//! Mage dual-stream NR-MMDiT.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor, Var, D};
use candle_gen::gen_core::{PrecisionFloorComponent, Quant};
use candle_gen::quant::{AdaptLinear as QLinear, PackedWeightSidecars};
use candle_gen::train::projection::FrozenProjectionPack;
use candle_gen_boogu::loader::Weights;

use crate::config::{HEAD_DIM, NORM_EPS};
use crate::quant::{linear, move_onto, quantize_onto, tensor_onto};
use crate::rope::{self, PackLayout, RopeTable};

fn streamed_linear(
    weights: &Weights,
    base: &str,
    bias: bool,
    sidecars: Option<&PackedWeightSidecars>,
) -> Result<QLinear> {
    let Some(sidecars) = sidecars.filter(|_| weights.contains(&format!("{base}.scales"))) else {
        return linear(weights, base, bias);
    };
    if !sidecars.contains(base) {
        candle_core::bail!(
            "mage streamed packed projection `{base}` has no prepared device-format sidecar"
        );
    }
    let dense_bias = if bias {
        Some(weights.get(&format!("{base}.bias"))?)
    } else {
        None
    };
    let base_linear = candle_gen::quant::QLinear::from_qtensor_dequant(
        Arc::new(sidecars.load(base, weights.device())?),
        dense_bias,
    );
    let scales = weights.get_f32(&format!("{base}.scales"))?;
    let (out_dim, groups) = scales.dims2()?;
    let group_size = weights
        .packed()
        .map_or(64, |config| config.group_size as usize);
    Ok(QLinear::from_packed(
        base_linear,
        groups * group_size,
        out_dim,
    ))
}

fn rms(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    if candle_gen::train::comparison::legacy_e1() {
        candle_gen::train::profile::cohort_reuse("mage:comparison-legacy-rms");
        // Exact pre-epic primitive chain (3e374b5271^); do not substitute the
        // inference-only no-backward RMS kernel or leave a new autograd owner.
        let norm = x
            .to_dtype(DType::F32)?
            .sqr()?
            .mean_keepdim(D::Minus1)?
            .affine(1., NORM_EPS)?
            .sqrt()?;
        return x
            .to_dtype(DType::F32)?
            .broadcast_div(&norm)?
            .broadcast_mul(&weight.to_dtype(DType::F32)?)?
            .to_dtype(x.dtype());
    }
    if candle_gen::train::comparison::active_stage().is_some() {
        candle_gen::train::profile::cohort_reuse("mage:comparison-shared-rms");
    }
    candle_gen::train::norm::rms_norm_diff(x, &weight.to_dtype(DType::F32)?, NORM_EPS)
}

#[cfg(test)]
fn layer_norm(x: &Tensor) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let mean = xf.mean_keepdim(D::Minus1)?;
    let centered = xf.broadcast_sub(&mean)?;
    let denom = centered
        .sqr()?
        .mean_keepdim(D::Minus1)?
        .affine(1., NORM_EPS)?
        .sqrt()?;
    centered.broadcast_div(&denom)?.to_dtype(x.dtype())
}

/// `x · (1 + scale) + shift` — the shared composable modulate (SW-6129) in this crate's
/// `(shift, scale)` argument order.
#[cfg(test)]
fn modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
    candle_gen::modulate::modulate(x, scale, shift)
}

/// `layer_norm(x) · (1 + scale) + shift`, in this crate's `(shift, scale)` order — the shared fused
/// AdaLN (SW-6129). `layer_norm` is the f32 `mean_keepdim` / sub / `sqr` / `mean_keepdim` /
/// `affine(1, eps)` / `sqrt` / div chain cast back to `x`'s dtype, i.e. `AdaLnChain::layer(NORM_EPS)`
/// op for op (`affine(1, eps)` is `+ eps`); the modulation runs in `x`'s dtype as before.
fn ln_modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let spec = candle_gen::modulate::AdaLnChain::layer(NORM_EPS);
    candle_gen::modulate::adaln_chain(x, &spec, scale, shift)
}

struct TimestepEmbedder {
    l1: QLinear,
    l2: QLinear,
}

impl TimestepEmbedder {
    fn load(w: &Weights) -> Result<Self> {
        Ok(Self {
            l1: linear(w, "time_text_embed.timestep_embedder.linear_1", true)?,
            l2: linear(w, "time_text_embed.timestep_embedder.linear_2", true)?,
        })
    }

    fn forward(&self, sigma: &Tensor, dtype: DType) -> Result<Tensor> {
        let half = 128usize;
        let mut freqs = candle_gen::timestep::sinusoid_inv_freq_f32(
            2 * half,
            &candle_gen::timestep::SinusoidSpec::diffusers_cos_first(),
        )
        .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
        if dtype == DType::BF16 {
            freqs = Tensor::from_vec(freqs, half, sigma.device())?
                .to_dtype(DType::BF16)?
                .to_dtype(DType::F32)?
                .to_vec1()?;
        }
        let f = Tensor::from_vec(freqs, (1, half), sigma.device())?;
        let t = sigma.to_dtype(DType::F32)?.unsqueeze(1)?;
        let a = t.broadcast_mul(&f)?.affine(1000., 0.)?;
        let emb = Tensor::cat(&[a.cos()?, a.sin()?], 1)?.to_dtype(dtype)?;
        self.l2.forward(&self.l1.forward(&emb)?.silu()?)
    }

    fn place(&mut self, quant: Option<Quant>, device: &Device) -> Result<()> {
        place_linear(&mut self.l1, quant, device)?;
        place_linear(&mut self.l2, quant, device)
    }

    fn quantized_count(&self) -> usize {
        usize::from(self.l1.is_quantized()) + usize::from(self.l2.is_quantized())
    }
}

struct FeedForward {
    proj: QLinear,
    out: QLinear,
}

impl FeedForward {
    fn load_with_sidecars(
        w: &Weights,
        prefix: &str,
        sidecars: Option<&PackedWeightSidecars>,
    ) -> Result<Self> {
        Ok(Self {
            proj: streamed_linear(w, &format!("{prefix}.net.0.proj"), true, sidecars)?,
            out: streamed_linear(w, &format!("{prefix}.net.2"), true, sidecars)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Candle's `gelu` is the tanh approximation used by diffusers' gelu-approximate.
        self.out.forward(&self.proj.forward(x)?.gelu()?)
    }

    fn place(&mut self, quant: Option<Quant>, device: &Device) -> Result<()> {
        place_linear(&mut self.proj, quant, device)?;
        place_linear(&mut self.out, quant, device)
    }

    fn quantized_count(&self) -> usize {
        usize::from(self.proj.is_quantized()) + usize::from(self.out.is_quantized())
    }
}

struct JointAttention {
    image_pack: Option<FrozenProjectionPack>,
    text_pack: Option<FrozenProjectionPack>,
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    to_out: QLinear,
    add_q: QLinear,
    add_k: QLinear,
    add_v: QLinear,
    add_out: QLinear,
    norm_q: Tensor,
    norm_k: Tensor,
    norm_add_q: Tensor,
    norm_add_k: Tensor,
    heads: usize,
}

#[cfg(any(test, feature = "testkit"))]
pub mod attention_head_chunk_probe {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MAX_CHUNK_COUNT: AtomicUsize = AtomicUsize::new(0);

    pub fn reset() {
        MAX_CHUNK_COUNT.store(0, Ordering::Relaxed);
    }

    pub fn max_chunk_count() -> usize {
        MAX_CHUNK_COUNT.load(Ordering::Relaxed)
    }

    pub(super) fn record(count: usize) {
        MAX_CHUNK_COUNT.fetch_max(count, Ordering::Relaxed);
    }
}

#[cfg(any(test, feature = "testkit"))]
fn record_attention_head_chunk_count(count: usize) {
    attention_head_chunk_probe::record(count);
}

#[cfg(not(any(test, feature = "testkit")))]
fn record_attention_head_chunk_count(_count: usize) {}

/// Bound the score tensor over complete attention heads before falling back to query rows.
///
/// Mage repeatedly feeds BF16 attention output back through the diffusion trajectory. Query-row
/// chunking changes GEMM's `M` dimension and can amplify otherwise-small rounding differences across
/// steps. Complete heads are independent, and the shared planner can fit three full Mage heads in the
/// 64 Mi score budget at 1024px. Splitting that axis keeps every query GEMM shape intact while the
/// shared kernel remains the single-head fallback for shapes where one head itself exceeds budget.
fn sdpa_planned_by_heads(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    plan: candle_gen::gen_core::attention_budget::AttentionPlan<'_>,
) -> candle_gen::Result<Tensor> {
    let (b, h, sq, _d) = q.dims4()?;
    let sk = k.dim(2)?;
    let head_plan = plan
        .budget
        .head_chunks(b as u64, h as u64, sq as u64, sk as u64);
    // A call the shared router sends to a fused kernel (flash, or an opted-in INT8 / Sol-Attn
    // route) materializes no scores for the head chunks to bound: one launch (SW-6130, SW-6132).
    let fused = candle_gen::fused_attention::route_attention_kernel(q, k, v, None).is_fused();
    if fused || !head_plan.chunks_heads() {
        record_attention_head_chunk_count(1);
        return candle_gen::fused_attention::training_sdpa_bhsd(
            q,
            k,
            v,
            scale,
            None,
            |scores| {
                if scores.track_op() {
                    candle_nn::ops::softmax(scores, D::Minus1)
                } else {
                    candle_nn::ops::softmax_last_dim(scores)
                }
            },
            plan,
        );
    }

    let heads_per_chunk = head_plan.heads_per_chunk() as usize;
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < h {
        if plan.is_cancelled() {
            return Err(candle_gen::CandleError::Canceled);
        }
        let len = heads_per_chunk.min(h - start);
        chunks.push(candle_gen::fused_attention::training_sdpa_bhsd(
            &q.narrow(1, start, len)?,
            &k.narrow(1, start, len)?,
            &v.narrow(1, start, len)?,
            scale,
            None,
            |scores| {
                if scores.track_op() {
                    candle_nn::ops::softmax(scores, D::Minus1)
                } else {
                    candle_nn::ops::softmax_last_dim(scores)
                }
            },
            plan,
        )?);
        start += len;
    }
    record_attention_head_chunk_count(chunks.len());
    Ok(Tensor::cat(&chunks, 1)?)
}

impl JointAttention {
    fn load_with_sidecars(
        w: &Weights,
        prefix: &str,
        heads: usize,
        sidecars: Option<&PackedWeightSidecars>,
    ) -> Result<Self> {
        let l = |name: &str| streamed_linear(w, &format!("{prefix}.{name}"), true, sidecars);
        Ok(Self {
            image_pack: None,
            text_pack: None,
            to_q: l("to_q")?,
            to_k: l("to_k")?,
            to_v: l("to_v")?,
            to_out: l("to_out.0")?,
            add_q: l("add_q_proj")?,
            add_k: l("add_k_proj")?,
            add_v: l("add_v_proj")?,
            add_out: l("to_add_out")?,
            norm_q: w.get(&format!("{prefix}.norm_q.weight"))?,
            norm_k: w.get(&format!("{prefix}.norm_k.weight"))?,
            norm_add_q: w.get(&format!("{prefix}.norm_added_q.weight"))?,
            norm_add_k: w.get(&format!("{prefix}.norm_added_k.weight"))?,
            heads,
        })
    }

    fn forward_with_memory(
        &self,
        image: &Tensor,
        text: &Tensor,
        table: &RopeTable,
        layout: &PackLayout,
        attention_budget: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> Result<(Tensor, Tensor)> {
        let (_, ni, _) = image.dims3()?;
        let (_, nt, _) = text.dims3()?;
        let shape_i = (ni, self.heads, HEAD_DIM);
        let shape_t = (nt, self.heads, HEAD_DIM);
        let project = |pack: &Option<FrozenProjectionPack>,
                       x: &Tensor,
                       q: &QLinear,
                       k: &QLinear,
                       v: &QLinear|
         -> Result<(Tensor, Tensor, Tensor)> {
            if let Some(pack) = pack {
                candle_gen::train::profile::cohort_reuse("mage:frozen-projection-pack");
                let mut ys = pack.forward_adapt(x, &[q, k, v])?.into_iter();
                Ok((ys.next().unwrap(), ys.next().unwrap(), ys.next().unwrap()))
            } else {
                Ok((q.forward(x)?, k.forward(x)?, v.forward(x)?))
            }
        };
        let (iq, ik, iv) = project(&self.image_pack, image, &self.to_q, &self.to_k, &self.to_v)?;
        let (tq, tk, tv) = project(&self.text_pack, text, &self.add_q, &self.add_k, &self.add_v)?;
        let iq = rope::apply(&rms(&iq.reshape(shape_i)?, &self.norm_q)?, table)?;
        let ik = rope::apply(&rms(&ik.reshape(shape_i)?, &self.norm_k)?, table)?;
        let iv = iv.reshape(shape_i)?;
        let tq = rms(&tq.reshape(shape_t)?, &self.norm_add_q)?;
        let tk = rms(&tk.reshape(shape_t)?, &self.norm_add_k)?;
        let tv = tv.reshape(shape_t)?;

        let image_cu = layout.image_cu();
        let text_cu = layout.text_cu();
        let mut image_parts = Vec::with_capacity(layout.segments());
        let mut text_parts = Vec::with_capacity(layout.segments());
        for s in 0..layout.segments() {
            if cancel.is_cancelled() {
                candle_core::bail!("mage canceled");
            }
            let il = image_cu[s + 1] - image_cu[s];
            let tl = text_cu[s + 1] - text_cu[s];
            let joint = |t: &Tensor, i: &Tensor| -> Result<Tensor> {
                Tensor::cat(
                    &[t.narrow(0, text_cu[s], tl)?, i.narrow(0, image_cu[s], il)?],
                    0,
                )?
                .transpose(0, 1)?
                .unsqueeze(0)
            };
            let q = joint(&tq, &iq)?;
            let k = joint(&tk, &ik)?;
            let v = joint(&tv, &iv)?;
            let plan = candle_gen::gen_core::attention_budget::AttentionPlan::budgeted(
                candle_gen::gen_core::attention_budget::AttentionBudget::from_score_elements(
                    attention_budget as u64,
                    false,
                ),
            )
            .with_cancel(cancel);
            let o = sdpa_planned_by_heads(&q, &k, &v, (HEAD_DIM as f64).powf(-0.5), plan)
                .map_err(|error| candle_core::Error::Msg(error.to_string()))?
                .squeeze(0)?
                .transpose(0, 1)?
                .reshape((tl + il, self.heads * HEAD_DIM))?;
            text_parts.push(o.narrow(0, 0, tl)?);
            image_parts.push(o.narrow(0, tl, il)?);
        }
        let image = Tensor::cat(&image_parts.iter().collect::<Vec<_>>(), 0)?.unsqueeze(0)?;
        let text = Tensor::cat(&text_parts.iter().collect::<Vec<_>>(), 0)?.unsqueeze(0)?;
        Ok((self.to_out.forward(&image)?, self.add_out.forward(&text)?))
    }

    fn place(&mut self, quant: Option<Quant>, device: &Device) -> Result<()> {
        for linear in [
            &mut self.to_q,
            &mut self.to_k,
            &mut self.to_v,
            &mut self.to_out,
            &mut self.add_q,
            &mut self.add_k,
            &mut self.add_v,
            &mut self.add_out,
        ] {
            place_linear(linear, quant, device)?;
        }
        for tensor in [
            &mut self.norm_q,
            &mut self.norm_k,
            &mut self.norm_add_q,
            &mut self.norm_add_k,
        ] {
            tensor_onto(tensor, device)?;
        }
        Ok(())
    }

    fn quantized_count(&self) -> usize {
        [
            &self.to_q,
            &self.to_k,
            &self.to_v,
            &self.to_out,
            &self.add_q,
            &self.add_k,
            &self.add_v,
            &self.add_out,
        ]
        .into_iter()
        .filter(|linear| linear.is_quantized())
        .count()
    }
}

struct Block {
    image_mod: QLinear,
    text_mod: QLinear,
    attention: JointAttention,
    image_ff: FeedForward,
    text_ff: FeedForward,
}

enum MageBlocks {
    Resident(Vec<Block>),
    Streamed {
        dir: PathBuf,
        depth: usize,
        heads: usize,
        sidecars: Option<Arc<PackedWeightSidecars>>,
        target_device: Device,
    },
}

#[cfg(feature = "testkit")]
pub mod block_window_probe {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MATERIALIZED_WINDOWS: AtomicUsize = AtomicUsize::new(0);

    pub fn reset() {
        MATERIALIZED_WINDOWS.store(0, Ordering::Relaxed);
    }

    pub fn materialized_windows() -> usize {
        MATERIALIZED_WINDOWS.load(Ordering::Relaxed)
    }

    pub(super) fn record() {
        MATERIALIZED_WINDOWS.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(feature = "testkit")]
fn record_materialized_window() {
    block_window_probe::record();
}

#[cfg(not(feature = "testkit"))]
fn record_materialized_window() {}

struct Mods {
    shift: Tensor,
    scale: Tensor,
    gate: Tensor,
}

impl Block {
    fn load(w: &Weights, prefix: &str, heads: usize) -> Result<Self> {
        Self::load_with_sidecars(w, prefix, heads, None)
    }

    fn load_with_sidecars(
        w: &Weights,
        prefix: &str,
        heads: usize,
        sidecars: Option<&PackedWeightSidecars>,
    ) -> Result<Self> {
        Ok(Self {
            image_mod: streamed_linear(w, &format!("{prefix}.img_mod.1"), true, sidecars)?,
            text_mod: streamed_linear(w, &format!("{prefix}.txt_mod.1"), true, sidecars)?,
            attention: JointAttention::load_with_sidecars(
                w,
                &format!("{prefix}.attn"),
                heads,
                sidecars,
            )?,
            image_ff: FeedForward::load_with_sidecars(w, &format!("{prefix}.img_mlp"), sidecars)?,
            text_ff: FeedForward::load_with_sidecars(w, &format!("{prefix}.txt_mlp"), sidecars)?,
        })
    }

    fn mods(linear: &QLinear, temb: &Tensor, ids: &Tensor, tokens: usize) -> Result<(Mods, Mods)> {
        let p = linear.forward(&temb.silu()?)?;
        let dim = p.dim(1)? / 6;
        let one = |offset: usize| -> Result<Mods> {
            let expand = |part: usize| -> Result<Tensor> {
                p.narrow(1, offset + part * dim, dim)?
                    .contiguous()?
                    .index_select(ids, 0)?
                    .reshape((1, tokens, dim))
            };
            Ok(Mods {
                shift: expand(0)?,
                scale: expand(1)?,
                gate: expand(2)?,
            })
        };
        Ok((one(0)?, one(3 * dim)?))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_memory(
        &self,
        image: Tensor,
        text: Tensor,
        temb: &Tensor,
        table: &RopeTable,
        layout: &PackLayout,
        attention_budget: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> Result<(Tensor, Tensor)> {
        let image_ids = layout.image_segment_ids(image.device())?;
        let text_ids: Vec<u32> = layout
            .text_lens()
            .iter()
            .enumerate()
            .flat_map(|(i, n)| std::iter::repeat_n(i as u32, *n))
            .collect();
        let text_ids = Tensor::from_vec(text_ids, layout.text_tokens(), text.device())?;
        let (im1, im2) = Self::mods(&self.image_mod, temb, &image_ids, layout.image_tokens())?;
        let (tx1, tx2) = Self::mods(&self.text_mod, temb, &text_ids, layout.text_tokens())?;
        let imn = ln_modulate(&image, &im1.shift, &im1.scale)?;
        let txn = ln_modulate(&text, &tx1.shift, &tx1.scale)?;
        let (ia, ta) = self.attention.forward_with_memory(
            &imn,
            &txn,
            table,
            layout,
            attention_budget,
            cancel,
        )?;
        let image = (&image + ia.broadcast_mul(&im1.gate)?)?;
        let text = (&text + ta.broadcast_mul(&tx1.gate)?)?;
        let iff = self
            .image_ff
            .forward(&ln_modulate(&image, &im2.shift, &im2.scale)?)?;
        let tff = self
            .text_ff
            .forward(&ln_modulate(&text, &tx2.shift, &tx2.scale)?)?;
        Ok((
            (&image + iff.broadcast_mul(&im2.gate)?)?,
            (&text + tff.broadcast_mul(&tx2.gate)?)?,
        ))
    }

    fn place(&mut self, quant: Option<Quant>, device: &Device) -> Result<()> {
        place_linear(&mut self.image_mod, quant, device)?;
        place_linear(&mut self.text_mod, quant, device)?;
        self.attention.place(quant, device)?;
        self.image_ff.place(quant, device)?;
        self.text_ff.place(quant, device)
    }

    fn quantized_count(&self) -> usize {
        usize::from(self.image_mod.is_quantized())
            + usize::from(self.text_mod.is_quantized())
            + self.attention.quantized_count()
            + self.image_ff.quantized_count()
            + self.text_ff.quantized_count()
    }
}

pub struct MageTransformer {
    packed_source: bool,
    image_in: QLinear,
    text_norm: Tensor,
    text_in: QLinear,
    timestep: TimestepEmbedder,
    blocks: MageBlocks,
    final_mod: QLinear,
    output: QLinear,
    dtype: DType,
    training_rope: Vec<(PackLayout, RopeTable)>,
    // Frozen initial conditioning base only. Live txt_in residuals are evaluated each step.
    training_text: Vec<(
        candle_core::TensorId,
        candle_core::TensorId,
        candle_core::TensorId,
        Option<candle_core::TensorId>,
        Tensor,
        Tensor,
    )>,
}

impl MageTransformer {
    /// Retained geometry and initial-conditioning base outputs, priced before allocation.
    pub(crate) fn training_preparation_bytes(&self, inputs: &[(&Tensor, &PackLayout)]) -> u64 {
        if !candle_gen::train::policy::cache_enabled() {
            return 0;
        }
        let mut layouts = Vec::new();
        let mut ids = std::collections::HashSet::new();
        let mut bytes = 0usize;
        for (text, layout) in inputs {
            if !layouts.contains(layout) {
                layouts.push(*layout);
                bytes += layout.image_tokens() * HEAD_DIM * self.dtype.size_in_bytes();
            }
            if !text.track_op() && !self.text_norm.track_op() && ids.insert(text.id()) {
                if let Some(base) = self
                    .text_in
                    .dense_base()
                    .filter(|b| !b.weight().track_op() && !b.bias().is_some_and(Tensor::track_op))
                {
                    bytes += (text.elem_count()
                        + text.elem_count() / text.dims()[2] * base.weight().dims()[0])
                        * self.dtype.size_in_bytes();
                }
            }
        }
        bytes as u64
    }

    /// Maximum deterministic scratch during the sequential preparation above.
    /// RoPE keeps its f32 angles and one f32 trig output while casting. Frozen
    /// text normalization can overlap its input cast, f32 full-width intermediates,
    /// reduction rows and weight cast; retained norm/output tensors are priced separately.
    pub(crate) fn training_preparation_workspace_bytes(
        &self,
        inputs: &[(&Tensor, &PackLayout)],
    ) -> u64 {
        if !candle_gen::train::policy::cache_enabled() {
            return 0;
        }
        inputs
            .iter()
            .map(|(text, layout)| {
                let rope = layout.image_tokens() as u64 * (HEAD_DIM / 2) as u64 * 8;
                let norm = if !text.track_op()
                    && !self.text_norm.track_op()
                    && self.text_in.dense_base().is_some_and(|base| {
                        !base.weight().track_op() && !base.bias().is_some_and(Tensor::track_op)
                    }) {
                    let elements = text.elem_count() as u64;
                    let width = *text.dims().last().expect("validated text rank") as u64;
                    elements * (12 + self.dtype.size_in_bytes() as u64)
                        + width * 4
                        + elements / width * 12
                } else {
                    0
                };
                rope.max(norm)
            })
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn prepare_training(&mut self, inputs: &[(&Tensor, &PackLayout)]) -> Result<()> {
        if candle_gen::train::policy::projection_enabled() {
            if let MageBlocks::Resident(blocks) = &mut self.blocks {
                for block in blocks {
                    let a = &mut block.attention;
                    if a.image_pack.is_none() {
                        a.image_pack = FrozenProjectionPack::prepare_adapt(&mut [
                            &mut a.to_q,
                            &mut a.to_k,
                            &mut a.to_v,
                        ])?;
                    }
                    if a.text_pack.is_none() {
                        a.text_pack = FrozenProjectionPack::prepare_adapt(&mut [
                            &mut a.add_q,
                            &mut a.add_k,
                            &mut a.add_v,
                        ])?;
                    }
                }
            }
        }
        self.training_rope.clear();
        self.training_text.clear();
        if !candle_gen::train::policy::cache_enabled() {
            return Ok(());
        }
        for (text, layout) in inputs {
            if !self.training_rope.iter().any(|(key, _)| key == *layout) {
                self.training_rope.push((
                    (*layout).clone(),
                    RopeTable::build(layout, self.dtype, text.device())?,
                ));
            }
            if !text.track_op()
                && !self.text_norm.track_op()
                && !self.training_text.iter().any(|(id, ..)| *id == text.id())
            {
                if let Some(base) = self
                    .text_in
                    .dense_base()
                    .filter(|b| !b.weight().track_op() && !b.bias().is_some_and(Tensor::track_op))
                {
                    let normed = rms(&text.to_dtype(self.dtype)?, &self.text_norm)?;
                    let output = candle_nn::Module::forward(base, &normed)?;
                    self.training_text.push((
                        text.id(),
                        self.text_norm.id(),
                        base.weight().id(),
                        base.bias().map(Tensor::id),
                        normed,
                        output,
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn visit_adaptable_mut(
        &mut self,
        visitor: &mut dyn FnMut(&str, &mut candle_gen::quant::AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        visitor("img_in", &mut self.image_in)?;
        visitor("txt_in", &mut self.text_in)?;
        visitor(
            "time_text_embed.timestep_embedder.linear_1",
            &mut self.timestep.l1,
        )?;
        visitor(
            "time_text_embed.timestep_embedder.linear_2",
            &mut self.timestep.l2,
        )?;
        match &mut self.blocks {
            MageBlocks::Resident(blocks) => {
                for (index, block) in blocks.iter_mut().enumerate() {
                    let prefix = format!("transformer_blocks.{index}");
                    visitor(&format!("{prefix}.img_mod.1"), &mut block.image_mod)?;
                    visitor(&format!("{prefix}.txt_mod.1"), &mut block.text_mod)?;
                    for (name, linear) in [
                        ("to_q", &mut block.attention.to_q),
                        ("to_k", &mut block.attention.to_k),
                        ("to_v", &mut block.attention.to_v),
                        ("to_out.0", &mut block.attention.to_out),
                        ("add_q_proj", &mut block.attention.add_q),
                        ("add_k_proj", &mut block.attention.add_k),
                        ("add_v_proj", &mut block.attention.add_v),
                        ("to_add_out", &mut block.attention.add_out),
                    ] {
                        visitor(&format!("{prefix}.attn.{name}"), linear)?;
                    }
                    visitor(
                        &format!("{prefix}.img_mlp.net.0.proj"),
                        &mut block.image_ff.proj,
                    )?;
                    visitor(&format!("{prefix}.img_mlp.net.2"), &mut block.image_ff.out)?;
                    visitor(
                        &format!("{prefix}.txt_mlp.net.0.proj"),
                        &mut block.text_ff.proj,
                    )?;
                    visitor(&format!("{prefix}.txt_mlp.net.2"), &mut block.text_ff.out)?;
                }
            }
            MageBlocks::Streamed { .. } => {
                candle_core::bail!(
                    "Mage adapters require resident transformer blocks; disable block streaming"
                )
            }
        }
        visitor("norm_out.linear", &mut self.final_mod)?;
        visitor("proj_out", &mut self.output)
    }

    pub fn load(dir: &Path, cfg: &crate::config::MageConfig, device: &Device) -> Result<Self> {
        Self::load_with_quant(dir, cfg, None, device)
    }

    pub(crate) fn load_dtype(
        dir: &Path,
        cfg: &crate::config::MageConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let weights = Weights::from_dir(dir, device, dtype)?;
        Self::from_resident_weights(&weights, cfg, dtype)
    }

    pub fn load_with_quant(
        dir: &Path,
        cfg: &crate::config::MageConfig,
        quant: Option<Quant>,
        device: &Device,
    ) -> Result<Self> {
        let staging = if quant.is_some() {
            Device::Cpu
        } else {
            device.clone()
        };
        let mut weights = Weights::from_dir(dir, &staging, DType::BF16)?;
        // Dense snapshots stage on CPU and fold each projection directly onto the target. Physical
        // q4/q8 tiers are already packed: reopen their mmap on the target so `from_packed_gs` builds
        // each resident GGUF tensor there rather than leaving an idempotent packed projection on CPU.
        if quant.is_some() && weights.packed().is_some() {
            weights = Weights::from_dir(dir, device, DType::BF16)?;
        }
        let mut transformer = Self::from_resident_weights(&weights, cfg, DType::BF16)?;
        if quant.is_some() {
            transformer.place(quant, device)?;
            let count = transformer.quantized_linear_count();
            if count != 174 {
                candle_core::bail!(
                    "mage transformer quantized {count}/174 required live projections"
                );
            }
        }
        Ok(transformer)
    }

    /// Build the production transformer over a complete owned dense parameter map. Every returned
    /// variable retains its original checkpoint key and is reachable by the same forward used by
    /// inference; the full-base trainer optimizes this complete list rather than a curated subset.
    pub(crate) fn load_trainable(
        dir: &Path,
        cfg: &crate::config::MageConfig,
        device: &Device,
    ) -> Result<(Self, Vec<(String, Var)>)> {
        let (weights, named) = Weights::from_trainable_dir(dir, device, DType::F32)?;
        let transformer = Self::from_resident_weights(&weights, cfg, DType::F32)?;
        Ok((transformer, named))
    }

    fn from_resident_weights(
        weights: &Weights,
        cfg: &crate::config::MageConfig,
        dtype: DType,
    ) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(Block::load(
                weights,
                &format!("transformer_blocks.{i}"),
                cfg.num_heads,
            )?);
        }
        Ok(Self {
            packed_source: weights.packed().is_some(),
            image_in: linear(weights, "img_in", true)?,
            text_norm: weights.get("txt_norm.weight")?,
            text_in: linear(weights, "txt_in", true)?,
            timestep: TimestepEmbedder::load(weights)?,
            blocks: MageBlocks::Resident(blocks),
            final_mod: linear(weights, "norm_out.linear", true)?,
            output: linear(weights, "proj_out", true)?,
            dtype,
            training_rope: Vec::new(),
            training_text: Vec::new(),
        })
    }

    /// Load the non-block shell once and retain only the host-backed transformer directory for the
    /// shared block-window driver. Each window reopens a fresh mmap view and materializes exactly its
    /// block range on the target device.
    pub fn load_block_streamed(
        dir: &Path,
        cfg: &crate::config::MageConfig,
        quant: Option<Quant>,
        target_device: &Device,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> Result<Self> {
        let mut weights = Weights::from_dir(dir, &Device::Cpu, DType::BF16)?;
        let sidecars = if let Some(packed) = weights.packed() {
            let files = candle_gen::sorted_safetensors(dir, "mage")
                .map_err(|error| candle_core::Error::Msg(error.to_string()))?;
            let (_, sidecars) = PackedWeightSidecars::open_and_prepare_prefix_cancelable(
                &files,
                dir,
                packed,
                target_device,
                cancel,
                "transformer_blocks.",
            )?;
            Some(Arc::new(sidecars))
        } else {
            None
        };
        if quant.is_some() && sidecars.is_none() {
            candle_core::bail!(
                "mage dense q4/q8 transformer snapshots do not provide prepared device-format block sidecars"
            );
        }
        if quant.is_some() && sidecars.is_some() {
            weights = Weights::from_dir(dir, target_device, DType::BF16)?;
        }
        let mut transformer = Self {
            packed_source: weights.packed().is_some(),
            image_in: linear(&weights, "img_in", true)?,
            text_norm: weights.get("txt_norm.weight")?,
            text_in: linear(&weights, "txt_in", true)?,
            timestep: TimestepEmbedder::load(&weights)?,
            blocks: MageBlocks::Streamed {
                dir: dir.to_path_buf(),
                depth: cfg.depth,
                heads: cfg.num_heads,
                sidecars,
                target_device: target_device.clone(),
            },
            final_mod: linear(&weights, "norm_out.linear", true)?,
            output: linear(&weights, "proj_out", true)?,
            dtype: DType::BF16,
            training_rope: Vec::new(),
            training_text: Vec::new(),
        };
        transformer.place_non_blocks(quant, target_device)?;
        Ok(transformer)
    }

    fn place(&mut self, quant: Option<Quant>, device: &Device) -> Result<()> {
        self.place_non_blocks(quant, device)?;
        let MageBlocks::Resident(blocks) = &mut self.blocks else {
            return Ok(());
        };
        for block in blocks {
            block.place(quant, device)?;
        }
        Ok(())
    }

    fn place_non_blocks(&mut self, quant: Option<Quant>, device: &Device) -> Result<()> {
        place_linear(&mut self.image_in, quant, device)?;
        tensor_onto(&mut self.text_norm, device)?;
        place_linear(&mut self.text_in, quant, device)?;
        self.timestep.place(quant, device)?;
        let final_mod_quant = quant.map(|selected| {
            crate::quant::component_quant(PrecisionFloorComponent::TransformerHead, selected)
        });
        place_linear(&mut self.final_mod, final_mod_quant, device)?;
        place_linear(&mut self.output, quant, device)
    }

    pub fn quantized_linear_count(&self) -> usize {
        usize::from(self.image_in.is_quantized())
            + usize::from(self.text_in.is_quantized())
            + self.timestep.quantized_count()
            + self
                .blocks
                .resident()
                .map(|blocks| blocks.iter().map(Block::quantized_count).sum::<usize>())
                .unwrap_or(0)
            + usize::from(self.final_mod.is_quantized())
            + usize::from(self.output.is_quantized())
    }

    pub(crate) fn has_packed_source(&self) -> bool {
        self.packed_source
    }

    /// Inputs are packed `[1, image_tokens, 128]`, `[1, text_tokens, 2560]`, and one sigma per
    /// attention segment. Output is packed flow velocity `[1, image_tokens, 128]`.
    pub fn forward(
        &self,
        image: &Tensor,
        text: &Tensor,
        sigma: &Tensor,
        layout: &PackLayout,
    ) -> Result<Tensor> {
        self.forward_with_memory(
            image,
            text,
            sigma,
            layout,
            candle_gen::ATTN_SCORES_BUDGET,
            usize::MAX,
            &candle_gen::gen_core::CancelFlag::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory(
        &self,
        image: &Tensor,
        text: &Tensor,
        sigma: &Tensor,
        layout: &PackLayout,
        attention_budget: usize,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> Result<Tensor> {
        let temporary;
        let table =
            if let Some((_, table)) = self.training_rope.iter().find(|(key, table)| {
                key == layout && table.cos.device().same_device(image.device())
            }) {
                candle_gen::train::profile::cohort_reuse("mage:geometry-storage-hit");
                table
            } else {
                temporary = RopeTable::build(layout, self.dtype, image.device())?;
                &temporary
            };
        let image = self.image_in.forward(&image.to_dtype(self.dtype)?)?;
        let text = if let Some((_, norm_id, base_id, bias_id, normed, output)) =
            self.training_text.iter().find(|(id, ..)| *id == text.id())
        {
            if self.text_norm.id() != *norm_id
                || self.text_in.dense_base().map(|b| b.weight().id()) != Some(*base_id)
                || self
                    .text_in
                    .dense_base()
                    .and_then(|b| b.bias().map(Tensor::id))
                    != *bias_id
            {
                candle_core::bail!(
                    "mage prepared conditioning invalidated by norm/base replacement"
                );
            }
            candle_gen::train::profile::cohort_reuse("mage:frozen-caption-base-hit-live-residual");
            self.text_in.apply_residuals(normed, output.clone())?
        } else {
            self.text_in
                .forward(&rms(&text.to_dtype(self.dtype)?, &self.text_norm)?)?
        };
        let temb = self
            .timestep
            .forward(&sigma.to_dtype(self.dtype)?, self.dtype)?;
        let (next_image, next_text) = match &self.blocks {
            MageBlocks::Resident(blocks) => {
                let mut image = image;
                let mut text = text;
                for block in blocks {
                    if cancel.is_cancelled() {
                        candle_core::bail!("mage canceled");
                    }
                    (image, text) = block.forward_with_memory(
                        image,
                        text,
                        &temb,
                        table,
                        layout,
                        attention_budget,
                        cancel,
                    )?;
                }
                (image, text)
            }
            MageBlocks::Streamed {
                dir,
                depth,
                heads,
                sidecars,
                target_device,
            } => {
                let plan =
                    candle_gen::block_window::BlockPlan::new(*depth, transformer_window.max(1))
                        .map_err(|error| candle_core::Error::Msg(error.to_string()))?;
                candle_gen::block_window::run_windowed(
                    target_device,
                    &plan,
                    cancel,
                    (image, text),
                    || Weights::from_dir(dir, target_device, DType::BF16).map_err(Into::into),
                    |(mut image, mut text), weights, range| {
                        record_materialized_window();
                        let blocks = range
                            .map(|index| {
                                Block::load_with_sidecars(
                                    weights,
                                    &format!("transformer_blocks.{index}"),
                                    *heads,
                                    sidecars.as_deref(),
                                )
                            })
                            .collect::<Result<Vec<_>>>()?;
                        for block in &blocks {
                            if cancel.is_cancelled() {
                                return Err(candle_gen::CandleError::Canceled);
                            }
                            (image, text) = block
                                .forward_with_memory(
                                    image,
                                    text,
                                    &temb,
                                    table,
                                    layout,
                                    attention_budget,
                                    cancel,
                                )
                                .map_err(candle_gen::CandleError::from)?;
                        }
                        Ok((image, text))
                    },
                )
                .map_err(|error| candle_core::Error::Msg(error.to_string()))?
            }
        };
        let image = next_image;
        let _text = next_text;
        let params = self.final_mod.forward(&temb.silu()?)?;
        let dim = params.dim(1)? / 2;
        let ids = layout.image_segment_ids(image.device())?;
        // Output head is scale,shift—the opposite of block shift,scale,gate.
        let scale = params
            .narrow(1, 0, dim)?
            .contiguous()?
            .index_select(&ids, 0)?
            .reshape((1, layout.image_tokens(), dim))?;
        let shift = params
            .narrow(1, dim, dim)?
            .contiguous()?
            .index_select(&ids, 0)?
            .reshape((1, layout.image_tokens(), dim))?;
        self.output.forward(&ln_modulate(&image, &shift, &scale)?)
    }
}

impl MageBlocks {
    fn resident(&self) -> Option<&[Block]> {
        match self {
            Self::Resident(blocks) => Some(blocks),
            Self::Streamed { .. } => None,
        }
    }
}

fn place_linear(linear: &mut QLinear, quant: Option<Quant>, device: &Device) -> Result<()> {
    match quant {
        Some(quant) => quantize_onto(linear, quant, device),
        None => move_onto(linear, device),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
    use std::collections::HashMap;

    #[test]
    fn final_head_is_scale_then_shift() {
        let d = Device::Cpu;
        let x = Tensor::new(&[[[0f32, 4.]]], &d).unwrap();
        let scale = Tensor::ones((1, 1, 2), DType::F32, &d).unwrap();
        let shift = Tensor::new(&[[[10f32, 20.]]], &d).unwrap();
        let got = modulate(&layer_norm(&x).unwrap(), &shift, &scale)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        assert!((got[0][0][0] - 8.).abs() < 1e-4);
        assert!((got[0][0][1] - 22.).abs() < 1e-4);
    }

    #[test]
    fn quantized_projection_count_tracks_the_full_architecture() {
        assert_eq!(6 + crate::config::DEPTH * 14, 174);
    }

    #[test]
    fn bounded_attention_chunks_complete_heads_without_query_fallback() -> Result<()> {
        let device = Device::Cpu;
        let q = Tensor::randn(0f32, 1f32, (1, 2, 7, 4), &device)?;
        candle_gen::attention::chunk_probe::reset();
        attention_head_chunk_probe::reset();
        let full = sdpa_planned_by_heads(&q, &q, &q, 0.5, AttentionPlan::UNBOUNDED)
            .map_err(|error| candle_core::Error::Msg(error.to_string()))?;
        assert_eq!(attention_head_chunk_probe::max_chunk_count(), 1);
        assert_eq!(candle_gen::attention::chunk_probe::max_chunk_count(), 1);

        candle_gen::attention::chunk_probe::reset();
        attention_head_chunk_probe::reset();
        let bounded = sdpa_planned_by_heads(
            &q,
            &q,
            &q,
            0.5,
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(7 * 7, false)),
        )
        .map_err(|error| candle_core::Error::Msg(error.to_string()))?;
        assert_eq!(attention_head_chunk_probe::max_chunk_count(), 2);
        assert_eq!(candle_gen::attention::chunk_probe::max_chunk_count(), 1);
        assert_eq!(
            full.flatten_all()?.to_vec1::<f32>()?,
            bounded.flatten_all()?.to_vec1::<f32>()?,
        );
        Ok(())
    }

    #[test]
    fn bounded_head_chunks_honor_request_cancellation() {
        let device = Device::Cpu;
        let q = Tensor::randn(0f32, 1f32, (1, 2, 7, 4), &device).unwrap();
        let cancel = candle_gen::gen_core::CancelFlag::default();
        cancel.cancel();
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(7 * 7, false))
            .with_cancel(&cancel);
        let error = sdpa_planned_by_heads(&q, &q, &q, 0.5, plan).unwrap_err();
        assert!(matches!(error, candle_gen::CandleError::Canceled));
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn packed_streamed_projection_loads_prepared_device_format_sidecar() -> Result<()> {
        let device = Device::Cpu;
        let base = "transformer_blocks.0.attn.to_q";
        let dense = Tensor::randn(0f32, 1f32, (64usize, 128usize), &device)?;
        let (weight, scales, biases) = candle_gen::quant::pack_mlx_affine(&dense, 4, 64)?;
        let mut tensors = HashMap::new();
        tensors.insert(format!("{base}.weight"), weight);
        tensors.insert(format!("{base}.scales"), scales);
        tensors.insert(format!("{base}.biases"), biases);
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        candle_core::safetensors::save(&tensors, dir.join("model.safetensors"))?;
        std::fs::write(
            dir.join("config.json"),
            r#"{"quantization":{"bits":4,"group_size":64}}"#,
        )?;

        let weights = Weights::from_dir(&dir, &device, DType::BF16)?;
        let files = candle_gen::sorted_safetensors(&dir, "mage-test")
            .map_err(|error| candle_core::Error::Msg(error.to_string()))?;
        let (_source, sidecars) = PackedWeightSidecars::open_and_prepare_prefix_cancelable(
            &files,
            &dir,
            weights.packed().expect("packed fixture"),
            &device,
            &candle_gen::gen_core::CancelFlag::default(),
            "transformer_blocks.",
        )?;
        assert_eq!(sidecars.created_count(), 1);
        assert!(sidecars.contains(base));
        let direct = linear(&weights, base, false)?;
        let streamed = streamed_linear(&weights, base, false, Some(&sidecars))?;
        let input = Tensor::randn(0f32, 1f32, (3usize, 128usize), &device)?;
        assert_eq!(
            direct.forward(&input)?.to_vec2::<f32>()?,
            streamed.forward(&input)?.to_vec2::<f32>()?,
            "device-format sidecar changed the packed projection"
        );

        drop(streamed);
        drop(direct);
        drop(sidecars);
        drop(weights);
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::packed_streamed_projection_loads_prepared_device_format_sidecar");
        Ok(())
    }
}

/// SW-6129: the Mage DiT AdaLN sites are the shared fused composable-chain AdaLN.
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

    /// CPU: bit-identical to the former `modulate(&layer_norm(x)?, shift, scale)` for f32 / bf16 /
    /// f16 at hidden 3072 with per-token `[1, T, D]` (segment-gathered) modulation.
    #[test]
    fn ln_modulate_matches_the_former_layer_norm_and_modulate() {
        let dev = Device::Cpu;
        let d = crate::config::HIDDEN_SIZE;
        let x32 = values(&[1, 24, d], 3, 3.0, 0.4, &dev);
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let x = x32.to_dtype(dtype).unwrap();
            let shift = values(&[1, 24, d], 5, 0.5, 0.0, &dev)
                .to_dtype(dtype)
                .unwrap();
            let scale = values(&[1, 24, d], 7, 0.5, 0.0, &dev)
                .to_dtype(dtype)
                .unwrap();
            let want = modulate(&layer_norm(&x).unwrap(), &shift, &scale).unwrap();
            let got = ln_modulate(&x, &shift, &scale).unwrap();
            assert_eq!(bits(&got), bits(&want), "{dtype:?}");
        }
    }

    /// SW-6129 CUDA smoke: Mage `ln_modulate` (bf16, 1024^2: 4096 image tokens and 512 text tokens,
    /// per-token modulation) is fused (2 calls) and bit-identical to the switch-off chain.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        let dev = Device::new_cuda(0).unwrap();
        let d = crate::config::HIDDEN_SIZE;
        let bf = |t: Tensor| t.to_dtype(DType::BF16).unwrap();
        let image = bf(values(&[1, 4096, d], 11, 3.0, 0.3, &dev));
        let text = bf(values(&[1, 512, d], 12, 3.0, 0.3, &dev));
        let mi = (
            bf(values(&[1, 4096, d], 13, 0.5, 0.0, &dev)),
            bf(values(&[1, 4096, d], 14, 0.5, 0.0, &dev)),
        );
        let mt = (
            bf(values(&[1, 512, d], 15, 0.5, 0.0, &dev)),
            bf(values(&[1, 512, d], 16, 0.5, 0.0, &dev)),
        );
        assert_fused_and_bit_identical(
            "mage ln_modulate (bf16, [1,4096,3072] + [1,512,3072], per-token)",
            2,
            &|| {
                let a = ln_modulate(&image, &mi.0, &mi.1).unwrap();
                let b = ln_modulate(&text, &mt.0, &mt.1).unwrap();
                Tensor::cat(&[&a, &b], 1).unwrap()
            },
        );
    }
}
