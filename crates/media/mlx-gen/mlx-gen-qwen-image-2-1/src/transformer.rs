//! The Qwen-Image 2.1 single-stream DiT — a faithful port of diffusers'
//! `QwenImage21Transformer2DModel` (`transformer_qwenimage21.py` @
//! [`crate::UPSTREAM_DIFFUSERS_REVISION`]): the prefill path (`QwenImage21AttnProcessor`) and the
//! prefix-KV-cached decode path (`QwenImage21KVCache`, sc-25903).
//!
//! Text and image latents share **one joint sequence** ([`JointLayout`]): the projected text tokens
//! in order, condition-image blocks substituted at the vision slots the encoder reserved for them
//! (a later story), and the target image's tokens appended. Two behaviours distinguish 2.1:
//!
//! * **Block-causal attention** — `(q ≥ kv) or same_image_block`: the joint sequence is causal,
//!   every image block is internally bidirectional, and the target block (last) therefore sees
//!   everything. Realised exactly as upstream's SDPA processor does: one attention call per prefix
//!   segment (text segments with a causal mask over keys `[0, end)`, image segments unmasked) plus
//!   one unmasked call for the target over all keys.
//! * **`causal_condition`** — the shared modulation is computed for two timestep rows, the sampled
//!   `t` and `t = 0`; text/condition tokens read the `t = 0` row, target tokens their own.
//!
//! Together those two make every block's **prefix** hidden states — and so its prefix keys and
//! values — independent of the denoise step: a prefix token never attends to the target and never
//! reads the sampled timestep. [`PrefixKvCache`] is upstream's `QwenImage21KVCache`: the first model
//! evaluation runs the full joint sequence and keeps each block's prefix K/V
//! ([`QwenImage21Transformer::forward_joint_extract`]); every later one feeds the blocks the target
//! tokens only and attends over `[cached prefix, target]`
//! ([`QwenImage21Transformer::forward_joint_cached`]).
//!
//! Numerics: the model runs in the dtype of its weights (bf16 for the released checkpoint, f32 for
//! the parity fixtures); the zero-centred text norm, RoPE rotation and timestep sinusoids are
//! computed in f32 and rounded back, as upstream does. The 3-axis RoPE
//! (`axes_dims_rope = [16, 56, 56]`, `θ = 10000`) rotates **adjacent** channel pairs
//! (`view_as_complex`, `use_real=False`), unlike the text tower's half-split RoPE.

use std::rc::Rc;

use mlx_gen::adapters::{prefixed_paths, AdaptableHost, AdaptableLinear};
use mlx_gen::array::scalar;
use mlx_gen::attention::{AttentionOp, AttnMask, AttnPolicy};
use mlx_gen::nn::{gelu_tanh, rope_sincos_from_ids, silu, timestep_sincos};
use mlx_gen::train::lora::{LoraParams, TrainAdapter};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::fast::{layer_norm, rms_norm};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{add, broadcast_to, concatenate_axis, mean_axis, multiply, r#where, split, tanh};
use mlx_rs::transforms::checkpoint;
use mlx_rs::{Array, Dtype};

use crate::config::TransformerConfig;

/// Rotary base of the joint-sequence RoPE (`QwenImage21Rope(theta=10000)`).
const ROPE_THETA: f32 = 10_000.0;
/// Sinusoidal timestep projection width (`QwenImage21TemporalTimesteps(timestep_dim=256)`).
const TIMESTEP_DIM: usize = 256;
/// `time_factor`: the transformer receives `sigma` and scales it by 1000 inside.
const TIME_FACTOR: f32 = 1000.0;
/// Group size for a pre-quantized (packed) DiT — the codebase-wide default (64).
/// Single-sourced from [`crate::quant::GROUP_SIZE`]: the converter writes tiers at this group
/// size and the packed-detect loaders must read them back at the same one.
const GROUP_SIZE: i32 = crate::quant::GROUP_SIZE;

/// One run of the joint sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment {
    /// `len` prompt tokens (strictly causal among themselves).
    Text { len: usize },
    /// One image block of `height × width` latent tokens (row-major), internally bidirectional.
    /// The **last** image segment of a layout is the target being denoised; any earlier one is a
    /// condition image (edit path).
    Image { height: usize, width: usize },
}

/// The joint text/image token layout the transformer attends over. Built by the pipeline; for
/// text-to-image it is `[Text { len }, Image { target }]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointLayout {
    pub segments: Vec<Segment>,
}

impl JointLayout {
    /// The text-to-image layout: the prompt then the target image.
    pub fn text_to_image(text_len: usize, height: usize, width: usize) -> Self {
        Self {
            segments: vec![
                Segment::Text { len: text_len },
                Segment::Image { height, width },
            ],
        }
    }

    fn validate(&self) -> Result<()> {
        match self.segments.last() {
            Some(Segment::Image { height, width }) if *height > 0 && *width > 0 => Ok(()),
            _ => Err(Error::Msg(
                "qwen_image_2_1: the joint layout must end with the non-empty target image block"
                    .into(),
            )),
        }
    }

    fn segment_len(segment: &Segment) -> usize {
        match segment {
            Segment::Text { len } => *len,
            Segment::Image { height, width } => height * width,
        }
    }

    pub fn total_len(&self) -> usize {
        self.segments.iter().map(Self::segment_len).sum()
    }

    /// Tokens of the target image block.
    pub fn target_tokens(&self) -> usize {
        self.segments.last().map_or(0, Self::segment_len)
    }

    /// Everything before the target block.
    pub fn prefix_len(&self) -> usize {
        self.total_len() - self.target_tokens()
    }

    /// `(start, end, is_text)` runs over the prefix — `_qwenimage21_prefix_segments`.
    pub fn prefix_segments(&self) -> Vec<(usize, usize, bool)> {
        let mut out = Vec::new();
        let mut cursor = 0;
        for segment in &self.segments[..self.segments.len().saturating_sub(1)] {
            let len = Self::segment_len(segment);
            if len > 0 {
                out.push((
                    cursor,
                    cursor + len,
                    matches!(segment, Segment::Text { .. }),
                ));
            }
            cursor += len;
        }
        out
    }

    /// `(frame, height, width)` RoPE position per token — `QwenImage21Rope.forward`: text tokens
    /// advance one shared position on all three axes; each image block freezes the frame axis at
    /// the position reached so far and lays its tokens on a zero-centred grid, then advances the
    /// shared position by `max(height, width)`.
    pub fn position_ids(&self) -> Vec<[i32; 3]> {
        let mut ids = Vec::with_capacity(self.total_len());
        let mut position: i32 = 0;
        for segment in &self.segments {
            match *segment {
                Segment::Text { len } => {
                    for _ in 0..len {
                        ids.push([position, position, position]);
                        position += 1;
                    }
                }
                Segment::Image { height, width } => {
                    let (h, w) = (height as i32, width as i32);
                    for y in -(h - h / 2)..(h / 2) {
                        for x in -(w - w / 2)..(w / 2) {
                            ids.push([position, y, x]);
                        }
                    }
                    position += h.max(w);
                }
            }
        }
        ids
    }

    /// `true` at the target image's tokens.
    pub fn target_mask(&self) -> Vec<bool> {
        let total = self.total_len();
        let target = self.target_tokens();
        (0..total).map(|i| i >= total - target).collect()
    }
}

/// Zero-centred RMSNorm (`QwenImage21ZeroCenterRMSNorm`): effective scale `weight + 1`, f32.
fn zero_center_rms_norm(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    let dtype = x.dtype();
    let x32 = x.as_dtype(Dtype::Float32)?;
    let ms = mean_axis(&multiply(&x32, &x32)?, -1, true)?;
    let rrms = add(&ms, scalar(eps))?.rsqrt()?;
    let scale = add(&weight.as_dtype(Dtype::Float32)?, scalar(1.0))?;
    Ok(multiply(&multiply(&x32, &rrms)?, &scale)?.as_dtype(dtype)?)
}

/// `x · (1 + scale)` with the literal `1` in `scale`'s dtype (upstream's bf16 `1 + scale`).
fn scale_residual(x: &Array, scale: &Array) -> Result<Array> {
    let one = Array::from_f32(1.0).as_dtype(scale.dtype())?;
    Ok(multiply(x, &add(&one, scale)?)?)
}

/// Adjacent-pair complex rotation of `x` `[B, S, H, D]` by `cos`/`sin` `[S, D/2]`, in f32 and cast
/// back to `x`'s dtype: the shared [`mlx_gen::qkv::apply_rope`] (SW-6140) under
/// `RopeDtype::RestoreInput` — the same `nn::rope_rotate` kernel over the same `[1, S, 1, D/2]`
/// broadcast this crate's private copy ran.
fn apply_rope(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    mlx_gen::qkv::apply_rope(
        x,
        mlx_gen::qkv::RopeTables::new(cos, sin),
        mlx_gen::qkv::RopeStyle::AdjacentPair,
        mlx_gen::qkv::RotationAxes::TokenMajor,
        None,
        mlx_gen::qkv::RopeDtype::RestoreInput,
    )
}

#[derive(Clone)]
struct Attention {
    to_q: AdaptableLinear,
    to_k: AdaptableLinear,
    to_v: AdaptableLinear,
    to_out: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    heads: i32,
    head_dim: i32,
    eps: f32,
}

impl Attention {
    fn from_weights(w: &Weights, prefix: &str, cfg: &TransformerConfig) -> Result<Self> {
        let lin =
            |name: &str| mlx_gen::quant::lin(w, &format!("{prefix}.{name}"), false, GROUP_SIZE);
        Ok(Self {
            to_q: lin("to_q")?,
            to_k: lin("to_k")?,
            to_v: lin("to_v")?,
            to_out: lin("to_out.0")?,
            norm_q: w.require(&format!("{prefix}.norm_q.weight"))?.clone(),
            norm_k: w.require(&format!("{prefix}.norm_k.weight"))?.clone(),
            heads: cfg.num_attention_heads as i32,
            head_dim: cfg.attention_head_dim as i32,
            eps: cfg.eps,
        })
    }

    fn linears(&mut self) -> [&mut AdaptableLinear; 4] {
        [
            &mut self.to_q,
            &mut self.to_k,
            &mut self.to_v,
            &mut self.to_out,
        ]
    }

    /// `_qwenimage21_prepare_qkv` up to the cache bookkeeping: project, split into heads, QK-norm
    /// and rotate. Returns `(q, k, v)` as `[B, S, heads, head_dim]` — the layout upstream caches the
    /// prefix in — with `q`/`k` post-norm **and post-RoPE**, `v` the raw projection.
    fn project(&self, x: &Array, cos: &Array, sin: &Array) -> Result<(Array, Array, Array)> {
        let shape = x.shape().to_vec();
        let (b, s) = (shape[0], shape[1]);
        let heads = |y: Array| y.reshape(&[b, s, self.heads, self.head_dim]);
        let q = heads(self.to_q.forward(x)?)?;
        let k = heads(self.to_k.forward(x)?)?;
        let v = heads(self.to_v.forward(x)?)?;
        let q = rms_norm(&q, &self.norm_q, self.eps)?.as_dtype(v.dtype())?;
        let k = rms_norm(&k, &self.norm_k, self.eps)?.as_dtype(v.dtype())?;
        let q = apply_rope(&q, cos, sin)?;
        let k = apply_rope(&k, cos, sin)?;
        Ok((q, k, v))
    }

    /// `[B, heads, S, head_dim]` attention output → `to_out` over `[B, S, inner]`.
    fn merge(&self, out: &Array, b: i32, s: i32) -> Result<Array> {
        let out =
            out.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, s, self.heads * self.head_dim])?;
        self.to_out.forward(&out)
    }

    /// Block-causal attention over the joint sequence `x` `[B, S, inner]` — the prefill. With
    /// `capture`, the block's prefix `(k, v)` rows (`[B, prefix_len, heads, head_dim]`, exactly what
    /// the target's attention call below consumes for those keys) are pushed onto it: upstream's
    /// `kv_cache_mode == "extract"`. Capturing adds two slices and changes nothing else.
    #[allow(clippy::too_many_arguments)]
    fn forward_with_pag(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        prefix_segments: &[(usize, usize, bool)],
        prefix_len: usize,
        capture: Option<&mut Vec<(Array, Array)>>,
        perturb_target: bool,
    ) -> Result<Array> {
        let shape = x.shape().to_vec();
        let (b, s) = (shape[0], shape[1]);
        let (q, k, v) = self.project(x, cos, sin)?;
        if let Some(capture) = capture {
            let prefix = prefix_len as i32;
            capture.push((
                k.index((.., 0..prefix, .., ..)),
                v.index((.., 0..prefix, .., ..)),
            ));
        }
        let q = q.transpose_axes(&[0, 2, 1, 3])?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        let scale = (self.head_dim as f32).powf(-0.5);

        let mut outputs = Vec::with_capacity(prefix_segments.len() + 1);
        for &(start, end, is_text) in prefix_segments {
            let (start, end) = (start as i32, end as i32);
            let qs = q.index((.., .., start..end, ..));
            let ks = k.index((.., .., 0..end, ..));
            let vs = v.index((.., .., 0..end, ..));
            // A text run attends causally within itself and to everything before it; MLX's causal
            // mask aligns the diagonal to the last key, which is exactly that when the keys are
            // `[0, end)` and the queries `[start, end)`. An image block sees all of `[0, end)`.
            let mask = if is_text {
                AttnMask::Causal
            } else {
                AttnMask::None
            };
            outputs.push(AttentionOp::attend_bhsd(
                &qs,
                &ks,
                &vs,
                scale,
                mask,
                AttnPolicy::dense(),
            )?);
        }
        let prefix_len = prefix_len as i32;
        if perturb_target {
            outputs.push(v.index((.., .., prefix_len..s, ..)));
        } else {
            let qt = q.index((.., .., prefix_len..s, ..));
            outputs.push(AttentionOp::attend_bhsd(
                &qt,
                &k,
                &v,
                scale,
                AttnMask::None,
                AttnPolicy::dense(),
            )?);
        }
        let refs: Vec<&Array> = outputs.iter().collect();
        self.merge(&concatenate_axis(&refs, 2)?, b, s)
    }

    /// The cached decode (`kv_cache_mode == "cached"`): `x` is the **target tokens only**
    /// `[B, T, inner]`, `cos`/`sin` their RoPE rows, and the target attends — unmasked, as the
    /// block-causal mask degenerates to for target rows — over `[cached prefix, target]` keys and
    /// values (or bypasses SDPA/cache to `to_out(to_v(x))` when `perturb_target`).
    fn forward_cached_with_pag(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        cached_k: &Array,
        cached_v: &Array,
        perturb_target: bool,
    ) -> Result<Array> {
        if perturb_target {
            // In cached mode every token in `x` belongs to `TargetImage`, so identity
            // self-attention perturbation bypasses `to_q`/`to_k`/SDPA and cached prefix K/V
            // completely and projects `to_out(to_v(x))`.
            return self.to_out.forward(&self.to_v.forward(x)?);
        }
        let shape = x.shape().to_vec();
        let (b, s) = (shape[0], shape[1]);
        let (q, k, v) = self.project(x, cos, sin)?;
        // A text-free, reference-free layout has an empty prefix: nothing to prepend.
        let (k, v) = if cached_k.shape()[1] == 0 {
            (k, v)
        } else {
            (
                concatenate_axis(&[cached_k, &k], 1)?,
                concatenate_axis(&[cached_v, &v], 1)?,
            )
        };
        let q = q.transpose_axes(&[0, 2, 1, 3])?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        let scale = (self.head_dim as f32).powf(-0.5);
        let out = AttentionOp::attend_bhsd(&q, &k, &v, scale, AttnMask::None, AttnPolicy::dense())?;
        self.merge(&out, b, s)
    }
}

/// Trained-file (diffusers/peft) naming → fields. 2.1 is **single-stream**: one `to_q/k/v` +
/// `to_out.0` set serves the whole joint sequence — there is no text-stream `add_{q,k,v}_proj` /
/// `to_add_out` as on the 2512 dual-stream DiT, so a 2512 adapter's text-stream keys surface as
/// unmatched (the strict install refuses them by name) rather than landing anywhere.
impl AdaptableHost for Attention {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["to_q"] => Some(&mut self.to_q),
            ["to_k"] => Some(&mut self.to_k),
            ["to_v"] => Some(&mut self.to_v),
            ["to_out", "0"] => Some(&mut self.to_out),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["to_q", "to_k", "to_v", "to_out.0"]
            .into_iter()
            .map(String::from)
            .collect()
    }
}

#[derive(Clone)]
struct FeedForward {
    gate_layer: AdaptableLinear,
    proj: AdaptableLinear,
    out: AdaptableLinear,
}

impl FeedForward {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        let lin =
            |name: &str| mlx_gen::quant::lin(w, &format!("{prefix}.{name}"), false, GROUP_SIZE);
        Ok(Self {
            gate_layer: lin("gate_layer")?,
            proj: lin("proj")?,
            out: lin("out")?,
        })
    }

    /// `out(silu(gate(x)) · proj(x))`.
    fn forward(&self, x: &Array) -> Result<Array> {
        let gated = multiply(&silu(&self.gate_layer.forward(x)?)?, &self.proj.forward(x)?)?;
        self.out.forward(&gated)
    }
}

/// `img_mlp.{gate_layer, proj, out}` — the SwiGLU's three Linears, in checkpoint naming. The single
/// stream has no `txt_mlp`.
impl AdaptableHost for FeedForward {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["gate_layer"] => Some(&mut self.gate_layer),
            ["proj"] => Some(&mut self.proj),
            ["out"] => Some(&mut self.out),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["gate_layer", "proj", "out"]
            .into_iter()
            .map(String::from)
            .collect()
    }
}

/// Optional per-stage capture for the parity tests: every named intermediate, cast to f32, in
/// forward order. `None` costs nothing on the production path.
pub struct Trace<'a>(Option<&'a mut Vec<(String, Array)>>);

impl Trace<'_> {
    /// No capture — the production path.
    pub(crate) fn none() -> Trace<'static> {
        Trace(None)
    }

    fn push(&mut self, name: impl Into<String>, value: &Array) -> Result<()> {
        if let Some(sink) = self.0.as_deref_mut() {
            sink.push((name.into(), value.as_dtype(Dtype::Float32)?));
        }
        Ok(())
    }
}

/// Per-token modulation rows for one forward: `[1, S, inner]` each, already selected between the
/// sampled-timestep row (target tokens) and the `t = 0` row (prefix tokens).
#[derive(Clone)]
struct Modulation {
    scale1: Array,
    gate1: Array,
    scale2: Array,
    gate2: Array,
}

/// How one block's attention runs: the block-causal prefill over the whole joint sequence
/// (optionally capturing the prefix K/V), or the cached decode over the target tokens.
enum BlockAttention<'a> {
    Prefill {
        prefix_segments: &'a [(usize, usize, bool)],
        prefix_len: usize,
        capture: Option<&'a mut Vec<(Array, Array)>>,
    },
    Cached {
        k: &'a Array,
        v: &'a Array,
    },
}

#[derive(Clone)]
struct Block {
    attn: Attention,
    mlp: FeedForward,
    eps: f32,
}

impl Block {
    fn from_weights(w: &Weights, prefix: &str, cfg: &TransformerConfig) -> Result<Self> {
        Ok(Self {
            attn: Attention::from_weights(w, &format!("{prefix}.attn"), cfg)?,
            mlp: FeedForward::from_weights(w, &format!("{prefix}.img_mlp"))?,
            eps: cfg.eps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        index: usize,
        x: &Array,
        m: &Modulation,
        cos: &Array,
        sin: &Array,
        prefix_segments: &[(usize, usize, bool)],
        prefix_len: usize,
        trace: &mut Trace<'_>,
    ) -> Result<Array> {
        self.forward_with(
            index,
            x,
            m,
            cos,
            sin,
            BlockAttention::Prefill {
                prefix_segments,
                prefix_len,
                capture: None,
            },
            trace,
        )
    }

    /// The block body, shared by the prefill and the cached decode — only the attention differs.
    #[allow(clippy::too_many_arguments)]
    fn forward_with(
        &self,
        index: usize,
        x: &Array,
        m: &Modulation,
        cos: &Array,
        sin: &Array,
        attention: BlockAttention<'_>,
        trace: &mut Trace<'_>,
    ) -> Result<Array> {
        self.forward_with_pag(index, x, m, cos, sin, attention, false, trace)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_pag(
        &self,
        index: usize,
        x: &Array,
        m: &Modulation,
        cos: &Array,
        sin: &Array,
        attention: BlockAttention<'_>,
        perturb_target: bool,
        trace: &mut Trace<'_>,
    ) -> Result<Array> {
        let h = scale_residual(&layer_norm(x, None, None, self.eps)?, &m.scale1)?;
        #[cfg(test)]
        if index == 0 && crate::q4_diagnostic::capture_enabled() {
            crate::q4_diagnostic::capture_linear("attn.to_k", &self.attn.to_k, &h)?;
        }
        let a = match attention {
            BlockAttention::Prefill {
                prefix_segments,
                prefix_len,
                capture,
            } => self.attn.forward_with_pag(
                &h,
                cos,
                sin,
                prefix_segments,
                prefix_len,
                capture,
                perturb_target,
            )?,
            BlockAttention::Cached { k, v } => {
                self.attn
                    .forward_cached_with_pag(&h, cos, sin, k, v, perturb_target)?
            }
        };
        trace.push(format!("block_{index}_attn"), &a)?;
        let x = add(x, &multiply(&tanh(&m.gate1)?, &a)?)?;
        let h = scale_residual(&layer_norm(&x, None, None, self.eps)?, &m.scale2)?;
        #[cfg(test)]
        if index == 0 && crate::q4_diagnostic::capture_enabled() {
            crate::q4_diagnostic::capture_linear("img_mlp.gate_layer", &self.mlp.gate_layer, &h)?;
            let gated = multiply(
                &silu(&self.mlp.gate_layer.forward(&h)?)?,
                &self.mlp.proj.forward(&h)?,
            )?;
            crate::q4_diagnostic::capture_linear("img_mlp.out", &self.mlp.out, &gated)?;
        }
        let f = self.mlp.forward(&h)?;
        trace.push(format!("block_{index}_mlp"), &f)?;
        let out = add(&x, &multiply(&tanh(&m.gate2)?, &f)?)?;
        trace.push(format!("block_{index}_out"), &out)?;
        Ok(out)
    }
}

impl AdaptableHost for Block {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attn", rest @ ..] => self.attn.adaptable_mut(rest),
            ["img_mlp", rest @ ..] => self.mlp.adaptable_mut(rest),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = prefixed_paths("attn", &self.attn);
        out.extend(prefixed_paths("img_mlp", &self.mlp));
        out
    }
}

/// One block addressed by its **full** DiT path (`transformer_blocks.{index}.…`), so a training
/// adapter built against the whole transformer installs onto a lone (cloned) block unchanged —
/// the gradient-checkpoint segment reuses the very [`TrainAdapter::install_as`] the dense path
/// runs, which is what keeps the recompute numerically identical to the dense forward.
struct BlockHost<'a> {
    index: usize,
    block: &'a mut Block,
}

impl AdaptableHost for BlockHost<'_> {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["transformer_blocks", n, rest @ ..] if n.parse::<usize>() == Ok(self.index) => {
                self.block.adaptable_mut(rest)
            }
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        prefixed_paths(&format!("transformer_blocks.{}", self.index), &*self.block)
    }
}

/// The trainable adapter factors one transformer block carries during training (sc-24159).
pub struct BlockTrainables {
    /// The training adapter restricted to this block's targets (built against the whole DiT, so
    /// its paths are `transformer_blocks.{i}.…`), or `None` for a block with no trained target.
    pub adapter: Option<Rc<TrainAdapter>>,
    /// The factor keys ([`LoraParams`] keys) `adapter` reads, in the order they are threaded into
    /// the checkpoint segment as explicit inputs.
    pub keys: Vec<Rc<str>>,
}

/// What [`QwenImage21Transformer::forward_checkpointed`] needs to rebuild each block's adapters
/// inside its checkpoint segment: the live (traced) factor map plus the install parameters the
/// dense path's [`TrainAdapter::install_as`] takes.
pub struct CheckpointedTrainables<'a> {
    pub params: &'a LoraParams,
    /// One entry per transformer block, in block order.
    pub blocks: &'a [BlockTrainables],
    pub alpha: f32,
    pub rank: f32,
    pub lora_dtype: Option<Dtype>,
    pub lokr_dtype: Dtype,
}

/// Everything the block stack and the output head consume, built once per forward.
struct JointInputs {
    x: Array,
    m: Modulation,
    out_scale: Array,
    cos: Array,
    sin: Array,
    prefix_segments: Vec<(usize, usize, bool)>,
    prefix_len: usize,
    seq: i32,
    target: i32,
}

/// A fresh, exactly-sized buffer holding `x`'s values.
///
/// An MLX slice is a **view**: it shares (and keeps alive) the buffer it was cut from, so caching a
/// block's prefix rows as a slice would pin that block's whole prefill K/V — target rows included —
/// for every later step. This is upstream's `key[:, cache_write_slice].clone()` ("`clone()`, not
/// `contiguous()`"). `concatenate` always allocates its output, which neither `contiguous` (shares
/// an already-contiguous view) nor an arithmetic identity (may donate the input buffer) guarantees;
/// joining the two halves of the last axis back together is value-exact.
fn owned_copy(x: &Array) -> Result<Array> {
    let last = (x.ndim() - 1) as i32;
    let parts = split(x, 2, last)?;
    Ok(concatenate_axis(&[&parts[0], &parts[1]], last)?)
}

/// The prefix K/V of every block for one prompt branch — the port of upstream's
/// `QwenImage21KVCache` (sc-25903).
///
/// Built **only** by [`QwenImage21Transformer::forward_joint_extract`], complete and materialized,
/// and consumed by [`QwenImage21Transformer::forward_joint_cached`]; there is no way to hold an
/// empty or partly filled one. It belongs to the branch (prompt + references + target geometry) it
/// was extracted from: true CFG keeps one for the positive branch and an independent one for the
/// negative branch, whose prompt is a different prefix.
///
/// Per block it stores `(k, v)` as `[1, prefix_len, heads, head_dim]` in the model's compute dtype
/// — `k` post-QK-norm **and post-RoPE**, `v` the raw `to_v` projection, i.e. exactly the rows the
/// target's attention consumes for the prefix keys (upstream stores the same tensors in the same
/// layout). The arrays are evaluated and own their buffers: holding a cache holds
/// [`Self::nbytes`] and nothing else of the forward that produced it.
pub struct PrefixKvCache {
    layers: Vec<(Array, Array)>,
    /// RoPE rows of the target block (`[target_tokens, head_dim / 2]` each).
    target_cos: Array,
    target_sin: Array,
    prefix_len: usize,
    target_tokens: usize,
}

impl PrefixKvCache {
    /// Tokens of the cached prefix (text + condition-image blocks).
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Tokens of the target block this cache decodes for.
    pub fn target_tokens(&self) -> usize {
        self.target_tokens
    }

    /// Number of blocks cached — always the transformer's block count.
    pub fn num_blocks(&self) -> usize {
        self.layers.len()
    }

    /// Block `index`'s cached `(k, v)`, each `[1, prefix_len, heads, head_dim]`.
    pub fn layer(&self, index: usize) -> Option<(&Array, &Array)> {
        self.layers.get(index).map(|(k, v)| (k, v))
    }

    /// Bytes the cached K/V hold: `2 · blocks · prefix_len · inner_dim · itemsize`.
    pub fn nbytes(&self) -> usize {
        self.layers
            .iter()
            .map(|(k, v)| k.nbytes() + v.nbytes())
            .sum()
    }
}

/// Every non-block Linear of the DiT, in checkpoint (diffusers) naming — the dotted path an adapter
/// file addresses and the key [`QwenImage21Transformer::from_weights`] loads it from. 2.1 has no
/// per-block modulation Linear (one shared `modulation.1` feeds every block), so these are the only
/// Linears outside `transformer_blocks.{i}`.
pub const GLOBAL_ADAPTER_TARGETS: [&str; 8] = [
    "img_in",
    "txt_in.in_layer",
    "txt_in.out_layer",
    "time_text_embed.timestep_embedder.linear_1",
    "time_text_embed.timestep_embedder.linear_2",
    "modulation.1",
    "norm_out.linear",
    "proj_out",
];

/// Per-block adapter targets, relative to `transformer_blocks.{i}`: the attention projections and
/// the SwiGLU's three Linears. The single-stream DiT has no text-stream twin of any of them.
pub const BLOCK_ADAPTER_TARGETS: [&str; 7] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "img_mlp.gate_layer",
    "img_mlp.proj",
    "img_mlp.out",
];

/// The single-stream Qwen-Image 2.1 transformer.
pub struct QwenImage21Transformer {
    cfg: TransformerConfig,
    img_in: AdaptableLinear,
    txt_norm: Array,
    txt_in: AdaptableLinear,
    txt_out: AdaptableLinear,
    time_in: AdaptableLinear,
    time_out: AdaptableLinear,
    modulation: AdaptableLinear,
    blocks: Vec<Block>,
    norm_out: AdaptableLinear,
    proj_out: AdaptableLinear,
}

/// The 2.1 adapter key→module map (sc-24156): every Linear of the DiT, addressed by the path it is
/// keyed under in the checkpoint — per block [`BLOCK_ADAPTER_TARGETS`], outside the blocks
/// [`GLOBAL_ADAPTER_TARGETS`]. The norms (`norm_q`/`norm_k`, `txt_in.text_norm`) are not Linears
/// and are not adaptable.
///
/// Adapters install as forward-time residuals ([`AdaptableLinear::push`]) that never touch the
/// base, so the same map serves a dense bf16 DiT and a packed Q4/Q8 one alike.
///
/// A raw PEFT `PeftModel.save_pretrained` export wraps every module path in `base_model.model.`
/// (optionally over a `transformer.` / `diffusion_model.` namespace); the shared loader's prefix
/// detection only strips the namespaces, so the wrapper is routed here (sc-24158) — matching the
/// candle twin's normalisation. No checkpoint module is named `base_model`, so the alias can only
/// turn an otherwise-unmatched key into its projection.
impl AdaptableHost for QwenImage21Transformer {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["base_model", "model", "transformer" | "diffusion_model", rest @ ..]
            | ["base_model", "model", rest @ ..] => self.adaptable_mut(rest),
            ["transformer_blocks", n, rest @ ..] => self
                .blocks
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            ["img_in"] => Some(&mut self.img_in),
            ["txt_in", "in_layer"] => Some(&mut self.txt_in),
            ["txt_in", "out_layer"] => Some(&mut self.txt_out),
            ["time_text_embed", "timestep_embedder", "linear_1"] => Some(&mut self.time_in),
            ["time_text_embed", "timestep_embedder", "linear_2"] => Some(&mut self.time_out),
            ["modulation", "1"] => Some(&mut self.modulation),
            ["norm_out", "linear"] => Some(&mut self.norm_out),
            ["proj_out"] => Some(&mut self.proj_out),
            _ => None,
        }
    }

    /// The kohya `lora_unet_` surface: every per-block target plus [`GLOBAL_ADAPTER_TARGETS`], so a
    /// kohya file that also trains the globals resolves them through the same flattened table
    /// instead of surfacing them as unmatched. Collision-free once flattened (pinned by a test).
    fn adaptable_paths(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(i, b)| prefixed_paths(&format!("transformer_blocks.{i}"), b))
            .collect();
        out.extend(GLOBAL_ADAPTER_TARGETS.iter().map(|p| (*p).to_string()));
        out
    }
}

impl QwenImage21Transformer {
    /// Build from diffusers-keyed weights (`img_in.weight`, `transformer_blocks.{i}.…`, …).
    pub fn from_weights(w: &Weights, cfg: &TransformerConfig) -> Result<Self> {
        let lin = |name: &str| mlx_gen::quant::lin(w, name, false, GROUP_SIZE);
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Block::from_weights(
                w,
                &format!("transformer_blocks.{i}"),
                cfg,
            )?);
        }
        Ok(Self {
            cfg: cfg.clone(),
            img_in: lin("img_in")?,
            txt_norm: w.require("txt_in.text_norm.weight")?.clone(),
            txt_in: lin("txt_in.in_layer")?,
            txt_out: lin("txt_in.out_layer")?,
            time_in: lin("time_text_embed.timestep_embedder.linear_1")?,
            time_out: lin("time_text_embed.timestep_embedder.linear_2")?,
            modulation: lin("modulation.1")?,
            blocks,
            norm_out: lin("norm_out.linear")?,
            proj_out: lin("proj_out")?,
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.cfg
    }

    /// Number of single-stream `transformer_blocks`.
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// `true` when any Linear of the DiT holds a packed (Q4/Q8) base — the trainer refuses to
    /// train over one (sc-24159: the trainer is dense-bf16 only).
    pub fn is_quantized(&self) -> bool {
        let globals = [
            &self.img_in,
            &self.txt_in,
            &self.txt_out,
            &self.time_in,
            &self.time_out,
            &self.modulation,
            &self.norm_out,
            &self.proj_out,
        ];
        globals.iter().any(|lin| lin.is_quantized())
            || self.blocks.iter().any(|block| {
                [
                    &block.attn.to_q,
                    &block.attn.to_k,
                    &block.attn.to_v,
                    &block.attn.to_out,
                    &block.mlp.gate_layer,
                    &block.mlp.proj,
                    &block.mlp.out,
                ]
                .iter()
                .any(|lin| lin.is_quantized())
            })
    }

    /// Cast every dense weight (Linears and the three norm scales) to `dtype` — the trainer's
    /// compute-dtype switch (sc-24159: bf16 mixed precision over the bf16 release, or f32 over the
    /// f32 parity snapshot). Packed Linears are left untouched.
    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        for lin in [
            &mut self.img_in,
            &mut self.txt_in,
            &mut self.txt_out,
            &mut self.time_in,
            &mut self.time_out,
            &mut self.modulation,
            &mut self.norm_out,
            &mut self.proj_out,
        ] {
            lin.cast_weights(dtype)?;
        }
        self.txt_norm = self.txt_norm.as_dtype(dtype)?;
        for block in &mut self.blocks {
            for lin in block.attn.linears() {
                lin.cast_weights(dtype)?;
            }
            for lin in [
                &mut block.mlp.gate_layer,
                &mut block.mlp.proj,
                &mut block.mlp.out,
            ] {
                lin.cast_weights(dtype)?;
            }
            block.attn.norm_q = block.attn.norm_q.as_dtype(dtype)?;
            block.attn.norm_k = block.attn.norm_k.as_dtype(dtype)?;
        }
        Ok(())
    }

    /// The dtype the model computes in — its weight dtype (bf16 released, f32 fixtures).
    pub fn compute_dtype(&self) -> Dtype {
        self.img_in.weight_dtype().unwrap_or(Dtype::Float32)
    }

    /// Quantize every Linear to Q4/Q8; the two per-head norms and the text norm stay dense. The
    /// released DiT's input widths (64 / 4096 / 12288) all take the codebase-wide group size 64;
    /// a Linear whose input width is not a multiple of 64 (only the miniature parity snapshot has
    /// one) takes 32, and a width below 32 stays dense rather than failing the load.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        fn quantize_one(lin: &mut AdaptableLinear, bits: i32) -> Result<()> {
            let group = if lin.is_quant_aligned(Some(GROUP_SIZE)) {
                GROUP_SIZE
            } else if lin.is_quant_aligned(Some(32)) {
                32
            } else {
                return Ok(());
            };
            lin.quantize(bits, Some(group))
        }
        for lin in [
            &mut self.img_in,
            &mut self.txt_in,
            &mut self.txt_out,
            &mut self.time_in,
            &mut self.time_out,
            &mut self.modulation,
            &mut self.norm_out,
            &mut self.proj_out,
        ] {
            quantize_one(lin, bits)?;
        }
        for block in &mut self.blocks {
            for lin in block.attn.linears() {
                quantize_one(lin, bits)?;
            }
            for lin in [
                &mut block.mlp.gate_layer,
                &mut block.mlp.proj,
                &mut block.mlp.out,
            ] {
                quantize_one(lin, bits)?;
            }
        }
        Ok(())
    }

    /// The joint RoPE table `(cos, sin)`, each `[S, head_dim/2]` f32, for `layout`.
    pub fn rope(&self, layout: &JointLayout) -> Result<(Array, Array)> {
        self.rope_for_ids(&layout.position_ids())
    }

    /// The RoPE rows for explicit `(frame, height, width)` positions — [`Self::rope`] is this over
    /// the whole layout, the cached decode over the target block's rows alone.
    fn rope_for_ids(&self, ids: &[[i32; 3]]) -> Result<(Array, Array)> {
        let flat: Vec<f32> = ids.iter().flatten().map(|&p| p as f32).collect();
        let ids = Array::from_slice(&flat, &[ids.len() as i32, 3]);
        let axes: Vec<i32> = self.cfg.axes_dims_rope.iter().map(|&d| d as i32).collect();
        rope_sincos_from_ids(&ids, &axes, ROPE_THETA)
    }

    /// `[1, target_tokens, in_channels]` latents + `[1, text_len, context_in_dim]` text → the
    /// target's velocity `[1, target_tokens, out_channels]` (f32), for the text-to-image layout.
    pub fn forward(
        &self,
        latents: &Array,
        encoder_hidden_states: &Array,
        timestep: f32,
        height: usize,
        width: usize,
    ) -> Result<Array> {
        let layout =
            JointLayout::text_to_image(encoder_hidden_states.shape()[1] as usize, height, width);
        self.forward_joint(encoder_hidden_states, &[latents], timestep, &layout)
    }

    /// The general joint forward: `text` `[1, L, context_in_dim]` and one `[1, h·w, in_channels]`
    /// array per [`Segment::Image`] of `layout` in order (condition images first, target last).
    /// Returns the **target block's** velocity `[1, target_tokens, out_channels]` in f32.
    pub fn forward_joint(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
    ) -> Result<Array> {
        #[cfg(test)]
        crate::q4_diagnostic::assert_owner();
        self.run_joint(text, images, timestep, layout, Trace(None))
    }

    /// [`Self::forward_joint`] that also captures every named intermediate (`img_in`, `txt_in`,
    /// `temb`, `modulation`, `block_{i}_attn` / `_mlp` / `_out`, `norm_out`, `proj_out`) in
    /// forward order — the localisation seam the parity tests read. Returns the velocity and the
    /// trace.
    pub fn forward_joint_traced(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
    ) -> Result<(Array, Vec<(String, Array)>)> {
        let mut trace = Vec::new();
        let velocity = self.run_joint(text, images, timestep, layout, Trace(Some(&mut trace)))?;
        Ok((velocity, trace))
    }

    /// [`Self::forward_joint_traced`] stopped after block `last`: the trace of the joint
    /// sequence's projections and of blocks `0..=last` only, with no head and no velocity. The
    /// prefill side of the real-weight suite's cached-vs-prefill block comparison — the whole
    /// trace of a ten-reference (~42k-token) joint sequence holds every block's `[1, S, inner]`
    /// f32 intermediates, tens of GiB, where this holds `last + 1` blocks' worth.
    pub fn forward_joint_traced_through(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
        last: usize,
    ) -> Result<Vec<(String, Array)>> {
        let mut sink = Vec::new();
        let mut trace = Trace(Some(&mut sink));
        let j = self.embed_joint(text, images, timestep, layout, &mut trace)?;
        let mut x = j.x.clone();
        for (index, block) in self.blocks.iter().enumerate().take(last + 1) {
            x = block.forward(
                index,
                &x,
                &j.m,
                &j.cos,
                &j.sin,
                &j.prefix_segments,
                j.prefix_len,
                &mut trace,
            )?;
        }
        Ok(sink)
    }

    fn run_joint(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
        trace: Trace<'_>,
    ) -> Result<Array> {
        self.run_joint_pag(text, images, timestep, layout, None, trace)
    }

    pub(crate) fn run_joint_pag(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
        pag_perturb: Option<&[bool]>,
        mut trace: Trace<'_>,
    ) -> Result<Array> {
        if let Some(mask) = pag_perturb {
            if mask.len() != self.blocks.len() {
                return Err(Error::Msg(format!(
                    "qwen_image_2_1 PAG: perturb mask length {} does not match {} blocks",
                    mask.len(),
                    self.blocks.len()
                )));
            }
        }
        let j = self.embed_joint(text, images, timestep, layout, &mut trace)?;
        let mut x = j.x.clone();
        for (index, block) in self.blocks.iter().enumerate() {
            let perturb = pag_perturb
                .and_then(|mask| mask.get(index).copied())
                .unwrap_or(false);
            x = block.forward_with_pag(
                index,
                &x,
                &j.m,
                &j.cos,
                &j.sin,
                BlockAttention::Prefill {
                    prefix_segments: &j.prefix_segments,
                    prefix_len: j.prefix_len,
                    capture: None,
                },
                perturb,
                &mut trace,
            )?;
        }
        self.head(&x, &j, &mut trace)
    }

    /// The joint-sequence preamble shared by [`Self::run_joint`] and
    /// [`Self::forward_checkpointed`]: text/image projections, RoPE, timestep embedding and the
    /// per-token modulation rows.
    fn embed_joint(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
        trace: &mut Trace<'_>,
    ) -> Result<JointInputs> {
        layout.validate()?;
        let dtype = self.compute_dtype();
        let image_segments = layout
            .segments
            .iter()
            .filter(|s| matches!(s, Segment::Image { .. }))
            .count();
        if images.len() != image_segments {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: layout has {image_segments} image blocks but {} latent arrays were given",
                images.len()
            )));
        }
        let text_len: usize = layout
            .segments
            .iter()
            .map(|s| match s {
                Segment::Text { len } => *len,
                Segment::Image { .. } => 0,
            })
            .sum();
        if text.shape()[1] as usize != text_len {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: layout expects {text_len} text tokens, got {}",
                text.shape()[1]
            )));
        }

        // Projections into the joint width.
        let txt = zero_center_rms_norm(&text.as_dtype(dtype)?, &self.txt_norm, self.cfg.eps)?;
        let txt = self
            .txt_out
            .forward(&gelu_tanh(&self.txt_in.forward(&txt)?)?)?;
        trace.push("txt_in", &txt)?;
        let mut pieces: Vec<Array> = Vec::with_capacity(layout.segments.len());
        let (mut text_cursor, mut image_cursor) = (0i32, 0usize);
        for segment in &layout.segments {
            match *segment {
                Segment::Text { len } => {
                    let len = len as i32;
                    pieces.push(txt.index((.., text_cursor..text_cursor + len, ..)));
                    text_cursor += len;
                }
                Segment::Image { height, width } => {
                    let img = images[image_cursor];
                    if img.shape()[1] as usize != height * width {
                        return Err(Error::Msg(format!(
                            "qwen_image_2_1: image block {image_cursor} expects {} tokens, got {}",
                            height * width,
                            img.shape()[1]
                        )));
                    }
                    let projected = self.img_in.forward(&img.as_dtype(dtype)?)?;
                    trace.push("img_in", &projected)?;
                    pieces.push(projected);
                    image_cursor += 1;
                }
            }
        }
        let refs: Vec<&Array> = pieces.iter().collect();
        let x = concatenate_axis(&refs, 1)?;
        let s = x.shape()[1];

        let (cos, sin) = self.rope(layout)?;

        let (modulation, out_rows) = self.modulation_rows(timestep, trace)?;
        let inner = self.cfg.inner_dim() as i32;
        let target_mask: Vec<bool> = layout.target_mask();
        let select = |rows: &Array| -> Result<Array> {
            // `_select_modulation_rows`: target tokens take row 0 (their sample's timestep), every
            // other token the trailing `t = 0` row.
            let real = rows.index((0..1, ..)).reshape(&[1, 1, inner])?;
            if !self.cfg.causal_condition {
                return Ok(broadcast_to(&real, &[1, s, inner])?);
            }
            let zero = rows.index((1..2, ..)).reshape(&[1, 1, inner])?;
            let mask = Array::from_slice(&target_mask, &[1, s, 1]);
            Ok(r#where(&mask, &real, &zero)?)
        };
        let chunks = split(&modulation, 4, 1)?;
        let m = Modulation {
            scale1: select(&chunks[0])?,
            gate1: select(&chunks[1])?,
            scale2: select(&chunks[2])?,
            gate2: select(&chunks[3])?,
        };
        let out_scale = select(&out_rows)?;

        Ok(JointInputs {
            x,
            m,
            out_scale,
            cos,
            sin,
            prefix_segments: layout.prefix_segments(),
            prefix_len: layout.prefix_len(),
            seq: s,
            target: layout.target_tokens() as i32,
        })
    }

    /// The timestep embedding → `(modulation, norm_out)` rows, `[rows, 4·inner]` and
    /// `[rows, inner]`: row 0 is the sampled `t`; under `causal_condition` a trailing row is `t = 0`
    /// (the row every prefix token modulates from). Shared by the prefill and the cached decode,
    /// which keeps the two-row shape so the sampled row is computed identically on both.
    fn modulation_rows(&self, timestep: f32, trace: &mut Trace<'_>) -> Result<(Array, Array)> {
        let dtype = self.compute_dtype();
        // Timestep rows: the sampled `t` and, under `causal_condition`, an extra `t = 0` row.
        let ts: Vec<f32> = if self.cfg.causal_condition {
            vec![timestep * TIME_FACTOR, 0.0]
        } else {
            vec![timestep * TIME_FACTOR]
        };
        let proj = timestep_sincos(
            &Array::from_slice(&ts, &[ts.len() as i32]),
            TIMESTEP_DIM,
            10_000.0,
            0.0,
        )?
        .as_dtype(dtype)?;
        let temb = self
            .time_out
            .forward(&silu(&self.time_in.forward(&proj)?)?)?;
        trace.push("temb", &temb)?;
        let silu_temb = silu(&temb)?;
        let modulation = self.modulation.forward(&silu_temb)?; // [rows, 4·inner]
        trace.push("modulation", &modulation)?;
        Ok((modulation, self.norm_out.forward(&silu_temb)?))
    }

    /// The first model evaluation of a cached denoise — upstream's `kv_cache_mode="extract"`:
    /// [`Self::forward_joint`] over the full joint sequence, which also keeps every block's prefix
    /// K/V. Returns the target's velocity and the branch's [`PrefixKvCache`].
    ///
    /// Both are **evaluated** before returning. MLX is lazy: an unevaluated cache would re-run the
    /// whole prefix graph on every later step (saving nothing) while keeping that graph alive, so
    /// the K/V are materialized here — block by block, as the forward advances, so that the
    /// extract never holds more than the prefill forward plus the cache it is building.
    ///
    /// Refused unless the model is `causal_condition`: the cache is only valid because the prefix
    /// tokens modulate from `t = 0`, which is what makes their activations step-independent.
    pub fn forward_joint_extract(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
    ) -> Result<(Array, PrefixKvCache)> {
        let (velocity, cache, _) =
            self.run_joint_extract(text, images, timestep, layout, Trace(None))?;
        Ok((velocity, cache))
    }

    /// Every later model evaluation of a cached denoise — upstream's `kv_cache_mode="cached"`: the
    /// blocks receive **only** the target tokens `target` `[1, target_tokens, in_channels]`, and
    /// each block's target attention reads `cache`'s prefix K/V in front of its own. Returns the
    /// target's velocity `[1, target_tokens, out_channels]` in f32.
    ///
    /// Valid at any timestep and in any order — the cache does not depend on the step — so a
    /// solver that evaluates the model more than once per step, or off the schedule, is served by
    /// the same cache.
    pub fn forward_joint_cached(
        &self,
        target: &Array,
        timestep: f32,
        cache: &PrefixKvCache,
    ) -> Result<Array> {
        self.run_joint_cached(target, timestep, cache, Trace(None))
            .map(|(velocity, _)| velocity)
    }

    /// [`Self::forward_joint_cached`] that also captures the named intermediates (`img_in`, `temb`,
    /// `modulation`, `block_{i}_attn` / `_mlp` / `_out`, `norm_out`, `proj_out`) in forward order.
    /// Every joint-sequence stage is `[1, target_tokens, C]`: the tensors the blocks actually ran on.
    pub fn forward_joint_cached_traced(
        &self,
        target: &Array,
        timestep: f32,
        cache: &PrefixKvCache,
    ) -> Result<(Array, Vec<(String, Array)>)> {
        let mut trace = Vec::new();
        let (velocity, _) =
            self.run_joint_cached(target, timestep, cache, Trace(Some(&mut trace)))?;
        Ok((velocity, trace))
    }

    /// The typed refusal upstream raises for `kv_cache` without `causal_condition`.
    fn require_causal_condition(&self) -> Result<()> {
        if self.cfg.causal_condition {
            return Ok(());
        }
        Err(Error::Unsupported(
            "qwen_image_2_1: the prefix KV cache requires `causal_condition = true` — it is only \
             valid because text and condition-image tokens modulate from t = 0, which makes their \
             activations independent of the denoising step"
                .into(),
        ))
    }

    /// [`Self::forward_joint_extract`] plus the token count the block stack ran on (read off the
    /// stack's own output), for the denoise loop's report.
    pub(crate) fn run_joint_extract(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
        mut trace: Trace<'_>,
    ) -> Result<(Array, PrefixKvCache, usize)> {
        #[cfg(test)]
        crate::q4_diagnostic::assert_owner();
        self.require_causal_condition()?;
        let j = self.embed_joint(text, images, timestep, layout, &mut trace)?;
        let mut layers: Vec<(Array, Array)> = Vec::with_capacity(self.blocks.len());
        let mut x = j.x.clone();
        for (index, block) in self.blocks.iter().enumerate() {
            let mut captured: Vec<(Array, Array)> = Vec::with_capacity(1);
            x = block.forward_with(
                index,
                &x,
                &j.m,
                &j.cos,
                &j.sin,
                BlockAttention::Prefill {
                    prefix_segments: &j.prefix_segments,
                    prefix_len: j.prefix_len,
                    capture: Some(&mut captured),
                },
                &mut trace,
            )?;
            let (k, v) = captured.pop().ok_or_else(|| {
                Error::Msg(format!(
                    "qwen_image_2_1: block {index} captured no prefix K/V"
                ))
            })?;
            let owned = (owned_copy(&k)?, owned_copy(&v)?);
            drop((k, v));
            // Materialize this block's cache entry — and the block's output — before the next
            // block is built. A captured slice is a view of the block's full
            // `[1, prefix + target, heads, head_dim]` K or V; evaluating only at the end of the
            // forward would keep every block's full K/V alive until then
            // (`blocks · 2 · (prefix + target) · inner · itemsize` on top of the prefill). After
            // this eval the copies are plain buffers and the block's K/V are released exactly as
            // on the prefill path.
            mlx_rs::transforms::eval([&x, &owned.0, &owned.1])?;
            layers.push(owned);
        }
        let block_tokens = x.shape()[1] as usize;
        let velocity = self.head(&x, &j, &mut trace)?;

        let ids = layout.position_ids();
        let (target_cos, target_sin) = self.rope_for_ids(&ids[j.prefix_len..])?;
        let cache = PrefixKvCache {
            layers,
            target_cos,
            target_sin,
            prefix_len: j.prefix_len,
            target_tokens: j.target as usize,
        };
        // The K/V are already materialized block by block; this covers the head and the target's
        // RoPE rows, so the returned velocity and cache are plain buffers.
        mlx_rs::transforms::eval([&velocity, &cache.target_cos, &cache.target_sin])?;
        Ok((velocity, cache, block_tokens))
    }

    /// [`Self::forward_joint_cached`] plus the token count the block stack ran on.
    pub(crate) fn run_joint_cached(
        &self,
        target: &Array,
        timestep: f32,
        cache: &PrefixKvCache,
        trace: Trace<'_>,
    ) -> Result<(Array, usize)> {
        self.run_joint_cached_pag(target, timestep, cache, None, trace)
    }

    /// [`Self::run_joint_cached`] with optional per-block PAG perturbation, reading `cache`
    /// strictly read-only.
    pub(crate) fn run_joint_cached_pag(
        &self,
        target: &Array,
        timestep: f32,
        cache: &PrefixKvCache,
        pag_perturb: Option<&[bool]>,
        mut trace: Trace<'_>,
    ) -> Result<(Array, usize)> {
        #[cfg(test)]
        crate::q4_diagnostic::assert_owner();
        self.require_causal_condition()?;
        if let Some(mask) = pag_perturb {
            if mask.len() != self.blocks.len() {
                return Err(Error::Msg(format!(
                    "qwen_image_2_1 PAG: perturb mask length {} does not match {} blocks",
                    mask.len(),
                    self.blocks.len()
                )));
            }
        }
        if cache.layers.len() != self.blocks.len() {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: a {}-block prefix KV cache was given to a {}-block DiT",
                cache.layers.len(),
                self.blocks.len()
            )));
        }
        if target.shape()[1] as usize != cache.target_tokens {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: the prefix KV cache was extracted for a {}-token target, got {}",
                cache.target_tokens,
                target.shape()[1]
            )));
        }
        let dtype = self.compute_dtype();
        let tokens = cache.target_tokens as i32;
        let inner = self.cfg.inner_dim() as i32;

        let x = self.img_in.forward(&target.as_dtype(dtype)?)?;
        trace.push("img_in", &x)?;
        let (modulation, out_rows) = self.modulation_rows(timestep, &mut trace)?;
        // `modulation_mask[prefix_len:]`: every remaining token is a target token, so each reads
        // row 0 — the sampled timestep.
        let select = |rows: &Array| -> Result<Array> {
            let real = rows.index((0..1, ..)).reshape(&[1, 1, inner])?;
            Ok(broadcast_to(&real, &[1, tokens, inner])?)
        };
        let chunks = split(&modulation, 4, 1)?;
        let j = JointInputs {
            x,
            m: Modulation {
                scale1: select(&chunks[0])?,
                gate1: select(&chunks[1])?,
                scale2: select(&chunks[2])?,
                gate2: select(&chunks[3])?,
            },
            out_scale: select(&out_rows)?,
            cos: cache.target_cos.clone(),
            sin: cache.target_sin.clone(),
            prefix_segments: Vec::new(),
            prefix_len: 0,
            seq: tokens,
            target: tokens,
        };
        let mut x = j.x.clone();
        for (index, (block, (k, v))) in self.blocks.iter().zip(&cache.layers).enumerate() {
            let perturb = pag_perturb
                .and_then(|mask| mask.get(index).copied())
                .unwrap_or(false);
            x = block.forward_with_pag(
                index,
                &x,
                &j.m,
                &j.cos,
                &j.sin,
                BlockAttention::Cached { k, v },
                perturb,
                &mut trace,
            )?;
        }
        let block_tokens = x.shape()[1] as usize;
        Ok((self.head(&x, &j, &mut trace)?, block_tokens))
    }

    /// `norm_out` → `proj_out` → the target block's velocity, f32.
    fn head(&self, x: &Array, j: &JointInputs, trace: &mut Trace<'_>) -> Result<Array> {
        let x = scale_residual(&layer_norm(x, None, None, self.cfg.eps)?, &j.out_scale)?;
        trace.push("norm_out", &x)?;
        let out = self.proj_out.forward(&x)?;
        trace.push("proj_out", &out)?;
        Ok(out
            .index((.., j.seq - j.target..j.seq, ..))
            .as_dtype(Dtype::Float32)?)
    }

    /// [`Self::forward`] with **per-block gradient checkpointing** (sc-24159, training only).
    ///
    /// Numerically the dense forward, but each transformer block runs inside an `mlx::checkpoint`
    /// segment whose explicit inputs are the joint hidden state, the four per-token modulation
    /// rows, and that block's trainable adapter factors — so the backward recomputes the block
    /// instead of retaining its activations, while gradients still reach the factors (and, through
    /// the modulation rows, any adapter on the shared `modulation.1`). The preamble and the output
    /// head run normally: adapters on the global Linears are installed on `self` by the caller and
    /// train through ordinary autograd.
    ///
    /// Inside a segment the block's adapters are rebuilt with the caller's own
    /// [`TrainAdapter::install_as`] (LoRA or LoKr alike) over the threaded factors, so the
    /// recompute is the dense path's install op-for-op. Blocks with no trained target still run
    /// checkpointed.
    pub fn forward_checkpointed(
        &self,
        latents: &Array,
        text: &Array,
        timestep: f32,
        height: usize,
        width: usize,
        trainables: &CheckpointedTrainables<'_>,
    ) -> Result<Array> {
        let layout = JointLayout::text_to_image(text.shape()[1] as usize, height, width);
        self.forward_checkpointed_joint(text, &[latents], timestep, &layout, trainables)
    }

    /// [`Self::forward_joint`] with per-block gradient checkpointing — the general (edit-capable,
    /// sc-24161) form of [`Self::forward_checkpointed`]: `images` are the layout's image blocks in
    /// order (condition images first, target last), exactly as [`Self::forward_joint`] takes them,
    /// and the returned velocity is the target block's. The preamble is the dense path's own
    /// `embed_joint`, so the joint sequence, positions and RoPE are identical.
    pub fn forward_checkpointed_joint(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
        trainables: &CheckpointedTrainables<'_>,
    ) -> Result<Array> {
        if trainables.blocks.len() != self.blocks.len() {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: {} checkpoint block entries for a {}-block DiT",
                trainables.blocks.len(),
                self.blocks.len()
            )));
        }
        let mut trace = Trace(None);
        let j = self.embed_joint(text, images, timestep, layout, &mut trace)?;
        let mut x = j.x.clone();
        for (index, (block, trainable)) in self.blocks.iter().zip(trainables.blocks).enumerate() {
            // Threaded inputs: [hidden, scale1, gate1, scale2, gate2, factor_0, factor_1, …].
            let mut inputs: Vec<Array> = Vec::with_capacity(5 + trainable.keys.len());
            inputs.push(x.clone());
            inputs.push(j.m.scale1.clone());
            inputs.push(j.m.gate1.clone());
            inputs.push(j.m.scale2.clone());
            inputs.push(j.m.gate2.clone());
            for key in &trainable.keys {
                let factor = trainables.params.get(key.as_ref()).ok_or_else(|| {
                    Error::Msg(format!(
                        "qwen_image_2_1: trainable factor {key} is missing from the params"
                    ))
                })?;
                inputs.push(factor.clone());
            }
            // The segment OWNS its state (Arrays and `Rc`s are cheap refcounted clones): the
            // backward recompute calls it again after this frame has moved on.
            let mut owned = block.clone();
            let keys = trainable.keys.clone();
            let adapter = trainable.adapter.clone();
            let (cos, sin) = (j.cos.clone(), j.sin.clone());
            let prefix_segments = j.prefix_segments.clone();
            let prefix_len = j.prefix_len;
            let (alpha, rank) = (trainables.alpha, trainables.rank);
            let (lora_dtype, lokr_dtype) = (trainables.lora_dtype, trainables.lokr_dtype);
            let mut segment = checkpoint(move |inp: &[Array]| -> MlxResult<Vec<Array>> {
                if let Some(adapter) = adapter.as_deref() {
                    let factors: LoraParams =
                        keys.iter().cloned().zip(inp[5..].iter().cloned()).collect();
                    adapter.install_as(
                        &mut BlockHost {
                            index,
                            block: &mut owned,
                        },
                        &factors,
                        alpha,
                        rank,
                        lora_dtype,
                        lokr_dtype,
                    )?;
                }
                let m = Modulation {
                    scale1: inp[1].clone(),
                    gate1: inp[2].clone(),
                    scale2: inp[3].clone(),
                    gate2: inp[4].clone(),
                };
                let out = owned
                    .forward(
                        index,
                        &inp[0],
                        &m,
                        &cos,
                        &sin,
                        &prefix_segments,
                        prefix_len,
                        &mut Trace(None),
                    )
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Ok(vec![out])
            });
            x = segment(&inputs)?.into_iter().next().ok_or_else(|| {
                Error::Msg("qwen_image_2_1: a checkpointed block produced no output".into())
            })?;
        }
        self.head(&x, &j, &mut trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t2i_layout_positions_follow_upstream_rope() {
        // text 3, target 2x4: text positions 0,1,2 on every axis; image frame 3, height in
        // range(-1, 1), width in range(-2, 2), row-major.
        let layout = JointLayout::text_to_image(3, 2, 4);
        let ids = layout.position_ids();
        assert_eq!(ids.len(), 11);
        assert_eq!(&ids[..3], &[[0, 0, 0], [1, 1, 1], [2, 2, 2]]);
        assert_eq!(ids[3], [3, -1, -2]);
        assert_eq!(ids[6], [3, -1, 1]);
        assert_eq!(ids[7], [3, 0, -2]);
        assert_eq!(ids[10], [3, 0, 1]);
        assert_eq!(layout.prefix_len(), 3);
        assert_eq!(layout.target_tokens(), 8);
        assert_eq!(layout.prefix_segments(), vec![(0, 3, true)]);
        let mask = layout.target_mask();
        assert!(!mask[2] && mask[3] && mask[10]);
    }

    #[test]
    fn condition_image_blocks_keep_their_own_segments() {
        let layout = JointLayout {
            segments: vec![
                Segment::Text { len: 2 },
                Segment::Image {
                    height: 2,
                    width: 2,
                },
                Segment::Text { len: 1 },
                Segment::Image {
                    height: 2,
                    width: 2,
                },
            ],
        };
        assert_eq!(
            layout.prefix_segments(),
            vec![(0, 2, true), (2, 6, false), (6, 7, true)]
        );
        let ids = layout.position_ids();
        // After the first block the shared position advanced by max(2, 2) = 2 → the trailing text
        // token sits at 4 and the target block freezes its frame axis at 5.
        assert_eq!(ids[6], [4, 4, 4]);
        assert_eq!(ids[7], [5, -1, -1]);
    }
}
