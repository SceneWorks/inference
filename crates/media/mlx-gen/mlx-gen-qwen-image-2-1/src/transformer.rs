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

use mlx_gen::adapters::{prefixed_paths, AdaptableHost, AdaptableLinear, Adapter};
use mlx_gen::array::scalar;
use mlx_gen::attention::{
    AttentionOp, AttentionPlan, AttnInputs, AttnMask, AttnPerturbation, AttnPolicy, AttnScale,
};
use mlx_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockPerturbationPolicy, BlockStackConfig, BlockStackLayout,
    BranchKind, BranchSet, MlxBlockStack, NoopBlockHooks,
};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::gen_core::nag::{AttnNag, NagLayout};
use mlx_gen::gen_core::NagConfig;
use mlx_gen::mlp::SwiGluMlp;
use mlx_gen::nn::{gelu_tanh, rope_sincos_from_ids, silu, timestep_sincos};
use mlx_gen::train::lora::{LoraParams, TrainAdapter};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Result, WeightsSource};
use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::fast::{layer_norm, rms_norm};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{add, broadcast_to, concatenate_axis, mean_axis, multiply, r#where, split};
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

    /// The frame position of the target block: where the prefix leaves the shared position.
    pub fn target_frame(&self) -> i64 {
        self.segments[..self.segments.len().saturating_sub(1)]
            .iter()
            .map(|segment| match *segment {
                Segment::Text { len } => len as i64,
                Segment::Image { height, width } => height.max(width) as i64,
            })
            .sum()
    }

    /// [`Self::position_ids`] of the prefix rows with `frame_shift` added to the frame axis.
    ///
    /// The NAG negative prefix is laid out against the positive branch's target: shifting by
    /// `NagTextShift::keep_positive(positive.target_frame(), negative.target_frame())` puts the
    /// negative target frame on the positive one. Only the frame axis moves, because only it
    /// depends on the prefix length — the height and width axes of a text row are its own index
    /// and of an image row its grid — so every prefix-to-target offset on every axis, and every
    /// offset inside the prefix, is the one a separate negative run has.
    pub fn prefix_position_ids(&self, frame_shift: i64) -> Result<Vec<[i32; 3]>> {
        let shift = i32::try_from(frame_shift).map_err(|_| {
            Error::Msg(format!(
                "qwen_image_2_1: frame shift {frame_shift} does not fit a RoPE position"
            ))
        })?;
        let mut ids = self.position_ids();
        ids.truncate(self.prefix_len());
        for id in &mut ids {
            id[0] += shift;
        }
        Ok(ids)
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
/// Routes through the shared retained-compiled [`mlx_gen::nn::scale_modulate`] epilogue when
/// compile glue is enabled (`SW-7443`), falling back cleanly in composable mode or when disabled.
fn scale_residual(x: &Array, scale: &Array) -> Result<Array> {
    mlx_gen::nn::scale_modulate(x, scale, true)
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
    /// `kv_cache_mode == "extract"`. Capturing adds two slices and changes nothing else. A
    /// prefix-only pass (the NAG negative prefix, `S == prefix_len`) has no target call.
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        prefix_segments: &[(usize, usize, bool)],
        prefix_len: usize,
        attention_plan: AttentionPlan<'_>,
        capture: Option<&mut Vec<(Array, Array)>>,
        target: TargetGuidance<'_>,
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
        let policy = AttnPolicy::dense().with_plan(attention_plan);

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
                &qs, &ks, &vs, scale, mask, policy,
            )?);
        }
        let prefix_len = prefix_len as i32;
        if s > prefix_len {
            let qt = q.index((.., .., prefix_len..s, ..));
            outputs.push(target_attention(&qt, &k, &v, scale, policy, target)?);
        }
        let refs: Vec<&Array> = outputs.iter().collect();
        self.merge(&concatenate_axis(&refs, 2)?, b, s)
    }

    /// The cached decode (`kv_cache_mode == "cached"`): `x` is the **target tokens only**
    /// `[B, T, inner]`, `cos`/`sin` their RoPE rows, and the target attends — unmasked, as the
    /// block-causal mask degenerates to for target rows — over `[cached prefix, target]` keys and
    /// values. A perturbed block reads only `to_v(x)`: the shared op bypasses the target rows'
    /// attention to their own values, so neither the query and key projections nor the cached
    /// prefix are needed.
    #[allow(clippy::too_many_arguments)]
    fn forward_cached(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        cached_k: &Array,
        cached_v: &Array,
        attention_plan: AttentionPlan<'_>,
        target: TargetGuidance<'_>,
    ) -> Result<Array> {
        let shape = x.shape().to_vec();
        let (b, s) = (shape[0], shape[1]);
        let scale = (self.head_dim as f32).powf(-0.5);
        let policy = AttnPolicy::dense().with_plan(attention_plan);
        if let TargetGuidance::Perturbed = target {
            let v = self
                .to_v
                .forward(x)?
                .reshape(&[b, s, self.heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            // The bypass reads no query; the values stand in for its shape.
            let out = target_attention(&v, &v, &v, scale, policy, target)?;
            return self.merge(&out, b, s);
        }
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
        let out = target_attention(&q, &k, &v, scale, policy, target)?;
        self.merge(&out, b, s)
    }
}

/// How the target rows of one block attend.
#[derive(Clone, Copy)]
enum TargetGuidance<'a> {
    /// Over every key they can see.
    Ordinary,
    /// The block stack perturbs this block (PAG): the shared op bypasses the target rows' attention
    /// to their own values.
    Perturbed,
    /// Normalized Attention Guidance: the target rows also read this block's negative prefix K/V,
    /// `[1, negative_prefix, heads, head_dim]`, through the shared op.
    Nag {
        k: &'a Array,
        v: &'a Array,
        config: &'a NagConfig,
    },
}

/// The target rows' attention call: `qt` `[B, H, T, D]` over `k`, `v` `[B, H, Sk, D]`, whose last
/// `T` rows are the target's own.
fn target_attention(
    qt: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    policy: AttnPolicy<'_>,
    target: TargetGuidance<'_>,
) -> Result<Array> {
    match target {
        TargetGuidance::Ordinary => {
            AttentionOp::attend_bhsd(qt, k, v, scale, AttnMask::None, policy)
        }
        // Every query of this call is a target row, so within it the attended prefix is empty:
        // `PagPrefix { prefix_len: 0 }` over the target's own keys and values.
        TargetGuidance::Perturbed => {
            let (rows, keys) = (qt.shape()[2], k.shape()[2]);
            let own_k = k.index((.., .., keys - rows..keys, ..));
            let own_v = v.index((.., .., keys - rows..keys, ..));
            AttentionOp::attend(
                AttnInputs::new(qt, &own_k, &own_v),
                policy
                    .with_scale(AttnScale::Explicit(scale))
                    .with_perturbation(AttnPerturbation::PagPrefix { prefix_len: 0 }),
            )
        }
        TargetGuidance::Nag {
            k: negative_k,
            v: negative_v,
            config,
        } => {
            let negative_k = negative_k.transpose_axes(&[0, 2, 1, 3])?;
            let negative_v = negative_v.transpose_axes(&[0, 2, 1, 3])?;
            let layout = nag_cached_prefix_layout(
                k.shape()[2] as usize,
                qt.shape()[2] as usize,
                negative_k.shape()[2] as usize,
            )?;
            let packed_k = concatenate_axis(&[k, &negative_k], 2)?;
            let packed_v = concatenate_axis(&[v, &negative_v], 2)?;
            mlx_gen::nag::attend(
                AttnInputs::new(qt, &packed_k, &packed_v).with_nag(AttnNag {
                    layout: &layout,
                    config,
                }),
                policy.with_scale(AttnScale::Explicit(scale)),
            )
        }
    }
}

/// The rows of the target's NAG call. `keys` are what the target sees without NAG — the positive
/// prefix followed by the `target` rows themselves — and the negative prefix comes last:
/// `k = [positive prefix, target, negative prefix]`.
pub fn nag_cached_prefix_layout(
    keys: usize,
    target: usize,
    negative_prefix: usize,
) -> Result<NagLayout> {
    let positive_prefix = keys.checked_sub(target).ok_or_else(|| {
        Error::Msg(format!(
            "qwen_image_2_1 NAG: {target} target rows cannot be among {keys} keys"
        ))
    })?;
    Ok(NagLayout::cached_prefix(
        positive_prefix,
        target,
        negative_prefix,
    )?)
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
struct FeedForward(SwiGluMlp);

impl FeedForward {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        let lin =
            |name: &str| mlx_gen::quant::lin(w, &format!("{prefix}.{name}"), false, GROUP_SIZE);
        Ok(Self(SwiGluMlp::new(
            lin("gate_layer")?,
            lin("proj")?,
            lin("out")?,
        )))
    }

    /// `out(silu(gate(x)) · proj(x))`.
    fn forward(&self, x: &Array) -> Result<Array> {
        self.0.forward(x)
    }
}

/// `img_mlp.{gate_layer, proj, out}` — the SwiGLU's three Linears, in checkpoint naming. The single
/// stream has no `txt_mlp`.
impl AdaptableHost for FeedForward {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        let [gate, up, down] = self.0.projections_mut();
        match path {
            ["gate_layer"] => Some(gate),
            ["proj"] => Some(up),
            ["out"] => Some(down),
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
pub(crate) struct Modulation {
    pub(crate) scale1: Array,
    pub(crate) gate1: Array,
    pub(crate) scale2: Array,
    pub(crate) gate2: Array,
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
pub(crate) struct Block {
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
            AttentionPlan::UNBOUNDED,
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
        attention_plan: AttentionPlan<'_>,
        trace: &mut Trace<'_>,
    ) -> Result<Array> {
        self.forward_guided(
            index,
            x,
            m,
            cos,
            sin,
            attention,
            attention_plan,
            TargetGuidance::Ordinary,
            trace,
        )
    }

    /// [`Self::forward_with`] with the target rows' [`TargetGuidance`].
    #[allow(clippy::too_many_arguments)]
    fn forward_guided(
        &self,
        index: usize,
        x: &Array,
        m: &Modulation,
        cos: &Array,
        sin: &Array,
        attention: BlockAttention<'_>,
        attention_plan: AttentionPlan<'_>,
        target: TargetGuidance<'_>,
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
            } => self.attn.forward_prefill(
                &h,
                cos,
                sin,
                prefix_segments,
                prefix_len,
                attention_plan,
                capture,
                target,
            )?,
            BlockAttention::Cached { k, v } => {
                self.attn
                    .forward_cached(&h, cos, sin, k, v, attention_plan, target)?
            }
        };
        trace.push(format!("block_{index}_attn"), &a)?;
        let x = mlx_gen::nn::gated_tanh(x, &m.gate1, &a)?;
        let h = scale_residual(&layer_norm(&x, None, None, self.eps)?, &m.scale2)?;
        #[cfg(test)]
        if index == 0 && crate::q4_diagnostic::capture_enabled() {
            let [gate_layer, proj, out] = self.mlp.0.projections();
            crate::q4_diagnostic::capture_linear("img_mlp.gate_layer", gate_layer, &h)?;
            let gated = multiply(&silu(&gate_layer.forward(&h)?)?, &proj.forward(&h)?)?;
            crate::q4_diagnostic::capture_linear("img_mlp.out", out, &gated)?;
        }
        let f = self.mlp.forward(&h)?;
        trace.push(format!("block_{index}_mlp"), &f)?;
        let out = mlx_gen::nn::gated_tanh(&x, &m.gate2, &f)?;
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
pub(crate) struct JointInputs {
    pub(crate) x: Array,
    pub(crate) m: Modulation,
    pub(crate) out_scale: Array,
    pub(crate) cos: Array,
    pub(crate) sin: Array,
    pub(crate) prefix_segments: Vec<(usize, usize, bool)>,
    pub(crate) prefix_len: usize,
    pub(crate) seq: i32,
    pub(crate) target: i32,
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

/// The negative prefix of Normalized Attention Guidance: every block's `(k, v)` of the negative
/// prompt and the request's references, `[1, prefix_len, heads, head_dim]`, from a text pass of
/// its own ([`QwenImage21Transformer::extract_negative_prefix`]) that never sees a target row.
/// Evaluated, owned buffers.
///
/// Built once per render and read by every step: the prefix modulates from `t = 0`, does not read
/// the target, and is laid out against the positive branch's target frame, so neither the step,
/// the seed nor the target grid changes it.
pub struct NegativePrefix {
    layers: Vec<(Array, Array)>,
    prefix_len: usize,
}

impl NegativePrefix {
    /// Tokens of the negative prefix (negative text + condition-image blocks).
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Number of blocks held — always the transformer's block count.
    pub fn num_blocks(&self) -> usize {
        self.layers.len()
    }

    /// Block `index`'s `(k, v)`, each `[1, prefix_len, heads, head_dim]`.
    pub fn layer(&self, index: usize) -> Option<(&Array, &Array)> {
        self.layers.get(index).map(|(k, v)| (k, v))
    }

    /// Bytes the held K/V take: `2 · blocks · prefix_len · inner_dim · itemsize`.
    pub fn nbytes(&self) -> usize {
        self.layers
            .iter()
            .map(|(k, v)| k.nbytes() + v.nbytes())
            .sum()
    }
}

/// Resolved Normalized Attention Guidance of one forward: the render's negative prefix and the
/// controls. Target rows only; the prefix rows attend exactly as they do without it.
#[derive(Clone, Copy)]
pub struct NagGuide<'a> {
    pub prefix: &'a NegativePrefix,
    pub config: &'a NagConfig,
}

impl<'a> NagGuide<'a> {
    /// How block `index`'s target rows attend, with `perturb` the block stack's PAG flag.
    fn target(guide: Option<Self>, index: usize, perturb: bool) -> Result<TargetGuidance<'a>> {
        match (guide, perturb) {
            (None, false) => Ok(TargetGuidance::Ordinary),
            (None, true) => Ok(TargetGuidance::Perturbed),
            (Some(_), true) => Err(Error::Unsupported(
                "qwen_image_2_1: NAG and PAG cannot guide the same forward".into(),
            )),
            (Some(guide), false) => {
                let (k, v) = guide.prefix.layer(index).ok_or_else(|| {
                    Error::Msg(format!(
                        "qwen_image_2_1 NAG: the negative prefix has no block {index}"
                    ))
                })?;
                Ok(TargetGuidance::Nag {
                    k,
                    v,
                    config: guide.config,
                })
            }
        }
    }

    /// Refuses a negative prefix built by a DiT with another block count.
    fn check(guide: Option<Self>, num_blocks: usize) -> Result<()> {
        match guide {
            Some(guide) if guide.prefix.num_blocks() != num_blocks => Err(Error::Msg(format!(
                "qwen_image_2_1 NAG: a {}-block negative prefix was given to a {num_blocks}-block DiT",
                guide.prefix.num_blocks()
            ))),
            _ => Ok(()),
        }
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

#[derive(Clone, Default)]
struct BlockAdapters {
    per_path: Vec<(String, Vec<Adapter>)>,
}

impl BlockAdapters {
    fn install(&self, block: &mut Block) -> Result<()> {
        for (path, adapters) in &self.per_path {
            let segments: Vec<&str> = path.split('.').collect();
            let target = block.adaptable_mut(&segments).ok_or_else(|| {
                Error::Msg(format!(
                    "qwen_image_2_1 block stream: adapter target `{path}` is absent from the rebuilt block"
                ))
            })?;
            target.set_adapters(adapters.clone());
        }
        Ok(())
    }
}

/// Re-openable checkpoint descriptor for rung-4 `MlxBlockStack` streaming over the 32 single-stream
/// `transformer_blocks.{i}` without retaining all blocks materialized at once.
#[derive(Clone)]
struct Qwen21BlockStream {
    source: WeightsSource,
    cfg: TransformerConfig,
    quant_bits: Option<i32>,
    adapters: Vec<BlockAdapters>,
}

impl Qwen21BlockStream {
    fn new(source: WeightsSource, cfg: TransformerConfig) -> Self {
        let n_blocks = cfg.num_layers;
        Self {
            source,
            cfg,
            quant_bits: None,
            adapters: vec![BlockAdapters::default(); n_blocks],
        }
    }

    fn set_quant_bits(&mut self, bits: i32) {
        self.quant_bits = Some(bits);
    }

    fn capture_adapters(&mut self, blocks: &mut [Block]) {
        self.adapters = blocks
            .iter_mut()
            .map(|block| {
                let mut per_path = Vec::new();
                for path in block.adaptable_paths() {
                    let segments: Vec<&str> = path.split('.').collect();
                    if block
                        .adaptable_facts(&segments)
                        .is_some_and(|facts| facts.adapter_count > 0)
                    {
                        let adapters = block
                            .adaptable_mut(&segments)
                            .expect("resolved through adaptable_facts above")
                            .adapters()
                            .to_vec();
                        per_path.push((path, adapters));
                    }
                }
                BlockAdapters { per_path }
            })
            .collect();
    }

    fn open(&self) -> Result<Weights> {
        match &self.source {
            WeightsSource::Dir(path) => Weights::from_dir(path),
            WeightsSource::File(path) => Weights::from_file(path),
        }
    }

    fn materialize(&self, view: &mut Weights, index: usize) -> Result<Block> {
        if index >= self.cfg.num_layers {
            return Err(Error::Msg(format!(
                "qwen_image_2_1 block stream: block {index} is out of range for {} blocks",
                self.cfg.num_layers
            )));
        }
        let prefix = format!("transformer_blocks.{index}");
        let mut block = Block::from_weights(view, &prefix, &self.cfg)?;
        // Materialize this single block's safetensors reads on the CPU stream before dropping the
        // view references so dropping the window returns its Metal buffers immediately.
        view.materialize_accessed()?;
        view.remove_accessed();
        if let Some(bits) = self.quant_bits {
            quantize_block(&mut block, bits)?;
        }
        if let Some(adapters) = self.adapters.get(index) {
            adapters.install(&mut block)?;
        }
        Ok(block)
    }
}

fn quantize_one_linear(lin: &mut AdaptableLinear, bits: i32) -> Result<()> {
    let group = if lin.is_quant_aligned(Some(GROUP_SIZE)) {
        GROUP_SIZE
    } else if lin.is_quant_aligned(Some(32)) {
        32
    } else {
        return Ok(());
    };
    lin.quantize(bits, Some(group))
}

fn quantize_block(block: &mut Block, bits: i32) -> Result<()> {
    for lin in block.attn.linears() {
        quantize_one_linear(lin, bits)?;
    }
    for lin in block.mlp.0.projections_mut() {
        quantize_one_linear(lin, bits)?;
    }
    Ok(())
}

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
    block_stream: Option<Qwen21BlockStream>,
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
            block_stream: None,
            norm_out: lin("norm_out.linear")?,
            proj_out: lin("proj_out")?,
        })
    }

    /// Arm rung-4 windowed block streaming from `source` (`<root>/transformer`).
    pub(crate) fn with_block_stream(mut self, source: WeightsSource) -> Self {
        self.block_stream = Some(Qwen21BlockStream::new(source, self.cfg.clone()));
        self
    }

    /// Whether rung-4 block streaming is armed on this transformer.
    pub fn is_block_streamed(&self) -> bool {
        self.block_stream.is_some()
    }

    /// Capture forward-time LoRA/LoKr residuals installed on `self.blocks` so streamed windows
    /// replay the exact same adapters on every reconstructed block.
    pub(crate) fn capture_block_adapters(&mut self) {
        if let Some(stream) = self.block_stream.as_mut() {
            stream.capture_adapters(&mut self.blocks);
        }
    }

    /// Declarative [`BlockStackLayout`] for Qwen-Image 2.1 given block count and streamability.
    pub fn block_stack_layout_for(num_blocks: usize, streamable: bool) -> BlockStackLayout {
        BlockStackLayout::single_group(
            "qwen_image_2_1",
            BlockGroupLayout::new(
                "transformer_blocks",
                "transformer_blocks.",
                BlockGroupKind::SingleStream,
                num_blocks,
            )
            .with_streamable(streamable)
            .with_perturbation(true),
        )
    }

    /// Declarative [`BlockStackLayout`] describing Qwen-Image 2.1's single-stream DiT stack.
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        Self::block_stack_layout_for(self.num_blocks(), self.is_block_streamed())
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
            || self
                .block_stream
                .as_ref()
                .is_some_and(|stream| stream.quant_bits.is_some())
            || self.blocks.iter().any(|block| {
                [
                    &block.attn.to_q,
                    &block.attn.to_k,
                    &block.attn.to_v,
                    &block.attn.to_out,
                ]
                .into_iter()
                .chain(block.mlp.0.projections())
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
            Self::cast_block_weights(block, dtype)?;
        }
        Ok(())
    }

    fn cast_block_weights(block: &mut Block, dtype: Dtype) -> Result<()> {
        for lin in block.attn.linears() {
            lin.cast_weights(dtype)?;
        }
        for lin in block.mlp.0.projections_mut() {
            lin.cast_weights(dtype)?;
        }
        block.attn.norm_q = block.attn.norm_q.as_dtype(dtype)?;
        block.attn.norm_k = block.attn.norm_k.as_dtype(dtype)?;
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
            quantize_one_linear(lin, bits)?;
        }
        if let Some(stream) = self.block_stream.as_mut() {
            stream.set_quant_bits(bits);
        } else {
            for block in &mut self.blocks {
                quantize_block(block, bits)?;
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
        let j = self.embed_joint(text, images, timestep, layout, &mut Trace(Some(&mut sink)))?;
        let mut x = j.x.clone();
        let take_count = last.saturating_add(1).min(self.num_blocks());
        if let Some(stream) = self.block_stream.as_ref() {
            let mut view = stream.open()?;
            let exec = MlxExecPolicy::new();
            for index in 0..take_count {
                let start = sink.len();
                let block = stream.materialize(&mut view, index)?;
                x = block.forward(
                    index,
                    &x,
                    &j.m,
                    &j.cos,
                    &j.sin,
                    &j.prefix_segments,
                    j.prefix_len,
                    &mut Trace(Some(&mut sink)),
                )?;
                let mut to_eval: Vec<&Array> = Vec::with_capacity(1 + (sink.len() - start));
                to_eval.push(&x);
                to_eval.extend(sink[start..].iter().map(|(_, arr)| arr));
                exec.materialize_all(to_eval)?;
            }
        } else {
            let mut trace = Trace(Some(&mut sink));
            for (index, block) in self.blocks.iter().enumerate().take(take_count) {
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
        }
        Ok(sink)
    }

    fn run_block_stack(
        &self,
        init: Array,
        pag_perturb: Option<&[bool]>,
        prefix_len: usize,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
        mut run_block: impl FnMut(&Block, usize, Array, bool) -> Result<Array>,
    ) -> Result<Array> {
        let num_blocks = self.blocks.len();
        if let Some(mask) = pag_perturb {
            if mask.len() != num_blocks {
                return Err(Error::Msg(format!(
                    "qwen_image_2_1 PAG: perturb mask length {} does not match {} blocks",
                    mask.len(),
                    num_blocks
                )));
            }
        }
        if num_blocks == 0 {
            return Ok(init);
        }
        let pag_layers: Vec<u32> = pag_perturb
            .map(|mask| {
                mask.iter()
                    .enumerate()
                    .filter_map(|(i, &p)| p.then_some(i as u32))
                    .collect()
            })
            .unwrap_or_default();
        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let mut stack_config = BlockStackConfig::resident_default();
        if !pag_layers.is_empty() {
            stack_config = stack_config.with_branch(BranchKind::Pag).with_perturbation(
                BlockPerturbationPolicy::pag_layers(&pag_layers, prefix_len, BranchSet::PAG),
            );
        }
        let effective_window =
            transformer_window.or_else(|| self.block_stream.as_ref().map(|_| num_blocks));
        match effective_window {
            None => {
                let mut hooks = mlx_gen::step_cache::StepCacheSingleBlockHooks::new(NoopBlockHooks);
                let (out, _) = stack.run_resident(
                    0,
                    &self.blocks,
                    &stack_config,
                    cancel,
                    init,
                    &mut hooks,
                    |block, x, _kv, ctx| {
                        run_block(block, ctx.local_index, x, ctx.perturbation.is_active())
                    },
                )?;
                Ok(out)
            }
            Some(window) => {
                let stream = self.block_stream.as_ref().ok_or_else(|| {
                    Error::Unsupported(
                        "qwen_image_2_1: window requested without a re-openable block stream"
                            .into(),
                    )
                })?;
                let streamed_cfg = stack_config
                    .with_window(Some(window.max(1)))
                    .with_cancel_per_block(false);
                let mut hooks = mlx_gen::step_cache::StepCacheSingleBlockHooks::new(NoopBlockHooks);
                let (out, _) = stack.run_streamed_state(
                    0,
                    &streamed_cfg,
                    cancel,
                    init,
                    &mut hooks,
                    || stream.open(),
                    |view, index| stream.materialize(view, index),
                    |block, x, _kv, ctx| {
                        run_block(block, ctx.local_index, x, ctx.perturbation.is_active())
                    },
                )?;
                Ok(out)
            }
        }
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
        trace: Trace<'_>,
    ) -> Result<Array> {
        self.run_joint_pag_planned(
            text,
            images,
            timestep,
            layout,
            pag_perturb,
            None,
            AttentionPlan::UNBOUNDED,
            None,
            &CancelFlag::default(),
            trace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_joint_pag_planned(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
        pag_perturb: Option<&[bool]>,
        nag: Option<NagGuide<'_>>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
        mut trace: Trace<'_>,
    ) -> Result<Array> {
        NagGuide::check(nag, self.num_blocks())?;
        let j = self.embed_joint(text, images, timestep, layout, &mut trace)?;
        let x = self.run_block_stack(
            j.x.clone(),
            pag_perturb,
            j.prefix_len,
            transformer_window,
            cancel,
            |block, index, x, perturb| {
                block.forward_guided(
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
                    attention_plan,
                    NagGuide::target(nag, index, perturb)?,
                    &mut trace,
                )
            },
        )?;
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
        self.embed_rows(text, images, timestep, layout, None, trace)
    }

    /// [`Self::embed_joint`], or with `prefix_only = Some(frame_shift)` the prefix of `layout`
    /// alone: no target latents are given and no target row is built, and the frame axis of every
    /// prefix position moves by `frame_shift`.
    fn embed_rows(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
        prefix_only: Option<i64>,
        trace: &mut Trace<'_>,
    ) -> Result<JointInputs> {
        layout.validate()?;
        let dtype = self.compute_dtype();
        let image_segments = layout
            .segments
            .iter()
            .filter(|s| matches!(s, Segment::Image { .. }))
            .count()
            - usize::from(prefix_only.is_some());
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
        let segments = match prefix_only {
            Some(_) => &layout.segments[..layout.segments.len() - 1],
            None => &layout.segments[..],
        };
        for segment in segments {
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

        let (cos, sin) = match prefix_only {
            Some(frame_shift) => self.rope_for_ids(&layout.prefix_position_ids(frame_shift)?)?,
            None => self.rope(layout)?,
        };

        let (modulation, out_rows) = self.modulation_rows(timestep, trace)?;
        let inner = self.cfg.inner_dim() as i32;
        let mut target_mask: Vec<bool> = layout.target_mask();
        target_mask.truncate(s as usize);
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
            target: if prefix_only.is_some() {
                0
            } else {
                layout.target_tokens() as i32
            },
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
        trace: Trace<'_>,
    ) -> Result<(Array, PrefixKvCache, usize)> {
        self.run_joint_extract_planned(
            text,
            images,
            timestep,
            layout,
            None,
            AttentionPlan::UNBOUNDED,
            None,
            &CancelFlag::default(),
            trace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_joint_extract_planned(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
        nag: Option<NagGuide<'_>>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
        mut trace: Trace<'_>,
    ) -> Result<(Array, PrefixKvCache, usize)> {
        #[cfg(test)]
        crate::q4_diagnostic::assert_owner();
        self.require_causal_condition()?;
        NagGuide::check(nag, self.num_blocks())?;
        let j = self.embed_joint(text, images, timestep, layout, &mut trace)?;
        let mut layers: Vec<(Array, Array)> = Vec::with_capacity(self.blocks.len());
        let x = self.run_block_stack(
            j.x.clone(),
            None,
            j.prefix_len,
            transformer_window,
            cancel,
            |block, index, x, _perturb| {
                let mut captured: Vec<(Array, Array)> = Vec::with_capacity(1);
                let next_x = block.forward_guided(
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
                    attention_plan,
                    NagGuide::target(nag, index, false)?,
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
                // (`blocks · 2 · (prefix + target) · inner · itemsize` on top of the prefill).
                // After this eval the copies are plain buffers and the block's K/V are released
                // exactly as on the prefill path.
                MlxExecPolicy::new().materialize_all([&next_x, &owned.0, &owned.1])?;
                layers.push(owned);
                Ok(next_x)
            },
        )?;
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
        MlxExecPolicy::new().materialize_all([&velocity, &cache.target_cos, &cache.target_sin])?;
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
        trace: Trace<'_>,
    ) -> Result<(Array, usize)> {
        self.run_joint_cached_pag_planned(
            target,
            timestep,
            cache,
            pag_perturb,
            None,
            AttentionPlan::UNBOUNDED,
            None,
            &CancelFlag::default(),
            trace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_joint_cached_pag_planned(
        &self,
        target: &Array,
        timestep: f32,
        cache: &PrefixKvCache,
        pag_perturb: Option<&[bool]>,
        nag: Option<NagGuide<'_>>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
        mut trace: Trace<'_>,
    ) -> Result<(Array, usize)> {
        #[cfg(test)]
        crate::q4_diagnostic::assert_owner();
        self.require_causal_condition()?;
        NagGuide::check(nag, self.num_blocks())?;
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
        let x = self.run_block_stack(
            j.x.clone(),
            pag_perturb,
            j.prefix_len,
            transformer_window,
            cancel,
            |block, index, x, perturb| {
                let (k, v) = &cache.layers[index];
                block.forward_guided(
                    index,
                    &x,
                    &j.m,
                    &j.cos,
                    &j.sin,
                    BlockAttention::Cached { k, v },
                    attention_plan,
                    NagGuide::target(nag, index, perturb)?,
                    &mut trace,
                )
            },
        )?;
        let block_tokens = x.shape()[1] as usize;
        Ok((self.head(&x, &j, &mut trace)?, block_tokens))
    }

    /// The NAG negative prefix of one render: the negative prompt's text rows `text` and the
    /// request's condition latents `references` through every block, prefix rows only — no target
    /// row is built or attended. `layout` is the negative branch's joint layout (target block last,
    /// the same grid as the positive one), and `frame_shift` moves its frame axis onto the positive
    /// branch's target ([`JointLayout::prefix_position_ids`]).
    ///
    /// Each prefix row attends exactly as it does in a joint prefill of the negative branch, so
    /// every block's `(k, v)` is the one a separate negative run caches. Every block's entry is
    /// evaluated as the pass advances, like [`Self::forward_joint_extract`]. Refused without
    /// `causal_condition`: only the `t = 0` modulation makes the prefix step-independent.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_negative_prefix(
        &self,
        text: &Array,
        references: &[&Array],
        layout: &JointLayout,
        frame_shift: i64,
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
    ) -> Result<NegativePrefix> {
        if !self.cfg.causal_condition {
            return Err(Error::Unsupported(
                "qwen_image_2_1: NAG needs `causal_condition = true` — the negative prefix is built \
                 once per render, which is only exact when the prefix modulates from t = 0"
                    .into(),
            ));
        }
        let mut trace = Trace(None);
        let j = self.embed_rows(text, references, 0.0, layout, Some(frame_shift), &mut trace)?;
        let mut layers: Vec<(Array, Array)> = Vec::with_capacity(self.blocks.len());
        self.run_block_stack(
            j.x.clone(),
            None,
            j.prefix_len,
            transformer_window,
            cancel,
            |block, index, x, _perturb| {
                let mut captured: Vec<(Array, Array)> = Vec::with_capacity(1);
                let next_x = block.forward_guided(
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
                    attention_plan,
                    TargetGuidance::Ordinary,
                    &mut trace,
                )?;
                let (k, v) = captured.pop().ok_or_else(|| {
                    Error::Msg(format!(
                        "qwen_image_2_1 NAG: block {index} captured no negative prefix K/V"
                    ))
                })?;
                let owned = (owned_copy(&k)?, owned_copy(&v)?);
                drop((k, v));
                MlxExecPolicy::new().materialize_all([&next_x, &owned.0, &owned.1])?;
                layers.push(owned);
                Ok(next_x)
            },
        )?;
        Ok(NegativePrefix {
            layers,
            prefix_len: j.prefix_len,
        })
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

    pub(crate) fn train_embed_joint(
        &self,
        text: &Array,
        images: &[&Array],
        timestep: f32,
        layout: &JointLayout,
    ) -> Result<JointInputs> {
        self.embed_joint(text, images, timestep, layout, &mut Trace(None))
    }

    pub(crate) fn train_head_joint(&self, x: &Array, j: &JointInputs) -> Result<Array> {
        self.head(x, j, &mut Trace(None))
    }

    /// Materialize ONLY block `index` for 1-block-window streamed training (`SW-7433`): opens a
    /// fresh view from `source` when provided, falls back to the transformer's own `stream` if
    /// deferred, or clones the resident block for in-memory fixtures.
    pub(crate) fn load_train_block(
        &self,
        source: Option<&mlx_gen::train::block_swap::LazyBlockWeights>,
        index: usize,
    ) -> Result<Block> {
        if let Some(src) = source {
            let mut view = src.open_view()?;
            let prefix = format!("transformer_blocks.{index}");
            let mut block = Block::from_weights(&view, &prefix, &self.cfg)?;
            let target_dt = self.compute_dtype();
            if block.attn.norm_q.dtype() != target_dt {
                Self::cast_block_weights(&mut block, target_dt)?;
            }
            view.materialize_accessed()?;
            view.remove_accessed();
            return Ok(block);
        }
        if let Some(stream) = &self.block_stream {
            let mut view = stream.open()?;
            return stream.materialize(&mut view, index);
        }
        self.blocks.get(index).cloned().ok_or_else(|| {
            Error::Msg(format!(
                "qwen_image_2_1 block swap: block {index} is neither streamed nor resident"
            ))
        })
    }

    /// Release all resident transformer blocks once 1-block-window training streaming is armed
    /// (`SW-7433`), reclaiming device allocations before the training loop begins.
    pub(crate) fn release_resident_blocks(&mut self) -> usize {
        let count = self.blocks.len();
        self.blocks.clear();
        self.blocks.shrink_to_fit();
        mlx_rs::memory::clear_cache();
        count
    }

    /// Re-materialize resident transformer blocks from `source` (used around periodic preview
    /// rendering while 1-block-window streaming is enabled, `SW-7433`).
    pub(crate) fn restore_blocks_from_source(
        &mut self,
        source: &mlx_gen::train::block_swap::LazyBlockWeights,
    ) -> Result<()> {
        let n = self.num_blocks();
        if self.blocks.len() == n {
            return Ok(());
        }
        let target_dt = self.compute_dtype();
        let mut view = source.open_view()?;
        let mut blocks = Vec::with_capacity(n);
        for index in 0..n {
            let prefix = format!("transformer_blocks.{index}");
            let mut block = Block::from_weights(&view, &prefix, &self.cfg)?;
            if block.attn.norm_q.dtype() != target_dt {
                Self::cast_block_weights(&mut block, target_dt)?;
            }
            blocks.push(block);
        }
        view.materialize_accessed()?;
        view.remove_accessed();
        self.blocks = blocks;
        Ok(())
    }

    /// Run one Qwen-Image 2.1 block with `block_params` installed via [`BlockHost`] (`SW-7433`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_train_block(
        index: usize,
        block: &mut Block,
        state: &[Array],
        j: &JointInputs,
        trainable: &BlockTrainables,
        block_params: &LoraParams,
        alpha: f32,
        rank: f32,
        lora_dtype: Option<Dtype>,
        lokr_dtype: Dtype,
    ) -> MlxResult<Vec<Array>> {
        if let Some(adapter) = trainable.adapter.as_deref() {
            adapter.install_as(
                &mut BlockHost { index, block },
                block_params,
                alpha,
                rank,
                lora_dtype,
                lokr_dtype,
            )?;
        }
        let m = Modulation {
            scale1: state[1].clone(),
            gate1: state[2].clone(),
            scale2: state[3].clone(),
            gate2: state[4].clone(),
        };
        let out = block
            .forward(
                index,
                &state[0],
                &m,
                &j.cos,
                &j.sin,
                &j.prefix_segments,
                j.prefix_len,
                &mut Trace(None),
            )
            .map_err(|e| Exception::custom(e.to_string()))?;
        Ok(vec![
            out,
            state[1].clone(),
            state[2].clone(),
            state[3].clone(),
            state[4].clone(),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::nag::NagTextShift;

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

    /// Tiny synthetic numerical parity test (SW-7438 / OPT-11): verifies that combining
    /// block-causal chunked attention (forcing multiple query chunks across causal text segments,
    /// bidirectional reference image segments, target rows, and cached decode) with 1-block and
    /// 2-block streaming through `MlxBlockStack` matches the resident unbounded transformer
    /// within tight f32 tolerance across prefill, multi-segment edit, and prefix-KV-cached decode.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_block_stream_and_chunked_attention_parity() {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-snapshot");
        let resident = crate::loader::load_transformer(&root).unwrap();
        let streamed = crate::loader::load_transformer_with(&root, true)
            .unwrap()
            .with_block_stream(WeightsSource::Dir(root.join("transformer")));
        assert!(!resident.is_block_streamed());
        assert!(streamed.is_block_streamed());
        assert_eq!(resident.num_blocks(), streamed.num_blocks());

        let cfg = resident.config();
        let layout = JointLayout {
            segments: vec![
                Segment::Text { len: 5 },
                Segment::Image {
                    height: 2,
                    width: 2,
                },
                Segment::Text { len: 3 },
                Segment::Image {
                    height: 2,
                    width: 3,
                },
            ],
        };
        let mk = |dims: &[i32], seed: usize| -> Array {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 19 + seed * 37) % 101) as f32 / 101.0) - 0.5)
                .collect();
            Array::from_slice(&vals, dims)
        };
        let text = mk(&[1, 8, cfg.context_in_dim as i32], 1);
        let ref_img = mk(&[1, 4, cfg.in_channels as i32], 2);
        let target = mk(&[1, 6, cfg.in_channels as i32], 3);
        let images = [&ref_img, &target];
        let cancel = CancelFlag::default();

        let tight_plan = AttentionPlan::budgeted(
            mlx_gen::attention::AttentionBudget::from_score_elements(32, true),
        )
        .with_cancel(&cancel);

        let want_prefill = resident
            .forward_joint(&text, &images, 0.625, &layout)
            .unwrap();
        MlxExecPolicy::new().materialize(&want_prefill).unwrap();

        let max_abs_diff = |a: &Array, b: &Array| -> f32 {
            let diff = mlx_rs::ops::abs(mlx_rs::ops::subtract(a, b).unwrap())
                .unwrap()
                .max(None)
                .unwrap();
            MlxExecPolicy::new().materialize(&diff).unwrap();
            diff.try_item::<f32>().unwrap()
        };

        let peak_rel_diff = |want: &Array, got: &Array| -> f32 {
            let diff = max_abs_diff(want, got);
            let peak = mlx_rs::ops::abs(want).unwrap().max(None).unwrap();
            MlxExecPolicy::new().materialize(&peak).unwrap();
            diff / peak.try_item::<f32>().unwrap().max(1e-12)
        };

        // 1. Block streaming alone (window=1, unbounded attention) is bit-exact against resident.
        let got_streamed_only = streamed
            .run_joint_pag_planned(
                &text,
                &images,
                0.625,
                &layout,
                None,
                None,
                AttentionPlan::UNBOUNDED,
                Some(1),
                &cancel,
                Trace::none(),
            )
            .unwrap();
        MlxExecPolicy::new()
            .materialize(&got_streamed_only)
            .unwrap();
        let stream_diff = max_abs_diff(&want_prefill, &got_streamed_only);
        assert!(
            stream_diff < 1e-6,
            "prefill streamed-only (window=1) max_diff={stream_diff}"
        );

        // 2. Chunked block-causal attention on Metal uses different fused SDPA kernel
        // specializations across query-block sizes (SC-15615, `mlx_gen::attention` tolerance
        // class ~2e-3 peak-relative per SDPA call); over 2 transformer blocks, peak-relative diff
        // stays well below 5e-3, and composing block streaming with chunked attention adds zero
        // additional drift over resident + chunked.
        let got_resident_chunked = resident
            .run_joint_pag_planned(
                &text,
                &images,
                0.625,
                &layout,
                None,
                None,
                tight_plan,
                None,
                &cancel,
                Trace::none(),
            )
            .unwrap();
        MlxExecPolicy::new()
            .materialize(&got_resident_chunked)
            .unwrap();
        let chunk_rel = peak_rel_diff(&want_prefill, &got_resident_chunked);
        assert!(
            chunk_rel < 5e-3,
            "prefill resident+chunked vs unbounded peak_rel_diff={chunk_rel}"
        );

        for window in [1usize, 2] {
            mlx_gen::attention::reset_chunk_count();
            let got_prefill = streamed
                .run_joint_pag_planned(
                    &text,
                    &images,
                    0.625,
                    &layout,
                    None,
                    None,
                    tight_plan,
                    Some(window),
                    &cancel,
                    Trace::none(),
                )
                .unwrap();
            MlxExecPolicy::new().materialize(&got_prefill).unwrap();
            assert!(
                mlx_gen::attention::last_chunk_count() > 1,
                "tight attention budget must exercise multi-chunk block-causal SDPA (window={window})"
            );
            let stream_compose_diff = max_abs_diff(&got_resident_chunked, &got_prefill);
            assert!(
                stream_compose_diff < 1e-6,
                "prefill streamed+chunked vs resident+chunked (window={window}) max_diff={stream_compose_diff}"
            );
            let rel = peak_rel_diff(&want_prefill, &got_prefill);
            assert!(
                rel < 5e-3,
                "prefill resident vs optimized (window={window}) peak_rel_diff={rel}"
            );
        }

        // 3. Prefix KV cache extract + cached decode parity under streamed window=1 + chunked attn.
        let (want_ext, want_cache) = resident
            .forward_joint_extract(&text, &images, 0.75, &layout)
            .unwrap();
        let target_step2 = mk(&[1, 6, cfg.in_channels as i32], 9);
        let want_cached = resident
            .forward_joint_cached(&target_step2, 0.25, &want_cache)
            .unwrap();
        MlxExecPolicy::new()
            .materialize_all([&want_ext, &want_cached])
            .unwrap();

        mlx_gen::attention::reset_chunk_count();
        let (got_ext, got_cache, _) = streamed
            .run_joint_extract_planned(
                &text,
                &images,
                0.75,
                &layout,
                None,
                tight_plan,
                Some(1),
                &cancel,
                Trace::none(),
            )
            .unwrap();
        let ext_rel = peak_rel_diff(&want_ext, &got_ext);
        assert!(ext_rel < 5e-3, "extract peak_rel_diff={ext_rel}");

        mlx_gen::attention::reset_chunk_count();
        let (got_cached, _) = streamed
            .run_joint_cached_pag_planned(
                &target_step2,
                0.25,
                &got_cache,
                None,
                None,
                tight_plan,
                Some(1),
                &cancel,
                Trace::none(),
            )
            .unwrap();
        assert!(
            mlx_gen::attention::last_chunk_count() > 1,
            "tight attention budget must exercise multi-chunk cached decode SDPA"
        );
        let cached_rel = peak_rel_diff(&want_cached, &got_cached);
        assert!(
            cached_rel < 5e-3,
            "cached decode peak_rel_diff={cached_rel}"
        );

        // 4. Deferred/quantized block_stream checks (SW-7438):
        //    - `is_quantized()` reflects `block_stream.quant_bits` even when globals are dense and
        //      lazy `self.blocks` are untouched;
        //    - `transformer_window = None` (`run_joint_pag_planned` / `forward_joint`) and
        //      `forward_joint_traced_through` stream through `block_stream` rather than falling
        //      back to lazy unquantized `self.blocks`.
        let mut deferred_stream_only = crate::loader::load_transformer_with(&root, true)
            .unwrap()
            .with_block_stream(WeightsSource::Dir(root.join("transformer")));
        assert!(!deferred_stream_only.is_quantized());
        deferred_stream_only
            .block_stream
            .as_mut()
            .unwrap()
            .set_quant_bits(8);
        assert!(
            deferred_stream_only.is_quantized(),
            "is_quantized() must report true when block_stream.quant_bits is set"
        );
        let got_stream_only_q8 = deferred_stream_only
            .run_joint_pag_planned(
                &text,
                &images,
                0.625,
                &layout,
                None,
                None,
                AttentionPlan::UNBOUNDED,
                None,
                &cancel,
                Trace::none(),
            )
            .unwrap();
        MlxExecPolicy::new()
            .materialize(&got_stream_only_q8)
            .unwrap();
        let stream_only_vs_dense = max_abs_diff(&want_prefill, &got_stream_only_q8);
        assert!(
            stream_only_vs_dense > 1e-4,
            "transformer_window=None on deferred block_stream must execute quantized streamed blocks, not lazy unquantized self.blocks (diff={stream_only_vs_dense})"
        );

        let mut resident_q8 = crate::loader::load_transformer(&root).unwrap();
        resident_q8.quantize(8).unwrap();
        let mut deferred_q8 = crate::loader::load_transformer_with(&root, true)
            .unwrap()
            .with_block_stream(WeightsSource::Dir(root.join("transformer")));
        deferred_q8.quantize(8).unwrap();
        assert!(deferred_q8.is_quantized());

        let want_q8 = resident_q8
            .forward_joint(&text, &images, 0.625, &layout)
            .unwrap();
        let got_q8_default_window = deferred_q8
            .run_joint_pag_planned(
                &text,
                &images,
                0.625,
                &layout,
                None,
                None,
                AttentionPlan::UNBOUNDED,
                None,
                &cancel,
                Trace::none(),
            )
            .unwrap();
        MlxExecPolicy::new()
            .materialize_all([&want_q8, &got_q8_default_window])
            .unwrap();
        let q8_default_diff = max_abs_diff(&want_q8, &got_q8_default_window);
        assert!(
            q8_default_diff < 1e-6,
            "deferred Q8 with transformer_window=None must match resident Q8 (max_diff={q8_default_diff})"
        );

        let want_traced = resident_q8
            .forward_joint_traced_through(&text, &images, 0.625, &layout, 0)
            .unwrap();
        let got_traced = deferred_q8
            .forward_joint_traced_through(&text, &images, 0.625, &layout, 0)
            .unwrap();
        assert_eq!(want_traced.len(), got_traced.len());
        for ((wn, wa), (gn, ga)) in want_traced.iter().zip(got_traced.iter()) {
            assert_eq!(wn, gn);
            let diff = max_abs_diff(wa, ga);
            assert!(
                diff < 1e-6,
                "deferred Q8 forward_joint_traced_through stage `{wn}` max_diff={diff}"
            );
        }

        // Cancellation mid-streamed-forward surfaces typed Error::Canceled.
        let canceled = CancelFlag::default();
        canceled.cancel();
        let err = streamed
            .run_joint_pag_planned(
                &text,
                &images,
                0.5,
                &layout,
                None,
                None,
                AttentionPlan::budgeted(mlx_gen::attention::AttentionBudget::from_score_elements(
                    32, true,
                ))
                .with_cancel(&canceled),
                Some(1),
                &canceled,
                Trace::none(),
            )
            .unwrap_err();
        assert!(
            matches!(err, Error::Canceled),
            "expected Error::Canceled, got {err:?}"
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::resident_vs_optimized_block_stream_and_chunked_attention_parity");
    }

    fn det(dims: &[i32], seed: usize) -> Array {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let vals: Vec<f32> = (0..n)
            .map(|i| (((i * 29 + seed * 13) % 83) as f32 / 83.0) - 0.5)
            .collect();
        Array::from_slice(&vals, dims)
    }

    fn bits(x: &Array) -> Vec<u32> {
        // `flatten` copies a strided view into row-major order before the host read.
        let x = x
            .as_dtype(Dtype::Float32)
            .unwrap()
            .flatten(None, None)
            .unwrap();
        MlxExecPolicy::new().materialize(&x).unwrap();
        x.as_slice::<f32>().iter().map(|v| v.to_bits()).collect()
    }

    /// AC3: the shared op's `PagPrefix` reproduces the private split it replaced bit for bit: the
    /// old perturbed target call was `v[.., .., prefix..]`.
    #[test]
    fn pag_through_the_shared_op_is_bit_identical_to_the_private_split() {
        let (q, k, v) = (
            det(&[1, 2, 11, 4], 0),
            det(&[1, 2, 11, 4], 1),
            det(&[1, 2, 11, 4], 2),
        );
        let qt = q.index((.., .., 5..11, ..));
        let policy = AttnPolicy::dense().with_plan(AttentionPlan::UNBOUNDED);
        let got = target_attention(&qt, &k, &v, 0.5, policy, TargetGuidance::Perturbed).unwrap();
        let old = v.index((.., .., 5..11, ..));
        assert_eq!(bits(&got), bits(&old));
    }

    /// NAG on the target call: an active NAG changes the target rows, and an inactive config that
    /// reached attention is refused (phi 0 / alpha 0 resolve to no NAG before any forward).
    #[test]
    fn nag_target_attention_reads_the_negative_prefix_through_the_shared_op() {
        let (q, k, v) = (
            det(&[1, 2, 11, 4], 0),
            det(&[1, 2, 11, 4], 1),
            det(&[1, 2, 11, 4], 2),
        );
        // The negative prefix is held as `[1, rows, heads, head_dim]`, like a prefix cache.
        let (nk, nv) = (det(&[1, 5, 2, 4], 3), det(&[1, 5, 2, 4], 5));
        let qt = q.index((.., .., 5..11, ..));
        let policy = AttnPolicy::dense().with_plan(AttentionPlan::UNBOUNDED);
        let ordinary =
            target_attention(&qt, &k, &v, 0.5, policy, TargetGuidance::Ordinary).unwrap();
        let config = NagConfig {
            negative_prompt: "x".into(),
            phi: 4.0,
            tau: 2.5,
            alpha: 0.25,
        };
        let nag = |config| TargetGuidance::Nag {
            k: &nk,
            v: &nv,
            config,
        };
        let guided = target_attention(&qt, &k, &v, 0.5, policy, nag(&config)).unwrap();
        assert_eq!(guided.shape(), ordinary.shape());
        assert_ne!(bits(&guided), bits(&ordinary));
        let off = NagConfig {
            phi: 0.0,
            ..config.clone()
        };
        assert!(target_attention(&qt, &k, &v, 0.5, policy, nag(&off)).is_err());
        assert!(matches!(
            NagGuide::target(None, 0, false).unwrap(),
            TargetGuidance::Ordinary
        ));
    }

    #[test]
    fn nag_layout_is_positive_prefix_target_then_negative_prefix() {
        let layout = nag_cached_prefix_layout(17, 6, 9).unwrap();
        assert_eq!(layout.query_rows(), 6);
        assert_eq!(layout.key_rows(), 17 + 9);
        assert_eq!(layout, NagLayout::cached_prefix(11, 6, 9).unwrap());
        assert!(nag_cached_prefix_layout(5, 6, 9).is_err());
    }

    /// The negative prefix is laid out against the positive target: a frame-only shift by
    /// `keep_positive` puts every prefix-to-target offset where a separate negative run has it.
    #[test]
    fn negative_prefix_positions_keep_separate_run_offsets_to_the_positive_target() {
        let edit = |text: usize, tail: usize| JointLayout {
            segments: vec![
                Segment::Text { len: text },
                Segment::Image {
                    height: 2,
                    width: 4,
                },
                Segment::Text { len: tail },
                Segment::Image {
                    height: 3,
                    width: 2,
                },
            ],
        };
        let (positive, negative) = (edit(7, 2), edit(3, 4));
        assert_eq!(positive.target_frame(), 7 + 4 + 2);
        assert_eq!(negative.target_frame(), 3 + 4 + 4);
        let shift = NagTextShift::keep_positive(
            positive.target_frame() as usize,
            negative.target_frame() as usize,
        );
        let shifted = negative.prefix_position_ids(shift).unwrap();
        let separate = negative.position_ids();
        let positive_target = &positive.position_ids()[positive.prefix_len()..];
        let negative_target = &separate[negative.prefix_len()..];
        assert_eq!(shifted.len(), negative.prefix_len());
        for (row, (moved, own)) in shifted.iter().zip(&separate).enumerate() {
            assert_eq!(moved[1..], own[1..], "row {row}");
            for (pt, nt) in positive_target.iter().zip(negative_target) {
                for axis in 0..3 {
                    assert_eq!(pt[axis] - moved[axis], nt[axis] - own[axis], "row {row}");
                }
            }
        }
        assert_eq!(
            negative.prefix_position_ids(0).unwrap(),
            separate[..negative.prefix_len()]
        );
    }

    fn tiny() -> QwenImage21Transformer {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-snapshot");
        crate::loader::load_transformer(&root).unwrap()
    }

    fn max_abs(a: &Array, b: &Array) -> f32 {
        let diff = mlx_rs::ops::abs(mlx_rs::ops::subtract(a, b).unwrap())
            .unwrap()
            .max(None)
            .unwrap();
        MlxExecPolicy::new().materialize(&diff).unwrap();
        diff.try_item::<f32>().unwrap()
    }

    fn peak_rel(want: &Array, got: &Array) -> f32 {
        let peak = mlx_rs::ops::abs(want).unwrap().max(None).unwrap();
        MlxExecPolicy::new().materialize(&peak).unwrap();
        max_abs(want, got) / peak.try_item::<f32>().unwrap().max(1e-12)
    }

    /// SW-7520 AC2 on the tiny DiT, for text-to-image and for an edit layout with a reference
    /// block between two text runs (the MLX twin of the Candle proof):
    ///
    /// - the negative prefix is the separate negative run's prefix: with no shift every block's
    ///   `(k, v)` matches the prefix cache a full negative extract holds, and the shifted one keeps
    ///   `v` (which carries no RoPE) — no target row ever reaches that pass;
    /// - with NAG on, the prefill, the extract and the cached decode agree at every step;
    /// - NAG changes the velocity, a different negative reference changes it too (the references
    ///   reach the negative branch), and without NAG the forward is `forward_joint` bit for bit;
    /// - the denoise loop with NAG agrees cached vs prefill, and runs the positive branch only.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_negative_prefix_cached_and_prefill_agree() {
        use crate::pipeline::{
            denoise_reported_with_nag, DenoiseInputs, DenoiseReport, KvCacheMode, KvCachePath,
            PromptBranch, ReferenceConditioning,
        };

        let model = tiny();
        let cfg = model.config().clone();
        let cancel = CancelFlag::default();
        let plan = AttentionPlan::UNBOUNDED;
        let mk = |dims: &[i32], seed: usize| -> Array {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 19 + seed * 37) % 101) as f32 / 101.0) - 0.5)
                .collect();
            Array::from_slice(&vals, dims)
        };
        let config = NagConfig {
            negative_prompt: "n".into(),
            phi: 3.0,
            tau: 2.5,
            alpha: 0.25,
        };
        // 2x4 is the latent grid of a 64x32 request, the size the denoise loop below runs at.
        let target_image = Segment::Image {
            height: 2,
            width: 4,
        };
        let reference = Segment::Image {
            height: 2,
            width: 2,
        };
        let cases = [
            (
                JointLayout::text_to_image(6, 2, 4),
                JointLayout::text_to_image(4, 2, 4),
                6,
                4,
            ),
            (
                JointLayout {
                    segments: vec![
                        Segment::Text { len: 5 },
                        reference,
                        Segment::Text { len: 3 },
                        target_image,
                    ],
                },
                JointLayout {
                    segments: vec![
                        Segment::Text { len: 2 },
                        reference,
                        Segment::Text { len: 4 },
                        target_image,
                    ],
                },
                8,
                6,
            ),
        ];
        let (ctx, channels) = (cfg.context_in_dim as i32, cfg.in_channels as i32);
        for (case, (positive, negative, pos_rows, neg_rows)) in cases.iter().enumerate() {
            let text = mk(&[1, *pos_rows, ctx], 1 + case);
            let negative_text = mk(&[1, *neg_rows, ctx], 11 + case);
            let edit = positive.segments.len() > 2;
            let ref_a = mk(&[1, 4, channels], 2);
            let ref_b = mk(&[1, 4, channels], 5);
            let references: Vec<&Array> = if edit { vec![&ref_a] } else { Vec::new() };
            let targets = [
                mk(&[1, 8, channels], 3),
                mk(&[1, 8, channels], 4),
                mk(&[1, 8, channels], 6),
            ];
            let sigmas = [0.875f32, 0.5, 0.125];
            let images = |target: &Array| -> Vec<Array> {
                references
                    .iter()
                    .map(|r| (*r).clone())
                    .chain(std::iter::once(target.clone()))
                    .collect()
            };
            let shift = NagTextShift::keep_positive(
                positive.target_frame() as usize,
                negative.target_frame() as usize,
            );
            assert_ne!(
                shift, 0,
                "case {case}: the fixture must exercise a real shift"
            );
            let prefix = |references: &[&Array], shift| {
                model
                    .extract_negative_prefix(
                        &negative_text,
                        references,
                        negative,
                        shift,
                        plan,
                        None,
                        &cancel,
                    )
                    .unwrap()
            };

            // The prefix-only pass is the separate negative run's prefix.
            let unshifted = prefix(&references, 0);
            let separate_images = images(&targets[0]);
            let separate_refs: Vec<&Array> = separate_images.iter().collect();
            let (_, separate) = model
                .forward_joint_extract(&negative_text, &separate_refs, 0.5, negative)
                .unwrap();
            let shifted = prefix(&references, shift);
            assert_eq!(unshifted.prefix_len(), negative.prefix_len());
            assert_eq!(unshifted.num_blocks(), model.num_blocks());
            for block in 0..model.num_blocks() {
                let (k, v) = unshifted.layer(block).unwrap();
                let (sk, sv) = separate.layer(block).unwrap();
                for (name, got, want) in [
                    ("k", k, sk),
                    ("v", v, sv),
                    ("shifted v", shifted.layer(block).unwrap().1, sv),
                ] {
                    let rel = peak_rel(want, got);
                    assert!(rel < 1e-3, "case {case} block {block}: {name} {rel}");
                }
            }

            let guide = NagGuide {
                prefix: &shifted,
                config: &config,
            };
            let joint = |target: &Array, sigma, nag| {
                let images = images(target);
                let refs: Vec<&Array> = images.iter().collect();
                let out = model
                    .run_joint_pag_planned(
                        &text,
                        &refs,
                        sigma,
                        positive,
                        None,
                        nag,
                        plan,
                        None,
                        &cancel,
                        Trace::none(),
                    )
                    .unwrap();
                MlxExecPolicy::new().materialize(&out).unwrap();
                out
            };

            // NAG off is the ordinary forward, bit for bit.
            let ordinary = joint(&targets[0], sigmas[0], None);
            let want = {
                let images = images(&targets[0]);
                let refs: Vec<&Array> = images.iter().collect();
                model
                    .forward_joint(&text, &refs, sigmas[0], positive)
                    .unwrap()
            };
            assert_eq!(bits(&ordinary), bits(&want), "case {case}: NAG off");

            // Prefill, extract and cached decode agree with NAG on.
            let guided = joint(&targets[0], sigmas[0], Some(guide));
            assert!(
                max_abs(&guided, &ordinary) > 1e-4,
                "case {case}: NAG must change the velocity"
            );
            let first_images = images(&targets[0]);
            let first_refs: Vec<&Array> = first_images.iter().collect();
            let (extracted, cache, _) = model
                .run_joint_extract_planned(
                    &text,
                    &first_refs,
                    sigmas[0],
                    positive,
                    Some(guide),
                    plan,
                    None,
                    &cancel,
                    Trace::none(),
                )
                .unwrap();
            let rel = peak_rel(&guided, &extracted);
            assert!(rel < 1e-5, "case {case}: extract {rel}");
            for (target, sigma) in targets.iter().zip(sigmas).skip(1) {
                let prefill = joint(target, sigma, Some(guide));
                let (cached, tokens) = model
                    .run_joint_cached_pag_planned(
                        target,
                        sigma,
                        &cache,
                        None,
                        Some(guide),
                        plan,
                        None,
                        &cancel,
                        Trace::none(),
                    )
                    .unwrap();
                assert_eq!(tokens, 8);
                let rel = peak_rel(&prefill, &cached);
                assert!(
                    rel < 1e-3,
                    "case {case} sigma {sigma}: cached vs prefill {rel}"
                );
            }
            // PAG and NAG never guide one forward.
            assert!(model
                .run_joint_cached_pag_planned(
                    &targets[1],
                    sigmas[1],
                    &cache,
                    Some(&vec![true; model.num_blocks()]),
                    Some(guide),
                    plan,
                    None,
                    &cancel,
                    Trace::none(),
                )
                .is_err());

            if edit {
                // The negative prefix reads the references: another one changes the guidance.
                let other = prefix(&[&ref_b], shift);
                let other_guided = joint(
                    &targets[0],
                    sigmas[0],
                    Some(NagGuide {
                        prefix: &other,
                        config: &config,
                    }),
                );
                assert!(
                    max_abs(&other_guided, &guided) > 1e-6,
                    "the negative branch must see the references"
                );
            }

            // The denoise loop: cached and prefill agree with NAG on; only the positive branch
            // is evaluated.
            let denoise = |kv_cache| {
                let reference_latents: Vec<Array> =
                    references.iter().map(|r| (*r).clone()).collect();
                let mut report = DenoiseReport::default();
                let out = denoise_reported_with_nag(
                    DenoiseInputs {
                        transformer: &model,
                        sigmas: &[1.0, 0.6, 0.3, 0.0],
                        latents: targets[0].clone(),
                        prompt_embeds: &text,
                        negative_embeds: None,
                        true_cfg_scale: 1.0,
                        width: 64,
                        height: 32,
                        sampler: None,
                        seed: 7,
                        cancel: &cancel,
                        references: edit.then(|| ReferenceConditioning {
                            latents: &reference_latents,
                            layout: positive,
                            negative_layout: None,
                        }),
                        kv_cache,
                    },
                    guide,
                    &mut report,
                    &mut |_| {},
                )
                .unwrap();
                MlxExecPolicy::new().materialize(&out).unwrap();
                (out, report)
            };
            let (on, on_report) = denoise(KvCacheMode::On);
            let (off, off_report) = denoise(KvCacheMode::Off);
            assert_eq!(on_report.kv_cache, KvCachePath::Cached);
            assert_eq!(off_report.kv_cache, KvCachePath::Prefill);
            for report in [&on_report, &off_report] {
                assert_eq!(report.evaluations.len(), 3);
                assert!(report
                    .evaluations
                    .iter()
                    .all(|e| e.branch == PromptBranch::Positive));
            }
            let rel = peak_rel(&off, &on);
            assert!(rel < 1e-3, "case {case}: denoise cached vs prefill {rel}");
        }

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::nag_negative_prefix_cached_and_prefill_agree");
    }

    /// SW-7520 AC3 on the cached decode of a real block: a perturbed block's attention through the
    /// shared op is `to_out(to_v(x))` — the removed private early return — bit for bit, and the
    /// prefill's perturbed target rows read the bypassed values while the prefix rows are
    /// unchanged.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn pag_cached_bypass_is_the_removed_private_projection() {
        let model = tiny();
        let cfg = model.config().clone();
        let attn = &model.blocks[0].attn;
        let mk = |dims: &[i32], seed: usize| -> Array {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 23 + seed * 41) % 97) as f32 / 97.0) - 0.5)
                .collect();
            Array::from_slice(&vals, dims)
        };
        let layout = JointLayout::text_to_image(5, 2, 2);
        let (cos, sin) = model.rope(&layout).unwrap();
        let inner = cfg.inner_dim() as i32;
        let (heads, hd) = (
            cfg.num_attention_heads as i32,
            cfg.attention_head_dim as i32,
        );
        let x = mk(&[1, 4, inner], 1);
        let (ck, cv) = (mk(&[1, 5, heads, hd], 2), mk(&[1, 5, heads, hd], 3));
        let target_cos = cos.index((5..9, ..));
        let target_sin = sin.index((5..9, ..));
        let got = attn
            .forward_cached(
                &x,
                &target_cos,
                &target_sin,
                &ck,
                &cv,
                AttentionPlan::UNBOUNDED,
                TargetGuidance::Perturbed,
            )
            .unwrap();
        let old = attn
            .to_out
            .forward(&attn.to_v.forward(&x).unwrap())
            .unwrap();
        assert_eq!(bits(&got), bits(&old));

        let joint = mk(&[1, 9, inner], 4);
        let prefill = |target| {
            attn.forward_prefill(
                &joint,
                &cos,
                &sin,
                &layout.prefix_segments(),
                5,
                AttentionPlan::UNBOUNDED,
                None,
                target,
            )
            .unwrap()
        };
        let perturbed = prefill(TargetGuidance::Perturbed);
        let ordinary = prefill(TargetGuidance::Ordinary);
        assert_eq!(
            bits(&perturbed.index((.., 0..5, ..))),
            bits(&ordinary.index((.., 0..5, ..)))
        );
        let target_v = attn
            .to_out
            .forward(&attn.to_v.forward(&joint.index((.., 5..9, ..))).unwrap())
            .unwrap();
        let diff = max_abs(&perturbed.index((.., 5..9, ..)), &target_v);
        assert!(diff < 1e-5, "perturbed target rows {diff}");

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::pag_cached_bypass_is_the_removed_private_projection");
    }

    #[test]
    fn compiled_scale_residual_matches_eager_and_records_compile_disposition() {
        let x = Array::from_slice(
            &[1.0f32, -0.5, 0.25, 2.0, -1.5, 0.75, 0.125, -0.25],
            &[1, 2, 4],
        );
        let scale = Array::from_slice(
            &[0.25f32, -0.5, 1.0, 0.125, -0.25, 0.5, 0.75, -0.125],
            &[1, 2, 4],
        );
        let gate = Array::from_slice(
            &[0.5f32, -0.75, 0.25, 1.25, -0.5, 0.125, -1.0, 0.375],
            &[1, 2, 4],
        );
        let y = Array::from_slice(
            &[-0.25f32, 1.5, -0.75, 0.5, 1.0, -0.5, 0.25, 0.75],
            &[1, 2, 4],
        );

        mlx_gen::nn::set_compile_glue(false);
        let eager_scaled = scale_residual(&x, &scale).unwrap();
        let eager_gated = mlx_gen::nn::gated_tanh_eager(&x, &gate, &y).unwrap();

        let _guard = mlx_gen::nn::CompileGlueGuard::enable();
        let scope = mlx_gen::diagnostics::begin_observed_request(
            "qwen21-opt16-epilogue-parity",
            "qwen_image_2_1",
        )
        .unwrap();
        let compiled_scaled = scale_residual(&x, &scale).unwrap();
        let compiled_gated = mlx_gen::nn::gated_tanh(&x, &gate, &y).unwrap();
        let report = scope.finish();

        assert!(
            mlx_gen::nn::max_rel_diff(&compiled_scaled, &eager_scaled)
                <= mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL
        );
        assert!(
            mlx_gen::nn::max_rel_diff(&compiled_gated, &eager_gated)
                <= mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL
        );
        assert!(report.counters.iter().any(|c| matches!(
            c,
            mlx_gen::diagnostics::DiagnosticCounter::Compile {
                site: mlx_gen::exec_policy::SITE_SCALE_MODULATE,
                ..
            }
        )));
    }
}
