//! Parameterized QK-norm + RoPE + layout attention prologue and adapter/quant-aware fused QKV
//! projection for MLX (`SW-6987` / `BACK-4`, matching `candle_layers::qkv`).

use std::cell::Cell;

pub use gen_core::layer_kit::{
    NormDtype, QkNormPlacement, QkvPart, RopeDtype, RopeStyle, RotationAxes,
};
use mlx_rs::ops::{broadcast_to, concatenate_axis, split_sections};
use mlx_rs::{Array, Dtype};

use crate::adapters::{AdaptableLinear, LinearFacts};
use crate::norm::rms_norm_with_dtype;
pub use crate::rope::{
    apply_rope, apply_rope_1d, apply_rope_eager, fused_rope, plan_fused_rope, set_fused_rope,
    FusedRopeGuard, FusedRopePlan, FusedRopeRefusal, Rope1d, RopeFrequencies, RopeTables,
    FUSED_ROPE_SITE, FUSED_ROPE_TOGGLE,
};
use crate::{record_toggle_event, Error, Result, ToggleDisposition};

const FUSED_ATTENTION_PRIMITIVES_TOGGLE: &str = "fused_attention_primitives";

/// Which stream leads a joint attention sequence (`[image, text]` vs `[text, image]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamOrder {
    /// `[image, text]` — Lens, Ideogram.
    ImageFirst,
    /// `[text, image]` — Mage, Chroma, PID.
    TextFirst,
}

impl From<gen_core::layer_kit::StreamOrder> for StreamOrder {
    fn from(value: gen_core::layer_kit::StreamOrder) -> Self {
        match value {
            gen_core::layer_kit::StreamOrder::ImageFirst => Self::ImageFirst,
            gen_core::layer_kit::StreamOrder::TextFirst => Self::TextFirst,
        }
    }
}

impl From<StreamOrder> for gen_core::layer_kit::StreamOrder {
    fn from(value: StreamOrder) -> Self {
        match value {
            StreamOrder::ImageFirst => Self::ImageFirst,
            StreamOrder::TextFirst => Self::TextFirst,
        }
    }
}

/// The QK-norm half of [`AttnPrepSpec`]. Weights are borrowed, never owned or packed.
#[derive(Clone, Copy, Debug)]
pub struct QkNormSpec<'a> {
    pub q: Option<&'a Array>,
    pub k: Option<&'a Array>,
    pub eps: f32,
    pub placement: QkNormPlacement,
    pub dtype: NormDtype,
}

impl<'a> QkNormSpec<'a> {
    pub fn none() -> Self {
        Self {
            q: None,
            k: None,
            eps: 0.0,
            placement: QkNormPlacement::PerHeadPostSplit,
            dtype: NormDtype::Native,
        }
    }

    pub fn per_head(q: &'a Array, k: &'a Array, eps: f32) -> Self {
        Self {
            q: Some(q),
            k: Some(k),
            eps,
            placement: QkNormPlacement::PerHeadPostSplit,
            dtype: NormDtype::Native,
        }
    }

    pub fn full_dim_pre_split(q: &'a Array, k: &'a Array, eps: f32) -> Self {
        Self {
            q: Some(q),
            k: Some(k),
            eps,
            placement: QkNormPlacement::FullDimPreSplit,
            dtype: NormDtype::Native,
        }
    }

    pub fn with_dtype(mut self, dtype: NormDtype) -> Self {
        self.dtype = dtype;
        self
    }
}

/// The RoPE half of [`AttnPrepSpec`].
#[derive(Clone, Copy, Debug)]
pub struct RopeSpec<'a> {
    pub style: RopeStyle,
    pub q: Option<RopeTables<'a>>,
    pub k: Option<RopeTables<'a>>,
    pub rot_dims: Option<i32>,
    pub dtype: RopeDtype,
}

impl Default for RopeSpec<'_> {
    fn default() -> Self {
        Self {
            style: RopeStyle::None,
            q: None,
            k: None,
            rot_dims: None,
            dtype: RopeDtype::Promoted,
        }
    }
}

/// Complete attention prologue specification: geometry plus QK-norm, RoPE, and layout knobs.
#[derive(Clone, Copy, Debug)]
pub struct AttnPrepSpec<'a> {
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub qk_norm: QkNormSpec<'a>,
    pub rope: RopeSpec<'a>,
    pub rotation_axes: RotationAxes,
}

impl<'a> AttnPrepSpec<'a> {
    pub fn new(heads: i32, head_dim: i32) -> Self {
        Self {
            heads,
            kv_heads: heads,
            head_dim,
            qk_norm: QkNormSpec::none(),
            rope: RopeSpec::default(),
            rotation_axes: RotationAxes::TokenMajor,
        }
    }

    pub fn with_kv_heads(mut self, kv_heads: i32) -> Self {
        self.kv_heads = kv_heads;
        self
    }

    pub fn with_qk_norm(mut self, spec: QkNormSpec<'a>) -> Self {
        self.qk_norm = spec;
        self
    }

    pub fn with_rope(mut self, spec: RopeSpec<'a>) -> Self {
        self.rope = spec;
        self
    }

    pub fn with_rotation_axes(mut self, axes: RotationAxes) -> Self {
        self.rotation_axes = axes;
        self
    }

    pub fn kv_groups(&self) -> i32 {
        if self.kv_heads <= 0 {
            1
        } else {
            self.heads / self.kv_heads
        }
    }
}

/// How the caller's Q/K/V projections arrive.
pub enum QkvSource<'a> {
    Packed(&'a Array),
    Separate {
        q: &'a Array,
        k: &'a Array,
        v: &'a Array,
    },
}

/// Prepared Q/K/V triple in BHSD (`[B, H, S, D]`) layout.
#[derive(Clone, Debug)]
pub struct QkvHeads {
    pub q: Array,
    pub k: Array,
    pub v: Array,
}

/// Split a `[B, S, H·D]` projection into `[B, S, H, D]` heads.
pub fn split_heads(x: &Array, heads: i32, head_dim: i32) -> Result<Array> {
    let sh = x.shape();
    if sh.len() != 3 {
        return Err(Error::Msg(format!(
            "qkv::split_heads expects [B, S, heads·head_dim], got {sh:?}"
        )));
    }
    Ok(x.reshape(&[sh[0], sh[1], heads, head_dim])?)
}

/// `[B, S, H, D] ↔ [B, H, S, D]` — the SDPA transpose (its own inverse).
pub fn transpose_heads(x: &Array) -> Result<Array> {
    Ok(x.transpose_axes(&[0, 2, 1, 3])?)
}

/// `[B, H, S, D] → [B, S, H·D]` — post-SDPA head merge.
pub fn merge_heads(x: &Array) -> Result<Array> {
    let sh = x.shape();
    if sh.len() != 4 {
        return Err(Error::Msg(format!(
            "qkv::merge_heads expects [B, H, S, D], got {sh:?}"
        )));
    }
    Ok(x.transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[sh[0], sh[2], sh[1] * sh[3]])?)
}

/// Repeat each KV head `groups` times along the head axis (`TokenMajor` axis 2, `HeadMajor` axis 1).
pub fn repeat_kv(x: &Array, groups: i32, axes: RotationAxes) -> Result<Array> {
    if groups <= 1 {
        return Ok(x.clone());
    }
    let sh = x.shape();
    if sh.len() != 4 {
        return Err(Error::Msg(format!(
            "qkv::repeat_kv expects a rank-4 stream, got {sh:?}"
        )));
    }
    let head_axis = match axes {
        RotationAxes::TokenMajor => 2usize,
        RotationAxes::HeadMajor => 1usize,
    };
    let expanded = x.expand_dims((head_axis + 1) as i32)?;
    let mut target: Vec<i32> = sh.to_vec();
    target.insert(head_axis + 1, groups);
    let broadcast = broadcast_to(&expanded, &target[..])?;
    let mut merged: Vec<i32> = sh.to_vec();
    merged[head_axis] = sh[head_axis] * groups;
    Ok(broadcast.reshape(&merged[..])?)
}

/// Run one stream's full attention prologue and return Q/K/V in BHSD (`[B, H, S, D]`).
pub fn prepare(src: QkvSource<'_>, spec: &AttnPrepSpec<'_>) -> Result<QkvHeads> {
    let (mut q, mut k, v) = match src {
        QkvSource::Packed(packed) => {
            let q_out = spec.heads * spec.head_dim;
            let kv_out = spec.kv_heads * spec.head_dim;
            let sh = packed.shape();
            let last = *sh.last().ok_or_else(|| {
                Error::Msg("qkv::prepare: packed projection has no axes".to_string())
            })?;
            if last != q_out + 2 * kv_out {
                return Err(Error::Msg(format!(
                    "qkv::prepare: packed projection is {last} wide, expected {} \
                     (heads {} · head_dim {} + 2 · kv_heads {} · head_dim)",
                    q_out + 2 * kv_out,
                    spec.heads,
                    spec.head_dim,
                    spec.kv_heads
                )));
            }
            let axis = (sh.len() - 1) as i32;
            let mut parts = split_sections(packed, &[q_out, q_out + kv_out], axis)?;
            let v = parts.swap_remove(2);
            let k = parts.swap_remove(1);
            let q = parts.swap_remove(0);
            (q, k, v)
        }
        QkvSource::Separate { q, k, v } => (q.clone(), k.clone(), v.clone()),
    };

    if spec.qk_norm.placement == QkNormPlacement::FullDimPreSplit {
        if let Some(w) = spec.qk_norm.q {
            q = rms_norm_with_dtype(&q, w, spec.qk_norm.eps, spec.qk_norm.dtype)?;
        }
        if let Some(w) = spec.qk_norm.k {
            k = rms_norm_with_dtype(&k, w, spec.qk_norm.eps, spec.qk_norm.dtype)?;
        }
    }

    let mut q = split_heads(&q, spec.heads, spec.head_dim)?;
    let mut k = split_heads(&k, spec.kv_heads, spec.head_dim)?;
    let mut v = split_heads(&v, spec.kv_heads, spec.head_dim)?;

    if spec.qk_norm.placement == QkNormPlacement::PerHeadPostSplit {
        if let Some(w) = spec.qk_norm.q {
            q = rms_norm_with_dtype(&q, w, spec.qk_norm.eps, spec.qk_norm.dtype)?;
        }
        if let Some(w) = spec.qk_norm.k {
            k = rms_norm_with_dtype(&k, w, spec.qk_norm.eps, spec.qk_norm.dtype)?;
        }
    }

    if spec.qk_norm.dtype == NormDtype::PromoteToF32 {
        for s in [&mut q, &mut k, &mut v] {
            if s.dtype() != Dtype::Float32 {
                *s = s.as_dtype(Dtype::Float32)?;
            }
        }
    }

    if spec.rotation_axes == RotationAxes::HeadMajor {
        q = transpose_heads(&q)?;
        k = transpose_heads(&k)?;
        v = transpose_heads(&v)?;
    }

    if spec.rope.style != RopeStyle::None {
        if let Some(t) = spec.rope.q {
            q = apply_rope(
                &q,
                t,
                spec.rope.style,
                spec.rotation_axes,
                spec.rope.rot_dims,
                spec.rope.dtype,
            )?;
        }
        if let Some(t) = spec.rope.k {
            k = apply_rope(
                &k,
                t,
                spec.rope.style,
                spec.rotation_axes,
                spec.rope.rot_dims,
                spec.rope.dtype,
            )?;
        }
    }

    let groups = spec.kv_groups();
    if groups > 1 {
        k = repeat_kv(&k, groups, spec.rotation_axes)?;
        v = repeat_kv(&v, groups, spec.rotation_axes)?;
    }

    if spec.rotation_axes == RotationAxes::TokenMajor {
        q = transpose_heads(&q)?;
        k = transpose_heads(&k)?;
        v = transpose_heads(&v)?;
    }
    Ok(QkvHeads { q, k, v })
}

impl StreamOrder {
    /// Concatenate two prepared BHSD streams along the token axis (axis 2) in this order.
    pub fn join(&self, image: &QkvHeads, text: &QkvHeads) -> Result<QkvHeads> {
        let (a, b) = match self {
            StreamOrder::ImageFirst => (image, text),
            StreamOrder::TextFirst => (text, image),
        };
        Ok(QkvHeads {
            q: concatenate_axis(&[&a.q, &b.q], 2)?,
            k: concatenate_axis(&[&a.k, &b.k], 2)?,
            v: concatenate_axis(&[&a.v, &b.v], 2)?,
        })
    }

    /// Token count leading the joint sequence.
    pub fn lead_tokens(&self, image_tokens: i32, text_tokens: i32) -> i32 {
        match self {
            StreamOrder::ImageFirst => image_tokens,
            StreamOrder::TextFirst => text_tokens,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Adapter/quant-aware fused QKV projection
// ─────────────────────────────────────────────────────────────────────────────────────────────

thread_local! {
    static FUSED_QKV: Cell<bool> = const { Cell::new(false) };
}

/// Enable/disable read-side QKV projection fusion on the current thread (opt-in; defaults `false`).
pub fn set_fused_qkv(on: bool) {
    FUSED_QKV.set(on);
}

/// Whether QKV projection fusion is enabled on the current thread.
pub fn fused_qkv() -> bool {
    FUSED_QKV.get()
}

/// RAII guard restoring the prior [`fused_qkv`] value on drop.
#[must_use = "dropping the guard restores the prior fused-QKV setting"]
pub struct FusedQkvGuard {
    prev: bool,
}

impl FusedQkvGuard {
    pub fn set(on: bool) -> Self {
        Self {
            prev: FUSED_QKV.replace(on),
        }
    }
}

impl Drop for FusedQkvGuard {
    fn drop(&mut self) {
        FUSED_QKV.set(self.prev);
    }
}

/// Why a Q/K/V triple could not be packed into one matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoFusion {
    Disabled,
    AdaptersInstalled,
    MixedBases,
    QuantMismatch { bits: (i32, i32), group: (i32, i32) },
    OutFeaturesNotGroupAligned { out: i32, group: i32 },
    InFeaturesNotGroupAligned { inp: i32, group: i32 },
    Unfused,
    InputWidthMismatch,
    BiasMismatch,
}

#[derive(Clone)]
struct SplitQkv {
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
}

#[derive(Clone)]
enum Backing {
    Split(Box<SplitQkv>),
    Packed {
        linear: AdaptableLinear,
        splits: [i32; 2],
    },
}

/// Adapter- and quantization-aware fused QKV projection over three [`AdaptableLinear`]s.
#[derive(Clone)]
pub struct FusedQkvProjection {
    backing: Backing,
    refusal: Option<NoFusion>,
}

impl std::fmt::Debug for FusedQkvProjection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedQkvProjection")
            .field("fused", &self.fusion_engaged())
            .field("packed_shape", &self.packed_shape())
            .field("refusal", &self.refusal)
            .finish()
    }
}

impl FusedQkvProjection {
    pub fn new(q: AdaptableLinear, k: AdaptableLinear, v: AdaptableLinear) -> Self {
        let mut me = Self {
            backing: Backing::Split(Box::new(SplitQkv { q, k, v })),
            refusal: None,
        };
        me.repack();
        me
    }

    pub fn repack(&mut self) {
        if let Backing::Packed { .. } = self.backing {
            self.refusal = None;
            return;
        }
        if !fused_qkv() {
            self.refusal = Some(NoFusion::Disabled);
            return;
        }
        let Backing::Split(parts) = &self.backing else {
            unreachable!("the packed arm returned above");
        };
        match try_pack(&parts.q, &parts.k, &parts.v) {
            Ok((linear, splits)) => {
                self.backing = Backing::Packed { linear, splits };
                self.refusal = None;
            }
            Err(why) => {
                self.refusal = Some(why);
            }
        }
    }

    pub fn unfuse(&mut self) -> Result<()> {
        if let Backing::Packed { linear, splits } = &self.backing {
            let (q, k, v) = split_parts(linear, *splits)?;
            self.backing = Backing::Split(Box::new(SplitQkv { q, k, v }));
            self.refusal = Some(NoFusion::Unfused);
        }
        Ok(())
    }

    pub fn fusion_engaged(&self) -> bool {
        matches!(self.backing, Backing::Packed { .. })
    }

    pub fn refusal(&self) -> Option<&NoFusion> {
        self.refusal.as_ref()
    }

    pub fn packed_shape(&self) -> Option<Vec<i32>> {
        match &self.backing {
            Backing::Packed { linear, .. } => Some(linear.base_shape()),
            Backing::Split(_) => None,
        }
    }

    pub fn packed_quant_spec(&self) -> Option<(i32, i32)> {
        match &self.backing {
            Backing::Packed { linear, .. } => linear
                .quantized_params()
                .map(|(_, _, _, _, group, bits)| (bits, group)),
            Backing::Split(_) => None,
        }
    }

    pub fn parts_mut(
        &mut self,
    ) -> Result<(
        &mut AdaptableLinear,
        &mut AdaptableLinear,
        &mut AdaptableLinear,
    )> {
        self.unfuse()?;
        match &mut self.backing {
            Backing::Split(p) => Ok((&mut p.q, &mut p.k, &mut p.v)),
            Backing::Packed { .. } => unreachable!("unfuse leaves the split backing"),
        }
    }

    pub fn part_mut(&mut self, part: QkvPart) -> Result<&mut AdaptableLinear> {
        self.unfuse()?;
        match &mut self.backing {
            Backing::Split(p) => Ok(match part {
                QkvPart::Q => &mut p.q,
                QkvPart::K => &mut p.k,
                QkvPart::V => &mut p.v,
            }),
            Backing::Packed { .. } => unreachable!("unfuse leaves the split backing"),
        }
    }

    pub fn part_facts(&self, part: QkvPart) -> LinearFacts {
        let idx = part.index();
        match &self.backing {
            Backing::Split(p) => LinearFacts::of(match part {
                QkvPart::Q => &p.q,
                QkvPart::K => &p.k,
                QkvPart::V => &p.v,
            }),
            Backing::Packed { linear, splits } => {
                let shape = linear.base_shape();
                let (rows, inp) = (shape[0], shape[1]);
                let bounds = [0, splits[0], splits[1], rows];
                let out = bounds[idx + 1] - bounds[idx];
                LinearFacts {
                    base_shape: vec![out, inp],
                    is_quantized: linear.is_quantized(),
                    source_packed: linear.fp8_base().is_some() || linear.convrot_base().is_some(),
                    has_live_adapters: false,
                    adapter_count: 0,
                    bias_shape: linear.bias().map(|_| vec![out]),
                }
            }
        }
    }

    pub fn quantize(&mut self, bits: i32, group_size: Option<i32>) -> Result<()> {
        {
            let (q, k, v) = self.parts_mut()?;
            q.quantize(bits, group_size)?;
            k.quantize(bits, group_size)?;
            v.quantize(bits, group_size)?;
        }
        self.repack();
        Ok(())
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        {
            let (q, k, v) = self.parts_mut()?;
            q.cast_weights(dtype)?;
            k.cast_weights(dtype)?;
            v.cast_weights(dtype)?;
        }
        self.repack();
        Ok(())
    }

    pub fn forward_packed(&self, x: &Array) -> Result<Array> {
        match &self.backing {
            Backing::Packed { linear, .. } => {
                record_fusion(true);
                linear.forward(x)
            }
            Backing::Split(p) => {
                record_fusion(false);
                let q = p.q.forward(x)?;
                let k = p.k.forward(x)?;
                let v = p.v.forward(x)?;
                let axis = (q.shape().len() - 1) as i32;
                Ok(concatenate_axis(&[&q, &k, &v], axis)?)
            }
        }
    }

    pub fn forward(&self, x: &Array) -> Result<(Array, Array, Array)> {
        match &self.backing {
            Backing::Packed { linear, splits } => {
                record_fusion(true);
                let out = linear.forward(x)?;
                let axis = (out.shape().len() - 1) as i32;
                let mut parts = split_sections(&out, &splits[..], axis)?;
                let v = parts.swap_remove(2);
                let k = parts.swap_remove(1);
                let q = parts.swap_remove(0);
                Ok((q, k, v))
            }
            Backing::Split(p) => {
                record_fusion(false);
                Ok((p.q.forward(x)?, p.k.forward(x)?, p.v.forward(x)?))
            }
        }
    }

    pub fn materialize_weights(&self) -> Result<()> {
        match &self.backing {
            Backing::Packed { linear, .. } => linear.materialize_weights(),
            Backing::Split(p) => {
                p.q.materialize_weights()?;
                p.k.materialize_weights()?;
                p.v.materialize_weights()
            }
        }
    }
}

fn record_fusion(applied: bool) {
    record_toggle_event(
        FUSED_ATTENTION_PRIMITIVES_TOGGLE,
        if applied {
            ToggleDisposition::Applied
        } else {
            ToggleDisposition::Fallback
        },
    );
}

fn try_pack(
    q: &AdaptableLinear,
    k: &AdaptableLinear,
    v: &AdaptableLinear,
) -> std::result::Result<(AdaptableLinear, [i32; 2]), NoFusion> {
    let parts = [q, k, v];
    if parts.iter().any(|l| l.has_live_adapters()) {
        return Err(NoFusion::AdaptersInstalled);
    }

    let shapes: Vec<Vec<i32>> = parts.iter().map(|l| l.base_shape()).collect();
    if shapes.iter().any(|s| s.len() != 2) {
        return Err(NoFusion::InputWidthMismatch);
    }
    let inp = shapes[0][1];
    if shapes.iter().any(|s| s[1] != inp) {
        return Err(NoFusion::InputWidthMismatch);
    }
    let splits = [shapes[0][0], shapes[0][0] + shapes[1][0]];

    let quantized = parts.iter().filter(|l| l.is_quantized()).count();
    if quantized != 0 && quantized != parts.len() {
        return Err(NoFusion::MixedBases);
    }

    if quantized == 0 {
        let mut weights = Vec::with_capacity(3);
        let mut biases = Vec::with_capacity(3);
        for l in parts {
            let (w, b) = l.dense_weight().ok_or(NoFusion::MixedBases)?;
            weights.push(w.clone());
            if let Some(b) = b {
                biases.push(b.clone());
            }
        }
        if !biases.is_empty() && biases.len() != parts.len() {
            return Err(NoFusion::BiasMismatch);
        }
        let weight = cat_rows(&weights).map_err(|_| NoFusion::InputWidthMismatch)?;
        let bias = if biases.is_empty() {
            None
        } else {
            Some(cat_rows(&biases).map_err(|_| NoFusion::BiasMismatch)?)
        };
        return Ok((AdaptableLinear::dense(weight, bias), splits));
    }

    let mut packed_w = Vec::with_capacity(3);
    let mut packed_s = Vec::with_capacity(3);
    let mut packed_b = Vec::with_capacity(3);
    let mut dense_bias = Vec::with_capacity(3);
    let mut spec: Option<(i32, i32)> = None;
    for (l, shape) in parts.iter().zip(&shapes) {
        let (w, s, b, bias, group, bits) = l.quantized_params().ok_or(NoFusion::MixedBases)?;
        match spec {
            None => spec = Some((bits, group)),
            Some((eb, eg)) if eb == bits && eg == group => {}
            Some((eb, eg)) => {
                return Err(NoFusion::QuantMismatch {
                    bits: (eb, bits),
                    group: (eg, group),
                })
            }
        }
        if shape[1] % group != 0 {
            return Err(NoFusion::InFeaturesNotGroupAligned {
                inp: shape[1],
                group,
            });
        }
        if shape[0] % group != 0 {
            return Err(NoFusion::OutFeaturesNotGroupAligned {
                out: shape[0],
                group,
            });
        }
        packed_w.push(w.clone());
        packed_s.push(s.clone());
        packed_b.push(b.clone());
        if let Some(bias) = bias {
            dense_bias.push(bias.clone());
        }
    }
    if !dense_bias.is_empty() && dense_bias.len() != parts.len() {
        return Err(NoFusion::BiasMismatch);
    }
    let (bits, group) = spec.expect("a non-empty quantized triple sets the spec");
    let bias = if dense_bias.is_empty() {
        None
    } else {
        Some(cat_rows(&dense_bias).map_err(|_| NoFusion::BiasMismatch)?)
    };
    Ok((
        AdaptableLinear::from_quantized_parts(
            cat_rows(&packed_w).map_err(|_| NoFusion::InputWidthMismatch)?,
            cat_rows(&packed_s).map_err(|_| NoFusion::InputWidthMismatch)?,
            cat_rows(&packed_b).map_err(|_| NoFusion::InputWidthMismatch)?,
            bias,
            group,
            bits,
        ),
        splits,
    ))
}

fn cat_rows(parts: &[Array]) -> Result<Array> {
    let refs: Vec<&Array> = parts.iter().collect();
    Ok(concatenate_axis(&refs, 0)?)
}

fn split_parts(
    linear: &AdaptableLinear,
    splits: [i32; 2],
) -> Result<(AdaptableLinear, AdaptableLinear, AdaptableLinear)> {
    let rows = |a: &Array| -> Result<Vec<Array>> { Ok(split_sections(a, &splits[..], 0)?) };
    if let Some((w, bias)) = linear.dense_weight() {
        let mut ws = rows(w)?;
        let mut bs = match bias {
            Some(b) => rows(b)?.into_iter().map(Some).collect(),
            None => vec![None, None, None],
        };
        let (w2, w1, w0) = (ws.swap_remove(2), ws.swap_remove(1), ws.swap_remove(0));
        let (b2, b1, b0) = (bs.swap_remove(2), bs.swap_remove(1), bs.swap_remove(0));
        return Ok((
            AdaptableLinear::dense(w0, b0),
            AdaptableLinear::dense(w1, b1),
            AdaptableLinear::dense(w2, b2),
        ));
    }
    let (w, s, b, bias, group, bits) = linear.quantized_params().ok_or_else(|| {
        Error::Msg("qkv::split_parts: base is neither dense nor quantized".into())
    })?;
    let mut ws = rows(w)?;
    let mut ss = rows(s)?;
    let mut bs = rows(b)?;
    let mut biases: Vec<Option<Array>> = match bias {
        Some(x) => rows(x)?.into_iter().map(Some).collect(),
        None => vec![None, None, None],
    };
    let mut take = |i: usize| {
        AdaptableLinear::from_quantized_parts(
            ws.swap_remove(i),
            ss.swap_remove(i),
            bs.swap_remove(i),
            biases.swap_remove(i),
            group,
            bits,
        )
    };
    let v = take(2);
    let k = take(1);
    let q = take(0);
    Ok((q, k, v))
}

/// One documented attention path not expressible through [`prepare`].
#[derive(Clone, Copy, Debug)]
pub struct Exemption {
    pub path: &'static str,
    pub deviation: &'static str,
}

/// Documented structural exemptions from the shared [`prepare`] prologue (SC-18319).
pub const EXEMPTIONS: &[Exemption] = &[
    Exemption {
        path: "mlx-gen-qwen-image/src/text_encoder/vision/attention.rs",
        deviation: "`[seq, embed]` with no batch axis and block-diagonal windowed SDPA driven by \
                    `cu_seqlens`; not BHSD, so it cannot reach `sdpa_budgeted_bhsd` at all. Its \
                    `rotate_half` rotation is explicitly documented as non-interchangeable with the \
                    MMDiT interleaved one. No adapter and no quantization seam. Its `qkv` is \
                    already fused.",
    },
    Exemption {
        path: "mlx-gen-flux2/src/text_encoder/.. (Pixtral vision tower)",
        deviation: "Same non-BHSD windowed shape as the Qwen tower, and no adapter seam (raw \
                    `Array` weights).",
    },
    Exemption {
        path: "mlx-gen-wan/src/transformer.rs",
        deviation: "QK-norm is full-dim on the FLAT `[B, S, H·D]` projection pre-reshape, combined \
                    with a 3-axis asymmetric `[22|21|21]` RoPE (`rope.rs`) and an f32-RoPE-over-bf16 \
                    cast dance. The placement knob covers the norm; the asymmetric per-axis table \
                    split is a Wan-specific table construction, not a rotation style.",
    },
    Exemption {
        path: "mlx-gen-wan/src/vace.rs",
        deviation: "A self-contained diffusers-layout duplicate of the Wan block that is \
                    dtype-generic over f32/bf16; it inherits Wan's exemption and adds a second \
                    weight layout.",
    },
    Exemption {
        path: "mlx-gen-krea/src/block.rs",
        deviation: "Four simultaneous deviations: a `+1`-centred `RmsScale` (not RMSNorm), a fifth \
                    `to_gate` projection with a sigmoid applied BETWEEN SDPA and `to_out`, optional \
                    RoPE, and the GQA repeat placed between RoPE and the transpose rather than \
                    after both.",
    },
    Exemption {
        path: "mlx-gen-flux/src/transformer.rs (FLUX.1 IP-Adapter / XLabs seam)",
        deviation: "The `double_block_ip` seam taps the RMS-normed, PRE-RoPE query and feeds a \
                    second SDPA from it. A primitive that fuses QK-norm and RoPE cannot serve this \
                    without exposing that intermediate as an output, which would defeat the fusion.",
    },
    Exemption {
        path: "mlx-gen-sdxl/src/unet/transformer.rs (and mlx-gen-kolors, which only loads it)",
        deviation: "No RoPE, no QK-norm, cross-attention K/V from a different sequence, and a \
                    second IP-branch SDPA sharing the query. It exercises none of the primitive's \
                    parameters, so routing it through would add a call with every knob off.",
    },
    Exemption {
        path: "mlx-gen-sana/src/transformer.rs",
        deviation: "`attn1` is ReLU **linear** attention — no softmax and no score tensor, so it is \
                    not SDPA at all; `attn2` hand-rolls matmul→mask→softmax→matmul for a chunked \
                    mask. No RoPE anywhere. This exempts the PROLOGUE only: `attn1`'s q/k/v are \
                    ordinary `AdaptableLinear`s reading one stream and DO go through \
                    `FusedQkvProjection` (SC-18319 P4). `attn2` is cross-attention and must not.",
    },
    Exemption {
        path: "mlx-gen-seedvr2/src/dit.rs",
        deviation: "Partial RoPE (the knob exists here) combined with window-partitioned attention, \
                    a cached window PERMUTATION applied to the packed QKV between the projection \
                    and the QK-norm, and text outputs summed across windows. The mid-region tap is \
                    the blocker: fusing projection→QK-norm would hide the raw packed QKV the \
                    permutation needs.",
    },
    Exemption {
        path: "mlx-gen-pulid/src/.. (EVA-CLIP tower)",
        deviation: "No QK-norm at all (a post-attention LayerNorm instead), RoPE on patch tokens \
                    only with the CLS token passed through, and an asymmetric q/v-only bias.",
    },
    Exemption {
        path: "mlx-gen-svd/src/..",
        deviation: "No QK-norm, no RoPE, no adapters, no quantization — the primitive degenerates \
                    to a no-op wrapper, so using it would be pure indirection.",
    },
];
