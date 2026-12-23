//! Native StarVector-1B tensor modules.
//!
//! The GPTBigCode decoder implements the step seam (story sc-24138): its multi-query K/V live in
//! the shared [`StepKvCache`] (one K/V head per layer) rather than inside the decoder, so the
//! forward is `&self` and a request's cache is the request's own.

use candle_core::{DType, Device, Tensor};
use candle_nn::ops::softmax_last_dim;

use crate::decode::step::{LogitsScope, StepModel, StepOutput, StepRequest};
use crate::error::{Error, Result};
use crate::primitives::kv_cache::{KvCache, KvCacheKind};
use crate::primitives::nn::{conv2d, gelu, layer_norm};
use crate::primitives::step_kv_cache::{KvLayout, LayerKvShape, StepKvCache};
use crate::primitives::Weights;

const CLIP_WIDTH: usize = 1024;
const CLIP_LAYERS: usize = 23;
const CLIP_HEADS: usize = 16;
const CLIP_PATCH: usize = 14;
pub const STARVECTOR_IMAGE_TOKENS: usize = 257;
pub const STARVECTOR_HIDDEN: usize = 2048;

fn tensor(w: &Weights, prefix: &str, leaf: &str) -> Result<Tensor> {
    Ok(w.require(&format!("{prefix}.{leaf}"))?.clone())
}

// OpenAI CLIP uses QuickGELU; GPTBigCode below retains its distinct GELU activation.
fn clip_quick_gelu(value: &Tensor) -> Result<Tensor> {
    Ok((value * candle_nn::ops::sigmoid(&(value * 1.702)?)?)?)
}

struct ClipBlock {
    ln1w: Tensor,
    ln1b: Tensor,
    qkvw: crate::primitives::Projection,
    outw: crate::primitives::Projection,
    ln2w: Tensor,
    ln2b: Tensor,
    fcw: crate::primitives::Projection,
    projw: crate::primitives::Projection,
}

impl ClipBlock {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        let qkv = if w.contains(&format!("{p}.attn.in_proj.weight")) {
            "attn.in_proj.weight"
        } else {
            "attn.in_proj_weight"
        };
        let qkv_bias = if w.contains(&format!("{p}.attn.in_proj.bias")) {
            "attn.in_proj.bias"
        } else {
            "attn.in_proj_bias"
        };
        Ok(Self {
            ln1w: tensor(w, p, "ln_1.weight")?,
            ln1b: tensor(w, p, "ln_1.bias")?,
            qkvw: decoder_projection(w, p, qkv, Some(tensor(w, p, qkv_bias)?))?,
            outw: decoder_projection(
                w,
                p,
                "attn.out_proj.weight",
                Some(tensor(w, p, "attn.out_proj.bias")?),
            )?,
            ln2w: tensor(w, p, "ln_2.weight")?,
            ln2b: tensor(w, p, "ln_2.bias")?,
            fcw: decoder_projection(
                w,
                p,
                "mlp.c_fc.weight",
                Some(tensor(w, p, "mlp.c_fc.bias")?),
            )?,
            projw: decoder_projection(
                w,
                p,
                "mlp.c_proj.weight",
                Some(tensor(w, p, "mlp.c_proj.bias")?),
            )?,
        })
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let h = __model_proof_output!(layer_norm(input, &self.ln1w, &self.ln1b, 1e-5))?;
        let qkv = __model_proof_output!(self.qkvw.forward(&h))?;
        let (batch, seq, _) = qkv.dims3()?;
        let head = CLIP_WIDTH / CLIP_HEADS;
        let split = |start| -> Result<Tensor> {
            Ok(qkv
                .narrow(2, start, CLIP_WIDTH)?
                .reshape((batch, seq, CLIP_HEADS, head))?
                .transpose(1, 2)?)
        };
        let dtype = input.dtype();
        let q = split(0)?.to_dtype(DType::F32)?;
        let k = split(CLIP_WIDTH)?.to_dtype(DType::F32)?;
        let v = split(CLIP_WIDTH * 2)?.to_dtype(DType::F32)?;
        let budget = crate::models::qwen35::qwen4::SmallPieces::attn_scores_cap(
            candle_layers::attention::ATTN_SCORES_BUDGET,
        );
        let attn = candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
            &q,
            &k,
            &v,
            (head as f64).powf(-0.5),
            None,
            softmax_last_dim,
            budget,
        )?
        .to_dtype(dtype)?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((batch, seq, CLIP_WIDTH))?;
        let residual = (input + __model_proof_output!(self.outw.forward(&attn))?)?;
        let mlp = clip_quick_gelu(&__model_proof_output!(self.fcw.forward(
            &__model_proof_output!(layer_norm(&residual, &self.ln2w, &self.ln2b, 1e-5))?
        ))?)?;
        Ok((&residual + __model_proof_output!(self.projw.forward(&mlp))?)?)
    }
}

/// OpenAI CLIP ViT-L/14 with the exact packed-QKV naming used by the checkpoint.
pub struct StarVectorClip {
    conv: Tensor,
    class: Tensor,
    positions: Tensor,
    ln_pre_w: Tensor,
    ln_pre_b: Tensor,
    blocks: Vec<ClipBlock>,
    ln_out_w: Tensor,
    ln_out_b: Tensor,
}

fn align_clip_pixels(pixels: &Tensor, convolution: &Tensor) -> Result<Tensor> {
    Ok(pixels.to_dtype(convolution.dtype())?)
}

impl StarVectorClip {
    pub fn from_weights(w: &Weights) -> Result<Self> {
        let p = "model.image_encoder.visual_encoder";
        Ok(Self {
            conv: tensor(w, p, "conv1.weight")?,
            class: tensor(w, p, "class_embedding")?,
            positions: tensor(w, p, "positional_embedding")?,
            ln_pre_w: tensor(w, p, "ln_pre.weight")?,
            ln_pre_b: tensor(w, p, "ln_pre.bias")?,
            blocks: (0..CLIP_LAYERS)
                .map(|i| ClipBlock::load(w, &format!("{p}.transformer.resblocks.{i}")))
                .collect::<Result<Vec<_>>>()?,
            ln_out_w: tensor(w, "model.image_encoder.ln_vision", "weight")?,
            ln_out_b: tensor(w, "model.image_encoder.ln_vision", "bias")?,
        })
    }

    pub fn forward(&self, pixels: &Tensor) -> Result<Tensor> {
        let pixels = align_clip_pixels(pixels, &self.conv)?;
        let patches = conv2d(&pixels, &self.conv, None, CLIP_PATCH, 0)?;
        let (batch, _, height, width) = patches.dims4()?;
        if (height, width) != (16, 16) {
            return Err(Error::Msg(format!(
                "starvector CLIP expected 16x16 patch grid, got {height}x{width}"
            )));
        }
        let patches = patches.flatten_from(2)?.transpose(1, 2)?;
        let class = self
            .class
            .reshape((1, 1, CLIP_WIDTH))?
            .broadcast_as((batch, 1, CLIP_WIDTH))?;
        let mut h = Tensor::cat(&[&class, &patches], 1)?.broadcast_add(
            &self
                .positions
                .reshape((1, STARVECTOR_IMAGE_TOKENS, CLIP_WIDTH))?,
        )?;
        h = __model_proof_output!(layer_norm(&h, &self.ln_pre_w, &self.ln_pre_b, 1e-5))?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        __model_proof_output!(layer_norm(&h, &self.ln_out_w, &self.ln_out_b, 1e-5))
    }

    /// Whether a StarVector-1B tensor belongs to the CLIP image encoder (`model.image_encoder.*`).
    pub(crate) fn is_vision_tensor(name: &str) -> bool {
        name.starts_with("model.image_encoder.")
    }

    /// Required header keys for on-demand CLIP validation before reading weights.
    pub(crate) fn required_keys() -> Vec<String> {
        let p = "model.image_encoder.visual_encoder";
        let mut keys = vec![
            format!("{p}.conv1.weight"),
            format!("{p}.class_embedding"),
            format!("{p}.positional_embedding"),
            format!("{p}.ln_pre.weight"),
            format!("{p}.ln_pre.bias"),
            "model.image_encoder.ln_vision.weight".to_owned(),
            "model.image_encoder.ln_vision.bias".to_owned(),
        ];
        for i in 0..CLIP_LAYERS {
            let b = format!("{p}.transformer.resblocks.{i}");
            keys.extend([
                format!("{b}.ln_1.weight"),
                format!("{b}.ln_1.bias"),
                format!("{b}.attn.out_proj.weight"),
                format!("{b}.attn.out_proj.bias"),
                format!("{b}.ln_2.weight"),
                format!("{b}.ln_2.bias"),
                format!("{b}.mlp.c_fc.weight"),
                format!("{b}.mlp.c_fc.bias"),
                format!("{b}.mlp.c_proj.weight"),
                format!("{b}.mlp.c_proj.bias"),
            ]);
        }
        keys
    }
}

/// On-demand staged wrapper for [`StarVectorClip`] (`SW-7429` / `OPT-2`).
pub(crate) struct StagedStarVectorClip {
    source: Option<(std::path::PathBuf, Device)>,
    loaded: std::sync::Mutex<Option<std::sync::Arc<StarVectorClip>>>,
}

impl StagedStarVectorClip {
    pub(crate) fn resident(clip: StarVectorClip) -> Self {
        Self {
            source: None,
            loaded: std::sync::Mutex::new(Some(std::sync::Arc::new(clip))),
        }
    }

    pub(crate) fn on_demand(dir: &std::path::Path, device: &Device) -> Result<Self> {
        let tensors =
            crate::provider::snapshot_tensor_headers(dir).map_err(|e| Error::Msg(e.to_string()))?;
        let mut missing = StarVectorClip::required_keys();
        missing.retain(|key| !tensors.contains_key(key));
        let p = "model.image_encoder.visual_encoder";
        for i in 0..CLIP_LAYERS {
            let b = format!("{p}.transformer.resblocks.{i}");
            if !tensors.contains_key(&format!("{b}.attn.in_proj.weight"))
                && !tensors.contains_key(&format!("{b}.attn.in_proj_weight"))
            {
                missing.push(format!("{b}.attn.in_proj.weight"));
            }
            if !tensors.contains_key(&format!("{b}.attn.in_proj.bias"))
                && !tensors.contains_key(&format!("{b}.attn.in_proj_bias"))
            {
                missing.push(format!("{b}.attn.in_proj.bias"));
            }
        }
        if !missing.is_empty() {
            return Err(Error::Msg(format!(
                "starvector CLIP vision encoder is incomplete; missing {}",
                missing.join(", ")
            )));
        }
        Ok(Self {
            source: Some((dir.to_path_buf(), device.clone())),
            loaded: std::sync::Mutex::new(None),
        })
    }

    pub(crate) fn is_loaded(&self) -> bool {
        self.slot().is_some()
    }

    pub(crate) fn get(&self) -> Result<std::sync::Arc<StarVectorClip>> {
        let mut slot = self.slot();
        if let Some(clip) = &*slot {
            return Ok(clip.clone());
        }
        let (dir, device) = self.source.as_ref().ok_or_else(|| {
            Error::Msg("starvector CLIP: no backing snapshot to load from".into())
        })?;
        let weights =
            Weights::from_dir_without(dir, device, |name| !StarVectorClip::is_vision_tensor(name))?;
        let clip = std::sync::Arc::new(StarVectorClip::from_weights(&weights)?);
        *slot = Some(clip.clone());
        Ok(clip)
    }

    pub(crate) fn release(&self) {
        if self.source.is_some() {
            *self.slot() = None;
        }
    }

    pub(crate) fn release_guard<'a>(
        &'a self,
        device: &'a Device,
    ) -> StarVectorClipReleaseGuard<'a> {
        StarVectorClipReleaseGuard {
            vision: self,
            device,
            disarmed: false,
        }
    }

    fn slot(&self) -> std::sync::MutexGuard<'_, Option<std::sync::Arc<StarVectorClip>>> {
        self.loaded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// RAII guard that synchronizes `device` and releases a staged [`StagedStarVectorClip`] on both
/// success ([`Self::finish`]) and error/unwind (`Drop`).
pub(crate) struct StarVectorClipReleaseGuard<'a> {
    vision: &'a StagedStarVectorClip,
    device: &'a Device,
    disarmed: bool,
}

impl StarVectorClipReleaseGuard<'_> {
    pub(crate) fn finish(mut self) -> Result<()> {
        let sync = crate::provider::sync_device(self.device);
        self.vision.release();
        self.disarmed = true;
        sync.map_err(Into::into)
    }
}

impl Drop for StarVectorClipReleaseGuard<'_> {
    fn drop(&mut self) {
        if !self.disarmed {
            let _ = crate::provider::sync_device(self.device);
            self.vision.release();
        }
    }
}

/// Checkpoint adapter (`Linear → Swish → Linear → eval BatchNorm1d`).
pub struct StarVectorAdapter {
    fcw: crate::primitives::Projection,
    projw: crate::primitives::Projection,
    normw: Tensor,
    normb: Tensor,
    mean: Tensor,
    var: Tensor,
}
impl StarVectorAdapter {
    pub fn from_weights(w: &Weights) -> Result<Self> {
        let p = "model.image_projection";
        Ok(Self {
            fcw: decoder_projection(w, p, "c_fc.weight", Some(tensor(w, p, "c_fc.bias")?))?,
            projw: decoder_projection(w, p, "c_proj.weight", Some(tensor(w, p, "c_proj.bias")?))?,
            normw: tensor(w, p, "norm.weight")?,
            normb: tensor(w, p, "norm.bias")?,
            mean: tensor(w, p, "norm.running_mean")?,
            var: tensor(w, p, "norm.running_var")?,
        })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = __model_proof_output!(self.fcw.forward(x))?;
        let h = (&h * candle_nn::ops::sigmoid(&h)?)?;
        let h = __model_proof_output!(self.projw.forward(&h))?;
        let (_, tokens, hidden) = h.dims3()?;
        if tokens != STARVECTOR_IMAGE_TOKENS || hidden != STARVECTOR_HIDDEN {
            return Err(Error::Msg("starvector adapter shape mismatch".into()));
        }
        let inv_std = self.var.affine(1.0, 1e-5)?.sqrt()?.recip()?;
        let scale = self
            .normw
            .broadcast_mul(&inv_std)?
            .reshape((1, tokens, 1))?;
        let offset = self
            .normb
            .broadcast_sub(
                &self
                    .mean
                    .broadcast_mul(&self.normw.broadcast_mul(&inv_std)?)?,
            )?
            .reshape((1, tokens, 1))?;
        h.broadcast_mul(&scale)?
            .broadcast_add(&offset)
            .map_err(Into::into)
    }
}

enum StarVectorStack {
    Resident(Vec<BigCodeBlock>),
    Sequential(Box<StarVectorSequentialStack>),
}

struct StarVectorSequentialStack {
    shard_plan: crate::residency::ShardPlan,
    prefix: String,
    num_layers: usize,
    device: Device,
    window_size: std::sync::atomic::AtomicUsize,
    observation: std::sync::Arc<crate::residency::StreamObservation>,
}

impl StarVectorStack {
    fn len(&self) -> usize {
        match self {
            Self::Resident(layers) => layers.len(),
            Self::Sequential(s) => s.num_layers,
        }
    }

    fn is_sequential(&self) -> bool {
        matches!(self, Self::Sequential(_))
    }

    fn observation(&self) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        match self {
            Self::Resident(_) => None,
            Self::Sequential(s) => Some(&s.observation),
        }
    }
}

/// GPTBigCode decoder for the checkpoint's `inputs_embeds` StarVector prefill.
///
/// Stateless: the per-layer multi-query K/V are the caller's [`KvCache`] — a [`StepKvCache`]
/// through the step seam ([`StepModel`]) — so concurrent requests never share decoder state.
pub struct StarVectorDecoder {
    wte: Tensor,
    wpe: Tensor,
    stack: StarVectorStack,
    lnw: Tensor,
    lnb: Tensor,
    head: crate::primitives::Projection,
    geometry: StarVectorDecoderGeometry,
    /// Which KV cache [`StepModel::new_cache_for`] builds (static by default).
    step_kv_cache: KvCacheKind,
}

/// The GPTBigCode decoder's geometry. The shipped provider only ever loads
/// [`StarVectorDecoderGeometry::STARVECTOR_1B`]; the knob exists so the tiny-config parity tests
/// (sc-24138) can build the identical decoder at a CPU-sized width without a second code path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StarVectorDecoderGeometry {
    /// Residual width (`n_embd`).
    pub hidden: usize,
    /// Query heads; the single shared (multi-query) K/V head has the same `head_dim`.
    pub heads: usize,
    /// Per-head width.
    pub head_dim: usize,
    /// Decoder blocks.
    pub layers: usize,
    /// Learned absolute positions (`n_positions`) — the context bound.
    pub max_positions: usize,
}

impl StarVectorDecoderGeometry {
    /// The published StarVector-1B (StarCoderBase-1B) decoder.
    pub const STARVECTOR_1B: Self = Self {
        hidden: STARVECTOR_HIDDEN,
        heads: 16,
        head_dim: 128,
        layers: 24,
        max_positions: 8192,
    };
}
struct BigCodeBlock {
    ln1w: Tensor,
    ln1b: Tensor,
    qkvw: crate::primitives::Projection,
    outw: crate::primitives::Projection,
    ln2w: Tensor,
    ln2b: Tensor,
    fcw: crate::primitives::Projection,
    projw: crate::primitives::Projection,
}
impl BigCodeBlock {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        Ok(Self {
            ln1w: tensor(w, p, "ln_1.weight")?,
            ln1b: tensor(w, p, "ln_1.bias")?,
            qkvw: decoder_projection(
                w,
                p,
                "attn.c_attn.weight",
                Some(tensor(w, p, "attn.c_attn.bias")?),
            )?,
            outw: decoder_projection(
                w,
                p,
                "attn.c_proj.weight",
                Some(tensor(w, p, "attn.c_proj.bias")?),
            )?,
            ln2w: tensor(w, p, "ln_2.weight")?,
            ln2b: tensor(w, p, "ln_2.bias")?,
            fcw: decoder_projection(
                w,
                p,
                "mlp.c_fc.weight",
                Some(tensor(w, p, "mlp.c_fc.bias")?),
            )?,
            projw: decoder_projection(
                w,
                p,
                "mlp.c_proj.weight",
                Some(tensor(w, p, "mlp.c_proj.bias")?),
            )?,
        })
    }
    /// One block over `input` `[b, s, hidden]` at position `past`, appending this step's shared
    /// K/V (`[b, 1, s, head_dim]` each) to `cache` layer `layer`.
    fn forward(
        &self,
        input: &Tensor,
        past: usize,
        geometry: StarVectorDecoderGeometry,
        cache: &mut dyn KvCache,
        layer: usize,
    ) -> Result<Tensor> {
        let h = __model_proof_output!(layer_norm(input, &self.ln1w, &self.ln1b, 1e-5))?;
        let qkv = __model_proof_output!(self.qkvw.forward(&h))?;
        let (b, s, _) = qkv.dims3()?;
        let q = qkv.narrow(2, 0, geometry.hidden)?.reshape((
            b,
            s,
            geometry.heads,
            geometry.head_dim,
        ))?;
        let head = geometry.head_dim;
        let k = qkv.narrow(2, geometry.hidden, head)?.contiguous()?;
        let v = qkv.narrow(2, geometry.hidden + head, head)?.contiguous()?;
        let (keys, values) = cache.update(layer, &k.unsqueeze(1)?, &v.unsqueeze(1)?)?;
        let attn = multi_query_attention_split(&q, &keys.squeeze(1)?, &values.squeeze(1)?, past)?;
        let residual = (input + __model_proof_output!(self.outw.forward(&attn))?)?;
        let mlp = gelu(&__model_proof_output!(self.fcw.forward(
            &__model_proof_output!(layer_norm(&residual, &self.ln2w, &self.ln2b, 1e-5))?
        ))?)?;
        Ok((&residual + __model_proof_output!(self.projw.forward(&mlp))?)?)
    }
}

/// The pre-migration packed-cache form (`kv` `[b, total, 2·head]`, K then V), kept for the
/// shape-contract tests: split and attend.
#[cfg(test)]
fn multi_query_attention(q: &Tensor, kv: &Tensor, past: usize) -> Result<Tensor> {
    let (b, s, _heads, head) = q.dims4()?;
    let (kv_batch, total, kv_width) = kv.dims3()?;
    if kv_batch != b || total != past + s || kv_width != head * 2 {
        return Err(Error::Msg(format!(
            "starvector MQA shape mismatch: query={:?}, kv={:?}, past={past}",
            q.dims(),
            kv.dims()
        )));
    }
    multi_query_attention_split(q, &kv.narrow(2, 0, head)?, &kv.narrow(2, head, head)?, past)
}

/// GPTBigCode multi-query attention of `q` `[b, s, heads, head]` over the shared `keys` / `values`
/// `[b, total, head]` (`total = past + s`), bottom-right causal.
fn multi_query_attention_split(
    q: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    past: usize,
) -> Result<Tensor> {
    let (b, s, heads, head) = q.dims4()?;
    let (kv_batch, total, kv_width) = keys.dims3()?;
    if kv_batch != b || total != past + s || kv_width != head || values.dims() != keys.dims() {
        return Err(Error::Msg(format!(
            "starvector MQA shape mismatch: query={:?}, keys={:?}, values={:?}, past={past}",
            q.dims(),
            keys.dims(),
            values.dims()
        )));
    }

    // GPTBigCode's multi-query attention shares one K/V head across all query heads. Route through
    // the shared zero-copy folded GQA causal kernel so the shared K/V tensors are consumed once
    // without materializing sixteen copies. Restore `[batch, tokens, hidden]` after attention.
    let q_bhsd = q.transpose(1, 2)?;
    let k_bhsd = keys.unsqueeze(1)?;
    let v_bhsd = values.unsqueeze(1)?;
    let out = crate::primitives::attention::sdpa_gqa_causal(
        &q_bhsd,
        &k_bhsd,
        &v_bhsd,
        (head as f64).powf(-0.5) as f32,
    )?;
    Ok(out
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, s, heads * head))?)
}

/// The published StarVector GPTBigCode tensors are already `[out, in]`, exactly as Candle's
/// shared `linear` leaf expects. Keeping this boundary explicit prevents accidentally applying
/// the older Transformers `Conv1D` `[in, out]` convention to these safetensors.
fn decoder_projection(
    w: &Weights,
    prefix: &str,
    suffix: &str,
    bias: Option<Tensor>,
) -> Result<crate::primitives::Projection> {
    let key = format!("{prefix}.{suffix}");
    w.linear(&key, w.linear_dtype(&key)?, bias)
}

fn tied_token_embedding(
    w: &Weights,
    prefix: &str,
) -> Result<(Tensor, crate::primitives::Projection)> {
    let wte = tensor(w, prefix, "wte.weight")?;
    // GPTBigCode ties the output projection to the token embedding. The published
    // StarVector-1B snapshot therefore intentionally has no separate `lm_head.weight`.
    let head = match w.native_projection(
        &format!("{prefix}.wte.weight"),
        wte.dtype(),
        wte.device(),
        None,
    )? {
        Some(op) => op,
        None => crate::primitives::Projection::load(wte.clone(), None)?,
    };
    Ok((wte, head))
}

impl StarVectorDecoder {
    pub fn from_weights(w: &Weights) -> Result<Self> {
        Self::from_weights_with_geometry(w, StarVectorDecoderGeometry::STARVECTOR_1B)
    }

    /// Build a sequentially streamed StarVector-1B GPTBigCode decoder (`SW-7428` / `OPT-1`).
    pub fn from_source_sequential(
        trunk: &Weights,
        source: crate::residency::StreamedWeightsSource,
        geometry: StarVectorDecoderGeometry,
        window_size: usize,
    ) -> Result<Self> {
        Self::from_weights_inner(trunk, geometry, Some((source, window_size.max(1))))
    }

    /// [`from_weights`](Self::from_weights) at an explicit geometry (the tiny-config parity
    /// fixtures; the provider always loads [`StarVectorDecoderGeometry::STARVECTOR_1B`]).
    pub fn from_weights_with_geometry(
        w: &Weights,
        geometry: StarVectorDecoderGeometry,
    ) -> Result<Self> {
        Self::from_weights_inner(w, geometry, None)
    }

    fn from_weights_inner(
        w: &Weights,
        geometry: StarVectorDecoderGeometry,
        stream: Option<(crate::residency::StreamedWeightsSource, usize)>,
    ) -> Result<Self> {
        let p = "model.svg_transformer.transformer.transformer";
        let (wte, head) = tied_token_embedding(w, p)?;
        let stack = match stream {
            Some((source, window_size)) => {
                let shard_plan = source.resolve_shard_plan()?;
                StarVectorStack::Sequential(Box::new(StarVectorSequentialStack {
                    shard_plan,
                    prefix: p.to_string(),
                    num_layers: geometry.layers,
                    device: w.device().clone(),
                    window_size: std::sync::atomic::AtomicUsize::new(window_size.max(1)),
                    observation: std::sync::Arc::new(crate::residency::StreamObservation::default()),
                }))
            }
            None => StarVectorStack::Resident(
                (0..geometry.layers)
                    .map(|i| BigCodeBlock::load(w, &format!("{p}.h.{i}")))
                    .collect::<Result<Vec<_>>>()?,
            ),
        };
        Ok(Self {
            wte,
            wpe: tensor(w, p, "wpe.weight")?,
            stack,
            lnw: tensor(w, p, "ln_f.weight")?,
            lnb: tensor(w, p, "ln_f.bias")?,
            head,
            geometry,
            step_kv_cache: KvCacheKind::Static,
        })
    }

    /// Observation handle when loaded in sequential layer-streaming mode (`SW-7428` / `OPT-1`).
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        self.stack.observation()
    }

    pub fn embeddings(&self, ids: &Tensor) -> Result<Tensor> {
        __model_proof_output!(crate::primitives::nn::embed(&self.wte, ids))
    }
    /// The decoder's geometry.
    pub fn geometry(&self) -> StarVectorDecoderGeometry {
        self.geometry
    }
    /// Last-position logits `[b, vocab]` over `input` `[b, s, hidden]`, appended to `cache` at its
    /// current length.
    pub fn forward_embeds(&self, input: &Tensor, cache: &mut dyn KvCache) -> Result<Tensor> {
        let s = input.dim(1)?;
        if let Some(chunk) = crate::models::qwen35::qwen4::small_prefill_chunk() {
            if s > chunk {
                let mut last_out = None;
                for start in (0..s).step_by(chunk) {
                    if start > 0 {
                        crate::decode::cancel::check_canceled()?;
                    }
                    let len = (s - start).min(chunk);
                    let piece = input.narrow(1, start, len)?;
                    last_out = Some(self.normed_states(&piece, cache)?);
                }
                let out = last_out.ok_or_else(|| Error::Msg("starvector: empty embeds".into()))?;
                let last_len = out.dim(1)?;
                return self
                    .head
                    .forward(&out.narrow(1, last_len - 1, 1)?.squeeze(1)?);
            }
        }
        let out = self.normed_states(input, cache)?;
        self.head.forward(&out.narrow(1, s - 1, 1)?.squeeze(1)?)
    }
    /// The block stack over `input` at `cache`'s length, final-LayerNormed: `[b, s, hidden]`.
    fn normed_states(&self, input: &Tensor, cache: &mut dyn KvCache) -> Result<Tensor> {
        let (b, s, h) = input.dims3()?;
        let past = usize::try_from(cache.offset()).unwrap_or(0);
        let geometry = self.geometry;
        if h != geometry.hidden || past + s > geometry.max_positions {
            return Err(Error::Msg("starvector decoder context limit".into()));
        }
        let pos = self
            .wpe
            .narrow(0, past, s)?
            .reshape((1, s, h))?
            .broadcast_as((b, s, h))?;
        let mut out = input.broadcast_add(&pos)?;
        match &self.stack {
            StarVectorStack::Resident(layers) => {
                for (index, layer) in layers.iter().enumerate() {
                    out = layer.forward(&out, past, geometry, cache, index)?;
                }
            }
            StarVectorStack::Sequential(stream) => {
                let window = stream
                    .window_size
                    .load(std::sync::atomic::Ordering::Relaxed);
                let sync = crate::residency::PassSyncGuard::new(&stream.device);
                for index in 0..stream.num_layers {
                    let flush_window = (index + 1) % window == 0 || index + 1 == stream.num_layers;
                    let layer_prefix = format!("{}.h.{index}", stream.prefix);
                    crate::residency::run_streamed_layer(
                        &stream.shard_plan,
                        &stream.device,
                        index,
                        &stream.observation,
                        &sync,
                        flush_window,
                        |view| BigCodeBlock::load(view, &layer_prefix),
                        |layer| {
                            out = layer.forward(&out, past, geometry, cache, index)?;
                            Ok(())
                        },
                    )?;
                }
                stream.observation.record_pass(stream.num_layers);
                sync.finish()?;
            }
        }
        layer_norm(&out, &self.lnw, &self.lnb, 1e-5)
    }
    /// One shared K/V head per layer at `head_dim`, in the stored weights' dtype, on their device.
    pub fn kv_layout(&self) -> KvLayout {
        let shape = LayerKvShape {
            retention: None,
            kv_heads: 1,
            key_dim: self.geometry.head_dim,
            value_dim: self.geometry.head_dim,
            device: self.device().clone(),
        };
        KvLayout {
            layers: vec![Some(shape); self.stack.len()],
            dtype: self.wte.dtype(),
        }
    }
    /// Bytes [`new_static_cache`](Self::new_static_cache) preallocates for `capacity` positions.
    pub fn static_kv_bytes(&self, capacity: usize) -> usize {
        self.kv_layout().static_bytes(capacity)
    }
    /// A step-seam cache preallocated for `capacity` positions; past the learned positions
    /// (`max_positions`) is [`Error::KvCapacityExceeded`], before anything is allocated.
    pub fn new_static_cache(&self, capacity: usize) -> Result<StepKvCache> {
        if capacity > self.geometry.max_positions {
            return Err(Error::KvCapacityExceeded {
                requested: capacity,
                capacity: self.geometry.max_positions,
            });
        }
        StepKvCache::preallocated(&self.kv_layout(), capacity)
    }
    /// A step-seam cache on the growing backing.
    pub fn new_step_cache(&self) -> StepKvCache {
        StepKvCache::growing(&self.kv_layout())
    }
    /// Select which KV cache [`StepModel::new_cache_for`] builds.
    pub fn set_step_kv_cache(&mut self, kind: KvCacheKind) {
        self.step_kv_cache = kind;
    }
}

impl StepModel for StarVectorDecoder {
    type Cache = StepKvCache;

    fn new_cache(&self) -> StepKvCache {
        self.new_step_cache()
    }

    fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<StepKvCache> {
        match self.step_kv_cache {
            KvCacheKind::Static => self.new_static_cache(capacity.saturating_add(overshoot)),
            KvCacheKind::Growing => Ok(self.new_step_cache()),
        }
    }

    // `attn_formulation` keeps the default `Gqa`: the multi-query fold above attends the one
    // shared K/V head un-expanded on every backing.

    /// Not replayable as a CUDA graph (story sc-24134): the learned position rows are narrowed
    /// out of `wpe` at the cache's Rust-side length and the KV lands at that host offset, so a
    /// graph would replay at the captured position (`positions_host_scalar`).
    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        if self.stack.is_sequential() {
            return Err("sequential_layer_residency");
        }
        Err("positions_host_scalar")
    }

    fn device(&self) -> &Device {
        self.wte.device()
    }

    fn vocab_size(&self) -> usize {
        self.wte.dim(0).unwrap_or(0)
    }

    fn forward_step(
        &self,
        cache: &mut StepKvCache,
        request: StepRequest<'_>,
    ) -> Result<StepOutput> {
        if request.is_empty()? {
            return Err(Error::Msg(
                "StarVectorDecoder::forward_step: empty token slice".into(),
            ));
        }
        let embeds = self.embeddings(&request.tokens.ids(self.wte.device())?)?;
        debug_assert_eq!(
            cache.rope_delta(),
            0,
            "learned positions carry no RoPE delta"
        );
        let out = self.normed_states(&embeds, cache)?;
        let logits = match request.scope {
            LogitsScope::Last => {
                let s = out.dim(1)?;
                self.head.forward(&out.narrow(1, s - 1, 1)?.squeeze(1)?)?
            }
            // Row-wise through the same 2-D product the last-position path runs, so a one-token
            // verify step is bit-identical to a plain decode step.
            LogitsScope::All => {
                let (b, s, h) = out.dims3()?;
                let vocab = self.head.dims().0;
                self.head
                    .forward(&out.reshape((b * s, h))?)?
                    .reshape((b, s, vocab))?
            }
        };
        Ok(StepOutput {
            logits,
            hidden: request.want_hidden.then_some(out),
        })
    }
}

/// Loaded native tensor stack. The decoder is stateless (each request's K/V live in its own
/// [`StepKvCache`]); the provider still serializes generations behind a mutex, which bounds the
/// device memory it holds to one request's activations and cache.
pub struct StarVectorModel {
    vision: StagedStarVectorClip,
    pub adapter: StarVectorAdapter,
    pub decoder: StarVectorDecoder,
    offload_policy: core_llm::OffloadPolicy,
}
impl StarVectorModel {
    pub fn from_weights(weights: &Weights) -> Result<Self> {
        Ok(Self {
            vision: StagedStarVectorClip::resident(StarVectorClip::from_weights(weights)?),
            adapter: StarVectorAdapter::from_weights(weights)?,
            decoder: StarVectorDecoder::from_weights(weights)?,
            offload_policy: core_llm::OffloadPolicy::Resident,
        })
    }

    pub(crate) fn from_staged_with_decoder(
        vision: StagedStarVectorClip,
        weights: &Weights,
        decoder: StarVectorDecoder,
        offload_policy: core_llm::OffloadPolicy,
    ) -> Result<Self> {
        Ok(Self {
            vision,
            adapter: StarVectorAdapter::from_weights(weights)?,
            decoder,
            offload_policy,
        })
    }

    pub fn vision_encoder_loaded(&self) -> bool {
        self.vision.is_loaded()
    }

    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        self.decoder.stream_observation()
    }

    pub fn image_embeddings(&self, pixels: &Tensor) -> Result<Tensor> {
        let _small = self
            .offload_policy
            .is_sequential()
            .then(crate::models::qwen35::qwen4::SmallPieces::begin);
        let release_guard = self
            .offload_policy
            .is_sequential()
            .then(|| self.vision.release_guard(pixels.device()));
        let features = self.vision.get()?.forward(pixels)?;
        let projected = self.adapter.forward(&features)?;
        if let Some(guard) = release_guard {
            guard.finish()?;
        }
        Ok(projected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use std::collections::HashMap;

    #[test]
    fn clip_quick_gelu_matches_upstream_numeric_fixture() {
        let values = [-2.0f32, -1.0, 0.0, 1.0, 2.0];
        let input = Tensor::from_slice(&values, (1, 5), &Device::Cpu).unwrap();
        let actual = clip_quick_gelu(&input)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // Frozen scalar outputs from x * sigmoid(1.702 * x), including both tails.
        let expected = [
            -0.06434137685579186f64,
            -0.1542042340671787,
            0.0,
            0.8457957659328212,
            1.9356586231442083,
        ];
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((*actual as f64 - expected).abs() < 2e-7);
        }
        assert!(
            (gelu(&input)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()[4]
                - actual[4])
                .abs()
                > 0.01
        );
    }

    #[test]
    fn clip_aligns_f32_preprocessing_with_f16_checkpoint_weights() {
        let device = Device::Cpu;
        let pixels = Tensor::zeros((1,), DType::F32, &device).unwrap();
        let conv = Tensor::zeros((1,), DType::F16, &device).unwrap();

        let aligned = align_clip_pixels(&pixels, &conv).unwrap();

        assert_eq!(aligned.dtype(), DType::F16);
    }

    #[test]
    fn multi_query_attention_preserves_head_and_token_axes() {
        let device = Device::Cpu;
        let query = Tensor::from_vec(
            vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 1.0],
            (1, 2, 2, 2),
            &device,
        )
        .unwrap();
        let kv = Tensor::from_vec(
            vec![1.0f32, 0.0, 10.0, 20.0, 0.0, 1.0, 30.0, 40.0],
            (1, 2, 4),
            &device,
        )
        .unwrap();

        let output = multi_query_attention(&query, &kv, 0).unwrap();

        assert_eq!(output.dims(), &[1, 2, 4]);
        let output = output.to_vec3::<f32>().unwrap();
        assert_eq!(output[0][0], vec![10.0, 20.0, 10.0, 20.0]);
        assert!((output[0][1][0] - 20.0).abs() < 1e-5);
        assert!((output[0][1][1] - 30.0).abs() < 1e-5);
        assert!((output[0][1][2] - 26.088594).abs() < 1e-4);
        assert!((output[0][1][3] - 36.088596).abs() < 1e-4);
    }

    #[test]
    fn starvector_1b_prefill_mqa_accepts_the_native_axis_contract() {
        let device = Device::Cpu;
        let query = Tensor::zeros((1, 259, 16, 128), DType::F32, &device).unwrap();
        let kv = Tensor::zeros((1, 259, 256), DType::F32, &device).unwrap();

        let output = multi_query_attention(&query, &kv, 0).unwrap();

        assert_eq!(output.dims(), &[1, 259, STARVECTOR_HIDDEN]);
        assert_eq!(output.sum_all().unwrap().to_scalar::<f32>().unwrap(), 0.0);
    }

    #[test]
    fn multi_query_attention_decode_reads_the_complete_shared_cache() {
        let device = Device::Cpu;
        let query = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (1, 1, 2, 2), &device).unwrap();
        let kv = Tensor::from_vec(
            vec![
                1.0f32, 0.0, 10.0, 20.0, 0.0, 1.0, 30.0, 40.0, 1.0, 1.0, 50.0, 60.0,
            ],
            (1, 3, 4),
            &device,
        )
        .unwrap();

        let output = multi_query_attention(&query, &kv, 2)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();

        let exp_scaled = (1.0f32 / 2.0f32.sqrt()).exp();
        let high = exp_scaled / (2.0 * exp_scaled + 1.0);
        let low = 1.0 / (2.0 * exp_scaled + 1.0);
        let expected = [
            60.0 * high + 30.0 * low,
            80.0 * high + 40.0 * low,
            80.0 * high + 10.0 * low,
            100.0 * high + 20.0 * low,
        ];
        for (actual, expected) in output[0][0].iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn multi_query_attention_rejects_cache_geometry_that_disagrees_with_past() {
        let device = Device::Cpu;
        let query = Tensor::zeros((1, 1, 2, 2), DType::F32, &device).unwrap();
        let short_cache = Tensor::zeros((1, 2, 4), DType::F32, &device).unwrap();

        let error = multi_query_attention(&query, &short_cache, 2).unwrap_err();

        assert!(error
            .to_string()
            .contains("query=[1, 1, 2, 2], kv=[1, 2, 4], past=2"));
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn decoder_projection_preserves_published_out_in_layout() {
        let device = Device::Cpu;
        let projection =
            Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 2), &device).unwrap();
        let mut tensors = HashMap::new();
        tensors.insert("fixture.attn.c_attn.weight".into(), projection);
        let weights = Weights::from_map(tensors, device.clone());

        let projection =
            decoder_projection(&weights, "fixture", "attn.c_attn.weight", None).unwrap();
        assert_eq!(projection.dims(), (3, 2));
        let input = Tensor::from_vec(vec![1.0f32, 0.0], (1, 2), &device).unwrap();
        assert_eq!(
            projection
                .forward(&input)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap(),
            vec![vec![1.0, 3.0, 5.0]]
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::starvector::tests::decoder_projection_preserves_published_out_in_layout");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn tied_token_embedding_projects_without_a_separate_lm_head() {
        let device = Device::Cpu;
        let values = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let wte = Tensor::from_vec(values.clone(), (3, 2), &device).unwrap();
        let mut tensors = HashMap::new();
        tensors.insert(
            "model.svg_transformer.transformer.transformer.wte.weight".into(),
            wte,
        );
        let weights = Weights::from_map(tensors, device.clone());

        let (wte, head) =
            tied_token_embedding(&weights, "model.svg_transformer.transformer.transformer")
                .unwrap();
        assert_eq!(
            head.forward(&Tensor::eye(2, DType::F32, &device).unwrap())
                .unwrap()
                .t()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            values
        );
        assert_eq!(
            wte.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            head.forward(&Tensor::eye(2, DType::F32, &device).unwrap())
                .unwrap()
                .t()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        );
        let hidden = Tensor::from_vec(vec![1.0f32, 0.0], (1, 2), &device).unwrap();
        assert_eq!(
            head.forward(&hidden).unwrap().to_vec2::<f32>().unwrap(),
            vec![vec![1.0, 3.0, 5.0]]
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::starvector::tests::tied_token_embedding_projects_without_a_separate_lm_head");
    }
}
