//! `UNet2DConditionModel` — the SDXL denoising U-Net. Port of the vendored `unet.UNetModel`: a
//! conv stem, sinusoidal timestep + SDXL `text_time` micro-conditioning embeddings, a down /
//! mid / up stack of `UNetBlock2D`s with cross-attention to the dual-CLIP text conditioning, and
//! a conv head. Runs entirely in NHWC. Predicts the noise (`eps`) for one denoise step.

mod block;
mod controlnet;
mod embeddings;
pub(crate) mod pricing;
mod resnet;
// `pub(crate)` for ladder rung 4: `crate::residency` names `TransformerBlock` so it can rebuild
// one with the SAME constructor the resident stack used (SC-16355).
pub(crate) mod transformer;

use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::ops::add;
use mlx_rs::transforms::checkpoint;
use mlx_rs::{Array, Dtype};

use mlx_gen::adapters::{AdaptableConv2d, AdaptableHost, AdaptableLinear, Adapter};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::nn::{conv2d, group_norm};
use mlx_gen::train::lora::LoraParams;

use crate::silu_glue;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use crate::config::UNetConfig;
use block::{BlockSpec, UNetBlock2D};
pub(crate) use embeddings::SinusoidalPositionalEncoding;
use embeddings::{text_time_temb, TimestepEmbedding};
pub use transformer::Transformer2D;

// Shared with the VAE (the vendored VAE reuses the UNet `ResnetBlock2D` without a time embedding).
pub use resnet::ResnetBlock2D;

pub use controlnet::{ControlNet, ControlResiduals};

const GN_GROUPS: i32 = 32;
const GN_EPS: f32 = 1e-5;

/// Inject one ControlNet's already-scaled down-path residuals into the U-Net skip stack.
///
/// This is kept as the narrow production seam for the control/no-control distinction: every SDXL
/// denoise route, including the CFG-free Lightning route, reaches this helper through
/// [`UNet2DConditionModel::forward_planned`]. A mismatched ControlNet geometry remains a typed error
/// rather than being truncated by `zip`.
pub(crate) fn inject_control_down_residuals(
    residuals: &mut [Array],
    control: Option<&ControlResiduals>,
) -> Result<()> {
    let Some(control) = control else {
        return Ok(());
    };
    if control.down.len() != residuals.len() {
        return Err(mlx_gen::Error::Msg(format!(
            "controlnet produced {} down residuals, UNet expects {}",
            control.down.len(),
            residuals.len()
        )));
    }
    for (residual, control_residual) in residuals.iter_mut().zip(&control.down) {
        *residual = add(&*residual, control_residual)?;
    }
    Ok(())
}

/// Inject one ControlNet's already-scaled mid residual into the U-Net hidden state.
///
/// Keeping absent-control as an identity is important for the ordinary SDXL and acceleration paths;
/// a zero residual is the executable `conditioning_scale = 0` identity used by parity tests.
pub(crate) fn inject_control_mid_residual(
    hidden: Array,
    control: Option<&ControlResiduals>,
) -> Result<Array> {
    match control {
        Some(control) => Ok(add(&hidden, &control.mid)?),
        None => Ok(hidden),
    }
}

/// iOS scratch (sc-26270) of a U-Net / ControlNet stem quantum over the latent `x` and the context
/// `encoder_x` (at the conditioning batch), counted from the code:
///
/// * `conv_in` at the loaded weight: its output (the bias add donates), `extra_out` more
///   output-width buffers, and the kernel transient;
/// * the Kolors `encoder_hid_proj` output `[Bc, S, out]` at the context's width, when loaded;
/// * the timestep / `text_time` embedding MLPs at the conditioning batch: the sinusoid, the two
///   `time_embedding` linears and SiLU, the `add_embedding` input concat and its two linears and the
///   sum — eight f32 rows of `time_embed_dim` (diffusers' `4 · block_out_channels[0]`, i.e. four
///   times `conv_in`'s output width);
/// * the latent-sized lazy work this quantum is the first to materialize: the sampler's model-input
///   scaling, the compute-dtype cast and the batched-CFG `[x, x]` concatenation — three f32 buffers of
///   the forward's latent.
pub(crate) fn stem_bytes(
    x: &Array,
    encoder_x: &Array,
    conv_in: &Array,
    encoder_hid_proj: Option<&AdaptableLinear>,
    extra_out: u64,
    backend: crate::quantum::Backend,
) -> u64 {
    stem_work_bytes(
        x,
        encoder_x,
        &crate::quantum::ConvWork {
            weight: mlx_gen::adapters::facts::TensorFacts::of(conv_in),
            bias: None,
        },
        encoder_hid_proj,
        extra_out,
        backend,
    )
}

fn stem_work_bytes(
    x: &Array,
    encoder_x: &Array,
    conv_in: &crate::quantum::ConvWork,
    encoder_hid_proj: Option<&AdaptableLinear>,
    extra_out: u64,
    backend: crate::quantum::Backend,
) -> u64 {
    pricing::stem_work_bytes(
        &crate::quantum::activation_facts(x),
        &crate::quantum::activation_facts(encoder_x),
        conv_in,
        encoder_hid_proj
            .map(crate::quantum::LinearWork::of)
            .as_ref(),
        extra_out,
        backend,
    )
}

/// Transpose a stored NCHW conv weight `[out, in, kH, kW]` to mlx's NHWC `[out, kH, kW, in]`.
pub(crate) fn nchw_to_nhwc(w: &Array) -> Result<Array> {
    Ok(w.transpose_axes(&[0, 2, 3, 1])?)
}

/// Cast a raw parameter array (GroupNorm/LayerNorm weight or bias) to `dtype` in place if it differs
/// — the building block of the U-Net's `cast_weights` traversal for bf16 mixed-precision training
/// (sc-4941). `AdaptableLinear`/`AdaptableConv2d` carry their own `cast_weights`; this covers the
/// bare `Array`s that the norm ops consume directly.
pub(crate) fn cast_array(a: &mut Array, dtype: mlx_rs::Dtype) -> Result<()> {
    if a.dtype() != dtype {
        *a = a.as_dtype(dtype)?;
    }
    Ok(())
}

#[cfg(feature = "training")]
pub(super) fn array_elems(a: &Array) -> u64 {
    a.size() as u64
}

#[cfg(feature = "training")]
pub(super) fn linear_elems(l: &AdaptableLinear) -> u64 {
    l.base_arrays().into_iter().map(|a| a.size() as u64).sum()
}

#[cfg(feature = "training")]
pub(super) fn conv_elems(c: &AdaptableConv2d) -> u64 {
    let mut total = array_elems(c.weight());
    if let Some(b) = c.bias() {
        total = total.saturating_add(array_elems(b));
    }
    total
}

/// The U-Net bottleneck (`mid_block`): resnet0 → spatial transformer → resnet1.
/// Held inside `Option<UNetMidBlock>` on [`UNet2DConditionModel`] so 1-block-window streamed
/// training (`SW-7433`) can release all down/mid/up blocks from device memory while keeping the
/// trunk resident.
#[derive(Clone)]
pub struct UNetMidBlock {
    resnet0: ResnetBlock2D,
    transformer: Transformer2D,
    resnet1: ResnetBlock2D,
}

impl UNetMidBlock {
    fn from_weights(w: &Weights, cfg: &UNetConfig) -> Result<Self> {
        let boc = &cfg.block_out_channels;
        Ok(Self {
            resnet0: ResnetBlock2D::from_weights(w, "mid_block.resnets.0")?,
            transformer: Transformer2D::from_weights(
                w,
                "mid_block.attentions.0",
                *boc.last().unwrap(),
                *cfg.num_attention_heads.last().unwrap(),
                *cfg.transformer_layers_per_block.last().unwrap(),
            )?,
            resnet1: ResnetBlock2D::from_weights(w, "mid_block.resnets.1")?,
        })
    }

    #[cfg(feature = "training")]
    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.resnet0.cast_weights(dtype)?;
        self.transformer.cast_weights(dtype)?;
        self.resnet1.cast_weights(dtype)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn weight_elems(&self) -> u64 {
        self.resnet0
            .weight_elems()
            .saturating_add(self.transformer.weight_elems())
            .saturating_add(self.resnet1.weight_elems())
    }

    #[cfg(feature = "training")]
    fn forward_train(&self, x: &Array, encoder_x: &Array, temb: &Array) -> Result<Array> {
        let x = self.resnet0.forward(x, Some(temb))?;
        let x = self.transformer.forward_ip(
            &x,
            encoder_x,
            None,
            crate::plan::SdxlForwardPlan::UNBOUNDED,
        )?;
        self.resnet1.forward(&x, Some(temb))
    }
}

impl AdaptableHost for UNetMidBlock {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attentions", "0", rest @ ..] => self.transformer.adaptable_mut(rest),
            ["resnets", "0", rest @ ..] => self.resnet0.adaptable_mut(rest),
            ["resnets", "1", rest @ ..] => self.resnet1.adaptable_mut(rest),
            _ => None,
        }
    }

    fn adaptable_conv_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableConv2d> {
        match path {
            ["resnets", "0", rest @ ..] => self.resnet0.adaptable_conv_mut(rest),
            ["resnets", "1", rest @ ..] => self.resnet1.adaptable_conv_mut(rest),
            _ => None,
        }
    }
}

/// One materialized macro-block (`down_blocks.{i}`, `mid_block`, or `up_blocks.{k}`) during
/// 1-block-window streamed training (`SW-7433`).
#[cfg(feature = "training")]
pub enum StreamedUNetBlock {
    Down(UNetBlock2D),
    Mid(Box<UNetMidBlock>),
    Up(UNetBlock2D),
}

#[cfg(feature = "training")]
impl StreamedUNetBlock {
    pub fn forward_down(
        &self,
        x: &Array,
        encoder_x: &Array,
        temb: &Array,
    ) -> Result<(Array, Vec<Array>)> {
        match self {
            StreamedUNetBlock::Down(b) => b.forward_ip(
                x,
                encoder_x,
                temb,
                None,
                None,
                crate::plan::SdxlForwardPlan::UNBOUNDED,
            ),
            _ => Err(mlx_gen::Error::Msg(
                "sdxl block swap: expected down block".into(),
            )),
        }
    }

    pub fn forward_mid(&self, x: &Array, encoder_x: &Array, temb: &Array) -> Result<Array> {
        match self {
            StreamedUNetBlock::Mid(b) => b.forward_train(x, encoder_x, temb),
            _ => Err(mlx_gen::Error::Msg(
                "sdxl block swap: expected mid block".into(),
            )),
        }
    }

    pub fn forward_up(
        &self,
        x: &Array,
        encoder_x: &Array,
        temb: &Array,
        skips: &mut Vec<Array>,
    ) -> Result<Array> {
        match self {
            StreamedUNetBlock::Up(b) => {
                let (out, _) = b.forward_ip(
                    x,
                    encoder_x,
                    temb,
                    Some(skips),
                    None,
                    crate::plan::SdxlForwardPlan::UNBOUNDED,
                )?;
                Ok(out)
            }
            _ => Err(mlx_gen::Error::Msg(
                "sdxl block swap: expected up block".into(),
            )),
        }
    }
}

#[cfg(feature = "training")]
impl AdaptableHost for StreamedUNetBlock {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match self {
            StreamedUNetBlock::Down(b) | StreamedUNetBlock::Up(b) => b.adaptable_mut(path),
            StreamedUNetBlock::Mid(b) => b.adaptable_mut(path),
        }
    }

    fn adaptable_conv_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableConv2d> {
        match self {
            StreamedUNetBlock::Down(b) | StreamedUNetBlock::Up(b) => b.adaptable_conv_mut(path),
            StreamedUNetBlock::Mid(b) => b.adaptable_conv_mut(path),
        }
    }
}

/// Pure production block selector, shared by model construction and header target enumeration.
fn adapter_block_spec<'a>(
    cfg: &UNetConfig,
    index: usize,
    up: bool,
    prefix: &'a str,
) -> BlockSpec<'a> {
    let n = cfg.num_blocks();
    let ci = if up { n - 1 - index } else { index };
    BlockSpec {
        prefix,
        num_resnets: cfg.layers_per_block[ci] + i32::from(up),
        out_channels: cfg.block_out_channels[ci],
        num_heads: cfg.num_attention_heads[ci],
        transformer_layers: cfg.transformer_layers_per_block[ci],
        add_cross_attention: if up {
            cfg.up_block_types[ci].contains("CrossAttn")
        } else {
            cfg.down_block_types[ci].contains("CrossAttn")
        },
        add_downsample: !up && index < n - 1,
        add_upsample: up && ci > 0,
    }
}

/// Header-only counterpart of the actual constructed target topology. Block selection and leaf
/// name producers are SHARED with construction/runtime enumeration; no model/Array is created.
/// Returns (vendored Linear, complete Linear, convolution) paths in runtime enumeration order.
pub(crate) fn adapter_target_paths_from_headers(
    cfg: &UNetConfig,
    headers: &[mlx_gen::gen_core::weightsmeta::SafetensorsTensorHeader],
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let names: std::collections::BTreeSet<&str> = headers.iter().map(|h| h.name.as_str()).collect();
    let mut vendored = Vec::new();
    let mut feed_forward = Vec::new();
    let mut down_convs = Vec::new();
    let mut up_convs = Vec::new();
    let resnet = |prefix: &str, linear: &mut Vec<String>, conv: &mut Vec<String>| {
        // These are precisely ResnetBlock2D::from_weights' optional source selectors, including
        // the packed time projection and the dense 1x1 shortcut represented as a Linear.
        let time = names.contains(format!("{prefix}.time_emb_proj.weight").as_str())
            || names.contains(format!("{prefix}.time_emb_proj.scales").as_str());
        let shortcut = names.contains(format!("{prefix}.conv_shortcut.weight").as_str());
        ResnetBlock2D::append_lora_target_paths(prefix, time, linear);
        ResnetBlock2D::append_conv_target_paths(prefix, shortcut, conv);
    };
    for up in [false, true] {
        for index in 0..cfg.num_blocks() {
            let prefix = format!("{}_blocks.{index}", if up { "up" } else { "down" });
            let spec = adapter_block_spec(cfg, index, up, &prefix);
            let conv = if up { &mut up_convs } else { &mut down_convs };
            for j in 0..spec.num_resnets {
                resnet(&format!("{prefix}.resnets.{j}"), &mut vendored, conv);
            }
            if spec.add_cross_attention {
                for j in 0..spec.num_resnets {
                    let prefix = format!("{prefix}.attentions.{j}");
                    let depth = spec.transformer_layers.max(0) as usize;
                    Transformer2D::append_lora_target_paths(&prefix, depth, &mut vendored);
                    Transformer2D::append_lora_target_paths_ff(&prefix, depth, &mut feed_forward);
                }
            }
            if spec.add_downsample {
                conv.push(format!("{prefix}.downsamplers.0.conv"));
            }
            if spec.add_upsample {
                conv.push(format!("{prefix}.upsamplers.0.conv"));
            }
        }
    }
    let mut complete = vendored.clone();
    let mut mid_convs = Vec::new();
    resnet("mid_block.resnets.0", &mut complete, &mut mid_convs);
    let depth = cfg
        .transformer_layers_per_block
        .last()
        .copied()
        .unwrap_or(0)
        .max(0) as usize;
    Transformer2D::append_lora_target_paths("mid_block.attentions.0", depth, &mut complete);
    resnet("mid_block.resnets.1", &mut complete, &mut mid_convs);
    // Runtime's complete order is down FF, mid FF, up FF (not down+up then mid).
    let first_up = feed_forward
        .iter()
        .position(|p| p.starts_with("up_blocks."))
        .unwrap_or(feed_forward.len());
    complete.extend_from_slice(&feed_forward[..first_up]);
    Transformer2D::append_lora_target_paths_ff("mid_block.attentions.0", depth, &mut complete);
    complete.extend_from_slice(&feed_forward[first_up..]);
    let mut convs = vec!["conv_in".into(), "conv_out".into()];
    convs.extend(down_convs);
    convs.extend(mid_convs);
    convs.extend(up_convs);
    (vendored, complete, convs)
}

/// The SDXL conditional U-Net.
pub struct UNet2DConditionModel {
    #[cfg(feature = "training")]
    cfg: UNetConfig,
    /// Input conv stem (NHWC) — a conv-layer LoRA target (sc-2919).
    conv_in: AdaptableConv2d,
    timesteps: SinusoidalPositionalEncoding,
    time_embedding: TimestepEmbedding,
    add_time_proj: SinusoidalPositionalEncoding,
    add_embedding: TimestepEmbedding,
    down_blocks: Vec<UNetBlock2D>,
    mid_block: Option<UNetMidBlock>,
    up_blocks: Vec<UNetBlock2D>,
    conv_norm_out_w: Array,
    conv_norm_out_b: Array,
    /// Output conv head (NHWC) — a conv-layer LoRA target (sc-2919).
    conv_out: AdaptableConv2d,
    /// Optional context projection (diffusers `encoder_hid_proj`). Present only when the checkpoint
    /// carries `encoder_hid_proj.weight` — the **Kolors** U-Net (epic 3090), which projects the
    /// ChatGLM3 context (4096) down to `cross_attention_dim` (2048) before cross-attention. SDXL has
    /// no such key, so this stays `None` and the forward is byte-identical to before.
    encoder_hid_proj: Option<AdaptableLinear>,
    #[cfg(feature = "training")]
    trunk_weight_elems: u64,
    #[cfg(feature = "training")]
    block_weight_elems: Vec<u64>,
    #[cfg(feature = "training")]
    up_skip_counts: Vec<usize>,
}

impl UNet2DConditionModel {
    fn mid(&self) -> Result<&UNetMidBlock> {
        self.mid_block.as_ref().ok_or_else(|| {
            mlx_gen::Error::Msg(
                "sdxl unet: resident mid_block was released for 1-block-window streaming".into(),
            )
        })
    }

    /// Assemble the U-Net from a diffusers SDXL `unet/` checkpoint (keys read directly; conv weights
    /// transposed to NHWC on load). `cfg` is [`UNetConfig::sdxl_base`].
    pub fn from_weights(w: &Weights, cfg: &UNetConfig) -> Result<Self> {
        let n = cfg.num_blocks();
        let boc = &cfg.block_out_channels;
        let temb_dim_src = boc[0]; // sinusoidal timestep width

        // The same pure block selector drives header-only adapter target enumeration.
        let mut down_blocks = Vec::with_capacity(n);
        for i in 0..n {
            let prefix = format!("down_blocks.{i}");
            down_blocks.push(UNetBlock2D::from_weights(
                w,
                &adapter_block_spec(cfg, i, false, &prefix),
            )?);
        }

        // Mid: resnet, transformer, resnet (the vendored mid_blocks.0/1/2).
        let mid_block = UNetMidBlock::from_weights(w, cfg)?;

        let mut up_blocks = Vec::with_capacity(n);
        for k in 0..n {
            let prefix = format!("up_blocks.{k}");
            up_blocks.push(UNetBlock2D::from_weights(
                w,
                &adapter_block_spec(cfg, k, true, &prefix),
            )?);
        }

        let conv_in = AdaptableConv2d::new(
            nchw_to_nhwc(w.require("conv_in.weight")?)?,
            Some(w.require("conv_in.bias")?.clone()),
        );
        let timesteps = SinusoidalPositionalEncoding::timestep(temb_dim_src)?;
        let time_embedding = TimestepEmbedding::from_weights(w, "time_embedding")?;
        let add_time_proj =
            SinusoidalPositionalEncoding::timestep(cfg.addition_time_embed_dim.unwrap_or(256))?;
        let add_embedding = TimestepEmbedding::from_weights(w, "add_embedding")?;
        let conv_norm_out_w = w.require("conv_norm_out.weight")?.clone();
        let conv_norm_out_b = w.require("conv_norm_out.bias")?.clone();
        let conv_out = AdaptableConv2d::new(
            nchw_to_nhwc(w.require("conv_out.weight")?)?,
            Some(w.require("conv_out.bias")?.clone()),
        );
        // Kolors `encoder_hid_proj` (4096→2048). Auto-detected: absent for SDXL → `None`.
        // Packed-detect (sc-8746): quantized in [`Self::quantize`], and Kolors carries a bias, so
        // load it packed-or-dense via `crate::quant::lin`. Presence is keyed on the dense
        // `.weight` OR the packed `.scales` (a Q4/Q8 snapshot has no dense weight beyond codes).
        let encoder_hid_proj = if w.get("encoder_hid_proj.weight").is_some()
            || w.get("encoder_hid_proj.scales").is_some()
        {
            Some(crate::quant::lin(
                w,
                "encoder_hid_proj",
                w.get("encoder_hid_proj.bias").is_some(),
            )?)
        } else {
            None
        };

        #[cfg(feature = "training")]
        let trunk_weight_elems = {
            let mut total = conv_elems(&conv_in)
                .saturating_add(timesteps.weight_elems())
                .saturating_add(time_embedding.weight_elems())
                .saturating_add(add_time_proj.weight_elems())
                .saturating_add(add_embedding.weight_elems())
                .saturating_add(array_elems(&conv_norm_out_w))
                .saturating_add(array_elems(&conv_norm_out_b))
                .saturating_add(conv_elems(&conv_out));
            if let Some(proj) = &encoder_hid_proj {
                total = total.saturating_add(linear_elems(proj));
            }
            total
        };
        #[cfg(feature = "training")]
        let block_weight_elems = {
            let mut blocks = Vec::with_capacity(down_blocks.len() + 1 + up_blocks.len());
            for b in &down_blocks {
                blocks.push(b.weight_elems());
            }
            blocks.push(mid_block.weight_elems());
            for b in &up_blocks {
                blocks.push(b.weight_elems());
            }
            blocks
        };
        #[cfg(feature = "training")]
        let up_skip_counts: Vec<usize> =
            up_blocks.iter().map(UNetBlock2D::num_skip_inputs).collect();

        Ok(Self {
            #[cfg(feature = "training")]
            cfg: cfg.clone(),
            conv_in,
            timesteps,
            time_embedding,
            add_time_proj,
            add_embedding,
            down_blocks,
            mid_block: Some(mid_block),
            up_blocks,
            conv_norm_out_w,
            conv_norm_out_b,
            conv_out,
            encoder_hid_proj,
            #[cfg(feature = "training")]
            trunk_weight_elems,
            #[cfg(feature = "training")]
            block_weight_elems,
            #[cfg(feature = "training")]
            up_skip_counts,
        })
    }

    /// Quantize the true Linears (resnets' `time_emb_proj`, attention, FFN, proj_in/out, embeddings)
    /// to Q4/Q8. **Convs stay dense** — `conv_in`/`conv_out`, resnet `conv1`/`conv2`, the up/down
    /// samplers, **and the resnet `conv_shortcut`** (a 1×1 conv stored as a Linear; quantizing it
    /// collapses 1024² renders, sc-3329 — see [`ResnetBlock2D::quantize`]).
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.quantize_using(bits, &mut |_, linear, bits| {
            crate::quant::quantize_linear(linear, bits)
        })
    }

    pub(crate) fn quantize_using(
        &mut self,
        bits: i32,
        visit: &mut crate::quant::QuantizeLinear<'_>,
    ) -> Result<()> {
        self.time_embedding
            .quantize_using("time_embedding", bits, visit)?;
        self.add_embedding
            .quantize_using("add_embedding", bits, visit)?;
        if let Some(proj) = &mut self.encoder_hid_proj {
            visit("encoder_hid_proj", proj, bits)?;
        }
        for (index, b) in self.down_blocks.iter_mut().enumerate() {
            b.quantize_using(&format!("down_blocks.{index}"), bits, visit)?;
        }
        if let Some(mid) = &mut self.mid_block {
            mid.resnet0
                .quantize_using("mid_block.resnets.0", bits, visit)?;
            mid.transformer
                .quantize_using("mid_block.attentions.0", bits, visit)?;
            mid.resnet1
                .quantize_using("mid_block.resnets.1", bits, visit)?;
        }
        for (index, b) in self.up_blocks.iter_mut().enumerate() {
            b.quantize_using(&format!("up_blocks.{index}"), bits, visit)?;
        }
        Ok(())
    }

    /// Evaluate the retained U-Net representation one module at a time. This is the final step of
    /// fused-file Q4/Q8 loading: linears have already been replaced by packed projections, so the
    /// walk bounds dense source evaluation to the convolution/norm leaves that intentionally stay
    /// dense plus one packed projection at a time.
    pub(crate) fn materialize_weights(&self) -> Result<()> {
        self.conv_in.materialize_weights()?;
        self.timesteps.materialize_weights()?;
        self.time_embedding.materialize_weights()?;
        self.add_time_proj.materialize_weights()?;
        self.add_embedding.materialize_weights()?;
        for block in &self.down_blocks {
            block.materialize_weights()?;
        }
        if let Some(mid) = &self.mid_block {
            mid.resnet0.materialize_weights()?;
            mid.transformer.materialize_weights()?;
            mid.resnet1.materialize_weights()?;
        }
        for block in &self.up_blocks {
            block.materialize_weights()?;
        }
        MlxExecPolicy::new().materialize_all([&self.conv_norm_out_w, &self.conv_norm_out_b])?;
        self.conv_out.materialize_weights()?;
        if let Some(projection) = &self.encoder_hid_proj {
            projection.materialize_weights()?;
        }
        Ok(())
    }

    /// Toggle SDPA-segment gradient checkpointing across every cross-attention transformer (sc-4941):
    /// down/up blocks + the mid transformer. Training-only; opt-in (the SDXL first-step working set
    /// fits unified memory without it, so the trainer gates this on `gradient_checkpointing` rather
    /// than forcing it always-on). Grads are bit-identical to the retained backward.
    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        // Ladder rung 4 (SC-15525): this flag is per-block state with NO on-disk representation, so
        // a block re-materialized from the snapshot would silently run a DIFFERENT backward. The
        // rung is turned off rather than left to produce that; `block_window` then returns a typed
        // error for a window request. Inference never calls this mutator, so it is inert on every
        // render — it exists for the trainer's `gradient_checkpointing`, and `eval` is invalid
        // inside an autograd trace anyway.
        self.disarm_block_streams();
        for b in &mut self.down_blocks {
            b.set_sdpa_checkpoint(on);
        }
        if let Some(mid) = &mut self.mid_block {
            mid.transformer.set_sdpa_checkpoint(on);
        }
        for b in &mut self.up_blocks {
            b.set_sdpa_checkpoint(on);
        }
    }

    /// Cast every frozen base weight to `dtype` (sc-4941 bf16 mixed-precision training): the conv
    /// stem/head, the time + add embeddings, every down/mid/up block (resnets, attention transformers,
    /// samplers), the output GroupNorm, and the Kolors `encoder_hid_proj`. The trainable LoRA factors,
    /// loss, gradients, and optimizer state stay f32 (master-weights); only the base + the activation
    /// stream this casts become bf16. Destructive (f32→bf16 drops mantissa) — reload for f32.
    pub fn cast_weights(&mut self, dtype: mlx_rs::Dtype) -> Result<()> {
        self.conv_in.cast_weights(dtype)?;
        self.time_embedding.cast_weights(dtype)?;
        self.add_embedding.cast_weights(dtype)?;
        for b in &mut self.down_blocks {
            b.cast_weights(dtype)?;
        }
        if let Some(mid) = &mut self.mid_block {
            mid.resnet0.cast_weights(dtype)?;
            mid.transformer.cast_weights(dtype)?;
            mid.resnet1.cast_weights(dtype)?;
        }
        for b in &mut self.up_blocks {
            b.cast_weights(dtype)?;
        }
        cast_array(&mut self.conv_norm_out_w, dtype)?;
        cast_array(&mut self.conv_norm_out_b, dtype)?;
        self.conv_out.cast_weights(dtype)?;
        // The Kolors `encoder_hid_proj` (ChatGLM3 4096→2048 context projection) casts with the rest.
        // sc-4941 carve-out audit: an f32 carve-out on this conditioning entry (with f32
        // cross-attention) was MEASURED to make the bf16 grad direction WORSE, not better (global
        // cosine 0.9946→0.9933, min-large 0.971→0.924), so it is deliberately NOT applied — full bf16
        // is the better config for Kolors (see the Kolors trainer's `bf16_grads_direction` gate).
        if let Some(proj) = &mut self.encoder_hid_proj {
            proj.cast_weights(dtype)?;
        }
        Ok(())
    }

    /// The model's current compute dtype (read off the conv stem weight), or `None` if quantized.
    /// Lets the trainer detect a prior [`cast_weights`](Self::cast_weights) (the cast is destructive,
    /// so a trainer reused across runs must not silently re-cast a bf16 base for an f32 request).
    pub fn compute_dtype(&self) -> Option<mlx_rs::Dtype> {
        Some(self.conv_in.weight_dtype())
    }

    /// Arm ladder rung 4 (SC-15525, closing SC-16355) across **every** `Transformer2D` in the
    /// U-Net, recording where each sub-stack's blocks can be re-read from.
    ///
    /// `source` must be the exact U-Net weight file the resident stack was built from (the resolved
    /// `unet/diffusion_pytorch_model{,.fp16}.safetensors`, **not** the snapshot root), `dtype` the
    /// compute dtype the resident load cast it to, and `quant_bits` the load-time quantization the
    /// resident stack received, so a streamed block is byte-identical to its resident twin.
    ///
    /// Call this **last** — after `install_ip_adapter`, after the adapter merge, after `quantize` —
    /// because each stream captures the installed IP projections and residual adapters off the
    /// finished resident blocks. Arming earlier would capture an empty state and silently render
    /// without the image prompt.
    ///
    /// Deliberately not called for an eager load: its blocks are already committed, so a window
    /// would add a second copy on top rather than bounding anything.
    pub fn arm_block_streams(
        &mut self,
        source: &mlx_gen::WeightsSource,
        dtype: mlx_rs::Dtype,
        quant_bits: Option<i32>,
    ) {
        for (i, block) in self.down_blocks.iter_mut().enumerate() {
            block.arm_block_streams(source, &format!("down_blocks.{i}"), dtype, quant_bits);
        }
        if let Some(mid) = &mut self.mid_block {
            mid.transformer.arm_block_stream(
                source.clone(),
                "mid_block.attentions.0",
                dtype,
                quant_bits,
            );
        }
        for (k, block) in self.up_blocks.iter_mut().enumerate() {
            block.arm_block_streams(source, &format!("up_blocks.{k}"), dtype, quant_bits);
        }
    }

    /// Disarm rung 4 everywhere. See [`Self::set_sdpa_checkpoint`] for the one case that needs it.
    pub fn disarm_block_streams(&mut self) {
        for block in &mut self.down_blocks {
            block.disarm_block_streams();
        }
        if let Some(mid) = &mut self.mid_block {
            mid.transformer.disarm_block_stream();
        }
        for block in &mut self.up_blocks {
            block.disarm_block_streams();
        }
    }

    /// Whether rung 4 can execute on this U-Net — every `Transformer2D` has a re-openable stream.
    ///
    /// All-or-nothing on purpose: a partially armed U-Net would window some sub-stacks and leave
    /// others resident, which is neither the measured configuration nor a describable one.
    pub fn can_stream_blocks(&self) -> bool {
        self.down_blocks
            .iter()
            .all(UNetBlock2D::block_streams_armed)
            && self
                .mid_block
                .as_ref()
                .is_some_and(|mid| mid.transformer.can_stream_blocks())
            && self.up_blocks.iter().all(UNetBlock2D::block_streams_armed)
    }

    pub(crate) fn bind_source_inventory(&mut self, guard: &mlx_gen::gen_core::SourceInventory) {
        for block in self.down_blocks.iter_mut().chain(self.up_blocks.iter_mut()) {
            block.bind_source_inventory(guard);
        }
        if let Some(mid) = &mut self.mid_block {
            mid.transformer.bind_source_inventory(guard);
        }
    }

    /// Every windowable sub-stack's depth, in forward order — `down_blocks` → `mid` → `up_blocks`.
    ///
    /// For SDXL-base this is `[2, 2, 10, 10, 10, 10, 10, 10, 2, 2, 2]`: eleven `Transformer2D`, six
    /// at depth 10 and five at depth 2, 70 windowable blocks in total. It is derived from the built
    /// stacks rather than re-read from the config, so a config/checkpoint disagreement shows up here
    /// instead of in a window that silently covers the wrong number of blocks.
    pub fn transformer_stack_depths(&self) -> Vec<usize> {
        let mut depths: Vec<usize> = Vec::new();
        for block in &self.down_blocks {
            depths.extend(block.attention_depths());
        }
        if let Some(mid) = &self.mid_block {
            depths.push(mid.transformer.depth());
        }
        for block in &self.up_blocks {
            depths.extend(block.attention_depths());
        }
        depths
    }

    /// Install IP-Adapter decoupled K/V projections (sc-3059) into the cross-attention modules, in
    /// the diffusers `attn_processors` walk order — **down_blocks → up_blocks → mid_block** (the
    /// empirical `ip_adapter.{1,3,…}` numeric order). `pairs` are the `to_k_ip/to_v_ip` weights, one
    /// per cross-attention layer (70 for SDXL), in that numeric order. Errors on a count mismatch.
    pub fn install_ip_adapter<P: Into<AdaptableLinear>>(
        &mut self,
        pairs: Vec<(P, P)>,
    ) -> Result<()> {
        let expected = pairs.len();
        let mut it = pairs.into_iter();
        for b in &mut self.down_blocks {
            b.install_ip(&mut it)?;
        }
        for b in &mut self.up_blocks {
            b.install_ip(&mut it)?;
        }
        if let Some(mid) = &mut self.mid_block {
            mid.transformer.install_ip(&mut it)?;
        }
        let leftover = it.count();
        if leftover != 0 {
            return Err(mlx_gen::Error::Msg(format!(
                "ip_adapter: {leftover} of {expected} K/V pairs unused (cross-attn count mismatch)"
            )));
        }
        Ok(())
    }

    /// Predict `eps` for one denoise step.
    /// - `x`: NHWC latents `[B, H, W, 4]`.
    /// - `timestep`: the (sigma-space) time, broadcast to the batch.
    /// - `encoder_x`: dual-CLIP text conditioning `[B, S, 2048]`.
    /// - `text_emb`: pooled conditioning `[B, 1280]`; `time_ids`: micro-conditioning `[B, 6]`.
    pub fn forward(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
    ) -> Result<Array> {
        self.forward_core(
            x,
            timestep,
            encoder_x,
            text_emb,
            time_ids,
            None,
            None,
            crate::plan::SdxlForwardPlan::UNBOUNDED,
        )
    }

    /// Like [`forward`](Self::forward) but adds a ControlNet's residuals (sc-3058): each control
    /// down residual is added to the matching skip connection, the control mid residual to the mid
    /// output. The residuals are already scaled by `conditioning_scale` (see [`ControlNet::forward`]).
    pub fn forward_with_control(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
        control: &ControlResiduals,
    ) -> Result<Array> {
        self.forward_core(
            x,
            timestep,
            encoder_x,
            text_emb,
            time_ids,
            Some(control),
            None,
            crate::plan::SdxlForwardPlan::UNBOUNDED,
        )
    }

    /// Like [`forward`](Self::forward) but injects the IP-Adapter image tokens into every
    /// cross-attention via the decoupled branch (sc-3059). `ip = (tokens [B, N, cross_attention_dim],
    /// scale)`. CFG handling is the caller's: pass a zeros uncond row in the batched tokens so the
    /// negative pass contributes no IP signal.
    pub fn forward_with_ip(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
        ip: (&Array, f32),
    ) -> Result<Array> {
        self.forward_core(
            x,
            timestep,
            encoder_x,
            text_emb,
            time_ids,
            None,
            Some(ip),
            crate::plan::SdxlForwardPlan::UNBOUNDED,
        )
    }

    /// Combined decoupled-cross-attn IP tokens **and** ControlNet residuals in one forward — the
    /// InstantID path (epic 3109, sc-3113/3114): the face IP tokens drive the cross-attention while
    /// the IdentityNet's residuals add into the skip/mid connections. `encoder_x` is the text
    /// conditioning (to_k/to_v); `ip = (face_tokens, ip_adapter_scale)` feeds the decoupled
    /// to_k_ip/to_v_ip branch; `control` is the IdentityNet output (already `conditioning_scale`d, and
    /// itself conditioned on the face tokens — see [`ControlNet::forward`]). With `ip` scale 0 and a
    /// zero-scale `control` this is identical to [`forward`](Self::forward).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_ip_control(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
        ip: (&Array, f32),
        control: &ControlResiduals,
    ) -> Result<Array> {
        self.forward_core(
            x,
            timestep,
            encoder_x,
            text_emb,
            time_ids,
            Some(control),
            Some(ip),
            crate::plan::SdxlForwardPlan::UNBOUNDED,
        )
    }

    /// The **single bounded entry point** for the ladder (SC-15525): every denoise route in one
    /// signature, plus the rung-3/rung-4 [`SdxlForwardPlan`](crate::plan::SdxlForwardPlan).
    ///
    /// The four historical `forward*` wrappers above are preserved byte-for-byte and simply pass
    /// [`SdxlForwardPlan::UNBOUNDED`](crate::plan::SdxlForwardPlan::UNBOUNDED), so nothing that
    /// existed before this rung can change behaviour or signature. Adding a fifth bounded wrapper
    /// per (control × ip) combination would have been four more; the production denoise loop already
    /// dispatches on those two `Option`s in `pipeline::forward_eps`, so it calls this directly.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_planned(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
        control: Option<&ControlResiduals>,
        ip: Option<(&Array, f32)>,
        plan: crate::plan::SdxlForwardPlan<'_>,
    ) -> Result<Array> {
        self.forward_core(
            x, timestep, encoder_x, text_emb, time_ids, control, ip, plan,
        )
    }

    /// The common denoiser carries its actual deferred ControlNet add work to the EXISTING
    /// injection barriers. Historical public wrappers keep their signatures and do not invent
    /// producer provenance for externally supplied residual DAGs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_planned_with_control_work(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
        control: Option<&ControlResiduals>,
        ip: Option<(&Array, f32)>,
        plan: crate::plan::SdxlForwardPlan<'_>,
        pending: crate::quantum::ControlMergeWork,
    ) -> Result<Array> {
        self.forward_core_with_control_work(
            x, timestep, encoder_x, text_emb, time_ids, control, ip, plan, pending,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_core(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
        control: Option<&ControlResiduals>,
        ip: Option<(&Array, f32)>,
        plan: crate::plan::SdxlForwardPlan<'_>,
    ) -> Result<Array> {
        self.forward_core_with_control_work(
            x,
            timestep,
            encoder_x,
            text_emb,
            time_ids,
            control,
            ip,
            plan,
            crate::quantum::ControlMergeWork::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_core_with_control_work(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
        control: Option<&ControlResiduals>,
        ip: Option<(&Array, f32)>,
        plan: crate::plan::SdxlForwardPlan<'_>,
        pending: crate::quantum::ControlMergeWork,
    ) -> Result<Array> {
        let batch = x.shape()[0];
        let dtype = x.dtype();
        let input_elements = x.size() as u64;
        // sc-26270: one iOS quantum scope per forward; every quantum below is checked against live
        // headroom before its graph is built and materialized after. Pass-through off device.
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        mlx_gen::ios_quantum::before(
            crate::quantum::UNET_STEM,
            self.stem_scratch(x, encoder_x)
                .saturating_add(embeddings::stem_projection_scratch(
                    &self.time_embedding,
                    &self.add_embedding,
                    self.encoder_hid_proj.as_ref(),
                    pricing::StemInput {
                        batch: plan.conditioning_batch(batch),
                        dtype,
                        text: text_emb.dtype(),
                    },
                    encoder_x,
                    &crate::quantum::EffectScope::native(),
                )?),
        )?;

        let (mut x, temb, projected) = self.stem(
            x, timestep, encoder_x, text_emb, time_ids, plan, batch, dtype,
        )?;
        let encoder_x = projected.as_ref().unwrap_or(encoder_x);
        // A NAG negative text arrives in the raw context width, like `encoder_x`: the Kolors
        // `encoder_hid_proj` projects it exactly like the positive context before any
        // cross-attention reads it. (SDXL has no projection, so its negative passes through.)
        let projected_nag = match (plan.nag, &self.encoder_hid_proj) {
            (Some(nag), Some(projection)) => Some(projection.forward(nag.negative)?),
            _ => None,
        };
        let plan = match (plan.nag, projected_nag.as_ref()) {
            (Some(nag), Some(negative)) => plan.with_nag(Some(crate::plan::SdxlNag {
                negative,
                config: nag.config,
            })),
            _ => plan,
        };
        mlx_gen::ios_quantum::finish(crate::quantum::UNET_STEM, &[&x, &temb, encoder_x])?;
        if mlx_gen::ios_quantum::enabled() {
            // Actual existing materialization + stream-completion barrier, not Rust-drop or a
            // planned epoch. Pending cast/init parents cannot use the later persistent-only law.
            mlx_gen::ios_quantum::diagnostic_metadata(
                "sdxl",
                "forward-input-materialized",
                &[
                    ("schema", 1),
                    ("rows", batch as u64),
                    ("dtype", mlx_gen::sampler::sampling_dtype_code(dtype)),
                    ("elements", input_elements),
                ],
            );
        }

        if let Some(control) = control {
            control.diagnostic_ownership("control-unet-after-stem", 0);
            mlx_gen::ios_quantum::diagnostic_metadata(
                "sdxl",
                "control-pending-merge-work",
                &[
                    ("schema", 1),
                    ("down_logical_upper_bytes", pending.down),
                    ("mid_logical_upper_bytes", pending.mid),
                    ("physical_certificate", 0),
                ],
            );
        }

        // Down path — collect skip residuals (starting with the stem output).
        let mut residuals: Vec<Array> = vec![x.clone()];
        for block in &self.down_blocks {
            let (out, res) = block.forward_ip(&x, encoder_x, &temb, None, ip, plan)?;
            x = out;
            residuals.extend(res);
        }

        // ControlNet (sc-3058): add the (scaled) control down residuals to the skip connections.
        if let Some(control) = control {
            let scratch = residuals
                .iter()
                .zip(&control.down)
                .map(|(x, c)| crate::quantum::control_injection_bytes(x, c))
                .sum::<u64>()
                .saturating_add(pending.down);
            control.diagnostic_ownership("control-before-down-injection", 0);
            mlx_gen::ios_quantum::before(crate::quantum::CONTROL_DOWN_INJECTION, scratch)?;
        }
        inject_control_down_residuals(&mut residuals, control)?;
        if control.is_some() {
            let refs: Vec<&Array> = residuals.iter().collect();
            mlx_gen::ios_quantum::finish(crate::quantum::CONTROL_DOWN_INJECTION, &refs)?;
            if let Some(control) = control {
                control.diagnostic_ownership("control-after-down-injection", 0);
            }
        }

        // Mid.
        let mid = self.mid()?;
        x = mid.resnet0.forward_quantum(&x, None, Some(&temb), plan)?;
        x = mid.transformer.forward_ip(&x, encoder_x, ip, plan)?;
        x = mid.resnet1.forward_quantum(&x, None, Some(&temb), plan)?;
        // ControlNet: add the (scaled) control mid residual to the mid output.
        if let Some(control) = control {
            control.diagnostic_ownership("control-before-mid-injection", 0);
        }
        x = match control {
            Some(c) => mlx_gen::ios_quantum::run(
                crate::quantum::CONTROL_MID_INJECTION,
                crate::quantum::control_injection_bytes(&x, &c.mid).saturating_add(pending.mid),
                || inject_control_mid_residual(x.clone(), control),
            )?,
            None => x,
        };

        if let Some(control) = control {
            control.diagnostic_ownership("control-after-mid-injection", 0);
        }

        // Up path — each block pops its skip residuals.
        for block in &self.up_blocks {
            let (out, _) =
                block.forward_ip(&x, encoder_x, &temb, Some(&mut residuals), ip, plan)?;
            x = out;
        }

        // Conv head.
        let head_scratch = self.conv_out_scratch(&x);
        mlx_gen::ios_quantum::run(crate::quantum::UNET_CONV_OUT, head_scratch, || {
            let x = group_norm(
                &x,
                &self.conv_norm_out_w,
                &self.conv_norm_out_b,
                GN_GROUPS,
                GN_EPS,
            )?;
            let x = silu_glue(&x)?;
            conv2d(&x, self.conv_out.weight(), self.conv_out.bias(), 1, 1)
        })
    }

    /// iOS scratch (sc-26270) of the output GroupNorm + SiLU + `conv_out` over `x`.
    fn conv_out_scratch(&self, x: &Array) -> u64 {
        crate::quantum::norm_conv_bytes(
            &crate::quantum::ConvCall::new(
                x.shape(),
                crate::quantum::element_bytes(x),
                self.conv_out.weight(),
                1,
                1,
            ),
            crate::quantum::backend(),
        )
    }

    /// Header-only pricing of one [`Self::forward_planned`] (sc-26270 quanta, epic 16774 pricing):
    /// every quantum the forward checks, in order, with the guards' own formulas, over shape-only
    /// inputs — the latent `x` `[B, h, w, 4]` at the forward's batch and dtype, the text memory
    /// `encoder_x` and pooled `text_emb` at the conditioning batch, the shape-only ControlNet
    /// residuals when a branch is injected, and the IP tokens when the IP branch runs. Pushes into
    /// `out`; builds no graph that is ever evaluated. Returns the predicted noise's dtype.
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    pub(crate) fn price_forward(
        &self,
        x: &Array,
        encoder_x: &Array,
        text_emb: &Array,
        control: Option<&(Vec<Array>, Array)>,
        ip: Option<(&Array, f32)>,
        plan: crate::plan::SdxlForwardPlan<'_>,
        out: &mut crate::quantum::Quanta,
    ) -> Result<Dtype> {
        self.price_forward_with_effects(
            x,
            pricing::UNetConditioning {
                encoder_x,
                text_emb,
                control,
                ip,
            },
            plan,
            crate::quantum::ControlMergeWork::default(),
            out,
            &crate::quantum::EffectScope::native(),
        )
    }

    #[cfg(test)]
    pub(crate) fn price_forward_with_effects(
        &self,
        x: &Array,
        conditioning: pricing::UNetConditioning<'_, Array>,
        plan: crate::plan::SdxlForwardPlan<'_>,
        pending: crate::quantum::ControlMergeWork,
        out: &mut crate::quantum::Quanta,
        effects: &crate::quantum::EffectScope<'_>,
    ) -> Result<Dtype> {
        let pricing::UNetConditioning {
            encoder_x,
            text_emb,
            control,
            ip,
        } = conditioning;
        let batch = x.shape()[0];
        let dtype = x.dtype();
        let conv_in = effects.conv("conv_in", &self.conv_in);
        out.push((
            crate::quantum::UNET_STEM,
            stem_work_bytes(
                x,
                encoder_x,
                &conv_in,
                self.encoder_hid_proj.as_ref(),
                0,
                crate::quantum::backend(),
            )
            .saturating_add(embeddings::stem_projection_scratch(
                &self.time_embedding,
                &self.add_embedding,
                self.encoder_hid_proj.as_ref(),
                pricing::StemInput {
                    batch: plan.conditioning_batch(batch),
                    dtype,
                    text: text_emb.dtype(),
                },
                encoder_x,
                effects,
            )?),
        ));
        let projected = match &self.encoder_hid_proj {
            Some(proj) => {
                let e = encoder_x.shape();
                Some(crate::quantum::shaped(
                    &effects
                        .linear("encoder_hid_proj", proj)?
                        .output_shape(&[e[0], e[1], e[2]])?,
                    effects
                        .linear("encoder_hid_proj", proj)?
                        .output_dtype(encoder_x.dtype()),
                )?)
            }
            None => None,
        };
        let encoder_x = projected.as_ref().unwrap_or(encoder_x);
        let temb = crate::quantum::shaped(
            &[
                plan.conditioning_batch(batch),
                self.time_embedding
                    .out_features_with_effects(&effects.child("time_embedding"))?,
            ],
            embeddings::text_time_temb_dtype_with_effects(
                &self.time_embedding,
                &self.add_embedding,
                text_emb.dtype(),
                dtype,
                effects,
            )?,
        )?;
        let mut x = crate::quantum::shaped(
            &conv_in.output_shape(x.shape(), 1, 1)?,
            conv_in.output_dtype(dtype),
        )?;
        let mut residuals: Vec<Array> = vec![x.clone()];
        for (index, block) in self.down_blocks.iter().enumerate() {
            let (o, res) = block.price_forward_with_effects(
                &x,
                pricing::BlockForwardInputs {
                    encoder_x,
                    temb: &temb,
                    ip,
                    plan,
                },
                None,
                out,
                pricing::BlockOwners {
                    outer_held: 0,
                    owners: None,
                },
                &effects.child(&format!("down_blocks.{index}")),
            )?;
            x = o;
            residuals.extend(res);
        }
        if let Some((down, _)) = control {
            let scratch = residuals
                .iter()
                .zip(down)
                .map(|(x, c)| crate::quantum::control_injection_bytes(x, c))
                .sum::<u64>()
                .saturating_add(pending.down);
            out.push((crate::quantum::CONTROL_DOWN_INJECTION, scratch));
            for (residual, c) in residuals.iter_mut().zip(down) {
                *residual = crate::quantum::shaped(
                    residual.shape(),
                    Dtype::from_promoting_types(residual.dtype(), c.dtype()),
                )?;
            }
        }
        let mid = self.mid()?;
        for (index, (resnet, attention)) in
            [(&mid.resnet0, Some(&mid.transformer)), (&mid.resnet1, None)]
                .into_iter()
                .enumerate()
        {
            out.push((
                crate::quantum::UNET_RESNET,
                resnet.quantum_scratch_with_effects(
                    &x,
                    Some(&temb),
                    &effects.child(&format!("mid_block.resnets.{index}")),
                )?,
            ));
            x = crate::quantum::shaped(
                &resnet.output_shape_with_effects(
                    x.shape(),
                    None,
                    &effects.child(&format!("mid_block.resnets.{index}")),
                )?,
                resnet.output_dtype_with_effects(
                    x.dtype(),
                    Some(temb.dtype()),
                    &effects.child(&format!("mid_block.resnets.{index}")),
                )?,
            )?;
            if let Some(attention) = attention {
                x = attention.price_forward_with_effects(
                    &x,
                    encoder_x,
                    ip,
                    plan,
                    out,
                    &effects.child("mid_block.attentions.0"),
                )?;
            }
        }
        if let Some((_, mid)) = control {
            out.push((
                crate::quantum::CONTROL_MID_INJECTION,
                crate::quantum::control_injection_bytes(&x, mid).saturating_add(pending.mid),
            ));
            x = crate::quantum::shaped(
                x.shape(),
                Dtype::from_promoting_types(x.dtype(), mid.dtype()),
            )?;
        }
        for (index, block) in self.up_blocks.iter().enumerate() {
            let (o, _) = block.price_forward_with_effects(
                &x,
                pricing::BlockForwardInputs {
                    encoder_x,
                    temb: &temb,
                    ip,
                    plan,
                },
                Some(&mut residuals),
                out,
                pricing::BlockOwners {
                    outer_held: 0,
                    owners: None,
                },
                &effects.child(&format!("up_blocks.{index}")),
            )?;
            x = o;
        }
        let conv_out = effects.conv("conv_out", &self.conv_out);
        out.push((
            crate::quantum::UNET_CONV_OUT,
            crate::quantum::norm_conv_bytes(
                &conv_out.call(x.shape(), crate::quantum::element_bytes(&x), 1, 1),
                crate::quantum::backend(),
            ),
        ));
        // Validate the final biased convolution's actual broadcast geometry, not its old base shape.
        conv_out.output_shape(x.shape(), 1, 1)?;
        Ok(conv_out.output_dtype(crate::quantum::promote_all(
            x.dtype(),
            &[&self.conv_norm_out_w, &self.conv_norm_out_b],
        )))
    }

    /// The stem quantum's body: the Kolors context projection (when loaded), the timestep +
    /// `text_time` embedding at the conditioning batch, and `conv_in`. Returns
    /// `(conv_in(x), temb, projected context)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stem(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
        plan: crate::plan::SdxlForwardPlan<'_>,
        batch: i32,
        dtype: Dtype,
    ) -> Result<(Array, Array, Option<Array>)> {
        // Kolors: project the ChatGLM3 context (4096) to `cross_attention_dim` (2048) before any
        // cross-attention (diffusers applies `encoder_hid_proj` once, up front). No-op for SDXL.
        let projected = match &self.encoder_hid_proj {
            Some(proj) => Some(proj.forward(encoder_x)?),
            None => None,
        };

        // Timestep + SDXL `text_time` micro-conditioning embedding (shared verbatim with
        // `ControlNet::forward` — the encoder-copy contract requires bit-identity; F-070).
        let temb = text_time_temb(
            &self.timesteps,
            &self.time_embedding,
            &self.add_time_proj,
            &self.add_embedding,
            timestep,
            text_emb,
            time_ids,
            // A sequential CFG half embeds the whole guided pair (sc-26268): `temb` stays at the
            // pair's batch and each resnet keeps its own row after projecting it.
            plan.conditioning_batch(batch),
            dtype,
        )?;

        // Conv stem.
        let x = conv2d(x, self.conv_in.weight(), self.conv_in.bias(), 1, 1)?;
        Ok((x, temb, projected))
    }

    /// The stem quantum's price (sc-26270 proof tests).
    #[cfg(test)]
    pub(crate) fn stem_scratch_for_test(&self, x: &Array, encoder_x: &Array) -> u64 {
        self.stem_scratch(x, encoder_x)
    }

    /// The stem convolution's weight (test arithmetic for the stem quantum).
    #[cfg(test)]
    pub(crate) fn conv_in_weight(&self) -> &Array {
        self.conv_in.weight()
    }

    /// iOS scratch (sc-26270) of the stem quantum, from [`stem_bytes`] over this U-Net's loaded
    /// `conv_in` and Kolors context projection.
    fn stem_scratch(&self, x: &Array, encoder_x: &Array) -> u64 {
        stem_bytes(
            x,
            encoder_x,
            self.conv_in.weight(),
            self.encoder_hid_proj.as_ref(),
            0,
            crate::quantum::backend(),
        )
    }

    /// Training forward with **per-block gradient checkpointing** (sc-4941 — the `gradient_checkpointing`
    /// behavior for LoRA training): identical compute to [`forward`](Self::forward), but each down/up
    /// macro-block runs inside an `mlx::checkpoint` segment whose explicit inputs are the block hidden
    /// state, its up-path skip residuals, and its trainable LoRA factors — so the reverse pass
    /// recomputes the block (recovering the conv-resnet activation memory that dominates the SDXL
    /// first-step peak) instead of retaining it, while gradients still flow to the LoRA params (a
    /// captured param gets no grad through `checkpoint`, hence the explicit-input threading). The conv
    /// stem/head, the timestep + add embeddings, and the **mid block** (low resolution, cheap) run
    /// normally — their LoRA, if any, is installed on `self` by the caller and trains through ordinary
    /// autograd. LoRA-only (the caller falls LoKr back to the dense path, guarded). `target_paths` is
    /// the resolved LoRA target set; `params` the live factor map; `alpha` the LoRA alpha. The compute
    /// dtype is read off the input `x` (the U-Net was cast in `train_impl`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_checkpointed(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
        target_paths: &[String],
        params: &LoraParams,
        alpha: f32,
    ) -> Result<Array> {
        let batch = x.shape()[0];
        let dtype = x.dtype();

        // Kolors context projection + temb + conv stem — not checkpointed (identical to `forward_core`).
        let projected;
        let encoder_x = match &self.encoder_hid_proj {
            Some(proj) => {
                projected = proj.forward(encoder_x)?;
                &projected
            }
            None => encoder_x,
        };
        let temb = text_time_temb(
            &self.timesteps,
            &self.time_embedding,
            &self.add_time_proj,
            &self.add_embedding,
            timestep,
            text_emb,
            time_ids,
            batch,
            dtype,
        )?;
        let mut x = conv2d(x, self.conv_in.weight(), self.conv_in.bias(), 1, 1)?;

        // Down path — each block checkpointed; its output states (skip residuals) are checkpoint
        // OUTPUTS, collected onto the residual stack for the up path.
        let mut residuals: Vec<Array> = vec![x.clone()];
        for (i, block) in self.down_blocks.iter().enumerate() {
            let (locals, factors) =
                collect_block_lora(&format!("down_blocks.{i}"), target_paths, params)?;
            let mut inputs: Vec<Array> = Vec::with_capacity(1 + factors.len());
            inputs.push(x.clone());
            inputs.extend(factors);
            // The closure must OWN its block (the backward recompute runs after this frame is gone);
            // Arrays are refcounted, so the clone is cheap. `install_threaded_lora` replaces whatever
            // adapters the clone carried with the explicit-input factors, routing grads to `inp`.
            let mut blk = block.clone();
            let ex = encoder_x.clone();
            let tb = temb.clone();
            let mut seg = checkpoint(move |inp: &[Array]| -> MlxResult<Vec<Array>> {
                install_threaded_lora(&mut blk, &locals, &inp[1..], alpha, dtype)?;
                // The block's final output IS its last skip state (`out == output_states.last()`), so
                // return only the output states — emitting `out` separately would put the SAME array
                // twice in the checkpoint's output list and corrupt the multi-output VJP (the skip
                // path's cotangent would be dropped, scrambling the down-block grads). The next block
                // takes `x` from the last state.
                let (_out, res) = blk
                    .forward_ip(
                        &inp[0],
                        &ex,
                        &tb,
                        None,
                        None,
                        crate::plan::SdxlForwardPlan::UNBOUNDED,
                    )
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Ok(res)
            });
            let outs = seg(&inputs)?;
            x = outs
                .last()
                .ok_or_else(|| mlx_gen::Error::Msg("down block produced no output states".into()))?
                .clone();
            residuals.extend(outs);
        }

        // Mid — dense (lowest-resolution block, cheap to retain; its LoRA trains via the adapters the
        // caller installed on `self`).
        let mid = self.mid()?;
        x = mid.resnet0.forward(&x, Some(&temb))?;
        x = mid.transformer.forward_ip(
            &x,
            encoder_x,
            None,
            crate::plan::SdxlForwardPlan::UNBOUNDED,
        )?;
        x = mid.resnet1.forward(&x, Some(&temb))?;

        // Up path — each block checkpointed; its skip residuals are peeled off the stack (in push
        // order) and threaded as explicit inputs so the block's recompute consumes them.
        for (k, block) in self.up_blocks.iter().enumerate() {
            let (locals, factors) =
                collect_block_lora(&format!("up_blocks.{k}"), target_paths, params)?;
            let kskip = block.num_skip_inputs();
            let skips = residuals.split_off(residuals.len() - kskip); // push order
            let mut inputs: Vec<Array> = Vec::with_capacity(1 + kskip + factors.len());
            inputs.push(x.clone());
            inputs.extend(skips);
            inputs.extend(factors);
            let mut blk = block.clone();
            let ex = encoder_x.clone();
            let tb = temb.clone();
            let mut seg = checkpoint(move |inp: &[Array]| -> MlxResult<Vec<Array>> {
                // `forward_ip` pops one skip per resnet from the END — so a push-order Vec yields the
                // last-pushed skip first, matching the dense path.
                let mut skips_v: Vec<Array> = inp[1..1 + kskip].to_vec();
                install_threaded_lora(&mut blk, &locals, &inp[1 + kskip..], alpha, dtype)?;
                let (out, _) = blk
                    .forward_ip(
                        &inp[0],
                        &ex,
                        &tb,
                        Some(&mut skips_v),
                        None,
                        crate::plan::SdxlForwardPlan::UNBOUNDED,
                    )
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Ok(vec![out])
            });
            x = seg(&inputs)?
                .into_iter()
                .next()
                .ok_or_else(|| mlx_gen::Error::Msg("sdxl: up block produced no output".into()))?;
        }

        // Conv head — not checkpointed.
        let x = group_norm(
            &x,
            &self.conv_norm_out_w,
            &self.conv_norm_out_b,
            GN_GROUPS,
            GN_EPS,
        )?;
        let x = silu_glue(&x)?;
        conv2d(&x, self.conv_out.weight(), self.conv_out.bias(), 1, 1)
    }

    /// Every LoRA-targetable Linear's diffusers dotted path, matching the vendored `lora.py`
    /// reachable surface (sc-2639): down/up attention (`to_q/k/v`, `to_out.0`), the `proj_in`/`proj_out`
    /// projections, and each resnet's `time_emb_proj`. **`mid_block` is intentionally omitted** — the
    /// vendored mlx-examples UNet names it `mid_blocks.1.…`, so community/diffusers LoRA keys
    /// (`mid_block.attentions.0.…`) never match and the vendored path silently drops them; this port
    /// reproduces that exactly. The correct/complete mid_block + ff coverage (strictly more than the
    /// vendored path) is sc-2671. This list also builds the kohya `flattened→dotted` lookup table.
    pub fn lora_target_paths(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (i, b) in self.down_blocks.iter().enumerate() {
            b.lora_target_paths(&format!("down_blocks.{i}"), &mut out);
        }
        for (k, b) in self.up_blocks.iter().enumerate() {
            b.lora_target_paths(&format!("up_blocks.{k}"), &mut out);
        }
        out
    }

    /// The **complete** LoRA-targetable surface (sc-2671), strictly larger than the vendored-faithful
    /// [`lora_target_paths`](Self::lora_target_paths): the 515 down/up attention+proj+time_emb paths
    /// **plus** `mid_block.attentions.0` (attention + `proj_in`/`proj_out`) — which the vendored
    /// mlx-examples UNet names `mid_blocks.1.…` and so silently drops — **plus** the GEGLU feed-forward
    /// (`ff.net.0.proj`, `ff.net.2`) of every cross-attention transformer (down + mid + up). Used to
    /// build the kohya lookup table when complete coverage is requested; `mid_block`/`ff` deltas are
    /// reachable through [`AdaptableHost::adaptable_mut`] (the merge layer row-splits a `ff.net.0.proj`
    /// delta into `linear1`/`linear2`). This list is **Linear-only**; the conv-layer LoRA targets are
    /// enumerated separately by [`conv_target_paths`](Self::conv_target_paths) (sc-2919) and folded
    /// into the same complete table by the adapter merge.
    pub fn lora_target_paths_complete(&self) -> Vec<String> {
        let mut out = self.lora_target_paths();
        // mid_block attention + proj (the +82 the vendored path can't reach) and the two mid resnet
        // `time_emb_proj`s (symmetric with the down/up resnet time_emb already in the faithful 515).
        if let Some(mid) = &self.mid_block {
            mid.resnet0
                .lora_target_paths("mid_block.resnets.0", &mut out);
            mid.transformer
                .lora_target_paths("mid_block.attentions.0", &mut out);
            mid.resnet1
                .lora_target_paths("mid_block.resnets.1", &mut out);
        }
        // GEGLU feed-forward across every cross-attention transformer.
        for (i, b) in self.down_blocks.iter().enumerate() {
            b.lora_target_paths_ff(&format!("down_blocks.{i}"), &mut out);
        }
        if let Some(mid) = &self.mid_block {
            mid.transformer
                .lora_target_paths_ff("mid_block.attentions.0", &mut out);
        }
        for (k, b) in self.up_blocks.iter().enumerate() {
            b.lora_target_paths_ff(&format!("up_blocks.{k}"), &mut out);
        }
        out
    }

    /// Every **conv-layer** LoRA target (sc-2919), as diffusers dotted paths: `conv_in`, `conv_out`,
    /// each resnet's `conv1`/`conv2`/`conv_shortcut` (down / mid / up), and each down/up-sampler's
    /// `conv`. These are merged only under [`crate::adapters::LoraCoverage::Complete`] — the
    /// Linear-only vendored coverage drops them. Used to extend the kohya `flattened → dotted`
    /// lookup table so conv keys (`lora_unet_..._conv1`, `..._downsamplers_0_conv`, `conv_in`, …)
    /// resolve; the merge layer dispatches each to [`AdaptableHost::adaptable_conv_mut`] (or, for
    /// the 1×1 `conv_shortcut`, the reshaped Linear merge).
    pub fn conv_target_paths(&self) -> Vec<String> {
        let mut out = vec!["conv_in".to_string(), "conv_out".to_string()];
        for (i, b) in self.down_blocks.iter().enumerate() {
            b.conv_target_paths(&format!("down_blocks.{i}"), &mut out);
        }
        if let Some(mid) = &self.mid_block {
            mid.resnet0
                .conv_target_paths("mid_block.resnets.0", &mut out);
            mid.resnet1
                .conv_target_paths("mid_block.resnets.1", &mut out);
        }
        for (k, b) in self.up_blocks.iter().enumerate() {
            b.conv_target_paths(&format!("up_blocks.{k}"), &mut out);
        }
        out
    }

    /// Exact `(trunk_weight_bytes, per_block_weight_bytes)` at `dtype` for the shared SW-7433
    /// residency planner: trunk (`conv_in`, time/`text_time` embeddings, `conv_norm_out`, `conv_out`,
    /// optional Kolors `encoder_hid_proj`) plus each swappable macro-block in execution order
    /// (`down_blocks.0..n`, `mid_block`, `up_blocks.0..n`). Works even after
    /// [`Self::release_resident_blocks`].
    #[cfg(feature = "training")]
    pub fn residency_weight_bytes(&self, dtype: Dtype) -> (u64, Vec<u64>) {
        let elem_bytes = match dtype {
            Dtype::Bfloat16 | Dtype::Float16 => 2u64,
            _ => 4u64,
        };
        let trunk = self.trunk_weight_elems.saturating_mul(elem_bytes);
        let blocks = self
            .block_weight_elems
            .iter()
            .map(|&e| e.saturating_mul(elem_bytes))
            .collect();
        (trunk, blocks)
    }

    /// Plan resident vs 1-block-window streamed training residency (`SW-7433`).
    #[cfg(feature = "training")]
    pub fn block_residency_plan(
        &self,
        cfg: &mlx_gen::TrainingConfig,
        dtype: Dtype,
        non_block_step_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        let (trunk, blocks) = self.residency_weight_bytes(dtype);
        mlx_gen::train::block_swap::plan_block_residency(
            cfg,
            trunk,
            blocks,
            non_block_step_bytes,
            budget_bytes,
        )
    }

    #[cfg(feature = "training")]
    pub fn num_down_blocks(&self) -> usize {
        self.cfg.num_blocks()
    }

    #[cfg(feature = "training")]
    pub fn num_swappable_blocks(&self) -> usize {
        self.cfg.num_blocks() * 2 + 1
    }

    #[cfg(feature = "training")]
    pub fn up_block_skip_counts(&self) -> &[usize] {
        &self.up_skip_counts
    }

    /// Dotted module prefixes for each swappable stage in execution order:
    /// `["down_blocks.0.", ..., "mid_block.", "up_blocks.0.", ...]`.
    #[cfg(feature = "training")]
    pub fn block_prefixes(&self) -> Vec<String> {
        let n = self.cfg.num_blocks();
        let mut out = Vec::with_capacity(n * 2 + 1);
        for i in 0..n {
            out.push(format!("down_blocks.{i}."));
        }
        out.push("mid_block.".to_string());
        for k in 0..n {
            out.push(format!("up_blocks.{k}."));
        }
        out
    }

    /// Whether the resident down/mid/up macro-blocks are currently loaded on `self`.
    #[cfg(feature = "training")]
    pub fn has_resident_blocks(&self) -> bool {
        !self.down_blocks.is_empty() && self.mid_block.is_some() && !self.up_blocks.is_empty()
    }

    /// Release all resident down/mid/up macro-blocks from device memory for 1-block-window
    /// streamed training (`SW-7433`), keeping the trunk (`conv_in`, embeddings, `conv_out`,
    /// optional `encoder_hid_proj`) resident.
    #[cfg(feature = "training")]
    pub fn release_resident_blocks(&mut self) -> usize {
        let count =
            self.down_blocks.len() + usize::from(self.mid_block.is_some()) + self.up_blocks.len();
        self.down_blocks.clear();
        self.mid_block = None;
        self.up_blocks.clear();
        mlx_rs::memory::clear_cache();
        count
    }

    /// Rebuild resident down/mid/up macro-blocks from `source` at `dtype` (used for periodic
    /// preview sampling or post-training restoration after [`Self::release_resident_blocks`]).
    #[cfg(feature = "training")]
    pub fn restore_blocks_from_source(
        &mut self,
        source: &mlx_gen::train::block_swap::LazyBlockWeights,
        dtype: Dtype,
    ) -> Result<()> {
        if self.has_resident_blocks() {
            return Ok(());
        }
        let n = self.cfg.num_blocks();
        let mut down = Vec::with_capacity(n);
        for i in 0..n {
            let StreamedUNetBlock::Down(b) = self.load_streamed_block(i, Some(source), dtype)?
            else {
                unreachable!()
            };
            down.push(b);
        }
        let StreamedUNetBlock::Mid(mid) = self.load_streamed_block(n, Some(source), dtype)? else {
            unreachable!()
        };
        let mut up = Vec::with_capacity(n);
        for k in 0..n {
            let StreamedUNetBlock::Up(b) =
                self.load_streamed_block(n + 1 + k, Some(source), dtype)?
            else {
                unreachable!()
            };
            up.push(b);
        }
        self.down_blocks = down;
        self.mid_block = Some(*mid);
        self.up_blocks = up;
        Ok(())
    }

    /// Materialize exactly one macro-block (`stage`: `0..n` = down, `n` = mid, `n+1..2n+1` = up)
    /// from lazy disk weights (when `source` is `Some`), or clone the resident block (when `source`
    /// is `None`, used by weights-free tests or fallback).
    #[cfg(feature = "training")]
    pub fn load_streamed_block(
        &self,
        stage: usize,
        source: Option<&mlx_gen::train::block_swap::LazyBlockWeights>,
        dtype: Dtype,
    ) -> Result<StreamedUNetBlock> {
        let n = self.cfg.num_blocks();
        let total = n * 2 + 1;
        if stage >= total {
            return Err(mlx_gen::Error::Msg(format!(
                "sdxl block swap: stage {stage} out of range (total {total})"
            )));
        }
        if let Some(src) = source {
            let view = src.open_view()?;
            if stage < n {
                let prefix = format!("down_blocks.{stage}");
                let mut block = UNetBlock2D::from_weights(
                    &view,
                    &adapter_block_spec(&self.cfg, stage, false, &prefix),
                )?;
                block.cast_weights(dtype)?;
                block.materialize_weights()?;
                Ok(StreamedUNetBlock::Down(block))
            } else if stage == n {
                let mut mid = UNetMidBlock::from_weights(&view, &self.cfg)?;
                mid.cast_weights(dtype)?;
                mid.resnet0.materialize_weights()?;
                mid.transformer.materialize_weights()?;
                mid.resnet1.materialize_weights()?;
                Ok(StreamedUNetBlock::Mid(Box::new(mid)))
            } else {
                let k = stage - (n + 1);
                let prefix = format!("up_blocks.{k}");
                let mut block = UNetBlock2D::from_weights(
                    &view,
                    &adapter_block_spec(&self.cfg, k, true, &prefix),
                )?;
                block.cast_weights(dtype)?;
                block.materialize_weights()?;
                Ok(StreamedUNetBlock::Up(block))
            }
        } else if stage < n {
            let block = self.down_blocks.get(stage).ok_or_else(|| {
                mlx_gen::Error::Msg(format!(
                    "sdxl block swap: resident down_blocks.{stage} not loaded and no weight source"
                ))
            })?;
            Ok(StreamedUNetBlock::Down(block.clone()))
        } else if stage == n {
            Ok(StreamedUNetBlock::Mid(Box::new(self.mid()?.clone())))
        } else {
            let k = stage - (n + 1);
            let block = self.up_blocks.get(k).ok_or_else(|| {
                mlx_gen::Error::Msg(format!(
                    "sdxl block swap: resident up_blocks.{k} not loaded and no weight source"
                ))
            })?;
            Ok(StreamedUNetBlock::Up(block.clone()))
        }
    }

    /// Run the resident pre-block trunk (`encoder_hid_proj` if Kolors, `text_time_temb`, `conv_in`),
    /// returning `(h0, temb, effective_encoder_x)` for 1-block-window streamed training (`SW-7433`).
    #[cfg(feature = "training")]
    pub fn train_pre_blocks(
        &self,
        x: &Array,
        timestep: f32,
        encoder_x: &Array,
        text_emb: &Array,
        time_ids: &Array,
    ) -> Result<(Array, Array, Array)> {
        let batch = x.shape()[0];
        let dtype = x.dtype();
        let (h0, temb, projected) = self.stem(
            x,
            timestep,
            encoder_x,
            text_emb,
            time_ids,
            crate::plan::SdxlForwardPlan::UNBOUNDED,
            batch,
            dtype,
        )?;
        let effective_encoder_x = projected.unwrap_or_else(|| encoder_x.clone());
        Ok((h0, temb, effective_encoder_x))
    }

    /// Run the resident post-block output head (`conv_norm_out` → SiLU → `conv_out`) for
    /// 1-block-window streamed training (`SW-7433`).
    #[cfg(feature = "training")]
    pub fn train_post_blocks(&self, x: &Array) -> Result<Array> {
        let x = group_norm(
            x,
            &self.conv_norm_out_w,
            &self.conv_norm_out_b,
            GN_GROUPS,
            GN_EPS,
        )?;
        let x = silu_glue(&x)?;
        conv2d(&x, self.conv_out.weight(), self.conv_out.bias(), 1, 1)
    }
}

/// Collect the per-block LoRA factor inputs for [`UNet2DConditionModel::forward_block_checkpointed`]
/// (sc-4941): for every trained `target_paths` entry under `prefix` (e.g. `down_blocks.0`), return its
/// LOCAL path (after the prefix) plus its raw `[r,in]`/`[out,r]` factors looked up in `params`,
/// interleaved `[a_0, b_0, a_1, b_1, …]` in `locals` order. Threading these as explicit checkpoint
/// inputs is what lets gradients reach them (a captured param gets no grad through `checkpoint`).
fn collect_block_lora(
    prefix: &str,
    target_paths: &[String],
    params: &LoraParams,
) -> Result<(Vec<String>, Vec<Array>)> {
    let dot = format!("{prefix}.");
    let mut locals = Vec::new();
    let mut factors = Vec::new();
    for path in target_paths {
        let Some(local) = path.strip_prefix(&dot) else {
            continue;
        };
        let ak = format!("{path}.lora_a");
        let bk = format!("{path}.lora_b");
        let a = params
            .get(ak.as_str())
            .ok_or_else(|| mlx_gen::Error::Msg(format!("LoRA param missing: {ak}")))?;
        let b = params
            .get(bk.as_str())
            .ok_or_else(|| mlx_gen::Error::Msg(format!("LoRA param missing: {bk}")))?;
        locals.push(local.to_string());
        factors.push(a.clone());
        factors.push(b.clone());
    }
    Ok((locals, factors))
}

/// Reinstall threaded LoRA factors onto a freshly-cloned block inside a checkpoint segment — the SAME
/// `(transpose, alpha/rank fold, scale=1)` `install_training_lora` applies, so the checkpointed block
/// forward is numerically identical to the installed-adapter path, plus the dtype-follow on the block
/// hidden state (under the bf16 training cast the f32 factors must join the bf16 stream or every
/// adapted Linear re-promotes the block to f32). `factors` is `[a_0, b_0, a_1, b_1, …]` matching
/// `locals`. Grads flow back to the factors (f32) through the `astype` VJP (master-weights).
fn install_threaded_lora<H: AdaptableHost>(
    block: &mut H,
    locals: &[String],
    factors: &[Array],
    alpha: f32,
    dtype: Dtype,
) -> MlxResult<()> {
    for (j, local) in locals.iter().enumerate() {
        let a = factors[2 * j].t().as_dtype(dtype)?; // [r,in] -> [in,r]
        let rank = a.shape()[1] as f32;
        let b = factors[2 * j + 1]
            .t() // [out,r] -> [r,out]
            .multiply(Array::from_slice(&[alpha / rank], &[1]))?
            .as_dtype(dtype)?;
        let segs: Vec<&str> = local.split('.').collect();
        block
            .adaptable_mut(&segs)
            .ok_or_else(|| Exception::custom(format!("checkpoint LoRA target not found: {local}")))?
            .set_training_adapters(vec![Adapter::Lora { a, b, scale: 1.0 }]);
    }
    Ok(())
}

impl AdaptableHost for UNet2DConditionModel {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["down_blocks", i, rest @ ..] => self
                .down_blocks
                .get_mut(i.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            ["up_blocks", k, rest @ ..] => self
                .up_blocks
                .get_mut(k.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            // mid_block (sc-2671 complete coverage). Routable here, but the vendored coverage path
            // gates mid_block/ff keys out so the faithful 515-module merge is unaffected; only the
            // opt-in complete coverage actually merges into these.
            ["mid_block", rest @ ..] => self.mid_block.as_mut()?.adaptable_mut(rest),
            _ => None,
        }
    }

    /// Conv-layer LoRA routing (sc-2919) — the conv analog of [`adaptable_mut`](Self::adaptable_mut).
    /// `conv_in`/`conv_out` resolve directly; the resnet/sampler convs delegate into the down / up /
    /// mid sub-hosts. (The 1×1 `conv_shortcut` is a Linear, reached through `adaptable_mut`.)
    fn adaptable_conv_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableConv2d> {
        match path {
            ["conv_in"] => Some(&mut self.conv_in),
            ["conv_out"] => Some(&mut self.conv_out),
            ["down_blocks", i, rest @ ..] => self
                .down_blocks
                .get_mut(i.parse::<usize>().ok()?)?
                .adaptable_conv_mut(rest),
            ["up_blocks", k, rest @ ..] => self
                .up_blocks
                .get_mut(k.parse::<usize>().ok()?)?
                .adaptable_conv_mut(rest),
            ["mid_block", rest @ ..] => self.mid_block.as_mut()?.adaptable_conv_mut(rest),
            _ => None,
        }
    }
}
