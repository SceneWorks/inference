//! 2D UNet Denoising Models
//!
//! The 2D Unet models take as input a noisy sample and the current diffusion
//! timestep and return a denoised version of the input.
use super::attention::{CrossAttention, NagText};
use super::conv::{conv2d, Conv2d};
use super::embeddings::{TimestepEmbedding, Timesteps};
use super::unet_2d_blocks::*;
use candle_core::{DType, Device, Result, Tensor};
use candle_gen::train::gradient_checkpoint::Segment;
use candle_gen::train::lora::{LoraHost, LoraLinear};
use candle_nn as nn;
use candle_nn::Module;

use super::DenseGroupNorm;

#[derive(Debug, Clone, Copy)]
pub struct BlockConfig {
    pub out_channels: usize,
    /// When `None` no cross-attn is used, when `Some(d)` then cross-attn is used and `d` is the
    /// number of transformer blocks to be used.
    pub use_cross_attn: Option<usize>,
    pub attention_head_dim: usize,
}

#[derive(Debug, Clone)]
pub struct UNet2DConditionModelConfig {
    pub center_input_sample: bool,
    pub flip_sin_to_cos: bool,
    pub freq_shift: f64,
    pub blocks: Vec<BlockConfig>,
    pub layers_per_block: usize,
    pub downsample_padding: usize,
    pub mid_block_scale_factor: f64,
    pub norm_num_groups: usize,
    pub norm_eps: f64,
    pub cross_attention_dim: usize,
    pub use_linear_projection: bool,
}

impl Default for UNet2DConditionModelConfig {
    fn default() -> Self {
        Self {
            center_input_sample: false,
            flip_sin_to_cos: true,
            freq_shift: 0.,
            blocks: vec![
                BlockConfig {
                    out_channels: 320,
                    use_cross_attn: Some(1),
                    attention_head_dim: 8,
                },
                BlockConfig {
                    out_channels: 640,
                    use_cross_attn: Some(1),
                    attention_head_dim: 8,
                },
                BlockConfig {
                    out_channels: 1280,
                    use_cross_attn: Some(1),
                    attention_head_dim: 8,
                },
                BlockConfig {
                    out_channels: 1280,
                    use_cross_attn: None,
                    attention_head_dim: 8,
                },
            ],
            layers_per_block: 2,
            downsample_padding: 1,
            mid_block_scale_factor: 1.,
            norm_num_groups: 32,
            norm_eps: 1e-5,
            cross_attention_dim: 1280,
            use_linear_projection: false,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum UNetDownBlock {
    Basic(DownBlock2D),
    CrossAttn(CrossAttnDownBlock2D),
}

#[derive(Clone, Debug)]
enum UNetUpBlock {
    Basic(UpBlock2D),
    CrossAttn(CrossAttnUpBlock2D),
}

/// One macro-block of an SDXL/Kolors UNet (down, mid, or up) suitable for 1-block-window host
/// offload and device staging (`SW-7433`).
#[derive(Clone, Debug)]
enum SwappableUNetBlock {
    Down(UNetDownBlock),
    Mid(Box<UNetMidBlock2DCrossAttn>),
    Up(UNetUpBlock),
}

impl SwappableUNetBlock {
    fn migrate_frozen_base(&mut self, device: &Device) -> candle_gen::Result<()> {
        match self {
            Self::Down(UNetDownBlock::Basic(b)) => {
                b.visit_lora_mut(&mut |l| Ok(l.migrate_frozen_base(device)?))?;
                b.visit_conv_lora_mut(&mut |c| Ok(c.migrate_frozen_base(device)?))?;
                b.move_norms_to(device)?;
            }
            Self::Down(UNetDownBlock::CrossAttn(b)) => {
                b.visit_attention_mut(&mut |a| {
                    a.clear_training_caches();
                    Ok(())
                })?;
                b.visit_lora_mut(&mut |l| Ok(l.migrate_frozen_base(device)?))?;
                b.visit_conv_lora_mut(&mut |c| Ok(c.migrate_frozen_base(device)?))?;
                b.move_norms_to(device)?;
            }
            Self::Mid(b) => {
                b.visit_attention_mut(&mut |a| {
                    a.clear_training_caches();
                    Ok(())
                })?;
                b.visit_lora_mut(&mut |l| Ok(l.migrate_frozen_base(device)?))?;
                b.visit_conv_lora_mut(&mut |c| Ok(c.migrate_frozen_base(device)?))?;
                b.move_norms_to(device)?;
            }
            Self::Up(UNetUpBlock::Basic(b)) => {
                b.visit_lora_mut(&mut |l| Ok(l.migrate_frozen_base(device)?))?;
                b.visit_conv_lora_mut(&mut |c| Ok(c.migrate_frozen_base(device)?))?;
                b.move_norms_to(device)?;
            }
            Self::Up(UNetUpBlock::CrossAttn(b)) => {
                b.visit_attention_mut(&mut |a| {
                    a.clear_training_caches();
                    Ok(())
                })?;
                b.visit_lora_mut(&mut |l| Ok(l.migrate_frozen_base(device)?))?;
                b.visit_conv_lora_mut(&mut |c| Ok(c.migrate_frozen_base(device)?))?;
                b.move_norms_to(device)?;
            }
        }
        Ok(())
    }
}

impl candle_gen::train::block_swap::SwappableBlock for SwappableUNetBlock {
    fn base_weight_bytes(&self) -> u64 {
        match self {
            Self::Down(UNetDownBlock::Basic(b)) => b.base_weight_bytes(),
            Self::Down(UNetDownBlock::CrossAttn(b)) => b.base_weight_bytes(),
            Self::Mid(b) => b.base_weight_bytes(),
            Self::Up(UNetUpBlock::Basic(b)) => b.base_weight_bytes(),
            Self::Up(UNetUpBlock::CrossAttn(b)) => b.base_weight_bytes(),
        }
    }

    fn offload_base_to_host(&mut self) -> candle_gen::Result<()> {
        self.migrate_frozen_base(&Device::Cpu)
    }

    fn stage_to_device(&self, device: &Device) -> candle_gen::Result<Self> {
        let mut cloned = self.clone();
        cloned.migrate_frozen_base(device)?;
        Ok(cloned)
    }
}

#[derive(Debug)]
pub struct UNet2DConditionModel {
    conv_in: Conv2d,
    time_proj: Timesteps,
    time_embedding: TimestepEmbedding,
    down_blocks: Vec<UNetDownBlock>,
    mid_block: UNetMidBlock2DCrossAttn,
    up_blocks: Vec<UNetUpBlock>,
    conv_norm_out: DenseGroupNorm,
    conv_out: Conv2d,
    // SDXL `add_embedding` (`get_aug_embed`), loaded only for the InstantID inference path
    // ([`with_add_embedding`](UNet2DConditionModel::with_add_embedding)); the vendored UNet's plain
    // time embedding omits it. `None` on the training / stock build, so `forward` is unaffected (sc-5491).
    add_time_proj: Option<Timesteps>,
    add_embedding: Option<TimestepEmbedding>,
    addition_time_embed_dim: usize,
    span: tracing::Span,
    config: UNet2DConditionModelConfig,
}

impl UNet2DConditionModel {
    /// Fold the dense imported UNet's Linear target surface to Q4/Q8 while preserving additive
    /// LoRA/LoKr residuals. Convolutions, norms, and residual factors remain dense.
    pub(crate) fn quantize(
        &mut self,
        quant: candle_gen::gen_core::Quant,
    ) -> candle_gen::Result<()> {
        LoraHost::visit_lora_mut(self, &mut |linear| linear.quantize_base(quant))
    }

    /// CPU-stage a fused imported UNet, fold every advertised Linear directly onto `device`, then
    /// migrate only the dense-kept convolution/norm surface. No complete dense UNet is ever built on
    /// the accelerator before the packed tier exists.
    pub(crate) fn quantize_onto(
        &mut self,
        quant: candle_gen::gen_core::Quant,
        device: &Device,
    ) -> candle_gen::Result<()> {
        LoraHost::visit_lora_mut(self, &mut |linear| linear.quantize_base_onto(quant, device))?;
        self.visit_conv_lora_mut(&mut |conv| conv.move_to_device(device).map_err(Into::into))?;
        self.conv_norm_out.move_to_device(device)?;
        for block in &mut self.down_blocks {
            match block {
                UNetDownBlock::Basic(block) => block.move_norms_to(device)?,
                UNetDownBlock::CrossAttn(block) => block.move_norms_to(device)?,
            }
        }
        self.mid_block.move_norms_to(device)?;
        for block in &mut self.up_blocks {
            match block {
                UNetUpBlock::Basic(block) => block.move_norms_to(device)?,
                UNetUpBlock::CrossAttn(block) => block.move_norms_to(device)?,
            }
        }
        Ok(())
    }

    pub fn new(
        vs: nn::VarBuilder,
        in_channels: usize,
        out_channels: usize,
        use_flash_attn: bool,
        config: UNet2DConditionModelConfig,
    ) -> Result<Self> {
        let n_blocks = config.blocks.len();
        let b_channels = config.blocks[0].out_channels;
        let bl_channels = config.blocks.last().unwrap().out_channels;
        let bl_attention_head_dim = config.blocks.last().unwrap().attention_head_dim;
        let time_embed_dim = b_channels * 4;
        let conv_cfg = nn::Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv_in = conv2d(in_channels, b_channels, 3, conv_cfg, vs.pp("conv_in"))?;

        let time_proj = Timesteps::new(b_channels, config.flip_sin_to_cos, config.freq_shift);
        let time_embedding =
            TimestepEmbedding::new(vs.pp("time_embedding"), b_channels, time_embed_dim)?;

        let vs_db = vs.pp("down_blocks");
        let down_blocks = (0..n_blocks)
            .map(|i| {
                let BlockConfig {
                    out_channels,
                    use_cross_attn,
                    attention_head_dim,
                } = config.blocks[i];

                let in_channels = if i > 0 {
                    config.blocks[i - 1].out_channels
                } else {
                    b_channels
                };
                let db_cfg = DownBlock2DConfig {
                    num_layers: config.layers_per_block,
                    resnet_eps: config.norm_eps,
                    resnet_groups: config.norm_num_groups,
                    add_downsample: i < n_blocks - 1,
                    downsample_padding: config.downsample_padding,
                    ..Default::default()
                };
                if let Some(transformer_layers_per_block) = use_cross_attn {
                    let config = CrossAttnDownBlock2DConfig {
                        downblock: db_cfg,
                        attn_num_head_channels: attention_head_dim,
                        cross_attention_dim: config.cross_attention_dim,
                        use_linear_projection: config.use_linear_projection,
                        transformer_layers_per_block,
                    };
                    let block = CrossAttnDownBlock2D::new(
                        vs_db.pp(i.to_string()),
                        in_channels,
                        out_channels,
                        Some(time_embed_dim),
                        use_flash_attn,
                        config,
                    )?;
                    Ok(UNetDownBlock::CrossAttn(block))
                } else {
                    let block = DownBlock2D::new(
                        vs_db.pp(i.to_string()),
                        in_channels,
                        out_channels,
                        Some(time_embed_dim),
                        db_cfg,
                    )?;
                    Ok(UNetDownBlock::Basic(block))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        // https://github.com/huggingface/diffusers/blob/a76f2ad538e73b34d5fe7be08c8eb8ab38c7e90c/src/diffusers/models/unet_2d_condition.py#L462
        let mid_transformer_layers_per_block = match config.blocks.last() {
            None => 1,
            Some(block) => block.use_cross_attn.unwrap_or(1),
        };
        let mid_cfg = UNetMidBlock2DCrossAttnConfig {
            resnet_eps: config.norm_eps,
            output_scale_factor: config.mid_block_scale_factor,
            cross_attn_dim: config.cross_attention_dim,
            attn_num_head_channels: bl_attention_head_dim,
            resnet_groups: Some(config.norm_num_groups),
            use_linear_projection: config.use_linear_projection,
            transformer_layers_per_block: mid_transformer_layers_per_block,
            ..Default::default()
        };

        let mid_block = UNetMidBlock2DCrossAttn::new(
            vs.pp("mid_block"),
            bl_channels,
            Some(time_embed_dim),
            use_flash_attn,
            mid_cfg,
        )?;

        let vs_ub = vs.pp("up_blocks");
        let up_blocks = (0..n_blocks)
            .map(|i| {
                let BlockConfig {
                    out_channels,
                    use_cross_attn,
                    attention_head_dim,
                } = config.blocks[n_blocks - 1 - i];

                let prev_out_channels = if i > 0 {
                    config.blocks[n_blocks - i].out_channels
                } else {
                    bl_channels
                };
                let in_channels = {
                    let index = if i == n_blocks - 1 {
                        0
                    } else {
                        n_blocks - i - 2
                    };
                    config.blocks[index].out_channels
                };
                let ub_cfg = UpBlock2DConfig {
                    num_layers: config.layers_per_block + 1,
                    resnet_eps: config.norm_eps,
                    resnet_groups: config.norm_num_groups,
                    add_upsample: i < n_blocks - 1,
                    ..Default::default()
                };
                if let Some(transformer_layers_per_block) = use_cross_attn {
                    let config = CrossAttnUpBlock2DConfig {
                        upblock: ub_cfg,
                        attn_num_head_channels: attention_head_dim,
                        cross_attention_dim: config.cross_attention_dim,
                        use_linear_projection: config.use_linear_projection,
                        transformer_layers_per_block,
                    };
                    let block = CrossAttnUpBlock2D::new(
                        vs_ub.pp(i.to_string()),
                        in_channels,
                        prev_out_channels,
                        out_channels,
                        Some(time_embed_dim),
                        use_flash_attn,
                        config,
                    )?;
                    Ok(UNetUpBlock::CrossAttn(block))
                } else {
                    let block = UpBlock2D::new(
                        vs_ub.pp(i.to_string()),
                        in_channels,
                        prev_out_channels,
                        out_channels,
                        Some(time_embed_dim),
                        ub_cfg,
                    )?;
                    Ok(UNetUpBlock::Basic(block))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let conv_norm_out = DenseGroupNorm::new(
            config.norm_num_groups,
            b_channels,
            config.norm_eps,
            vs.pp("conv_norm_out"),
        )?;
        let conv_out = conv2d(b_channels, out_channels, 3, conv_cfg, vs.pp("conv_out"))?;
        let span = tracing::span!(tracing::Level::TRACE, "unet2d");
        Ok(Self {
            conv_in,
            time_proj,
            time_embedding,
            down_blocks,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
            add_time_proj: None,
            add_embedding: None,
            addition_time_embed_dim: 0,
            span,
            config,
        })
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        timestep: f64,
        encoder_hidden_states: &Tensor,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.forward_with_additional_residuals(xs, timestep, encoder_hidden_states, None, None)
    }

    pub fn forward_with_additional_residuals(
        &self,
        xs: &Tensor,
        timestep: f64,
        encoder_hidden_states: &Tensor,
        down_block_additional_residuals: Option<&[Tensor]>,
        mid_block_additional_residual: Option<&Tensor>,
    ) -> Result<Tensor> {
        // 1. time (the plain SDXL time embedding; the InstantID path folds in the `add_embedding`).
        let bsize = xs.dim(0)?;
        let emb = (Tensor::ones(bsize, xs.dtype(), xs.device())? * timestep)?;
        let emb = self.time_proj.forward(&emb)?;
        let emb = self.time_embedding.forward(&emb)?;
        self.run_blocks(
            xs,
            &emb,
            encoder_hidden_states,
            down_block_additional_residuals,
            mid_block_additional_residual,
            None,
        )
    }

    /// The conv-in → down → mid → up → conv-out body, parameterized on the precomputed time embedding
    /// `emb` (so the plain `forward` and the InstantID [`forward_instantid`](Self::forward_instantid) —
    /// which differ only in whether the SDXL `add_embedding` is folded into `emb` — share it) + the
    /// optional ControlNet residuals. Byte-identical to the previous inline body (the vendored-vs-stock
    /// parity test pins it).
    fn run_blocks(
        &self,
        xs: &Tensor,
        emb: &Tensor,
        encoder_hidden_states: &Tensor,
        down_block_additional_residuals: Option<&[Tensor]>,
        mid_block_additional_residual: Option<&Tensor>,
        nag: Option<&NagText>,
    ) -> Result<Tensor> {
        let (_bsize, _channels, height, width) = xs.dims4()?;
        let n_blocks = self.config.blocks.len();
        let num_upsamplers = n_blocks - 1;
        let default_overall_up_factor = 2usize.pow(num_upsamplers as u32);
        let forward_upsample_size =
            height % default_overall_up_factor != 0 || width % default_overall_up_factor != 0;
        // 0. center input if necessary
        let xs = if self.config.center_input_sample {
            ((xs * 2.0)? - 1.0)?
        } else {
            xs.clone()
        };
        // 2. pre-process
        let xs = self.conv_in.forward(&xs)?;
        // 3. down
        let mut down_block_res_xs = vec![xs.clone()];
        let mut xs = xs;
        for down_block in self.down_blocks.iter() {
            let (_xs, res_xs) = match down_block {
                UNetDownBlock::Basic(b) => b.forward(&xs, Some(emb))?,
                UNetDownBlock::CrossAttn(b) => {
                    b.forward_nag(&xs, Some(emb), Some(encoder_hidden_states), nag)?
                }
            };
            down_block_res_xs.extend(res_xs);
            xs = _xs;
        }

        let new_down_block_res_xs =
            if let Some(down_block_additional_residuals) = down_block_additional_residuals {
                let mut v = vec![];
                // A previous version of this code had a bug because of the addition being made
                // in place via += hence modifying the input of the mid block.
                for (i, residuals) in down_block_additional_residuals.iter().enumerate() {
                    v.push((&down_block_res_xs[i] + residuals)?)
                }
                v
            } else {
                down_block_res_xs
            };
        let mut down_block_res_xs = new_down_block_res_xs;

        // 4. mid
        let xs = self
            .mid_block
            .forward_nag(&xs, Some(emb), Some(encoder_hidden_states), nag)?;
        let xs = match mid_block_additional_residual {
            None => xs,
            Some(m) => (m + xs)?,
        };
        // 5. up
        let mut xs = xs;
        let mut upsample_size = None;
        for (i, up_block) in self.up_blocks.iter().enumerate() {
            let n_resnets = match up_block {
                UNetUpBlock::Basic(b) => b.resnets.len(),
                UNetUpBlock::CrossAttn(b) => b.upblock.resnets.len(),
            };
            let res_xs = down_block_res_xs.split_off(down_block_res_xs.len() - n_resnets);
            if i < n_blocks - 1 && forward_upsample_size {
                let (_, _, h, w) = down_block_res_xs.last().unwrap().dims4()?;
                upsample_size = Some((h, w))
            }
            xs = match up_block {
                UNetUpBlock::Basic(b) => b.forward(&xs, &res_xs, Some(emb), upsample_size)?,
                UNetUpBlock::CrossAttn(b) => b.forward_nag(
                    &xs,
                    &res_xs,
                    Some(emb),
                    upsample_size,
                    Some(encoder_hidden_states),
                    nag,
                )?,
            };
        }
        // 6. post-process
        let xs = self.conv_norm_out.forward(&xs)?;
        let xs = nn::ops::silu(&xs)?;
        self.conv_out.forward(&xs)
    }
}

impl LoraHost for UNet2DConditionModel {
    /// Walk every adaptable Linear in the UNet and visit it (attention + FF projections, the
    /// time-embedding / `add_embedding` micro-conditioning heads, and every resnet's `time_emb_proj`).
    /// sc-11679 widened this from the cross-attention-only walk: the `Basic` (non-cross-attn) down/up
    /// blocks carry no `SpatialTransformer` but DO carry resnets, so a distill LoRA targeting the
    /// timestep-embedding surface reaches them additively on a packed tier. The trainer's
    /// [`build_lora_targets`](candle_gen::train::lora::build_lora_targets) matches only its configured
    /// suffixes (default attention-only), so the time-embedding leaves are visited-but-unmatched during
    /// training — and the `time_embedding` / `add_embedding` heads are detached in the trainer's forward
    /// (a per-step constant), so they are inference-additive targets, not trainable ones.
    fn visit_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        self.time_embedding.visit_lora_mut(f)?;
        if let Some(add_embedding) = &mut self.add_embedding {
            add_embedding.visit_lora_mut(f)?;
        }
        for db in self.down_blocks.iter_mut() {
            match db {
                UNetDownBlock::Basic(b) => b.visit_lora_mut(f)?,
                UNetDownBlock::CrossAttn(b) => b.visit_lora_mut(f)?,
            }
        }
        self.mid_block.visit_lora_mut(f)?;
        for ub in self.up_blocks.iter_mut() {
            match ub {
                UNetUpBlock::Basic(b) => b.visit_lora_mut(f)?,
                UNetUpBlock::CrossAttn(b) => b.visit_lora_mut(f)?,
            }
        }
        Ok(())
    }
}

impl UNet2DConditionModel {
    /// Walk every convolution in the UNet — `conv_in`/`conv_out`, every down/up block's resnet + sampler
    /// convs (both `Basic` and `CrossAttn`, since all carry convs), and the mid block's resnet convs — so
    /// a conv-layer LoRA can install additive residuals on them (sc-11682). Keeping the conv base an
    /// unmutated mmap (residual, not fold) is what lets epic-10765 offload evict/restore it cheaply.
    pub fn visit_conv_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&mut Conv2d) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&mut self.conv_in)?;
        for db in self.down_blocks.iter_mut() {
            match db {
                UNetDownBlock::Basic(b) => b.visit_conv_lora_mut(f)?,
                UNetDownBlock::CrossAttn(b) => b.visit_conv_lora_mut(f)?,
            }
        }
        self.mid_block.visit_conv_lora_mut(f)?;
        for ub in self.up_blocks.iter_mut() {
            match ub {
                UNetUpBlock::Basic(b) => b.visit_conv_lora_mut(f)?,
                UNetUpBlock::CrossAttn(b) => b.visit_conv_lora_mut(f)?,
            }
        }
        f(&mut self.conv_out)?;
        Ok(())
    }

    /// Retained frozen cross-K/V activation bytes, excluding source contexts still required
    /// by live adapter residuals. Bucket clones are deduplicated by the caller.
    pub fn training_preparation_bytes(&mut self, contexts: &[Tensor]) -> Result<usize> {
        let mut bytes = 0;
        self.visit_attention_mut(&mut |attention| {
            bytes += attention.training_cache_bytes(contexts);
            Ok(())
        })?;
        Ok(bytes)
    }

    pub fn prepare_training(&mut self, contexts: &[Tensor]) -> Result<()> {
        self.visit_attention_mut(&mut |attention| attention.prepare_training(contexts))
    }

    /// The PEFT module paths of every adaptable attention projection (`to_q`/`to_k`/`to_v`/`to_out.0`
    /// across the down/mid/up cross-attention blocks), in deterministic walk order. Drives trainer
    /// target resolution + the `mid_block` exclusion check for LoKr (sc-2640).
    pub fn lora_target_paths(&mut self) -> candle_gen::Result<Vec<String>> {
        let mut paths = Vec::new();
        LoraHost::visit_lora_mut(self, &mut |lin| {
            paths.push(lin.path().to_string());
            Ok(())
        })?;
        Ok(paths)
    }
}

/// Gradient-checkpointing decomposition of the forward (sc-5165): the trainer drives these pieces
/// through [`candle_gen::train::gradient_checkpoint::checkpointed_backward`] so each down/mid/up block
/// is recomputed in the backward instead of retained. The pieces reproduce
/// [`forward`](UNet2DConditionModel::forward) exactly (no additional residuals; `upsample_size` is
/// `None`, valid for the square, /32-bucketed training resolutions), so the checkpointed grads are the
/// dense grads (modulo float reassociation) — pinned by the trainer's dense-vs-checkpoint parity test.
impl UNet2DConditionModel {
    /// The frozen time embedding (`timestep` → `[bsize, time_embed_dim]`): `time_proj` ∘
    /// `time_embedding`, exactly as `forward`'s step 1. No adapter; the trainer detaches it as a
    /// per-step constant shared across every block segment.
    pub fn time_embed(
        &self,
        timestep: f64,
        bsize: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let emb = (Tensor::ones(bsize, dtype, device)? * timestep)?;
        let emb = self.time_proj.forward(&emb)?;
        self.time_embedding.forward(&emb)
    }

    /// The pre-process prelude: optional `center_input_sample`, then `conv_in` (`forward` steps 0+2).
    /// Its output is both the first hidden state and the first skip residual (`res₀`).
    pub fn conv_in_forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = if self.config.center_input_sample {
            ((xs * 2.0)? - 1.0)?
        } else {
            xs.clone()
        };
        self.conv_in.forward(&xs)
    }

    /// The post-process tail: `conv_norm_out` → silu → `conv_out` (`forward` step 6). Frozen (no
    /// adapter); the trainer folds it into its loss segment, so it is recomputed cheaply in the
    /// backward like any other checkpointed work.
    pub fn head_out(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.conv_norm_out.forward(xs)?;
        let xs = nn::ops::silu(&xs)?;
        self.conv_out.forward(&xs)
    }

    /// Build the down→mid→up [`Segment`]s over a `[hidden, res…]` state vector. The trainer seeds the
    /// input state `[conv_in_out, conv_in_out]` (`hidden`, `res₀`), then appends a final loss segment
    /// mapping the post-up `[hidden]` → `[loss]` (via [`head_out`](Self::head_out)).
    ///
    /// State convention: index 0 is the live hidden; indices `1..` are the skip residuals in append
    /// order. A down block appends its residuals (so the up blocks pop the last `n_resnets` LIFO,
    /// matching `forward`'s `split_off`); the mid block passes residuals through untouched.
    pub fn block_segments<'a>(&'a self, emb: &'a Tensor, ehs: &'a Tensor) -> Vec<Segment<'a>> {
        let mut segs: Vec<Segment<'a>> = Vec::with_capacity(self.down_blocks.len() * 2 + 1);

        // Down: [hidden, res…] → [new_hidden, res…, new_res…] (append the produced residuals).
        for i in 0..self.down_blocks.len() {
            segs.push(Box::new(move |st: &[Tensor]| {
                let (new_hidden, new_res) = match &self.down_blocks[i] {
                    UNetDownBlock::Basic(b) => b.forward(&st[0], Some(emb))?,
                    UNetDownBlock::CrossAttn(b) => b.forward(&st[0], Some(emb), Some(ehs))?,
                };
                let mut out = Vec::with_capacity(st.len() + new_res.len());
                out.push(new_hidden);
                out.extend_from_slice(&st[1..]);
                out.extend(new_res);
                Ok(out)
            }));
        }

        // Mid: [hidden, res…] → [new_hidden, res…] (residuals untouched).
        segs.push(Box::new(move |st: &[Tensor]| {
            let new_hidden = self.mid_block.forward(&st[0], Some(emb), Some(ehs))?;
            let mut out = Vec::with_capacity(st.len());
            out.push(new_hidden);
            out.extend_from_slice(&st[1..]);
            Ok(out)
        }));

        // Up: pop the last `n_resnets` residuals (LIFO), [hidden, res…] → [new_hidden, res'…].
        for j in 0..self.up_blocks.len() {
            segs.push(Box::new(move |st: &[Tensor]| {
                let n = match &self.up_blocks[j] {
                    UNetUpBlock::Basic(b) => b.resnets.len(),
                    UNetUpBlock::CrossAttn(b) => b.upblock.resnets.len(),
                };
                let res = &st[1..];
                let split = res.len() - n;
                let res_for_block = &res[split..];
                let new_hidden = match &self.up_blocks[j] {
                    UNetUpBlock::Basic(b) => b.forward(&st[0], res_for_block, Some(emb), None)?,
                    UNetUpBlock::CrossAttn(b) => {
                        b.forward(&st[0], res_for_block, Some(emb), None, Some(ehs))?
                    }
                };
                let mut out = Vec::with_capacity(1 + split);
                out.push(new_hidden);
                out.extend_from_slice(&res[..split]);
                Ok(out)
            }));
        }

        segs
    }

    /// Public alias of `Self::instantid_temb` for Kolors checkpointed/streamed
    /// training (`SW-7433`): builds `time_embedding(time_proj(t)) + add_embedding(cat[pooled,
    /// add_time_proj(time_ids)])`.
    pub fn added_time_embed(
        &self,
        timestep: f64,
        text_emb: &Tensor,
        time_ids: &Tensor,
        xs: &Tensor,
    ) -> Result<Tensor> {
        self.instantid_temb(timestep, text_emb, time_ids, xs)
    }

    /// Number of swappable macro-blocks (`down_blocks.len() + 1 + up_blocks.len()`).
    pub fn num_swappable_blocks(&self) -> usize {
        self.down_blocks.len() + 1 + self.up_blocks.len()
    }

    /// Frozen trunk (non-swapped) weight bytes for `SW-7433` block-residency planning.
    pub fn trunk_weight_bytes(&self) -> u64 {
        self.conv_in
            .base_weight_bytes()
            .saturating_add(self.time_embedding.base_weight_bytes())
            .saturating_add(
                self.add_embedding
                    .as_ref()
                    .map_or(0, TimestepEmbedding::base_weight_bytes),
            )
            .saturating_add(self.conv_norm_out.base_weight_bytes())
            .saturating_add(self.conv_out.base_weight_bytes())
    }

    fn swappable_blocks(&self) -> Vec<SwappableUNetBlock> {
        let mut out = Vec::with_capacity(self.num_swappable_blocks());
        for b in &self.down_blocks {
            out.push(SwappableUNetBlock::Down(b.clone()));
        }
        out.push(SwappableUNetBlock::Mid(Box::new(self.mid_block.clone())));
        for b in &self.up_blocks {
            out.push(SwappableUNetBlock::Up(b.clone()));
        }
        out
    }

    /// Plan resident vs 1-block-window streamed training residency (`SW-7433`).
    pub fn block_residency_plan(
        &self,
        cfg: &candle_gen::gen_core::TrainingConfig,
        non_block_step_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> candle_gen::Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        let blocks = self.swappable_blocks();
        candle_gen::train::block_swap::plan_swappable_blocks(
            &blocks,
            cfg,
            self.trunk_weight_bytes(),
            non_block_step_bytes,
            budget_bytes,
        )
    }

    /// Offload frozen down/mid/up UNet block base weights to host (`Device::Cpu`) in place,
    /// keeping trainable LoRA/LoKr adapter `Var`s resident on device (`SW-7433`).
    pub fn offload_blocks_to_host(&mut self) -> candle_gen::Result<u64> {
        let mut moved = 0u64;
        for b in &mut self.down_blocks {
            let mut slot = SwappableUNetBlock::Down(b.clone());
            moved = moved.saturating_add(
                candle_gen::train::block_swap::SwappableBlock::base_weight_bytes(&slot),
            );
            candle_gen::train::block_swap::SwappableBlock::offload_base_to_host(&mut slot)?;
            if let SwappableUNetBlock::Down(offloaded) = slot {
                *b = offloaded;
            }
        }
        {
            let mut slot = SwappableUNetBlock::Mid(Box::new(self.mid_block.clone()));
            moved = moved.saturating_add(
                candle_gen::train::block_swap::SwappableBlock::base_weight_bytes(&slot),
            );
            candle_gen::train::block_swap::SwappableBlock::offload_base_to_host(&mut slot)?;
            if let SwappableUNetBlock::Mid(offloaded) = slot {
                self.mid_block = *offloaded;
            }
        }
        for b in &mut self.up_blocks {
            let mut slot = SwappableUNetBlock::Up(b.clone());
            moved = moved.saturating_add(
                candle_gen::train::block_swap::SwappableBlock::base_weight_bytes(&slot),
            );
            candle_gen::train::block_swap::SwappableBlock::offload_base_to_host(&mut slot)?;
            if let SwappableUNetBlock::Up(offloaded) = slot {
                *b = offloaded;
            }
        }
        Ok(moved)
    }

    /// Restore all offloaded UNet blocks back onto `device` (e.g. before resident preview).
    pub fn restore_blocks_to_device(&mut self, device: &Device) -> candle_gen::Result<u64> {
        let mut moved = 0u64;
        for b in &mut self.down_blocks {
            let slot = SwappableUNetBlock::Down(b.clone());
            let staged =
                candle_gen::train::block_swap::SwappableBlock::stage_to_device(&slot, device)?;
            moved = moved.saturating_add(
                candle_gen::train::block_swap::SwappableBlock::base_weight_bytes(&staged),
            );
            if let SwappableUNetBlock::Down(restored) = staged {
                *b = restored;
            }
        }
        {
            let slot = SwappableUNetBlock::Mid(Box::new(self.mid_block.clone()));
            let staged =
                candle_gen::train::block_swap::SwappableBlock::stage_to_device(&slot, device)?;
            moved = moved.saturating_add(
                candle_gen::train::block_swap::SwappableBlock::base_weight_bytes(&staged),
            );
            if let SwappableUNetBlock::Mid(restored) = staged {
                self.mid_block = *restored;
            }
        }
        for b in &mut self.up_blocks {
            let slot = SwappableUNetBlock::Up(b.clone());
            let staged =
                candle_gen::train::block_swap::SwappableBlock::stage_to_device(&slot, device)?;
            moved = moved.saturating_add(
                candle_gen::train::block_swap::SwappableBlock::base_weight_bytes(&staged),
            );
            if let SwappableUNetBlock::Up(restored) = staged {
                *b = restored;
            }
        }
        Ok(moved)
    }

    /// Per-macro-block gradient-checkpointed backward with optional 1-block-window streaming
    /// (`SW-7433`). Threads UNet skip residuals through `[hidden, res...]` identically to
    /// [`Self::block_segments`].
    #[allow(clippy::too_many_arguments)]
    pub fn checkpointed_backward_with_residency(
        &self,
        xs: &Tensor,
        emb: &Tensor,
        ehs: &Tensor,
        residency: gen_core_train::block_residency::ResolvedBlockResidency,
        vars: &[candle_core::Var],
        compute_loss: impl Fn(&Tensor) -> candle_gen::Result<Tensor>,
    ) -> candle_gen::Result<(
        f32,
        candle_core::backprop::GradStore,
        candle_gen::train::block_swap::BlockSwapDiagnostics,
    )> {
        use candle_gen::train::block_swap::{
            checkpointed_backward_with_block_swap, HostBlockWindow,
        };

        let h0 = self.conv_in_forward(xs)?;
        let blocks = self.swappable_blocks();
        let n_down = self.down_blocks.len();
        let n_up = self.up_blocks.len();
        let window = HostBlockWindow::new(&blocks, xs.device().clone(), residency);
        let mut segments: Vec<Segment<'_>> = Vec::with_capacity(blocks.len() + 1);

        for i in 0..n_down {
            let window = &window;
            segments.push(Box::new(move |st: &[Tensor]| {
                let blk = window
                    .stage_block(i)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                let (new_hidden, new_res) = match &*blk {
                    SwappableUNetBlock::Down(UNetDownBlock::Basic(b)) => {
                        b.forward(&st[0], Some(emb))?
                    }
                    SwappableUNetBlock::Down(UNetDownBlock::CrossAttn(b)) => {
                        b.forward(&st[0], Some(emb), Some(ehs))?
                    }
                    _ => unreachable!("down slot index"),
                };
                let mut out = Vec::with_capacity(st.len() + new_res.len());
                out.push(new_hidden);
                out.extend_from_slice(&st[1..]);
                out.extend(new_res);
                Ok(out)
            }));
        }

        {
            let window = &window;
            segments.push(Box::new(move |st: &[Tensor]| {
                let blk = window
                    .stage_block(n_down)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                let new_hidden = match &*blk {
                    SwappableUNetBlock::Mid(b) => b.forward(&st[0], Some(emb), Some(ehs))?,
                    _ => unreachable!("mid slot index"),
                };
                let mut out = Vec::with_capacity(st.len());
                out.push(new_hidden);
                out.extend_from_slice(&st[1..]);
                Ok(out)
            }));
        }

        for j in 0..n_up {
            let window = &window;
            let slot_idx = n_down + 1 + j;
            let n_skips = match &self.up_blocks[j] {
                UNetUpBlock::Basic(b) => b.resnets.len(),
                UNetUpBlock::CrossAttn(b) => b.upblock.resnets.len(),
            };
            segments.push(Box::new(move |st: &[Tensor]| {
                let blk = window
                    .stage_block(slot_idx)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                let res = &st[1..];
                let split = res.len() - n_skips;
                let res_for_block = &res[split..];
                let new_hidden = match &*blk {
                    SwappableUNetBlock::Up(UNetUpBlock::Basic(b)) => {
                        b.forward(&st[0], res_for_block, Some(emb), None)?
                    }
                    SwappableUNetBlock::Up(UNetUpBlock::CrossAttn(b)) => {
                        b.forward(&st[0], res_for_block, Some(emb), None, Some(ehs))?
                    }
                    _ => unreachable!("up slot index"),
                };
                let mut out = Vec::with_capacity(1 + split);
                out.push(new_hidden);
                out.extend_from_slice(&res[..split]);
                Ok(out)
            }));
        }

        segments.push(Box::new(|st: &[Tensor]| {
            let pred = self.head_out(&st[0])?;
            let loss = compute_loss(&pred).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            Ok(vec![loss])
        }));

        let (loss, mut grads, input_cotangents, diag) = checkpointed_backward_with_block_swap(
            &window,
            &segments,
            &[h0.clone(), h0.clone()],
            vars,
        )?;

        if h0.track_op() {
            let cot_sum = input_cotangents[0]
                .detach()
                .add(&input_cotangents[1].detach())?;
            let up_grads = h0.mul(&cot_sum)?.sum_all()?.backward()?;
            for v in vars {
                if let Some(g) = up_grads.get(v.as_tensor()) {
                    if let Some(existing) = grads.get(v.as_tensor()) {
                        let sum = existing.add(g)?;
                        grads.insert(v.as_tensor(), sum);
                    } else {
                        grads.insert(v.as_tensor(), g.clone());
                    }
                }
            }
        }

        Ok((loss, grads, diag))
    }
}

/// InstantID inference surface on the vendored SDXL UNet (sc-5491, epic 5480): the SDXL
/// `add_embedding` the plain forward omits, the decoupled IP-Adapter cross-attention install +
/// per-generation token set, and the ControlNet-residual forward. All additive — the training / stock
/// `forward` is untouched (the IP branch is inert until installed + set, and `add_embedding` is `None`).
impl UNet2DConditionModel {
    /// Load the SDXL `add_embedding` (`get_aug_embed`) for the InstantID path: the vendored UNet's
    /// plain time embedding omits the pooled-text + `time_ids` micro-conditioning the SDXL identity
    /// render needs. `vs` is the UNet `VarBuilder` (the `add_embedding.*` keys are in the stock SDXL
    /// `unet/` checkpoint); `addition_time_embed_dim` is 256 and `projection_input_dim` is diffusers
    /// `projection_class_embeddings_input_dim` (2816 = pooled 1280 + 6·256).
    pub fn with_add_embedding(
        mut self,
        vs: nn::VarBuilder,
        addition_time_embed_dim: usize,
        projection_input_dim: usize,
    ) -> Result<Self> {
        let time_embed_dim = self.config.blocks[0].out_channels * 4;
        self.add_time_proj = Some(Timesteps::new(
            addition_time_embed_dim,
            self.config.flip_sin_to_cos,
            self.config.freq_shift,
        ));
        self.add_embedding = Some(TimestepEmbedding::new(
            vs.pp("add_embedding"),
            projection_input_dim,
            time_embed_dim,
        )?);
        self.addition_time_embed_dim = addition_time_embed_dim;
        Ok(self)
    }

    /// The SDXL time + `add_embedding` (`get_aug_embed`): `time_embedding(time_proj(t)) +
    /// add_embedding(cat[pooled, add_time_proj(time_ids)])`. Errors if `add_embedding` is not loaded.
    fn instantid_temb(
        &self,
        timestep: f64,
        text_emb: &Tensor,
        time_ids: &Tensor,
        xs: &Tensor,
    ) -> Result<Tensor> {
        let (add_time_proj, add_embedding) = match (&self.add_time_proj, &self.add_embedding) {
            (Some(p), Some(e)) => (p, e),
            _ => {
                return Err(candle_core::Error::Msg(
                    "instantid: UNet add_embedding not loaded (call with_add_embedding)".into(),
                ))
            }
        };
        let bsize = xs.dim(0)?;
        let emb = (Tensor::ones(bsize, xs.dtype(), xs.device())? * timestep)?;
        let emb = self
            .time_embedding
            .forward(&self.time_proj.forward(&emb)?)?;
        let (b, l) = time_ids.dims2()?;
        let time_embeds = add_time_proj
            .forward(&time_ids.flatten_all()?)?
            .reshape((b, l * self.addition_time_embed_dim))?;
        let add_embeds = Tensor::cat(&[text_emb, &time_embeds], 1)?;
        let aug = add_embedding.forward(&add_embeds)?;
        emb + aug
    }

    /// InstantID inference forward: the SDXL UNet with the `add_embedding` micro-conditioning
    /// (`text_emb` pooled + `time_ids`), the decoupled IP-Adapter cross-attention (active once
    /// [`set_ip_context`](Self::set_ip_context) has set the face tokens), and the optional IdentityNet /
    /// OpenPose ControlNet residuals. Reuses the shared `run_blocks`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_instantid(
        &self,
        xs: &Tensor,
        timestep: f64,
        encoder_hidden_states: &Tensor,
        text_emb: &Tensor,
        time_ids: &Tensor,
        down_block_additional_residuals: Option<&[Tensor]>,
        mid_block_additional_residual: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_instantid_nag(
            xs,
            timestep,
            encoder_hidden_states,
            text_emb,
            time_ids,
            down_block_additional_residuals,
            mid_block_additional_residual,
            None,
        )
    }

    /// [`forward_instantid`](Self::forward_instantid) with the NAG negative text bound on every text
    /// cross-attention. `encoder_hidden_states`, `text_emb` and `time_ids` stay the positive
    /// conditioning; with `nag = None` this is exactly `forward_instantid`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_instantid_nag(
        &self,
        xs: &Tensor,
        timestep: f64,
        encoder_hidden_states: &Tensor,
        text_emb: &Tensor,
        time_ids: &Tensor,
        down_block_additional_residuals: Option<&[Tensor]>,
        mid_block_additional_residual: Option<&Tensor>,
        nag: Option<&NagText>,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let emb = self.instantid_temb(timestep, text_emb, time_ids, xs)?;
        self.run_blocks(
            xs,
            &emb,
            encoder_hidden_states,
            down_block_additional_residuals,
            mid_block_additional_residual,
            nag,
        )
    }

    /// Install the IP-Adapter decoupled K/V `pairs` into the cross-attentions in the diffusers
    /// `attn_processors` order (down → up → mid; see `visit_cross_attn_mut`)
    /// — 70 pairs for SDXL. Errors on a count mismatch (too few or too many) rather than silently
    /// leaving cross-attentions un-/over-installed.
    pub fn install_ip_adapter<P: Into<candle_nn::Linear>>(
        &mut self,
        pairs: Vec<(P, P)>,
    ) -> Result<()> {
        let mut pairs = pairs.into_iter();
        self.visit_spatial_transformers_mut(&mut |st| st.install_ip_from_iter(&mut pairs))?;
        if pairs.next().is_some() {
            return Err(candle_core::Error::Msg(
                "ip_adapter: more K/V pairs than UNet cross-attentions".into(),
            ));
        }
        Ok(())
    }

    /// Set (or clear, with `None`) the IP tokens + scale on every cross-attention. Constant across the
    /// denoise, so call once per generation before the loop; `forward_instantid` then runs the decoupled
    /// branch. `None` reverts to plain SDXL.
    pub fn set_ip_context(&mut self, tokens: Option<&Tensor>, scale: f64) -> Result<()> {
        self.visit_spatial_transformers_mut(&mut |st| st.set_ip_all(tokens, scale))
    }

    fn visit_spatial_transformers_mut(
        &mut self,
        f: &mut dyn FnMut(&mut super::attention::SpatialTransformer) -> Result<()>,
    ) -> Result<()> {
        for db in self.down_blocks.iter_mut() {
            if let UNetDownBlock::CrossAttn(b) = db {
                b.visit_spatial_transformers_mut(f)?;
            }
        }
        for ub in self.up_blocks.iter_mut() {
            if let UNetUpBlock::CrossAttn(b) = ub {
                b.visit_spatial_transformers_mut(f)?;
            }
        }
        self.mid_block.visit_spatial_transformers_mut(f)?;
        Ok(())
    }

    fn visit_attention_mut(
        &mut self,
        f: &mut dyn FnMut(&mut CrossAttention) -> Result<()>,
    ) -> Result<()> {
        for db in self.down_blocks.iter_mut() {
            if let UNetDownBlock::CrossAttn(b) = db {
                b.visit_attention_mut(f)?;
            }
        }
        for ub in self.up_blocks.iter_mut() {
            if let UNetUpBlock::CrossAttn(b) = ub {
                b.visit_attention_mut(f)?;
            }
        }
        self.mid_block.visit_attention_mut(f)?;
        Ok(())
    }
}

#[cfg(test)]
mod instantid_tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::{VarBuilder, VarMap};

    /// A tiny SDXL-shaped config: one basic + one cross-attn down block, cross-attn mid, mirrored up.
    /// Cross-attns: down1 (1) + mid (1) + up0 (2) = 4 — so the IP install consumes 4 pairs.
    fn tiny_cfg() -> UNet2DConditionModelConfig {
        UNet2DConditionModelConfig {
            center_input_sample: false,
            flip_sin_to_cos: true,
            freq_shift: 0.,
            blocks: vec![
                BlockConfig {
                    out_channels: 32,
                    use_cross_attn: None,
                    attention_head_dim: 8,
                },
                BlockConfig {
                    out_channels: 64,
                    use_cross_attn: Some(1),
                    attention_head_dim: 8,
                },
            ],
            layers_per_block: 1,
            downsample_padding: 1,
            mid_block_scale_factor: 1.,
            norm_num_groups: 32,
            norm_eps: 1e-5,
            cross_attention_dim: 16,
            use_linear_projection: false,
        }
    }

    fn maxdiff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn forward_instantid_folds_add_embedding_and_threads_ip() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let cfg = tiny_cfg();

        // Without `with_add_embedding`, the InstantID forward errors loudly (no silent plain-time path).
        let bare = UNet2DConditionModel::new(vb.clone(), 4, 4, false, cfg.clone()).unwrap();
        let (b, dev_ref) = (2usize, &dev);
        let x = Tensor::randn(0f32, 1f32, (b, 4, 16, 16), dev_ref).unwrap();
        let ehs = Tensor::randn(0f32, 1f32, (b, 5, 16), dev_ref).unwrap();
        let pooled = Tensor::randn(0f32, 1f32, (b, 16), dev_ref).unwrap();
        let time_ids = Tensor::randn(0f32, 1f32, (b, 2), dev_ref).unwrap();
        assert!(bare
            .forward_instantid(&x, 500.0, &ehs, &pooled, &time_ids, None, None)
            .is_err());

        // pooled(16) + time_ids_len(2)·addition_time_embed_dim(8) = 32.
        let mut unet = UNet2DConditionModel::new(vb.clone(), 4, 4, false, cfg)
            .unwrap()
            .with_add_embedding(vb, 8, 32)
            .unwrap();

        // The InstantID forward folds in the (random, nonzero) add_embedding, so it differs from the
        // plain time-only `forward`; its shape matches the latents.
        let base = unet
            .forward_instantid(&x, 500.0, &ehs, &pooled, &time_ids, None, None)
            .unwrap();
        assert_eq!(base.dims(), &[b, 4, 16, 16]);
        let plain = unet.forward(&x, 500.0, &ehs).unwrap();
        assert!(
            maxdiff(&base, &plain) > 1e-4,
            "add_embedding must change the time embedding vs the plain forward"
        );

        // Install one K/V pair per cross-attn (inner 64, cross_attention_dim 16) + set tokens.
        let pair = || {
            (
                Tensor::randn(0f32, 1f32, (64, 16), &dev).unwrap(),
                Tensor::randn(0f32, 1f32, (64, 16), &dev).unwrap(),
            )
        };
        unet.install_ip_adapter(vec![pair(), pair(), pair(), pair()])
            .unwrap();
        let ip_tokens = Tensor::randn(0f32, 1f32, (b, 3, 16), &dev).unwrap();
        unet.set_ip_context(Some(&ip_tokens), 0.8).unwrap();
        let with_ip = unet
            .forward_instantid(&x, 500.0, &ehs, &pooled, &time_ids, None, None)
            .unwrap();
        assert!(
            maxdiff(&with_ip, &base) > 1e-4,
            "the decoupled IP branch must change the output once installed + set"
        );

        // Clearing the tokens reverts to the no-IP InstantID output.
        unet.set_ip_context(None, 0.0).unwrap();
        let cleared = unet
            .forward_instantid(&x, 500.0, &ehs, &pooled, &time_ids, None, None)
            .unwrap();
        assert!(
            maxdiff(&cleared, &base) < 1e-6,
            "clearing the IP tokens reverts to the no-IP output"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED unet::unet_2d::instantid_tests::forward_instantid_folds_add_embedding_and_threads_ip");
    }

    /// An install with the wrong number of K/V pairs (too few / too many) errors rather than leaving
    /// cross-attentions un-/over-installed.
    #[test]
    fn install_ip_adapter_rejects_pair_count_mismatch() {
        let dev = Device::Cpu;
        let vb = VarBuilder::from_varmap(&VarMap::new(), DType::F32, &dev);
        let pair = || {
            (
                Tensor::randn(0f32, 1f32, (64, 16), &dev).unwrap(),
                Tensor::randn(0f32, 1f32, (64, 16), &dev).unwrap(),
            )
        };
        let mut unet = UNet2DConditionModel::new(vb, 4, 4, false, tiny_cfg()).unwrap();
        assert!(unet.install_ip_adapter(vec![pair(), pair()]).is_err()); // too few (needs 4)
        let mut unet2 = UNet2DConditionModel::new(
            VarBuilder::from_varmap(&VarMap::new(), DType::F32, &dev),
            4,
            4,
            false,
            tiny_cfg(),
        )
        .unwrap();
        assert!(unet2
            .install_ip_adapter(vec![pair(), pair(), pair(), pair(), pair()])
            .is_err()); // too many
    }

    /// sc-11679: the additive-LoRA walk (`visit_lora_mut`, driving both the trainer's target
    /// enumeration and the packed-tier `install_additive`) now reaches the time-embedding heads and
    /// every resnet `time_emb_proj`, not just the attention / FF projections — so a LoRA targeting the
    /// timestep / micro-conditioning surface installs additively instead of being reported skipped.
    #[test]
    fn additive_surface_reaches_time_embedding_and_resnet_time_emb_proj() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        use candle_gen::train::lora::{build_lora_targets, save_lora_peft, SDXL_PEFT_PREFIX};
        use std::collections::{BTreeMap, HashMap};

        let dev = Device::Cpu;
        let vb = VarBuilder::from_varmap(&VarMap::new(), DType::F32, &dev);
        // pooled(16) + time_ids_len(2)·addition_time_embed_dim(8) = 32 — load `add_embedding` too so its
        // head joins the walk (the InstantID inference surface).
        let mut unet = UNet2DConditionModel::new(vb.clone(), 4, 4, false, tiny_cfg())
            .unwrap()
            .with_add_embedding(vb, 8, 32)
            .unwrap();

        // (1) The widened walk reaches the time-embedding + add_embedding heads and the resnet timestep
        // projections across Basic + cross-attn blocks and the mid block — while keeping the attention
        // surface (no regression).
        let paths = unet.lora_target_paths().unwrap();
        for want in [
            "time_embedding.linear_1",
            "time_embedding.linear_2",
            "add_embedding.linear_1",
            "add_embedding.linear_2",
            "down_blocks.0.resnets.0.time_emb_proj", // Basic (non-cross-attn) down block
            "mid_block.resnets.0.time_emb_proj",     // mid block lead resnet
        ] {
            assert!(
                paths.iter().any(|p| p == want),
                "widened visit_lora_mut must reach `{want}` (got {paths:?})"
            );
        }
        assert!(
            paths.iter().any(|p| p.ends_with(".attn1.to_q")),
            "the attention surface must still be visited"
        );

        // (2) End-to-end: a LoRA authored over those leaves (via the real trainer save path, so the dims
        // are correct by construction) installs additively on a fresh UNet — every target `applied`, none
        // reported as a `skipped_target`.
        let targets = vec!["time_emb_proj".to_string(), "linear_1".to_string()];
        let set = build_lora_targets(&mut unet, &targets, 2, 4.0, 7, &dev).unwrap();
        for (i, v) in set.vars.iter().enumerate() {
            if i % 2 == 1 {
                // force each B factor nonzero so ΔW ≠ 0
                v.set(&Tensor::randn(0f32, 1f32, v.as_tensor().dims(), &dev).unwrap())
                    .unwrap();
            }
        }
        let file_tmp = tempfile::tempdir().unwrap();
        let file = file_tmp.path().join("sc11679_time_surface.safetensors");
        save_lora_peft(&set, SDXL_PEFT_PREFIX, &HashMap::new(), &file).unwrap();

        let vb2 = VarBuilder::from_varmap(&VarMap::new(), DType::F32, &dev);
        let mut fresh = UNet2DConditionModel::new(vb2.clone(), 4, 4, false, tiny_cfg())
            .unwrap()
            .with_add_embedding(vb2, 8, 32)
            .unwrap();
        let report = crate::adapters::install_additive(
            &mut fresh,
            &[AdapterSpec::new(file.clone(), 1.0, AdapterKind::Lora)],
            &BTreeMap::new(), // PEFT keys resolve without a kohya table
            &dev,
        )
        .unwrap();
        std::fs::remove_file(&file).ok();
        assert_eq!(
            report.applied,
            set.len(),
            "every time-surface target must install additively"
        );
        assert!(
            report.skipped_targets.is_empty(),
            "no time-surface target may be reported skipped: {:?}",
            report.skipped_targets
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_streamed_unet_and_chunked_attention_parity() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let resident = UNet2DConditionModel::new(vb, 4, 4, false, cfg.clone()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sdxl_unet_tiny.safetensors");
        vm.save(&path).unwrap();

        let source = std::sync::Arc::new(super::super::attention::SpatialTransformerStreamSource {
            files: vec![path.clone()],
            dtype: DType::F32,
            device: dev.clone(),
            group_size: 64,
            window_size: 1,
        });
        let streamed =
            super::super::attention::with_spatial_transformer_stream_source(Some(source), || {
                // SAFETY: freshly written temp safetensors owned by this test.
                let vb_s = unsafe {
                    VarBuilder::from_mmaped_safetensors(&[path.as_path()], DType::F32, &dev)
                }
                .unwrap();
                UNet2DConditionModel::new(vb_s, 4, 4, false, cfg.clone())
            })
            .unwrap();

        let x = Tensor::randn(0f32, 0.5f32, (1, 4, 16, 16), &dev).unwrap();
        let ehs = Tensor::randn(0f32, 0.5f32, (1, 5, 16), &dev).unwrap();
        let want = resident.forward(&x, 500.0, &ehs).unwrap();
        let mem = candle_gen::gen_core::GenerationMemory {
            chunk_attention: true,
            attention_chunk_size: Some(64),
            ..Default::default()
        };
        let got =
            crate::with_attention_memory(Some(mem), || streamed.forward(&x, 500.0, &ehs)).unwrap();
        let diff = maxdiff(&want, &got);
        assert!(
            diff < 1e-5,
            "sdxl resident vs streamed+chunked max_diff={diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED unet::unet_2d::instantid_tests::resident_vs_optimized_streamed_unet_and_chunked_attention_parity");
    }
}
