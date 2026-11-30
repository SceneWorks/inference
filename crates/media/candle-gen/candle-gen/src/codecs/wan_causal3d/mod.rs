//! Shared parametric causal 3-D (and folded 2-D) Wan-lineage latent codec on Candle (`ENG-10` /
//! `COMP-2` / `MEM-1` / `BACK-4`).
//!
//! Covers all four shipped Wan causal VAE parameterizations behind [`LatentCodec`] and
//! [`LatentDecoder`]:
//! - **Wan 2.1 z16** (`wan2_2_t2v_14b`, `wan2_2_i2v_14b`, `wan_vace`, `bernini`, `scail2`): causal
//!   streaming NCTHW decoder/encoder, non-residual stages, optional BF16 decode with F32 norm/softmax.
//! - **Wan 2.2 z48** (`wan2_2_ti2v_5b`): causal streaming NCTHW residual VAE (`DupUp3D`/`AvgDown3D`),
//!   2x2 spatial patchify/unpatchify (16x total spatial compression).
//! - **Qwen-Image z16** (`qwen-image`, `krea`, `anima`): 2-D folded single-frame NCHW codec using the
//!   last causal depth tap (`budgeted Conv2d`), shared `sdpa_budgeted_flat` mid-attention, and
//!   head-once tail-blended high-resolution decode.
//! - **Qwen-Image 2.1 RGBA z64** (`qwen-image-2-1`): 2-D folded NCHW residual codec (`AvgDown`/`DupUp`)
//!   with 4-channel RGBA output and white-composited [`LatentCodec`]/[`LatentDecoder`] RGB paths.

pub mod blocks;
pub mod config;

use candle_core::{DType, Device, Result as CoreResult, Tensor};
use candle_nn::VarBuilder;
use gen_core::tiling::TilingConfig;
#[cfg(test)]
use gen_core::tiling::VaeTiling;
use gen_core::{CancelFlag, LatentSpace};

pub use blocks::{
    chunked_conv2d, chunked_conv2d_budgeted, guard_dense, norm_silu_conv,
    preflight_streaming_decode, rgba_to_rgb_over_white, run_streaming_chunks,
    set_mutate_pad_side_for_test, to_core_error, AvgDown2d, AvgDown3d, CausalConv3d, CausalCtx,
    ChanNorm, DupUp2d, DupUp3d, FoldedConv2d, FrameConv2d, MidAttn2d, Resample2d, Resnet2d,
    StageTrace, WanAttn3d, WanResnet3d, WanSpatialDown3d, WanTemporalDown3d, WanUpsampler3d,
    WAN_IM2COL_BUDGET,
};
pub use config::{ChanNormStyle, WanCausal3dConfig, WanCausal3dVariant};

use super::LatentCodec;
use crate::{vae_tiling, CandleError as Error, LatentDecoder, Result};
use gen_core::latent_codec::TilingLaw;

/// Output side (px) above which a monolithic Qwen-Image decode overflows Candle's u32 im2col launch.
pub const QWEN_DECODE_TILE_ABOVE_PX: usize = 1536;

enum DownLayer3d {
    Res(WanResnet3d),
    FlatDown {
        spatial: WanSpatialDown3d,
        temporal: Option<WanTemporalDown3d>,
    },
    ResidualDown {
        shortcut: AvgDown3d,
        resnets: Vec<WanResnet3d>,
        spatial: Option<WanSpatialDown3d>,
        temporal: Option<WanTemporalDown3d>,
    },
}

impl DownLayer3d {
    fn forward(&self, x: &Tensor, ctx: &CausalCtx) -> CoreResult<Tensor> {
        match self {
            DownLayer3d::Res(r) => r.forward(x, ctx),
            DownLayer3d::FlatDown { spatial, temporal } => {
                let h = spatial.forward(x)?;
                match temporal {
                    Some(t) => t.forward(&h, ctx),
                    None => Ok(h),
                }
            }
            DownLayer3d::ResidualDown {
                shortcut,
                resnets,
                spatial,
                temporal,
            } => {
                let sc = shortcut.forward(x)?;
                let mut h = x.clone();
                for r in resnets {
                    h = r.forward(&h, ctx)?;
                }
                if let Some(s) = spatial {
                    h = s.forward(&h)?;
                }
                if let Some(t) = temporal {
                    h = t.forward(&h, ctx)?;
                }
                h + sc
            }
        }
    }

    fn reset_cache(&self) {
        match self {
            DownLayer3d::Res(r) => r.reset_cache(),
            DownLayer3d::FlatDown { temporal, .. } => {
                if let Some(t) = temporal {
                    t.reset_cache();
                }
            }
            DownLayer3d::ResidualDown {
                resnets, temporal, ..
            } => {
                for r in resnets {
                    r.reset_cache();
                }
                if let Some(t) = temporal {
                    t.reset_cache();
                }
            }
        }
    }
}

struct UpBlock3d {
    resnets: Vec<WanResnet3d>,
    upsampler: Option<WanUpsampler3d>,
    dup: Option<DupUp3d>,
}

impl UpBlock3d {
    fn forward(&self, x: &Tensor, ctx: &CausalCtx) -> CoreResult<Tensor> {
        let x_copy = x.clone();
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward(&h, ctx)?;
        }
        if let Some(up) = &self.upsampler {
            h = up.forward(&h, ctx)?;
        }
        if let Some(dup) = &self.dup {
            h = (h + dup.forward(&x_copy, ctx)?)?;
        }
        Ok(h)
    }

    fn reset_cache(&self) {
        for r in &self.resnets {
            r.reset_cache();
        }
        if let Some(up) = &self.upsampler {
            up.reset_cache();
        }
    }
}

struct Encoder3d {
    conv_in: CausalConv3d,
    down_blocks: Vec<DownLayer3d>,
    mid_resnet0: WanResnet3d,
    mid_attn: WanAttn3d,
    mid_resnet1: WanResnet3d,
    norm_out: ChanNorm,
    conv_out: CausalConv3d,
    quant_conv: CausalConv3d,
}

impl Encoder3d {
    fn load(cfg: &WanCausal3dConfig, vb: &VarBuilder) -> Result<Self> {
        let g = cfg.guard_dense;
        let enc = vb.pp("encoder");
        match cfg.variant {
            WanCausal3dVariant::Wan21 => {
                let b = cfg.base_dim;
                let stage_dim = [b, b * 2, b * 4, b * 4];
                let temporal_down = [false, true, true];
                let conv_in = CausalConv3d::load(3, b, (3, 3, 3), g, enc.pp("conv_in"))?;
                let mut down_blocks = Vec::new();
                let mut idx = 0usize;
                for (s, &out_d) in stage_dim.iter().enumerate() {
                    let in_d = if s == 0 { b } else { stage_dim[s - 1] };
                    for j in 0..cfg.num_res_blocks {
                        let rin = if j == 0 { in_d } else { out_d };
                        down_blocks.push(DownLayer3d::Res(WanResnet3d::load(
                            rin,
                            out_d,
                            g,
                            enc.pp("down_blocks").pp(idx),
                        )?));
                        idx += 1;
                    }
                    if s < 3 {
                        let db = enc.pp("down_blocks").pp(idx);
                        let spatial =
                            WanSpatialDown3d::load(out_d, out_d, g, db.pp("resample").pp("1"))?;
                        let temporal = if temporal_down[s] {
                            Some(WanTemporalDown3d::load(
                                out_d,
                                out_d,
                                g,
                                db.pp("time_conv"),
                            )?)
                        } else {
                            None
                        };
                        down_blocks.push(DownLayer3d::FlatDown { spatial, temporal });
                        idx += 1;
                    }
                }
                let mid = enc.pp("mid_block");
                let mid_dim = b * 4;
                Ok(Self {
                    conv_in,
                    down_blocks,
                    mid_resnet0: WanResnet3d::load(mid_dim, mid_dim, g, mid.pp("resnets").pp("0"))?,
                    mid_attn: WanAttn3d::load(mid_dim, g, mid.pp("attentions").pp("0"))?,
                    mid_resnet1: WanResnet3d::load(mid_dim, mid_dim, g, mid.pp("resnets").pp("1"))?,
                    norm_out: ChanNorm::load(
                        mid_dim,
                        ChanNormStyle::WanClamped,
                        enc.pp("norm_out"),
                    )?,
                    conv_out: CausalConv3d::load(
                        mid_dim,
                        2 * cfg.z_dim,
                        (3, 3, 3),
                        g,
                        enc.pp("conv_out"),
                    )?,
                    quant_conv: CausalConv3d::load(
                        2 * cfg.z_dim,
                        2 * cfg.z_dim,
                        (1, 1, 1),
                        g,
                        vb.pp("quant_conv"),
                    )?,
                })
            }
            WanCausal3dVariant::Wan22 => {
                let eb = cfg.base_dim;
                let dims = [eb, eb, eb * 2, eb * 4, eb * 4];
                let temporal = [false, true, true, false];
                let in_c = cfg.out_channels * cfg.spatial_patch_size * cfg.spatial_patch_size;
                let conv_in = CausalConv3d::load(in_c, dims[0], (3, 3, 3), g, enc.pp("conv_in"))?;
                let mut down_blocks = Vec::with_capacity(4);
                for i in 0..4 {
                    let db = enc.pp("down_blocks").pp(i);
                    let mut resnets = Vec::with_capacity(cfg.num_res_blocks);
                    let mut cur = dims[i];
                    for j in 0..cfg.num_res_blocks {
                        resnets.push(WanResnet3d::load(
                            cur,
                            dims[i + 1],
                            g,
                            db.pp("resnets").pp(j),
                        )?);
                        cur = dims[i + 1];
                    }
                    let down = i != 3;
                    down_blocks.push(DownLayer3d::ResidualDown {
                        shortcut: AvgDown3d::new(
                            dims[i],
                            dims[i + 1],
                            if temporal[i] { 2 } else { 1 },
                            if down { 2 } else { 1 },
                        ),
                        resnets,
                        spatial: if down {
                            Some(WanSpatialDown3d::load(
                                dims[i + 1],
                                dims[i + 1],
                                g,
                                db.pp("downsampler").pp("resample").pp("1"),
                            )?)
                        } else {
                            None
                        },
                        temporal: if down && temporal[i] {
                            Some(WanTemporalDown3d::load(
                                dims[i + 1],
                                dims[i + 1],
                                g,
                                db.pp("downsampler").pp("time_conv"),
                            )?)
                        } else {
                            None
                        },
                    });
                }
                let mid = enc.pp("mid_block");
                let mid_dim = dims[4];
                Ok(Self {
                    conv_in,
                    down_blocks,
                    mid_resnet0: WanResnet3d::load(mid_dim, mid_dim, g, mid.pp("resnets").pp("0"))?,
                    mid_attn: WanAttn3d::load(mid_dim, g, mid.pp("attentions").pp("0"))?,
                    mid_resnet1: WanResnet3d::load(mid_dim, mid_dim, g, mid.pp("resnets").pp("1"))?,
                    norm_out: ChanNorm::load(
                        mid_dim,
                        ChanNormStyle::WanClamped,
                        enc.pp("norm_out"),
                    )?,
                    conv_out: CausalConv3d::load(
                        mid_dim,
                        2 * cfg.z_dim,
                        (3, 3, 3),
                        g,
                        enc.pp("conv_out"),
                    )?,
                    quant_conv: CausalConv3d::load(
                        2 * cfg.z_dim,
                        2 * cfg.z_dim,
                        (1, 1, 1),
                        g,
                        vb.pp("quant_conv"),
                    )?,
                })
            }
            _ => unreachable!("Encoder3d only constructed for 3-D variants"),
        }
    }

    fn forward_chunk(&self, x: &Tensor, ctx: &CausalCtx) -> Result<Tensor> {
        let mut h = self.conv_in.forward(x, ctx)?;
        for layer in &self.down_blocks {
            h = layer.forward(&h, ctx)?;
        }
        h = self.mid_resnet0.forward(&h, ctx)?;
        h = self.mid_attn.forward(&h)?;
        h = self.mid_resnet1.forward(&h, ctx)?;
        Ok(norm_silu_conv(&self.norm_out, &self.conv_out, &h, ctx)?)
    }

    fn reset_cache(&self) {
        self.conv_in.reset_cache();
        for layer in &self.down_blocks {
            layer.reset_cache();
        }
        self.mid_resnet0.reset_cache();
        self.mid_resnet1.reset_cache();
        self.conv_out.reset_cache();
        self.quant_conv.reset_cache();
    }
}

struct Decoder3d {
    post_quant_conv: CausalConv3d,
    conv_in: CausalConv3d,
    mid_resnet0: WanResnet3d,
    mid_attn: WanAttn3d,
    mid_resnet1: WanResnet3d,
    up_blocks: Vec<UpBlock3d>,
    norm_out: ChanNorm,
    conv_out: CausalConv3d,
}

impl Decoder3d {
    fn load(cfg: &WanCausal3dConfig, vb: &VarBuilder) -> Result<Self> {
        let g = cfg.guard_dense;
        let z = cfg.z_dim;
        let post_quant_conv = CausalConv3d::load(z, z, (1, 1, 1), g, vb.pp("post_quant_conv"))?;
        let dec = vb.pp("decoder");
        let b = cfg.decoder_base_dim;
        let is_residual = cfg.variant == WanCausal3dVariant::Wan22;
        let dims = [b * 4, b * 4, b * 4, b * 2, b];
        let temporal = [true, true, false, false];
        let conv_in = CausalConv3d::load(z, dims[0], (3, 3, 3), g, dec.pp("conv_in"))?;
        let mid = dec.pp("mid_block");
        let mid_resnet0 = WanResnet3d::load(dims[0], dims[0], g, mid.pp("resnets").pp("0"))?;
        let mid_attn = WanAttn3d::load(dims[0], g, mid.pp("attentions").pp("0"))?;
        let mid_resnet1 = WanResnet3d::load(dims[0], dims[0], g, mid.pp("resnets").pp("1"))?;

        let mut up_blocks = Vec::with_capacity(4);
        let mut block_in = dims[0];
        for i in 0..4 {
            let out_c = dims[i + 1];
            let has_up = i != 3;
            let ub = dec.pp("up_blocks").pp(i);
            let mut resnets = Vec::with_capacity(cfg.num_res_blocks + 1);
            let mut cur = block_in;
            for j in 0..(cfg.num_res_blocks + 1) {
                resnets.push(WanResnet3d::load(cur, out_c, g, ub.pp("resnets").pp(j))?);
                cur = out_c;
            }
            let (upsampler, dup, next_in) = if has_up {
                let (us_vb, resample_out, dup) = if is_residual {
                    let ft = if temporal[i] { 2 } else { 1 };
                    (
                        ub.pp("upsampler"),
                        out_c,
                        Some(DupUp3d::new(block_in, out_c, ft, 2)),
                    )
                } else {
                    (ub.pp("upsamplers").pp("0"), out_c / 2, None)
                };
                let resample =
                    FrameConv2d::load(out_c, resample_out, 3, 1, g, us_vb.pp("resample").pp("1"))?;
                let up = if temporal[i] {
                    WanUpsampler3d::Temporal {
                        time_conv: CausalConv3d::load(
                            out_c,
                            out_c * 2,
                            (3, 1, 1),
                            g,
                            us_vb.pp("time_conv"),
                        )?,
                        resample,
                    }
                } else {
                    WanUpsampler3d::Spatial { resample }
                };
                (Some(up), dup, resample_out)
            } else {
                (None, None, out_c)
            };
            up_blocks.push(UpBlock3d {
                resnets,
                upsampler,
                dup,
            });
            block_in = next_in;
        }
        let norm_out = ChanNorm::load(dims[4], ChanNormStyle::WanClamped, dec.pp("norm_out"))?;
        let conv_out = CausalConv3d::load(
            dims[4],
            cfg.conv_out_channels,
            (3, 3, 3),
            g,
            dec.pp("conv_out"),
        )?;
        Ok(Self {
            post_quant_conv,
            conv_in,
            mid_resnet0,
            mid_attn,
            mid_resnet1,
            up_blocks,
            norm_out,
            conv_out,
        })
    }

    fn forward(&self, z: &Tensor, ctx: &CausalCtx) -> Result<Tensor> {
        let mut h = self.post_quant_conv.forward(z, ctx)?;
        h = self.conv_in.forward(&h, ctx)?;
        h = self.mid_resnet0.forward(&h, ctx)?;
        h = self.mid_attn.forward(&h)?;
        h = self.mid_resnet1.forward(&h, ctx)?;
        for ub in &self.up_blocks {
            h = ub.forward(&h, ctx)?;
        }
        Ok(norm_silu_conv(&self.norm_out, &self.conv_out, &h, ctx)?)
    }

    fn reset_caches(&self) {
        self.post_quant_conv.reset_cache();
        self.conv_in.reset_cache();
        self.mid_resnet0.reset_cache();
        self.mid_resnet1.reset_cache();
        for ub in &self.up_blocks {
            ub.reset_cache();
        }
        self.conv_out.reset_cache();
    }
}

enum DownBlock2d {
    FlatRes(Resnet2d),
    FlatDown(Resample2d),
    ResidualStage {
        resnets: Vec<Resnet2d>,
        downsampler: Option<Resample2d>,
        shortcut: AvgDown2d,
    },
}

impl DownBlock2d {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            DownBlock2d::FlatRes(r) => r.forward(x),
            DownBlock2d::FlatDown(d) => d.forward(x),
            DownBlock2d::ResidualStage {
                resnets,
                downsampler,
                shortcut,
            } => {
                let mut y = x.clone();
                for r in resnets {
                    y = r.forward(&y)?;
                }
                if let Some(down) = downsampler {
                    y = down.forward(&y)?;
                }
                Ok((y + shortcut.forward(x)?)?)
            }
        }
    }
}

struct UpBlock2d {
    resnets: Vec<Resnet2d>,
    upsampler: Option<Resample2d>,
    shortcut: Option<DupUp2d>,
}

impl UpBlock2d {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut y = x.clone();
        for r in &self.resnets {
            y = r.forward(&y)?;
        }
        if let Some(up) = &self.upsampler {
            y = up.forward(&y)?;
        }
        match &self.shortcut {
            Some(dup) => Ok((y + dup.forward(x)?)?),
            None => Ok(y),
        }
    }
}

struct MidBlock2d {
    first: Resnet2d,
    attn: MidAttn2d,
    second: Resnet2d,
}

impl MidBlock2d {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.first.forward(x)?;
        let x = self.attn.forward(&x)?;
        self.second.forward(&x)
    }
}

struct Encoder2d {
    conv_in: FoldedConv2d,
    down_blocks: Vec<DownBlock2d>,
    mid: MidBlock2d,
    norm_out: ChanNorm,
    conv_out: FoldedConv2d,
    quant_conv: FoldedConv2d,
    emit_trace_stages: bool,
}

impl Encoder2d {
    fn load(cfg: &WanCausal3dConfig, vb: &VarBuilder) -> Result<Self> {
        let enc = vb.pp("encoder");
        match cfg.variant {
            WanCausal3dVariant::QwenImage => {
                let quant_conv =
                    FoldedConv2d::from_causal_depth_tap(32, 32, 1, 0, vb.pp("quant_conv"))?;
                let conv_in = FoldedConv2d::from_causal_depth_tap(3, 96, 3, 1, enc.pp("conv_in"))?;
                let schedule: [(bool, usize, usize); 11] = [
                    (false, 96, 96),
                    (false, 96, 96),
                    (true, 96, 96),
                    (false, 96, 192),
                    (false, 192, 192),
                    (true, 192, 192),
                    (false, 192, 384),
                    (false, 384, 384),
                    (true, 384, 384),
                    (false, 384, 384),
                    (false, 384, 384),
                ];
                let mut down_blocks = Vec::with_capacity(schedule.len());
                for (i, &(is_down, in_c, out_c)) in schedule.iter().enumerate() {
                    let dvb = enc.pp("down_blocks").pp(i);
                    if is_down {
                        down_blocks.push(DownBlock2d::FlatDown(Resample2d::load_qwen_image(
                            in_c, in_c, false, dvb,
                        )?));
                    } else {
                        down_blocks.push(DownBlock2d::FlatRes(Resnet2d::load_qwen_image(
                            in_c, out_c, dvb,
                        )?));
                    }
                }
                let mid_vb = enc.pp("mid_block");
                Ok(Self {
                    conv_in,
                    down_blocks,
                    mid: MidBlock2d {
                        first: Resnet2d::load_qwen_image(384, 384, mid_vb.pp("resnets").pp("0"))?,
                        attn: MidAttn2d::load_qwen_image(384, mid_vb.pp("attentions").pp("0"))?,
                        second: Resnet2d::load_qwen_image(384, 384, mid_vb.pp("resnets").pp("1"))?,
                    },
                    norm_out: ChanNorm::load(
                        384,
                        ChanNormStyle::QwenImageEpsilon,
                        enc.pp("norm_out"),
                    )?,
                    conv_out: FoldedConv2d::from_causal_depth_tap(
                        384,
                        32,
                        3,
                        1,
                        enc.pp("conv_out"),
                    )?,
                    quant_conv,
                    emit_trace_stages: false,
                })
            }
            WanCausal3dVariant::QwenImage21 => {
                let stage_count = stage_count(cfg)?;
                let dims: Vec<usize> = std::iter::once(1)
                    .chain(cfg.dim_mult.iter().copied())
                    .map(|m| cfg.base_dim * m)
                    .collect();
                let last = stage_count - 1;
                let mut down_blocks = Vec::with_capacity(stage_count);
                for i in 0..=last {
                    let prefix = format!("encoder.down_blocks.{i}");
                    let down = i != last;
                    let temporal = down && cfg.temporal_downsample[i];
                    let resnets = (0..cfg.num_res_blocks)
                        .map(|j| {
                            Resnet2d::load_qwen_image_2_1(vb, &format!("{prefix}.resnets.{j}"))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let downsampler = if down {
                        Some(Resample2d::load_qwen_image_2_1(
                            vb,
                            &format!("{prefix}.downsampler"),
                            false,
                        )?)
                    } else {
                        None
                    };
                    let (in_dim, out_dim) = (dims[i], dims[i + 1]);
                    let factor = if temporal { 2 } else { 1 } * if down { 4 } else { 1 };
                    if out_dim == 0 || (in_dim * factor) % out_dim != 0 {
                        return Err(Error::Msg(format!(
                            "qwen_image_2_1 vae: encoder stage {i}: {in_dim}·{factor} is not divisible by {out_dim}"
                        )));
                    }
                    down_blocks.push(DownBlock2d::ResidualStage {
                        resnets,
                        downsampler,
                        shortcut: AvgDown2d {
                            out_channels: out_dim,
                            temporal,
                            spatial: down,
                        },
                    });
                }
                Ok(Self {
                    conv_in: FoldedConv2d::from_strict_2d(vb, "encoder.conv_in", 1, 1)?,
                    down_blocks,
                    mid: MidBlock2d {
                        first: Resnet2d::load_qwen_image_2_1(vb, "encoder.mid_block.resnets.0")?,
                        attn: MidAttn2d::load_qwen_image_2_1(vb, "encoder.mid_block.attentions.0")?,
                        second: Resnet2d::load_qwen_image_2_1(vb, "encoder.mid_block.resnets.1")?,
                    },
                    norm_out: ChanNorm::load(0, ChanNormStyle::QwenImage21F32, enc.pp("norm_out"))?,
                    conv_out: FoldedConv2d::from_strict_2d(vb, "encoder.conv_out", 1, 1)?,
                    quant_conv: FoldedConv2d::from_strict_2d(vb, "quant_conv", 1, 0)?,
                    emit_trace_stages: true,
                })
            }
            _ => unreachable!("Encoder2d only constructed for folded 2-D variants"),
        }
    }

    fn forward_moments(&self, x: &Tensor, mut trace: StageTrace<'_>) -> Result<Tensor> {
        let mut h = self.conv_in.forward(x)?;
        if self.emit_trace_stages {
            trace.push("encoder/conv_in", &h)?;
        }
        for (i, block) in self.down_blocks.iter().enumerate() {
            h = block.forward(&h)?;
            if self.emit_trace_stages {
                trace.push(format!("encoder/down_block_{i}"), &h)?;
            }
        }
        h = self.mid.forward(&h)?;
        if self.emit_trace_stages {
            trace.push("encoder/mid_block", &h)?;
        }
        let h = self.conv_out.forward(&self.norm_out.forward(&h)?.silu()?)?;
        if self.emit_trace_stages {
            trace.push("encoder/conv_out", &h)?;
        }
        let moments = self.quant_conv.forward(&h)?;
        trace.push("quant_conv", &moments)?;
        Ok(moments)
    }
}

struct Decoder2d {
    post_quant_conv: FoldedConv2d,
    conv_in: FoldedConv2d,
    mid: MidBlock2d,
    up_blocks: Vec<UpBlock2d>,
    norm_out: ChanNorm,
    conv_out: FoldedConv2d,
    emit_trace_stages: bool,
}

impl Decoder2d {
    fn load(cfg: &WanCausal3dConfig, vb: &VarBuilder) -> Result<Self> {
        let dec = vb.pp("decoder");
        match cfg.variant {
            WanCausal3dVariant::QwenImage => {
                let post_quant_conv =
                    FoldedConv2d::from_causal_depth_tap(16, 16, 1, 0, vb.pp("post_quant_conv"))?;
                let conv_in =
                    FoldedConv2d::from_causal_depth_tap(16, 384, 3, 1, dec.pp("conv_in"))?;
                let mid_vb = dec.pp("mid_block");
                let mid = MidBlock2d {
                    first: Resnet2d::load_qwen_image(384, 384, mid_vb.pp("resnets").pp("0"))?,
                    attn: MidAttn2d::load_qwen_image(384, mid_vb.pp("attentions").pp("0"))?,
                    second: Resnet2d::load_qwen_image(384, 384, mid_vb.pp("resnets").pp("1"))?,
                };
                let up_cfg: [(usize, usize, Option<usize>); 4] = [
                    (384, 384, Some(192)),
                    (192, 384, Some(192)),
                    (192, 192, Some(96)),
                    (96, 96, None),
                ];
                let mut up_blocks = Vec::with_capacity(4);
                for (i, &(in_c, width, up_out)) in up_cfg.iter().enumerate() {
                    let ub = dec.pp("up_blocks").pp(i);
                    let mut resnets = Vec::with_capacity(3);
                    for j in 0..3 {
                        let rin = if j == 0 { in_c } else { width };
                        resnets.push(Resnet2d::load_qwen_image(
                            rin,
                            width,
                            ub.pp("resnets").pp(j),
                        )?);
                    }
                    let upsampler = match up_out {
                        Some(out) => Some(Resample2d::load_qwen_image(
                            width,
                            out,
                            true,
                            ub.pp("upsamplers").pp("0"),
                        )?),
                        None => None,
                    };
                    up_blocks.push(UpBlock2d {
                        resnets,
                        upsampler,
                        shortcut: None,
                    });
                }
                Ok(Self {
                    post_quant_conv,
                    conv_in,
                    mid,
                    up_blocks,
                    norm_out: ChanNorm::load(
                        96,
                        ChanNormStyle::QwenImageEpsilon,
                        dec.pp("norm_out"),
                    )?,
                    conv_out: FoldedConv2d::from_causal_depth_tap(96, 3, 3, 1, dec.pp("conv_out"))?,
                    emit_trace_stages: false,
                })
            }
            WanCausal3dVariant::QwenImage21 => {
                let stage_count = stage_count(cfg)?;
                let dims: Vec<usize> = std::iter::once(*cfg.dim_mult.last().unwrap_or(&1))
                    .chain(cfg.dim_mult.iter().rev().copied())
                    .map(|m| cfg.decoder_base_dim * m)
                    .collect();
                let temporal_upsample: Vec<bool> =
                    cfg.temporal_downsample.iter().rev().copied().collect();
                let last = stage_count - 1;
                let mut up_blocks = Vec::with_capacity(stage_count);
                for i in 0..=last {
                    let prefix = format!("decoder.up_blocks.{i}");
                    let up = i != last;
                    let temporal = up && temporal_upsample[i];
                    let resnets = (0..=cfg.num_res_blocks)
                        .map(|j| {
                            Resnet2d::load_qwen_image_2_1(vb, &format!("{prefix}.resnets.{j}"))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let (in_dim, out_dim) = (dims[i], dims[i + 1]);
                    let (upsampler, shortcut) = if up {
                        let factor = if temporal { 2 } else { 1 } * 4;
                        if in_dim == 0 || (out_dim * factor) % in_dim != 0 {
                            return Err(Error::Msg(format!(
                                "qwen_image_2_1 vae: decoder stage {i}: {out_dim}·{factor} is not divisible by {in_dim}"
                            )));
                        }
                        (
                            Some(Resample2d::load_qwen_image_2_1(
                                vb,
                                &format!("{prefix}.upsampler"),
                                true,
                            )?),
                            Some(DupUp2d {
                                in_channels: in_dim,
                                out_channels: out_dim,
                                temporal,
                            }),
                        )
                    } else {
                        (None, None)
                    };
                    up_blocks.push(UpBlock2d {
                        resnets,
                        upsampler,
                        shortcut,
                    });
                }
                Ok(Self {
                    post_quant_conv: FoldedConv2d::from_strict_2d(vb, "post_quant_conv", 1, 0)?,
                    conv_in: FoldedConv2d::from_strict_2d(vb, "decoder.conv_in", 1, 1)?,
                    mid: MidBlock2d {
                        first: Resnet2d::load_qwen_image_2_1(vb, "decoder.mid_block.resnets.0")?,
                        attn: MidAttn2d::load_qwen_image_2_1(vb, "decoder.mid_block.attentions.0")?,
                        second: Resnet2d::load_qwen_image_2_1(vb, "decoder.mid_block.resnets.1")?,
                    },
                    up_blocks,
                    norm_out: ChanNorm::load(0, ChanNormStyle::QwenImage21F32, dec.pp("norm_out"))?,
                    conv_out: FoldedConv2d::from_strict_2d(vb, "decoder.conv_out", 1, 1)?,
                    emit_trace_stages: true,
                })
            }
            _ => unreachable!("Decoder2d only constructed for folded 2-D variants"),
        }
    }

    fn forward_head_from_vae_space(&self, z: &Tensor, mut trace: StageTrace<'_>) -> Result<Tensor> {
        let z = self.post_quant_conv.forward(z)?;
        if self.emit_trace_stages {
            trace.push("post_quant_conv", &z)?;
        }
        let h = self.conv_in.forward(&z)?;
        if self.emit_trace_stages {
            trace.push("decoder/conv_in", &h)?;
        }
        let h = self.mid.forward(&h)?;
        if self.emit_trace_stages {
            trace.push("decoder/mid_block", &h)?;
        }
        Ok(h)
    }

    fn forward_tail(&self, head: &Tensor, mut trace: StageTrace<'_>) -> Result<Tensor> {
        let mut h = head.clone();
        for (i, ub) in self.up_blocks.iter().enumerate() {
            h = ub.forward(&h)?;
            if self.emit_trace_stages {
                trace.push(format!("decoder/up_block_{i}"), &h)?;
            }
        }
        let out = self.conv_out.forward(&self.norm_out.forward(&h)?.silu()?)?;
        if self.emit_trace_stages {
            trace.push("decoder/conv_out", &out)?;
        }
        Ok(out)
    }
}

fn stage_count(cfg: &WanCausal3dConfig) -> Result<usize> {
    if cfg.dim_mult.is_empty() {
        return Err(Error::Msg(
            "qwen_image_2_1 vae: `dim_mult` must name at least one stage".into(),
        ));
    }
    Ok(cfg.dim_mult.len())
}

enum CodecDecoder {
    Video3d(Box<Decoder3d>),
    Image2d(Box<Decoder2d>),
}

enum CodecEncoder {
    Video3d(Box<Encoder3d>),
    Image2d(Box<Encoder2d>),
}

/// Shared Candle implementation of the Wan-lineage causal 3-D and folded 2-D autoencoders behind
/// [`LatentCodec`] and [`LatentDecoder`].
pub struct WanCausal3d {
    cfg: WanCausal3dConfig,
    device: Device,
    dtype: DType,
    mean: Tensor,
    std: Tensor,
    decoder: Option<CodecDecoder>,
    encoder: Option<CodecEncoder>,
}

impl WanCausal3d {
    /// Construct a parameterized Wan causal codec from a `VarBuilder` and [`WanCausal3dConfig`].
    pub fn from_vb(cfg: WanCausal3dConfig, vb: VarBuilder) -> Result<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let z = cfg.z_dim;
        let is_video_3d = matches!(
            cfg.variant,
            WanCausal3dVariant::Wan21 | WanCausal3dVariant::Wan22
        );
        let (mean, std) = if is_video_3d {
            (
                Tensor::from_vec(cfg.latent_mean.clone(), (1, z, 1, 1, 1), &device)?,
                Tensor::from_vec(cfg.latent_std.clone(), (1, z, 1, 1, 1), &device)?,
            )
        } else {
            (
                Tensor::from_vec(cfg.latent_mean.clone(), (1, z, 1, 1), &device)?,
                Tensor::from_vec(cfg.latent_std.clone(), (1, z, 1, 1), &device)?,
            )
        };
        let decoder = if cfg.load_decoder {
            Some(if is_video_3d {
                CodecDecoder::Video3d(Box::new(Decoder3d::load(&cfg, &vb)?))
            } else {
                CodecDecoder::Image2d(Box::new(Decoder2d::load(&cfg, &vb)?))
            })
        } else {
            None
        };
        let encoder = if cfg.load_encoder {
            Some(if is_video_3d {
                CodecEncoder::Video3d(Box::new(Encoder3d::load(&cfg, &vb)?))
            } else {
                CodecEncoder::Image2d(Box::new(Encoder2d::load(&cfg, &vb)?))
            })
        } else {
            None
        };
        Ok(Self {
            cfg,
            device,
            dtype,
            mean,
            std,
            decoder,
            encoder,
        })
    }

    pub fn config(&self) -> &WanCausal3dConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Outermost decoder conv weight dtype (mirrors `QwenImage21Vae::weight_dtype`).
    pub fn weight_dtype(&self) -> Result<DType> {
        let dec = self
            .decoder
            .as_ref()
            .ok_or_else(|| Error::Msg("WanCausal3d: decoder not loaded".into()))?;
        Ok(match dec {
            CodecDecoder::Video3d(d) => d.conv_out.weight().dtype(),
            CodecDecoder::Image2d(d) => d.conv_out.weight().dtype(),
        })
    }

    pub fn drop_encoder(&mut self) {
        self.encoder = None;
    }

    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    /// `z_vae = z_denoiser * std + mean` in F32 (and optionally cast to decoder weight dtype).
    pub fn denormalize(&self, z: &Tensor) -> Result<Tensor> {
        let out = z
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.std)?
            .broadcast_add(&self.mean)?;
        if self.cfg.cast_denorm_to_weight_dtype {
            Ok(out.to_dtype(self.dtype)?)
        } else {
            Ok(out)
        }
    }

    /// `z_denoiser = (z_vae - mean) / std` in F32.
    pub fn normalize(&self, z: &Tensor) -> Result<Tensor> {
        Ok(z.to_dtype(DType::F32)?
            .broadcast_sub(&self.mean)?
            .broadcast_div(&self.std)?)
    }

    fn decoder_3d(&self) -> Result<&Decoder3d> {
        match self.decoder.as_ref() {
            Some(CodecDecoder::Video3d(d)) => Ok(d),
            _ => Err(Error::Msg("WanCausal3d: 3-D decoder not loaded".into())),
        }
    }

    fn decoder_2d(&self) -> Result<&Decoder2d> {
        match self.decoder.as_ref() {
            Some(CodecDecoder::Image2d(d)) => Ok(d),
            _ => Err(Error::Msg("WanCausal3d: 2-D decoder not loaded".into())),
        }
    }

    fn encoder_3d(&self) -> Result<&Encoder3d> {
        match self.encoder.as_ref() {
            Some(CodecEncoder::Video3d(e)) => Ok(e),
            _ => Err(Error::Msg(
                "WanCausal3d: 3-D encoder not loaded (requires encoder weights)".into(),
            )),
        }
    }

    fn encoder_2d(&self) -> Result<&Encoder2d> {
        match self.encoder.as_ref() {
            Some(CodecEncoder::Image2d(e)) => Ok(e),
            _ => Err(Error::Msg(
                "WanCausal3d: 2-D encoder not loaded or already dropped".into(),
            )),
        }
    }

    fn reset_3d_decode_caches(&self) {
        if let Ok(d) = self.decoder_3d() {
            d.reset_caches();
        }
    }

    fn unpatchify_ncthw(&self, x: &Tensor) -> Result<Tensor> {
        let p = self.cfg.spatial_patch_size;
        if p == 1 {
            return Ok(x.clone());
        }
        let (b, _cp, t, h, w) = x.dims5()?;
        let c = self.cfg.out_channels;
        Ok(x.reshape(&[b, c, p, p, t, h, w][..])?
            .permute(&[0usize, 1, 4, 5, 3, 6, 2][..])?
            .reshape((b, c, t, h * p, w * p))?
            .contiguous()?)
    }

    /// Spatial `2x2` encoder input patchify (`Wan22`).
    pub fn patchify_encoder_input(video: &Tensor, patch_size: usize) -> Result<Tensor> {
        if patch_size == 1 {
            return Ok(video.clone());
        }
        let (b, c, t, h, w) = video.dims5()?;
        Ok(video
            .reshape(
                &[
                    b,
                    c,
                    t,
                    h / patch_size,
                    patch_size,
                    w / patch_size,
                    patch_size,
                ][..],
            )?
            .permute(&[0usize, 1, 6, 4, 2, 3, 5][..])?
            .reshape((
                b,
                c * patch_size * patch_size,
                t,
                h / patch_size,
                w / patch_size,
            ))?
            .contiguous()?)
    }

    /// Streaming 3-D decode (`Wan21` / `Wan22`), one latent frame at a time with cancellation.
    pub fn decode_video_with_cancel(&self, z: &Tensor, cancel: &CancelFlag) -> Result<Tensor> {
        let dec = self.decoder_3d()?;
        preflight_streaming_decode(cancel, || self.reset_3d_decode_caches())?;
        let z = self.denormalize(z)?;
        let t_lat = z.dim(2)?;
        crate::execution::runtime(z.device(), z.dtype());
        let policy_name = match self.cfg.variant {
            WanCausal3dVariant::Wan21 => "wan_z16_causal_decode",
            WanCausal3dVariant::Wan22 => "wan_z48_causal_decode",
            _ => "wan_causal_decode",
        };
        crate::execution::policy(
            policy_name,
            serde_json::json!({
                "latent_frames": t_lat,
                "chunk_latent_frames": 1,
                "spatial_shape": [z.dim(3)?, z.dim(4)?]
            }),
        );
        let chunks = run_streaming_chunks(
            t_lat,
            cancel,
            |i| {
                let zi = z.narrow(2, i, 1)?.contiguous()?;
                let raw = dec.forward(&zi, &CausalCtx::streaming(i == 0))?;
                self.unpatchify_ncthw(&raw)
            },
            || self.reset_3d_decode_caches(),
        )?;
        assert!(!chunks.is_empty(), "decode needs >= 1 latent frame");
        let cat = Tensor::cat(&chunks, 2)?;
        if self.cfg.clamp_output {
            Ok(cat.clamp(-1f32, 1f32)?)
        } else {
            Ok(cat)
        }
    }

    /// Tiled streaming 3-D decode using [`crate::vae_tiling::decode_tiled`].
    pub fn decode_video_tiled_with_cancel(
        &self,
        z: &Tensor,
        cfg: &TilingConfig,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        let cast_f32_for_blend = self.cfg.variant == WanCausal3dVariant::Wan21;
        vae_tiling::decode_tiled(self.cfg.vae_tiling, self.cfg.variant_name, z, cfg, |tile| {
            let decoded = self.decode_video_with_cancel(tile, cancel)?;
            if cast_f32_for_blend {
                Ok(decoded.to_dtype(DType::F32)?)
            } else {
                Ok(decoded)
            }
        })
    }

    /// Validate aligned `1 + 4*k` temporal encode length.
    pub fn require_aligned_encode_frames(t: usize) -> CoreResult<()> {
        if t == 0 || !(t - 1).is_multiple_of(4) {
            return Err(candle_core::Error::Msg(format!(
                "WanVae::encode: frame count must be 1 + 4·k (got {t}); the causal encode would \
                 silently drop the trailing {} frame(s)",
                t.saturating_sub(1) % 4
            )));
        }
        Ok(())
    }

    /// Chunked causal video encode `[B, 3, 1+4k, H, W]` → normalized latent `[B, z, 1+k, H/s, W/s]`.
    pub fn encode_video(&self, video: &Tensor) -> Result<Tensor> {
        let enc = self.encoder_3d()?;
        let (_b, c, t, h, w) = video.dims5()?;
        if c != self.cfg.out_channels {
            return Err(Error::Msg(format!(
                "WanCausal3d::encode_video expects {} channels, got {c}",
                self.cfg.out_channels
            )));
        }
        Self::require_aligned_encode_frames(t)?;
        let p = self.cfg.spatial_patch_size;
        if p > 1 && (!h.is_multiple_of(p) || !w.is_multiple_of(p)) {
            return Err(Error::Msg(format!(
                "WanCausal3d::encode_video image size must be divisible by patch size {p} (got {w}x{h})"
            )));
        }
        let prepared = if p > 1 {
            Self::patchify_encoder_input(&video.to_dtype(DType::F32)?, p)?
        } else {
            video.to_dtype(self.dtype)?
        };

        enc.reset_cache();
        let result = (|| -> Result<Tensor> {
            let num_chunks = 1 + (t - 1) / 4;
            let mut chunks = Vec::with_capacity(num_chunks);
            for i in 0..num_chunks {
                let (start, len) = if i == 0 { (0, 1) } else { (1 + 4 * (i - 1), 4) };
                let chunk = prepared.narrow(2, start, len)?.contiguous()?;
                chunks.push(enc.forward_chunk(&chunk, &CausalCtx::streaming(i == 0))?);
            }
            let out = Tensor::cat(&chunks, 2)?;
            let moments = enc.quant_conv.forward(&out, &CausalCtx::single_pass())?;
            let mu = moments.narrow(1, 0, self.cfg.z_dim)?.to_dtype(DType::F32)?;
            self.normalize(&mu)
        })();
        enc.reset_cache();
        result
    }

    /// Qwen-Image 2D global head (denormalize → post_quant_conv → conv_in → mid_block).
    pub fn decode_qwen_mid(&self, latents: &Tensor) -> Result<Tensor> {
        let l = self.denormalize(latents)?;
        self.decoder_2d()?
            .forward_head_from_vae_space(&l, StageTrace(None))
    }

    /// Qwen-Image / Qwen-Image 2.1 local upsampling tail. Returns unclamped for `QwenImage`,
    /// `[-1, 1]` clamped F32 for `QwenImage21`.
    pub fn decode_2d_tail(&self, head: &Tensor) -> Result<Tensor> {
        let dec = self.decoder_2d()?;
        let out = dec.forward_tail(head, StageTrace(None))?;
        if self.cfg.clamp_output {
            Ok(out.clamp(-1f32, 1f32)?.to_dtype(DType::F32)?)
        } else {
            Ok(out)
        }
    }

    /// Qwen-Image decode with explicit spatial tile/overlap and im2col correctness gate.
    pub fn decode_qwen_with_tile(
        &self,
        latents: &Tensor,
        tile: Option<(u32, u32)>,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let (_, _, lh, lw) = latents.dims4()?;
        let mid = self.decode_qwen_mid(latents)?;
        let out_px_max = (lh * 8).max(lw * 8);
        if tile.is_some() || out_px_max > QWEN_DECODE_TILE_ABOVE_PX {
            let (edge, overlap) = tile.unwrap_or((512, 128));
            self.tile_blend_2d_tail(&mid, edge, overlap, cancel)
        } else {
            self.decode_2d_tail(&mid)
        }
    }

    /// Trapezoidally blended 2D tail (`QwenImage` path preserving exact NCHW slice arithmetic).
    pub fn tile_blend_2d_tail(
        &self,
        mid: &Tensor,
        tile_edge: u32,
        overlap: u32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        let device = mid.device();
        let (_b, _c, h, w) = mid.dims4()?;
        let cfg = TilingConfig::spatial_only(tile_edge as i32, overlap as i32);
        let plan = cfg.plan(self.cfg.vae_tiling, 1, h as i32, w as i32);
        let (out_h, out_w) = (plan.out_h as usize, plan.out_w as usize);

        let mut output: Option<Tensor> = None;
        let mut weights: Option<Tensor> = None;
        for hh in &plan.h {
            for ww in &plan.w {
                if cancel.is_some_and(CancelFlag::is_cancelled) {
                    return Err(Error::Canceled);
                }
                let tile = mid
                    .narrow(2, hh.start as usize, (hh.end - hh.start) as usize)?
                    .narrow(3, ww.start as usize, (ww.end - ww.start) as usize)?;
                let dec = self.decode_2d_tail(&tile)?;
                let (_, _, dh, dw) = dec.dims4()?;
                let ah = dh.min((hh.out_stop - hh.out_start) as usize);
                let aw = dw.min((ww.out_stop - ww.out_start) as usize);
                let dec = dec.narrow(2, 0, ah)?.narrow(3, 0, aw)?;

                let hm = Tensor::from_slice(&hh.mask[..ah], (1, 1, ah, 1), device)?;
                let wm = Tensor::from_slice(&ww.mask[..aw], (1, 1, 1, aw), device)?;
                let blend = hm.broadcast_mul(&wm)?;
                let weighted = dec.broadcast_mul(&blend)?;

                let (pad_top, pad_bottom) =
                    (hh.out_start as usize, out_h - (hh.out_start as usize + ah));
                let (pad_left, pad_right) =
                    (ww.out_start as usize, out_w - (ww.out_start as usize + aw));
                let weighted_full = weighted
                    .pad_with_zeros(2, pad_top, pad_bottom)?
                    .pad_with_zeros(3, pad_left, pad_right)?;
                let blend_full = blend
                    .pad_with_zeros(2, pad_top, pad_bottom)?
                    .pad_with_zeros(3, pad_left, pad_right)?;

                output = Some(match output {
                    None => weighted_full,
                    Some(acc) => (acc + weighted_full)?,
                });
                weights = Some(match weights {
                    None => blend_full,
                    Some(acc) => (acc + blend_full)?,
                });
            }
        }
        let output =
            output.ok_or_else(|| Error::Msg("vae tail tiling produced no tiles".into()))?;
        let weights =
            weights.ok_or_else(|| Error::Msg("vae tail tiling produced no tiles".into()))?;
        Ok(output.broadcast_div(&weights.clamp(1e-8f32, f32::MAX)?)?)
    }

    fn to_compute_nchw(&self, x: &Tensor) -> Result<Tensor> {
        if x.dims().len() != 4 {
            return Err(Error::Msg(format!(
                "qwen_image_2_1 vae: expected an NCHW tensor, got shape {:?}",
                x.dims()
            )));
        }
        Ok(x.to_dtype(self.dtype)?.contiguous()?)
    }

    /// Encode image to raw Gaussian moments `[B, 2*z, H/s, W/s]` (`F32`, unnormalized).
    pub fn encode_moments(&self, image: &Tensor) -> Result<Tensor> {
        self.encode_moments_inner(image, StageTrace(None))
    }

    /// [`Self::encode_moments`] plus named stage activations for parity localization.
    pub fn encode_moments_traced(&self, image: &Tensor) -> Result<(Tensor, Vec<(String, Tensor)>)> {
        let mut trace = Vec::new();
        let moments = self.encode_moments_inner(image, StageTrace(Some(&mut trace)))?;
        Ok((moments, trace))
    }

    fn encode_moments_inner(&self, image: &Tensor, trace: StageTrace<'_>) -> Result<Tensor> {
        let enc = self.encoder_2d()?;
        let x = match self.cfg.variant {
            WanCausal3dVariant::QwenImage21 => self.to_compute_nchw(image)?,
            _ => image.to_dtype(DType::F32)?,
        };
        let moments = enc.forward_moments(&x, trace)?;
        Ok(moments.to_dtype(DType::F32)?)
    }

    /// Posterior mode `[B, z, H/s, W/s]` in VAE-space (`F32`, unnormalized).
    pub fn encode_mode(&self, image: &Tensor) -> Result<Tensor> {
        let moments = self.encode_moments(image)?;
        Ok(moments.narrow(1, 0, self.cfg.z_dim)?.contiguous()?)
    }

    /// Encode NCHW image → normalized 16-ch Qwen-Image latent `[B, 16, H/8, W/8]`.
    pub fn encode_qwen_normalized(&self, image: &Tensor) -> Result<Tensor> {
        let mode = self.encode_mode(image)?;
        self.normalize(&mode)
    }

    /// Decode VAE-space latent `[B, z, h, w]` (already denormalized) → clamped F32 RGBA NCHW.
    pub fn decode_rgba(&self, latents: &Tensor) -> Result<Tensor> {
        self.decode_rgba_inner(latents, StageTrace(None))
    }

    /// [`Self::decode_rgba`] plus named stage activations for parity localization.
    pub fn decode_rgba_traced(&self, latents: &Tensor) -> Result<(Tensor, Vec<(String, Tensor)>)> {
        let mut trace = Vec::new();
        let rgba = self.decode_rgba_inner(latents, StageTrace(Some(&mut trace)))?;
        Ok((rgba, trace))
    }

    fn decode_rgba_inner(&self, latents: &Tensor, mut trace: StageTrace<'_>) -> Result<Tensor> {
        let dec = self.decoder_2d()?;
        let z = self.to_compute_nchw(latents)?;
        let head = dec.forward_head_from_vae_space(&z, StageTrace(trace.0.as_deref_mut()))?;
        let out = dec.forward_tail(&head, trace)?;
        if self.cfg.clamp_output {
            Ok(out.clamp(-1f32, 1f32)?.to_dtype(DType::F32)?)
        } else {
            Ok(out.to_dtype(DType::F32)?)
        }
    }

    /// Decode global head in weight dtype (`post_quant_conv -> conv_in -> mid_block`).
    pub fn decode_rgba_head(&self, latents: &Tensor) -> Result<Tensor> {
        let z = self.to_compute_nchw(latents)?;
        self.decoder_2d()?
            .forward_head_from_vae_space(&z, StageTrace(None))
    }

    /// Bounded spatial RGBA decode for already-denormalized `[B, z, h, w]` latents.
    pub fn decode_rgba_tiled(
        &self,
        latents: &Tensor,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let (_, _, h, w) = latents.dims4()?;
        if !cfg.needs_tiling(self.cfg.vae_tiling, 1, h as i32, w as i32) {
            return self.decode_rgba(latents);
        }
        let head = self.decode_rgba_head(latents)?;
        let (hb, hc, hh, hw) = head.dims4()?;
        let head5 = head.reshape((hb, hc, 1, hh, hw))?;
        let out5 = vae_tiling::decode_tiled::<_, Error>(
            self.cfg.vae_tiling,
            self.cfg.variant_name,
            &head5,
            cfg,
            |tile| {
                if cancel.is_some_and(CancelFlag::is_cancelled) {
                    return Err(Error::Canceled);
                }
                let (tb, tc, _, th, tw) = tile.dims5()?;
                let dec = self.decode_2d_tail(&tile.reshape((tb, tc, th, tw))?.contiguous()?)?;
                let (db, dc, dh, dw) = dec.dims4()?;
                Ok(dec.reshape((db, dc, 1, dh, dw))?)
            },
        )?;
        let (ob, oc, _, oh, ow) = out5.dims5()?;
        Ok(out5.reshape((ob, oc, oh, ow))?)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CodecInputRank {
    Rank4Nchw,
    Rank5Ncthw,
}

fn normalize_ncthw_codec_input(x: &Tensor, who: &str) -> Result<(Tensor, CodecInputRank)> {
    let dims = x.dims();
    match dims.len() {
        4 => Ok((x.unsqueeze(2)?, CodecInputRank::Rank4Nchw)),
        5 => Ok((x.clone(), CodecInputRank::Rank5Ncthw)),
        _ => Err(Error::Msg(format!(
            "{who}: expected rank-4 NCHW [B, C, H, W] or rank-5 NCTHW [B, C, T, H, W], got {dims:?}"
        ))),
    }
}

fn restore_ncthw_codec_output(out5: Tensor, rank: CodecInputRank, who: &str) -> Result<Tensor> {
    match rank {
        CodecInputRank::Rank5Ncthw => Ok(out5),
        CodecInputRank::Rank4Nchw => {
            let dims = out5.dims();
            if dims.len() != 5 || dims[2] != 1 {
                return Err(Error::Msg(format!(
                    "{who}: expected singleton temporal output T=1 for 4-D NCHW input, got {dims:?}"
                )));
            }
            Ok(out5.squeeze(2)?)
        }
    }
}

fn normalize_nchw_codec_input(
    x: &Tensor,
    require_singleton_t: bool,
    who: &str,
) -> Result<(Tensor, CodecInputRank)> {
    let dims = x.dims();
    match dims.len() {
        4 => Ok((x.clone(), CodecInputRank::Rank4Nchw)),
        5 => {
            if require_singleton_t && dims[2] != 1 {
                return Err(Error::Msg(format!(
                    "{who}: expected singleton temporal dimension T=1 for 5-D NCTHW input, got {dims:?}"
                )));
            }
            Ok((x.squeeze(2)?, CodecInputRank::Rank5Ncthw))
        }
        _ => Err(Error::Msg(format!(
            "{who}: expected rank-4 NCHW [B, C, H, W] or rank-5 NCTHW [B, C, T, H, W], got {dims:?}"
        ))),
    }
}

fn restore_nchw_codec_output(out4: Tensor, rank: CodecInputRank) -> Result<Tensor> {
    match rank {
        CodecInputRank::Rank4Nchw => Ok(out4),
        CodecInputRank::Rank5Ncthw => Ok(out4.unsqueeze(2)?),
    }
}

fn resolve_qwen_tile_policy(
    tiling: &TilingConfig,
    vae_tiling: gen_core::tiling::VaeTiling,
    h: usize,
    w: usize,
) -> Result<Option<(u32, u32)>> {
    let tile = tiling
        .spatial
        .map(|spatial| {
            if spatial.tile_px <= 0
                || spatial.overlap_px < 0
                || spatial.overlap_px >= spatial.tile_px
            {
                return Err(Error::Msg(format!(
                    "Qwen VAE tile policy requires 0 <= overlap < edge, got {}/{}",
                    spatial.tile_px, spatial.overlap_px
                )));
            }
            Ok((spatial.tile_px as u32, spatial.overlap_px as u32))
        })
        .transpose()?;
    Ok(tile.filter(|_| tiling.needs_tiling(vae_tiling, 1, h as i32, w as i32)))
}

impl AsRef<WanCausal3d> for WanCausal3d {
    fn as_ref(&self) -> &WanCausal3d {
        self
    }
}

impl LatentCodec for WanCausal3d {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.cfg.latent_space
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.cfg.tiling_law
    }

    fn supports_encode(&self) -> bool {
        self.encoder.is_some()
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        match self.cfg.variant {
            WanCausal3dVariant::Wan21 | WanCausal3dVariant::Wan22 => {
                let (l5, rank) =
                    normalize_ncthw_codec_input(latents, "WanCausal3d(Video3d)::decode")?;
                let out5 = self.decode_video_with_cancel(&l5, &CancelFlag::default())?;
                restore_ncthw_codec_output(out5, rank, "WanCausal3d(Video3d)::decode")
            }
            WanCausal3dVariant::QwenImage => {
                let (l4, rank) =
                    normalize_nchw_codec_input(latents, true, "WanCausal3d(QwenImage)::decode")?;
                let out4 = self.decode_qwen_with_tile(&l4, None, None)?;
                restore_nchw_codec_output(out4, rank)
            }
            WanCausal3dVariant::QwenImage21 => {
                if latents.dims().len() != 4 {
                    return Err(Error::Msg(format!(
                        "qwen_image_2_1 vae: expected an NCHW tensor, got shape {:?}",
                        latents.dims()
                    )));
                }
                let rgba = self.decode_rgba(&self.denormalize(latents)?)?;
                rgba_to_rgb_over_white(&rgba)
            }
        }
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        match self.cfg.variant {
            WanCausal3dVariant::Wan21 | WanCausal3dVariant::Wan22 => {
                let (l5, rank) =
                    normalize_ncthw_codec_input(latents, "WanCausal3d(Video3d)::decode_tiled")?;
                let default_cancel = CancelFlag::default();
                let flag = cancel.unwrap_or(&default_cancel);
                let out5 = self.decode_video_tiled_with_cancel(&l5, tiling, flag)?;
                restore_ncthw_codec_output(out5, rank, "WanCausal3d(Video3d)::decode_tiled")
            }
            WanCausal3dVariant::QwenImage => {
                let (l4, rank) = normalize_nchw_codec_input(
                    latents,
                    true,
                    "WanCausal3d(QwenImage)::decode_tiled",
                )?;
                let (_, _, h, w) = l4.dims4()?;
                let selected_tile = resolve_qwen_tile_policy(tiling, self.cfg.vae_tiling, h, w)?;
                let out4 = self.decode_qwen_with_tile(&l4, selected_tile, cancel)?;
                restore_nchw_codec_output(out4, rank)
            }
            WanCausal3dVariant::QwenImage21 => {
                if latents.dims().len() != 4 {
                    return Err(Error::Msg(format!(
                        "qwen_image_2_1 vae: expected an NCHW tensor, got shape {:?}",
                        latents.dims()
                    )));
                }
                let rgba = self.decode_rgba_tiled(&self.denormalize(latents)?, tiling, cancel)?;
                rgba_to_rgb_over_white(&rgba)
            }
        }
    }

    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        match self.cfg.variant {
            WanCausal3dVariant::Wan21 | WanCausal3dVariant::Wan22 => {
                let (img5, rank) =
                    normalize_ncthw_codec_input(image, "WanCausal3d(Video3d)::encode")?;
                let out5 = self.encode_video(&img5)?;
                restore_ncthw_codec_output(out5, rank, "WanCausal3d(Video3d)::encode")
            }
            WanCausal3dVariant::QwenImage => {
                let (img4, rank) =
                    normalize_nchw_codec_input(image, true, "WanCausal3d(QwenImage)::encode")?;
                let out4 = self.encode_qwen_normalized(&img4)?;
                restore_nchw_codec_output(out4, rank)
            }
            WanCausal3dVariant::QwenImage21 => {
                let mode = self.encode_mode(image)?;
                self.normalize(&mode)
            }
        }
    }
}

impl LatentDecoder for WanCausal3d {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.latent_space()
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        LatentCodec::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        LatentCodec::decode_tiled(self, latents, tiling, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::latent_codec::{
        QWEN_IMAGE_2_1_TILING_LAW, QWEN_IMAGE_TILING_LAW, WAN_VAE16_CAUSAL_TILING_LAW,
        WAN_VAE22_TILING_LAW,
    };

    #[test]
    fn variant_configs_bind_exact_tiling_laws_and_geometry() {
        let wan21 = WanCausal3dConfig::wan21(false);
        assert_eq!(
            wan21.tiling_law.codec_family,
            WAN_VAE16_CAUSAL_TILING_LAW.codec_family
        );
        assert!(wan21.vae_tiling.causal_temporal);
        assert_eq!(wan21.vae_tiling.spatial_scale, 8);
        assert!(wan21.cast_denorm_to_weight_dtype);

        let wan22 = WanCausal3dConfig::wan22(true);
        assert_eq!(
            wan22.tiling_law.codec_family,
            WAN_VAE22_TILING_LAW.codec_family
        );
        assert_eq!(wan22.vae_tiling, VaeTiling::WAN22);
        assert_eq!(wan22.spatial_patch_size, 2);
        assert!(!wan22.cast_denorm_to_weight_dtype);

        let qwen = WanCausal3dConfig::qwen_image(true, false);
        assert_eq!(
            qwen.tiling_law.codec_family,
            QWEN_IMAGE_TILING_LAW.codec_family
        );
        assert!(!qwen.clamp_output);
        assert!(!qwen.guard_dense);

        let qwen21 = WanCausal3dConfig::qwen_image_2_1_production();
        assert_eq!(
            qwen21.tiling_law.codec_family,
            QWEN_IMAGE_2_1_TILING_LAW.codec_family
        );
        assert_eq!(qwen21.out_channels, 4);
        assert_eq!(qwen21.spatial_scale, 16);
        assert!(qwen21.clamp_output);
    }

    #[test]
    fn align_encode_frames_enforces_1_plus_4k() {
        for t in [1usize, 5, 9, 17, 33] {
            assert!(WanCausal3d::require_aligned_encode_frames(t).is_ok());
        }
        assert!(WanCausal3d::require_aligned_encode_frames(0).is_err());
        assert!(WanCausal3d::require_aligned_encode_frames(18).is_err());
    }

    #[test]
    fn streaming_driver_cancels_and_resets_caches() {
        let cancel = CancelFlag::new();
        let resets = std::cell::Cell::new(0usize);
        let decoded = std::cell::Cell::new(0usize);
        let err = run_streaming_chunks(
            4,
            &cancel,
            |i| {
                decoded.set(decoded.get() + 1);
                if i == 0 {
                    cancel.cancel();
                }
                Ok(i)
            },
            || resets.set(resets.get() + 1),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Canceled));
        assert_eq!(decoded.get(), 1);
        assert_eq!(resets.get(), 2);
    }

    #[test]
    fn guard_dense_rejects_mlx_packed_scales_and_allows_dense() {
        let dev = Device::Cpu;
        let dense = VarBuilder::from_tensors(Default::default(), DType::F32, &dev);
        assert!(guard_dense(&dense.pp("conv_in"), true).is_ok());

        let mut packed_map = std::collections::HashMap::new();
        packed_map.insert(
            "conv_in.scales".to_string(),
            Tensor::zeros((1,), DType::F32, &dev).unwrap(),
        );
        let packed = VarBuilder::from_tensors(packed_map, DType::F32, &dev);
        let err = guard_dense(&packed.pp("conv_in"), true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("conv_in.scales"));
        assert!(guard_dense(&packed.pp("conv_in"), false).is_ok());
    }

    #[test]
    fn qwen21_rejects_empty_dim_mult_and_rank5_weights() {
        let mut bad = WanCausal3dConfig::qwen_image_2_1_production();
        bad.dim_mult.clear();
        assert!(stage_count(&bad).is_err());

        let dev = Device::Cpu;
        let mut rank5 = std::collections::HashMap::new();
        rank5.insert(
            "post_quant_conv.weight".to_string(),
            Tensor::zeros((1, 1, 1, 1, 1), DType::F32, &dev).unwrap(),
        );
        let vb = VarBuilder::from_tensors(rank5, DType::F32, &dev);
        let err = match FoldedConv2d::from_strict_2d(&vb, "post_quant_conv", 1, 0) {
            Err(err) => err.to_string(),
            Ok(_) => panic!("rank-5 weight must be rejected by strict 2-D loader"),
        };
        assert!(err.contains("expected a 2-D conv"));
    }

    #[test]
    fn codec_rank_normalization_handles_3d_nchw_lifting_and_qwen_5d_singleton() {
        let dev = Device::Cpu;

        // 3-D video codec lifting: 4-D NCHW [B, C, H, W] <-> 5-D [B, C, 1, H, W], preserving rank.
        let nchw = Tensor::zeros((2, 48, 4, 6), DType::F32, &dev).unwrap();
        let (lifted, rank4) =
            normalize_ncthw_codec_input(&nchw, "WanCausal3d(Video3d)::decode").unwrap();
        assert_eq!(rank4, CodecInputRank::Rank4Nchw);
        assert_eq!(lifted.dims(), &[2, 48, 1, 4, 6]);
        assert_eq!(
            restore_ncthw_codec_output(lifted, rank4, "WanCausal3d(Video3d)::decode")
                .unwrap()
                .dims(),
            &[2, 48, 4, 6]
        );

        let ncthw = Tensor::zeros((2, 16, 5, 4, 6), DType::F32, &dev).unwrap();
        let (kept, rank5) =
            normalize_ncthw_codec_input(&ncthw, "WanCausal3d(Video3d)::decode").unwrap();
        assert_eq!(rank5, CodecInputRank::Rank5Ncthw);
        assert_eq!(kept.dims(), &[2, 16, 5, 4, 6]);
        assert_eq!(
            restore_ncthw_codec_output(kept, rank5, "WanCausal3d(Video3d)::decode")
                .unwrap()
                .dims(),
            &[2, 16, 5, 4, 6]
        );

        // Multi-frame 5-D output must be rejected when restoring for a 4-D NCHW request.
        let multi = Tensor::zeros((1, 3, 2, 4, 6), DType::F32, &dev).unwrap();
        assert!(restore_ncthw_codec_output(multi, CodecInputRank::Rank4Nchw, "bad").is_err());
        assert!(normalize_ncthw_codec_input(
            &Tensor::zeros((3, 4, 6), DType::F32, &dev).unwrap(),
            "bad"
        )
        .is_err());

        // 2-D folded QwenImage normalization: accepts 4-D NCHW and 5-D singleton [B, C, 1, H, W],
        // preserves input rank on return, and rejects non-singleton T != 1.
        let qwen_nchw = Tensor::zeros((1, 16, 4, 6), DType::F32, &dev).unwrap();
        let (q4, qrank4) =
            normalize_nchw_codec_input(&qwen_nchw, true, "WanCausal3d(QwenImage)::decode").unwrap();
        assert_eq!(qrank4, CodecInputRank::Rank4Nchw);
        assert_eq!(q4.dims(), &[1, 16, 4, 6]);
        assert_eq!(
            restore_nchw_codec_output(q4, qrank4).unwrap().dims(),
            &[1, 16, 4, 6]
        );

        let qwen_5d = Tensor::zeros((2, 16, 1, 4, 6), DType::F32, &dev).unwrap();
        let (q5_squeezed, qrank5) =
            normalize_nchw_codec_input(&qwen_5d, true, "WanCausal3d(QwenImage)::decode").unwrap();
        assert_eq!(qrank5, CodecInputRank::Rank5Ncthw);
        assert_eq!(q5_squeezed.dims(), &[2, 16, 4, 6]);
        assert_eq!(
            restore_nchw_codec_output(q5_squeezed, qrank5)
                .unwrap()
                .dims(),
            &[2, 16, 1, 4, 6]
        );

        let qwen_multi = Tensor::zeros((1, 16, 2, 4, 6), DType::F32, &dev).unwrap();
        assert!(
            normalize_nchw_codec_input(&qwen_multi, true, "WanCausal3d(QwenImage)::decode")
                .is_err()
        );
        assert!(normalize_nchw_codec_input(
            &Tensor::zeros((1, 16, 1, 1, 4, 6), DType::F32, &dev).unwrap(),
            true,
            "bad"
        )
        .is_err());

        let (_, _, sh, sw) = Tensor::zeros((1, 16, 64, 64), DType::F32, &dev)
            .unwrap()
            .dims4()
            .unwrap();
        assert_eq!(
            resolve_qwen_tile_policy(
                &TilingConfig::spatial_only(256, 64),
                VaeTiling::QWEN_IMAGE,
                sh,
                sw
            )
            .unwrap(),
            Some((256, 64))
        );
        assert_eq!(
            resolve_qwen_tile_policy(
                &TilingConfig::spatial_only(512, 64),
                VaeTiling::QWEN_IMAGE,
                sh,
                sw
            )
            .unwrap(),
            None
        );
        assert!(resolve_qwen_tile_policy(
            &TilingConfig::spatial_only(64, 64),
            VaeTiling::QWEN_IMAGE,
            sh,
            sw
        )
        .is_err());
    }
}
