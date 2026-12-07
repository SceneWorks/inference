//! SVD VAE — `AutoencoderKLTemporalDecoder`: a standard 2-D SD VAE **encoder** plus a
//! **spatio-temporal decoder**. candle port of diffusers
//! `models/autoencoders/autoencoder_kl_temporal_decoder.py` (+ the `SpatioTemporalResBlock` /
//! `TemporalResnetBlock` / `AlphaBlender` building blocks and the `Mid/UpBlockTemporalDecoder`).
//!
//! NCHW throughout (`[B·F, C, H, W]` spatial, `[B, C, F, H, W]` temporal, frame axis = the temporal
//! conv axis). Weights load in diffusers layout (`[O, I, kH, kW]`) with no transpose. diffusers
//! normalizes the SVD VAE at **eps 1e-6** (spatial / encoder / `conv_norm_out`) and **1e-5**
//! (temporal). Mirrors `mlx-gen-svd`'s `vae.rs` (which runs NHWC); validated against the same f32
//! reference.

use candle_gen::candle_core::{DType, Result, Tensor, D};
use candle_gen::candle_nn::ops::softmax_last_dim;
use candle_gen::candle_nn::{linear, Linear, Module, VarBuilder};
use candle_gen::codecs::{LatentCodec, LatentDecoder, SVD_TILING_LAW};
use candle_gen::gen_core::tiling::{
    TemporalOverlapPolicy, TileCandidates, TilingConfig, VaeTiling,
};
use candle_gen::gen_core::{CancelFlag, LatentSpace, Progress, TilingLaw, SVD_LATENT_SPACE};
use candle_gen::{check_cancel, vae_tiling, CandleError, Result as CResult};

use crate::config::VaeConfig;
use crate::conv3d::TemporalConv3d;

const GN_GROUPS: usize = 32;
/// Spatial / encoder / `conv_norm_out` GroupNorm epsilon (diffusers `resnet_eps` default).
const EPS_SPATIAL: f64 = 1e-6;
/// Temporal `TemporalResnetBlock` GroupNorm epsilon (the `SpatioTemporalResBlock` `temporal_eps`).
const EPS_TEMPORAL: f64 = 1e-5;

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
const SVD_VAE_BUDGET_ENV: &str = "SVD_VAE_BUDGET_GIB";
const SVD_VAE_BUDGET_SAFE_FRAC: f64 = 0.85;
const SVD_VAE_DEFAULT_BUDGET_GIB: f64 = 16.0;
/// Full-output blend buffers plus conservative decode/output temporaries, per output voxel.
const SVD_VAE_ACCUM_BYTES_PER_VOXEL: f64 = 64.0;
/// Conservative f32 temporal-decoder activation cost per output pixel and decoded frame.
///
/// This intentionally over-predicts the known 8-frame/chunk-1 32 GB control. It selects a 384 px
/// tile for an 8-frame 1024×576 chunk with ~26 GiB available, while leaving chunk-1 decodes
/// monolithic. Recalibrate from `CU_MEMPOOL_ATTR_USED_MEM_HIGH` whenever the decoder graph changes.
const SVD_VAE_FRAME_BYTES_PER_OUT_PX: f64 = 18_000.0;
const SVD_VAE_SPATIAL_PX: [i32; 7] = [768, 640, 512, 448, 384, 320, 256];
const SVD_VAE_SPATIAL_OVERLAP_PX: i32 = 128;
const SVD_VAE_TEMPORAL_FR: [(i32, i32); 0] = [];
/// Published Rung-2 spatial tile edges (output pixels) for SVD's temporal VAE.
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512, 448, 384, 320, 256];
/// Published Rung-2 spatial tile overlap (output pixels) paired with [`DECODE_TILE_EDGES`].
pub const DECODE_OVERLAP: u32 = 128;

fn estimated_svd_decode_peak_gib(
    out_f: i64,
    out_h: i64,
    out_w: i64,
    tile_f: i64,
    tile_h: i64,
    tile_w: i64,
) -> f64 {
    let out_voxels = (out_f * out_h * out_w) as f64;
    let tile_voxels = (tile_f * tile_h * tile_w) as f64;
    (SVD_VAE_ACCUM_BYTES_PER_VOXEL * out_voxels + SVD_VAE_FRAME_BYTES_PER_OUT_PX * tile_voxels)
        / GIB_F64
}

/// Resolve SVD decode headroom from the rendered GPU's live free VRAM, with an explicit override for
/// hermetic tests and controlled hardware sweeps.
pub fn svd_vae_safe_budget_gib() -> f64 {
    vae_tiling::free_aware_safe_budget_gib(
        SVD_VAE_BUDGET_ENV,
        SVD_VAE_BUDGET_SAFE_FRAC,
        SVD_VAE_DEFAULT_BUDGET_GIB,
    )
}

fn plan_svd_tiling(
    height: i32,
    width: i32,
    frames: i32,
    safe_gib: f64,
) -> Result<Option<TilingConfig>> {
    vae_tiling::plan_tiling(
        "svd temporal vae decode",
        SvdVae::VAE_TILING,
        height,
        width,
        frames,
        safe_gib,
        TileCandidates {
            spatial_px: &SVD_VAE_SPATIAL_PX,
            spatial_overlap_px: SVD_VAE_SPATIAL_OVERLAP_PX,
            temporal: &SVD_VAE_TEMPORAL_FR,
            temporal_overlap_policy: TemporalOverlapPolicy::HalfTile,
        },
        estimated_svd_decode_peak_gib,
    )
}

/// Select the largest spatial SVD VAE tile that fits the rendered GPU's current free-VRAM budget.
pub fn auto_tiling_budgeted_svd(
    height: i32,
    width: i32,
    frames: i32,
) -> Result<Option<TilingConfig>> {
    plan_svd_tiling(height, width, frames, svd_vae_safe_budget_gib())
}

/// GroupNorm over the channel axis (dim 1) for an arbitrary-rank `[B, C, ...]` tensor — normalize per
/// group over `(C/G)·spatial`, then affine. Hand-written (rather than `candle_nn::GroupNorm`) to pin
/// the exact eps per block and guarantee 4-D + 5-D support. `pub(crate)` so the transformer + UNet
/// reuse it.
pub(crate) struct GroupNormW {
    weight: Tensor, // [C]
    bias: Tensor,   // [C]
    groups: usize,
    eps: f64,
}

impl GroupNormW {
    pub(crate) fn load(channels: usize, groups: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(channels, "weight")?,
            bias: vb.get(channels, "bias")?,
            groups,
            eps,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let in_dtype = x.dtype();
        let dims = x.dims().to_vec();
        let (b, c) = (dims[0], dims[1]);
        let spatial: usize = dims[2..].iter().product();
        // Normalize in f32 even when the module runs at a lower precision (fp16/bf16 via `SVD_FORCE_*`;
        // the default is f32): an fp16 variance over `(C/G)·H·W` elements loses precision (catastrophic
        // cancellation), matching how torch / diffusers GroupNorm upcasts its statistics. The affine
        // (weight/bias) then runs in the input dtype.
        let xr = x
            .reshape((b, self.groups, (c / self.groups) * spatial))?
            .to_dtype(DType::F32)?;
        let mean = xr.mean_keepdim(2)?;
        let xc = xr.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(2)?;
        let xn = xc.broadcast_div(&(var + self.eps)?.sqrt()?)?;
        let xn = xn.reshape(dims.clone())?.to_dtype(in_dtype)?;
        let mut wshape = vec![1usize; dims.len()];
        wshape[1] = c;
        __model_proof_output!(__model_proof_output!(
            xn.broadcast_mul(&self.weight.reshape(wshape.clone())?)
        )?
        .broadcast_add(&self.bias.reshape(wshape)?))
    }
}

/// A 2-D conv with explicit pad/stride. Weight `[O, I, k, k]` (diffusers layout), bias `[1, O, 1, 1]`.
/// `pub(crate)` so the UNet reuses it.
pub(crate) struct Conv2dW {
    w: Tensor,
    b: Tensor,
    pad: usize,
    stride: usize,
}

impl Conv2dW {
    pub(crate) fn load(
        in_c: usize,
        out_c: usize,
        k: usize,
        pad: usize,
        stride: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            w: vb.get((out_c, in_c, k, k), "weight")?.contiguous()?,
            b: vb.get(out_c, "bias")?.reshape((1, out_c, 1, 1))?,
            pad,
            stride,
        })
    }

    /// `x`: `[N, C, H, W]`.
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        __model_proof_output!(__model_proof_output!(x.conv2d(
            &self.w,
            self.pad,
            self.stride,
            1,
            1
        ))?
        .broadcast_add(&self.b))
    }
}

/// Spatial `ResnetBlock2D` (temb-free in the VAE): GroupNorm→SiLU→Conv3×3 ×2 + a 1×1-conv residual
/// shortcut when channels change. NCHW `[B·F, C, H, W]`.
struct SpatialResnet {
    norm1: GroupNormW,
    conv1: Conv2dW,
    norm2: GroupNormW,
    conv2: Conv2dW,
    shortcut: Option<Conv2dW>,
}

impl SpatialResnet {
    fn load(in_c: usize, out_c: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: GroupNormW::load(in_c, GN_GROUPS, EPS_SPATIAL, vb.pp("norm1"))?,
            conv1: Conv2dW::load(in_c, out_c, 3, 1, 1, vb.pp("conv1"))?,
            norm2: GroupNormW::load(out_c, GN_GROUPS, EPS_SPATIAL, vb.pp("norm2"))?,
            conv2: Conv2dW::load(out_c, out_c, 3, 1, 1, vb.pp("conv2"))?,
            shortcut: if in_c != out_c {
                Some(Conv2dW::load(in_c, out_c, 1, 0, 1, vb.pp("conv_shortcut"))?)
            } else {
                None
            },
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.conv1.forward(&self.norm1.forward(x)?.silu()?)?;
        let y = self.conv2.forward(&self.norm2.forward(&y)?.silu()?)?;
        let residual = match &self.shortcut {
            Some(c) => c.forward(x)?,
            None => x.clone(),
        };
        residual + y
    }
}

/// `TemporalResnetBlock` (temb-free in the VAE): GroupNorm→SiLU→Conv3d`(3,1,1)` ×2 over the frame
/// axis + an optional 1×1×1 shortcut. NCDHW `[B, C, F, H, W]`.
struct TemporalResnet {
    norm1: GroupNormW,
    conv1: TemporalConv3d,
    norm2: GroupNormW,
    conv2: TemporalConv3d,
    shortcut: Option<TemporalConv3d>,
}

impl TemporalResnet {
    fn load(in_c: usize, out_c: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: GroupNormW::load(in_c, GN_GROUPS, EPS_TEMPORAL, vb.pp("norm1"))?,
            conv1: TemporalConv3d::load(in_c, out_c, 3, vb.pp("conv1"))?,
            norm2: GroupNormW::load(out_c, GN_GROUPS, EPS_TEMPORAL, vb.pp("norm2"))?,
            conv2: TemporalConv3d::load(out_c, out_c, 3, vb.pp("conv2"))?,
            shortcut: if in_c != out_c {
                Some(TemporalConv3d::load(
                    in_c,
                    out_c,
                    1,
                    vb.pp("conv_shortcut"),
                )?)
            } else {
                None
            },
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.conv1.forward(&self.norm1.forward(x)?.silu()?)?;
        let y = self.conv2.forward(&self.norm2.forward(&y)?.silu()?)?;
        let residual = match &self.shortcut {
            Some(c) => c.forward(x)?,
            None => x.clone(),
        };
        residual + y
    }
}

/// `SpatioTemporalResBlock` (VAE flavor): spatial pass on `[B·F, C, H, W]`, then the temporal pass on
/// `[B, C, F, H, W]`, blended by `AlphaBlender` (`merge_strategy="learned"`,
/// `switch_spatial_to_temporal_mix=True`): `out = (1−σ(mix))·spatial + σ(mix)·temporal`.
struct SpatioTemporalResBlock {
    spatial: SpatialResnet,
    temporal: TemporalResnet,
    mix_factor: Tensor, // [1]
}

impl SpatioTemporalResBlock {
    fn load(in_c: usize, out_c: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            spatial: SpatialResnet::load(in_c, out_c, vb.pp("spatial_res_block"))?,
            temporal: TemporalResnet::load(out_c, out_c, vb.pp("temporal_res_block"))?,
            mix_factor: vb.get(1, "time_mixer.mix_factor")?,
        })
    }

    fn forward(&self, x: &Tensor, num_frames: usize) -> Result<Tensor> {
        let spatial = self.spatial.forward(x)?; // [B·F, C_out, H, W]
        let (bf, c, h, w) = spatial.dims4()?;
        let b = bf / num_frames;
        // [B·F, C, H, W] → [B, F, C, H, W] → [B, C, F, H, W]
        let spatial5 = spatial
            .reshape((b, num_frames, c, h, w))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?;
        let temporal = self.temporal.forward(&spatial5)?; // [B, C, F, H, W]

        // AlphaBlender: alpha = σ(mix); switched → out = (1−alpha)·spatial + alpha·temporal.
        let alpha = candle_gen::candle_nn::ops::sigmoid(&self.mix_factor)?; // [1]
        let one_minus = alpha.affine(-1.0, 1.0)?; // 1 − alpha
        let blended = spatial5
            .broadcast_mul(&one_minus)?
            .add(&temporal.broadcast_mul(&alpha)?)?;
        // [B, C, F, H, W] → [B, F, C, H, W] → [B·F, C, H, W]
        blended
            .permute((0, 2, 1, 3, 4))?
            .reshape((bf, c, h, w))?
            .contiguous()
    }
}

/// Single-head spatial self-attention (diffusers `Attention`, `residual_connection=True`,
/// `norm_num_groups=32`, eps 1e-6) — the VAE mid-block attention. NCHW, per-frame.
struct VaeAttention {
    gn: GroupNormW,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
}

impl VaeAttention {
    fn load(channels: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gn: GroupNormW::load(channels, GN_GROUPS, EPS_SPATIAL, vb.pp("group_norm"))?,
            q: linear(channels, channels, vb.pp("to_q"))?,
            k: linear(channels, channels, vb.pp("to_k"))?,
            v: linear(channels, channels, vb.pp("to_v"))?,
            out: linear(channels, channels, vb.pp("to_out").pp("0"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let y = self.gn.forward(x)?;
        // [B, C, H, W] → [B, H·W, C] sequence for the Linear projections.
        let seq = y.reshape((b, c, h * w))?.transpose(1, 2)?.contiguous()?;
        let q = __model_proof_output!(self.q.forward(&seq))?; // [B, HW, C]
        let k = __model_proof_output!(self.k.forward(&seq))?;
        let v = __model_proof_output!(self.v.forward(&seq))?;
        let scale = (c as f64).powf(-0.5);
        // Single head: scores [B, HW, HW] → softmax → out [B, HW, C].
        let o = candle_gen::candle_layers::attention::AttentionOp::attend_flat_budgeted(
            &q,
            &k,
            &v,
            scale,
            softmax_last_dim,
            candle_gen::ATTN_SCORES_BUDGET,
        )?; // [B, HW, C]
        let o = __model_proof_output!(self.out.forward(&o))?;
        // [B, HW, C] → [B, C, H, W]
        let o = o.transpose(1, 2)?.reshape((b, c, h, w))?;
        x + o
    }
}

/// Encoder down-block: a run of spatial resnets, then an optional stride-2 downsample.
struct EncDownBlock {
    resnets: Vec<SpatialResnet>,
    downsample: Option<Conv2dW>,
}

impl EncDownBlock {
    fn load(
        in_c: usize,
        out_c: usize,
        num_resnets: usize,
        add_down: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let rvb = vb.pp("resnets");
        let resnets = (0..num_resnets)
            .map(|j| {
                let ic = if j == 0 { in_c } else { out_c };
                SpatialResnet::load(ic, out_c, rvb.pp(j))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            resnets,
            // The SD downsample conv is stride-2 / pad-0 with an asymmetric (right/bottom) pre-pad.
            downsample: if add_down {
                Some(Conv2dW::load(
                    out_c,
                    out_c,
                    3,
                    0,
                    2,
                    vb.pp("downsamplers").pp("0").pp("conv"),
                )?)
            } else {
                None
            },
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for r in &self.resnets {
            x = r.forward(&x)?;
        }
        if let Some(conv) = &self.downsample {
            // Asymmetric (right/bottom) zero-pad, then stride-2 / pad-0 conv (the SD downsample).
            x = x
                .pad_with_zeros(D::Minus1, 0, 1)?
                .pad_with_zeros(D::Minus2, 0, 1)?;
            x = conv.forward(&x)?;
        }
        Ok(x)
    }
}

/// The standard 2-D SD VAE encoder (image → latent moments).
struct Encoder {
    conv_in: Conv2dW,
    down_blocks: Vec<EncDownBlock>,
    mid_res0: SpatialResnet,
    mid_attn: VaeAttention,
    mid_res1: SpatialResnet,
    norm_out: GroupNormW,
    conv_out: Conv2dW,
}

impl Encoder {
    fn load(cfg: &VaeConfig, vb: VarBuilder) -> Result<Self> {
        let ch = &cfg.block_out_channels;
        let n = ch.len();
        let last = ch[n - 1];
        let dvb = vb.pp("down_blocks");
        let mut down_blocks = Vec::with_capacity(n);
        let mut input_channel = ch[0];
        for (i, &output_channel) in ch.iter().enumerate() {
            down_blocks.push(EncDownBlock::load(
                input_channel,
                output_channel,
                cfg.layers_per_block,
                i < n - 1,
                dvb.pp(i),
            )?);
            input_channel = output_channel;
        }
        let mvb = vb.pp("mid_block");
        Ok(Self {
            conv_in: Conv2dW::load(cfg.in_channels, ch[0], 3, 1, 1, vb.pp("conv_in"))?,
            down_blocks,
            mid_res0: SpatialResnet::load(last, last, mvb.pp("resnets").pp("0"))?,
            mid_attn: VaeAttention::load(last, mvb.pp("attentions").pp("0"))?,
            mid_res1: SpatialResnet::load(last, last, mvb.pp("resnets").pp("1"))?,
            norm_out: GroupNormW::load(last, GN_GROUPS, EPS_SPATIAL, vb.pp("conv_norm_out"))?,
            // 2·latent moments (mean+logvar).
            conv_out: Conv2dW::load(last, 2 * cfg.latent_channels, 3, 1, 1, vb.pp("conv_out"))?,
        })
    }

    /// `x`: NCHW `[B, 3, H, W]` → moments `[B, 8, H/8, W/8]`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = self.conv_in.forward(x)?;
        for db in &self.down_blocks {
            x = db.forward(&x)?;
        }
        x = self.mid_res0.forward(&x)?;
        x = self.mid_attn.forward(&x)?;
        x = self.mid_res1.forward(&x)?;
        let x = self.norm_out.forward(&x)?.silu()?;
        self.conv_out.forward(&x)
    }
}

/// Decoder mid block (`MidBlockTemporalDecoder`, `num_layers=2`): res0 → spatial attn → res1.
struct DecMidBlock {
    res0: SpatioTemporalResBlock,
    attn: VaeAttention,
    res1: SpatioTemporalResBlock,
}

impl DecMidBlock {
    fn load(channels: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            res0: SpatioTemporalResBlock::load(channels, channels, vb.pp("resnets").pp("0"))?,
            attn: VaeAttention::load(channels, vb.pp("attentions").pp("0"))?,
            res1: SpatioTemporalResBlock::load(channels, channels, vb.pp("resnets").pp("1"))?,
        })
    }

    fn forward(&self, x: &Tensor, num_frames: usize) -> Result<Tensor> {
        let x = self.res0.forward(x, num_frames)?;
        let x = self.attn.forward(&x)?;
        self.res1.forward(&x, num_frames)
    }
}

/// Decoder up-block (`UpBlockTemporalDecoder`): a run of spatio-temporal resnets, then an optional
/// nearest-2× + conv upsample.
struct DecUpBlock {
    resnets: Vec<SpatioTemporalResBlock>,
    upsample: Option<Conv2dW>,
}

impl DecUpBlock {
    fn load(
        in_c: usize,
        out_c: usize,
        num_resnets: usize,
        add_up: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let rvb = vb.pp("resnets");
        let resnets = (0..num_resnets)
            .map(|j| {
                let ic = if j == 0 { in_c } else { out_c };
                SpatioTemporalResBlock::load(ic, out_c, rvb.pp(j))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            resnets,
            upsample: if add_up {
                Some(Conv2dW::load(
                    out_c,
                    out_c,
                    3,
                    1,
                    1,
                    vb.pp("upsamplers").pp("0").pp("conv"),
                )?)
            } else {
                None
            },
        })
    }

    fn forward(&self, x: &Tensor, num_frames: usize) -> Result<Tensor> {
        let mut x = x.clone();
        for r in &self.resnets {
            x = r.forward(&x, num_frames)?;
        }
        if let Some(conv) = &self.upsample {
            let (_, _, h, w) = x.dims4()?;
            let up = x.upsample_nearest2d(h * 2, w * 2)?;
            x = conv.forward(&up)?;
        }
        Ok(x)
    }
}

/// The temporal decoder (latent → frames).
struct TemporalDecoder {
    conv_in: Conv2dW,
    mid: DecMidBlock,
    up_blocks: Vec<DecUpBlock>,
    norm_out: GroupNormW,
    conv_out: Conv2dW,
    time_conv_out: TemporalConv3d,
}

impl TemporalDecoder {
    fn load(cfg: &VaeConfig, vb: VarBuilder) -> Result<Self> {
        let ch = &cfg.block_out_channels;
        let n = ch.len();
        let last = ch[n - 1];
        let num_resnets = cfg.layers_per_block + 1;
        let reversed: Vec<usize> = ch.iter().rev().copied().collect();
        let uvb = vb.pp("up_blocks");
        let mut up_blocks = Vec::with_capacity(n);
        let mut prev = reversed[0];
        for (i, &out_c) in reversed.iter().enumerate() {
            up_blocks.push(DecUpBlock::load(
                prev,
                out_c,
                num_resnets,
                i < n - 1,
                uvb.pp(i),
            )?);
            prev = out_c;
        }
        Ok(Self {
            conv_in: Conv2dW::load(cfg.latent_channels, last, 3, 1, 1, vb.pp("conv_in"))?,
            mid: DecMidBlock::load(last, vb.pp("mid_block"))?,
            up_blocks,
            norm_out: GroupNormW::load(ch[0], GN_GROUPS, EPS_SPATIAL, vb.pp("conv_norm_out"))?,
            conv_out: Conv2dW::load(ch[0], cfg.out_channels, 3, 1, 1, vb.pp("conv_out"))?,
            time_conv_out: TemporalConv3d::load(
                cfg.out_channels,
                cfg.out_channels,
                3,
                vb.pp("time_conv_out"),
            )?,
        })
    }

    /// `z`: NCHW `[B·F, 4, H/8, W/8]` → frames NCHW `[B·F, 3, H, W]`.
    fn forward(&self, z: &Tensor, num_frames: usize) -> Result<Tensor> {
        let mut x = self.conv_in.forward(z)?;
        x = self.mid.forward(&x, num_frames)?;
        for ub in &self.up_blocks {
            x = ub.forward(&x, num_frames)?;
        }
        let x = self.norm_out.forward(&x)?.silu()?;
        let x = self.conv_out.forward(&x)?; // [B·F, 3, H, W]

        // `time_conv_out` over the frame axis: [B·F, C, H, W] → [B, C, F, H, W] → Conv3d → back.
        let (bf, c, h, w) = x.dims4()?;
        let b = bf / num_frames;
        let x5 = x
            .reshape((b, num_frames, c, h, w))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?;
        let x5 = self.time_conv_out.forward(&x5)?;
        x5.permute((0, 2, 1, 3, 4))?
            .reshape((bf, c, h, w))?
            .contiguous()
    }
}

/// The SVD `AutoencoderKLTemporalDecoder`. `encode_mode` produces the latent mean (the
/// `latent_dist.mode()` the SVD pipeline conditions on); `decode` reconstructs frames from a latent
/// (the caller divides by `scaling_factor` first — this VAE has no `post_quant_conv`).
pub struct SvdVae {
    encoder: Encoder,
    /// `quant_conv` `[8, 8, 1, 1]` → an `[8, 8]` Linear over the moment channels.
    quant: Linear,
    decoder: TemporalDecoder,
    scaling_factor: f32,
}

impl SvdVae {
    /// Geometry owned by this concrete decoder and consumed by its budget planner and tiled driver,
    /// single-sourced from [`SVD_TILING_LAW`].
    pub const VAE_TILING: VaeTiling = match SVD_TILING_LAW.to_vae_tiling() {
        Some(tiling) => tiling,
        None => unreachable!(),
    };

    /// Build from a VarBuilder rooted at the `vae/` safetensors (keys `encoder.*`, `decoder.*`,
    /// `quant_conv.*`).
    pub fn new(cfg: &VaeConfig, vb: VarBuilder) -> Result<Self> {
        let moments = 2 * cfg.latent_channels;
        // quant_conv is a 1×1 conv [8,8,1,1] — load as an [8,8] Linear over the moment channels.
        let qw = vb
            .get((moments, moments, 1, 1), "quant_conv.weight")?
            .reshape((moments, moments))?;
        let qb = vb.get(moments, "quant_conv.bias")?;
        Ok(Self {
            encoder: Encoder::load(cfg, vb.pp("encoder"))?,
            quant: Linear::new(qw, Some(qb)),
            decoder: TemporalDecoder::load(cfg, vb.pp("decoder"))?,
            scaling_factor: cfg.scaling_factor,
        })
    }

    /// The trained latent scale (`z = z · scaling_factor` for the diffusion model; the pipeline divides
    /// by it before [`decode`](Self::decode)).
    pub fn scaling_factor(&self) -> f32 {
        self.scaling_factor
    }

    /// Encode `[B, 3, H, W]` (NCHW, roughly `[-1, 1]`) → latent **mean** `[B, 4, H/8, W/8]` (raw,
    /// **unscaled** — `latent_dist.mode()`). This conditioning latent is fed through unscaled by
    /// design: diffusers SVD `_encode_vae_image` does NOT apply `scaling_factor` to it.
    pub fn encode_mode(&self, image: &Tensor) -> Result<Tensor> {
        let m = self.encoder.forward(image)?; // [B, 8, h, w]
        let (b, c, h, w) = m.dims4()?;
        // quant_conv (1×1) over channels: [B, C, h, w] → [B, h·w, C] → Linear → [B, C, h, w].
        let seq = m.reshape((b, c, h * w))?.transpose(1, 2)?.contiguous()?;
        let moments = __model_proof_output!(self.quant.forward(&seq))?
            .transpose(1, 2)?
            .reshape((b, c, h, w))?;
        // `DiagonalGaussian.mode()` = the mean = the first half of the channel axis.
        let half = c / 2;
        moments.narrow(1, 0, half)?.contiguous()
    }

    /// Decode a latent `[B·F, 4, H/8, W/8]` (NCHW, already divided by `scaling_factor`) → frames
    /// `[B·F, 3, H, W]`. Mirrors diffusers `vae.decode(z, num_frames)`.
    pub fn decode(&self, z: &Tensor, num_frames: usize) -> Result<Tensor> {
        self.decoder.forward(z, num_frames)
    }

    /// Decode one temporal chunk with a live-free-VRAM spatial plan. The shared Candle tiler owns the
    /// overlap/stitch arithmetic; this adapter only maps SVD's `[F,C,H,W]` layout to its
    /// `[B,C,F,H,W]` contract and keeps cancellation/progress responsive between spatial tiles.
    pub fn decode_budgeted_with_progress(
        &self,
        z: &Tensor,
        num_frames: usize,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<Tensor> {
        self.decode_budgeted_with_spatial_cap(z, num_frames, None, cancel, on_progress)
    }

    /// Like [`Self::decode_budgeted_with_progress`], additionally enforcing an explicit Rung-2
    /// spatial tile cap `(tile_edge_px, overlap_px)` from `GenerationMemory` when supplied.
    pub fn decode_budgeted_with_spatial_cap(
        &self,
        z: &Tensor,
        num_frames: usize,
        spatial_cap: Option<(u32, u32)>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<Tensor> {
        let (f, c, h, w) = z.dims4()?;
        if f != num_frames {
            return Err(candle_gen::CandleError::Msg(format!(
                "svd vae decode: latent frames {f} != requested chunk {num_frames}"
            )));
        }
        let latent = z
            .reshape((1, f, c, h, w))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?;
        let cfg = match spatial_cap {
            Some((edge, overlap)) => Some(TilingConfig::spatial_only(edge as i32, overlap as i32)),
            None => auto_tiling_budgeted_svd(
                (h * Self::VAE_TILING.spatial_scale as usize) as i32,
                (w * Self::VAE_TILING.spatial_scale as usize) as i32,
                f as i32,
            )?,
        };

        candle_gen::execution::policy(
            "svd_decode_chunk",
            serde_json::json!({"frames": f, "plan": format!("{cfg:?}")}),
        );
        let mut decode_tile = |tile: &Tensor| -> CResult<Tensor> {
            check_cancel(cancel)?;
            on_progress(Progress::Decoding);
            let (b, tc, tf, th, tw) = tile.dims5()?;
            debug_assert_eq!(b, 1);
            let flat = tile
                .permute((0, 2, 1, 3, 4))?
                .contiguous()?
                .reshape((tf, tc, th, tw))?;
            let decoded = self.decoder.forward(&flat, tf)?;
            let (_, oc, oh, ow) = decoded.dims4()?;
            Ok(decoded
                .reshape((1, tf, oc, oh, ow))?
                .permute((0, 2, 1, 3, 4))?
                .contiguous()?)
        };

        let decoded = match cfg {
            Some(cfg) => vae_tiling::decode_tiled(
                Self::VAE_TILING,
                "svd temporal vae",
                &latent,
                &cfg,
                &mut decode_tile,
            )?,
            None => decode_tile(&latent)?,
        };
        let (_, oc, _, oh, ow) = decoded.dims5()?;
        Ok(decoded
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .reshape((f, oc, oh, ow))?)
    }
}

impl LatentCodec for SvdVae {
    fn latent_space(&self) -> Option<&LatentSpace> {
        Some(&SVD_LATENT_SPACE)
    }

    fn tiling_law(&self) -> &TilingLaw {
        &SVD_TILING_LAW
    }

    fn supports_encode(&self) -> bool {
        true
    }

    fn decode(&self, latents: &Tensor) -> CResult<Tensor> {
        let was_4d = latents.rank() == 4;
        let z5 = if was_4d {
            latents.unsqueeze(2)?
        } else {
            latents.clone()
        };
        let (b, c, f, h, w) = z5.dims5()?;
        let unscaled = (z5 / f64::from(self.scaling_factor))?;
        let flat = unscaled
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .reshape((b * f, c, h, w))?;
        let decoded = self.decoder.forward(&flat, f)?;
        let (_, oc, oh, ow) = decoded.dims4()?;
        let out = decoded
            .reshape((b, f, oc, oh, ow))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?;
        if was_4d && out.dim(2)? == 1 {
            Ok(out.squeeze(2)?)
        } else {
            Ok(out)
        }
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(CandleError::Canceled);
        }
        let was_4d = latents.rank() == 4;
        let z5 = if was_4d {
            latents.unsqueeze(2)?
        } else {
            latents.clone()
        };
        let vae_tiling = self
            .tiling_law()
            .to_vae_tiling()
            .expect("svd tiling law exposes VaeTiling");
        let out = vae_tiling::decode_tiled(vae_tiling, "svd temporal vae", &z5, tiling, |tile| {
            if cancel.is_some_and(CancelFlag::is_cancelled) {
                return Err(CandleError::Canceled);
            }
            LatentCodec::decode(self, tile)
        })?;
        if was_4d && out.dim(2)? == 1 {
            Ok(out.squeeze(2)?)
        } else {
            Ok(out)
        }
    }

    fn encode(&self, image: &Tensor) -> CResult<Tensor> {
        let mode = self.encode_mode(image)?;
        Ok((mode * f64::from(self.scaling_factor))?)
    }
}

impl LatentDecoder for SvdVae {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.latent_space()
    }

    fn decode(&self, latents: &Tensor) -> CResult<Tensor> {
        LatentCodec::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Tensor> {
        LatentCodec::decode_tiled(self, latents, tiling, cancel)
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;
    use candle_gen::candle_core::Device;

    #[test]
    fn provider_tiling_is_load_bearing_at_both_shipped_geometries() {
        assert_eq!(
            SvdVae::VAE_TILING,
            VaeTiling {
                spatial_scale: 8,
                temporal_scale: 1,
                causal_temporal: false,
                full_res_channels: 256,
            }
        );

        for (width, height) in [(1024, 576), (576, 1024)] {
            let cap = SvdVae::VAE_TILING.writable_frame_cap(height, width);
            assert_eq!(cap, 14, "{width}x{height}");
            assert!(
                plan_svd_tiling(height, width, cap as i32, 1_000.0)
                    .unwrap()
                    .is_none(),
                "{width}x{height} at the exact write cap must remain single-pass with ample memory"
            );
            assert!(
                plan_svd_tiling(height, width, cap as i32 + 1, 1_000.0)
                    .unwrap()
                    .is_some(),
                "{width}x{height} one frame over the write cap must tile even with ample memory"
            );
        }
    }

    #[test]
    fn svd_plan_uses_chunk_frames_and_low_budget_selects_smaller_tiles() {
        let ample = plan_svd_tiling(576, 1024, 8, 1_000.0).unwrap();
        assert!(
            ample.is_none(),
            "ample live-free budget should stay monolithic"
        );

        let mid = plan_svd_tiling(576, 1024, 8, 24.0)
            .unwrap()
            .expect("32 GB-class budget should tile");
        let low = plan_svd_tiling(576, 1024, 8, 10.0)
            .unwrap()
            .expect("low but viable budget should select the floor tile");
        assert!(
            low.spatial.unwrap().tile_px < mid.spatial.unwrap().tile_px,
            "less live free VRAM must select a smaller tile"
        );
        assert!(
            plan_svd_tiling(576, 1024, 8, 1.0).is_err(),
            "impossible budgets must fail before an allocator OOM"
        );
    }

    #[test]
    fn the_product_chunk_is_not_write_cap_tiled_or_accumulator_dominated() {
        const PRODUCT_CHUNK: i64 = 8;
        const WIDTH: i64 = 1024;
        const HEIGHT: i64 = 576;
        assert!(
            PRODUCT_CHUNK <= SvdVae::VAE_TILING.writable_frame_cap(HEIGHT as i32, WIDTH as i32),
            "SceneWorks' resolved 8-frame pass is below the 14-frame write cap"
        );

        let accumulator_gib =
            SVD_VAE_ACCUM_BYTES_PER_VOXEL * (PRODUCT_CHUNK * WIDTH * HEIGHT) as f64 / GIB_F64;
        let smallest_tile = i64::from(*SVD_VAE_SPATIAL_PX.last().unwrap());
        let tile_activation_gib = SVD_VAE_FRAME_BYTES_PER_OUT_PX
            * (PRODUCT_CHUNK * smallest_tile * smallest_tile) as f64
            / GIB_F64;
        assert!(
            tile_activation_gib > accumulator_gib,
            "even the smallest candidate's activation term ({tile_activation_gib:.3} GiB) must \
             exceed the full-output accumulator ({accumulator_gib:.3} GiB); the accumulator is \
             not a universal SVD phase floor"
        );
        assert_eq!(
            estimated_svd_decode_peak_gib(
                PRODUCT_CHUNK,
                HEIGHT,
                WIDTH,
                PRODUCT_CHUNK,
                smallest_tile,
                smallest_tile,
            ),
            accumulator_gib + tile_activation_gib
        );
    }

    #[test]
    fn svd_overlap_stitch_reconstructs_a_constant_field() {
        let dev = Device::Cpu;
        let latent = Tensor::full(0.25f32, (1, 4, 2, 16, 16), &dev).unwrap();
        let cfg = TilingConfig::spatial_only(64, 32);
        let out = vae_tiling::decode_tiled(
            SvdVae::VAE_TILING,
            "svd stitch test",
            &latent,
            &cfg,
            |tile| -> Result<Tensor> {
                let (b, _, f, h, w) = tile.dims5()?;
                Tensor::full(0.25f32, (b, 3, f, h * 8, w * 8), tile.device())
            },
        )
        .unwrap();
        assert_eq!(out.dims(), &[1, 3, 2, 128, 128]);
        let values = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            values.iter().all(|v| (*v - 0.25).abs() < 1e-5),
            "overlap weights must form a seam-free partition of unity"
        );
    }

    #[test]
    fn svd_overlap_stitch_preserves_position_dependent_spatial_content() {
        let dev = Device::Cpu;
        let mut values = Vec::with_capacity(4 * 2 * 16 * 16);
        for c in 0..4 {
            for f in 0..2 {
                for y in 0..16 {
                    for x in 0..16 {
                        values.push((c * 10_000 + f * 1_000 + y * 16 + x) as f32);
                    }
                }
            }
        }
        let latent = Tensor::from_vec(values, (1, 4, 2, 16, 16), &dev).unwrap();
        let decode_nearest = |tile: &Tensor| -> Result<Tensor> {
            let (b, c, f, h, w) = tile.dims5()?;
            tile.permute((0, 2, 1, 3, 4))?
                .contiguous()?
                .reshape((b * f, c, h, w))?
                .upsample_nearest2d(h * 8, w * 8)?
                .reshape((b, f, c, h * 8, w * 8))?
                .permute((0, 2, 1, 3, 4))
        };
        let expected = decode_nearest(&latent).unwrap();
        let actual = vae_tiling::decode_tiled(
            SvdVae::VAE_TILING,
            "svd position-dependent stitch test",
            &latent,
            &TilingConfig::spatial_only(64, 32),
            decode_nearest,
        )
        .unwrap();
        let max_diff = (&actual - &expected)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max_diff < 1e-2,
            "tile offsets/order/overlap must preserve spatially varying content; max diff {max_diff}"
        );
    }

    /// Tiny synthetic SVD resident-vs-optimized parity proof (`SW-7441` AC2):
    /// compares resident untiled SVD encode+decode against staged (encode → explicit drop +
    /// `CandleExecPolicy::synchronize` → reload decoder) and spatially tiled decode
    /// (`decode_budgeted_with_spatial_cap`).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_staged_and_tiled_decode_parity() {
        use candle_gen::candle_core::{DType, Device};
        use std::collections::HashMap;

        let dev = Device::Cpu;
        let cfg = VaeConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![32, 32, 32, 32],
            layers_per_block: 1,
            scaling_factor: 0.18215,
        };
        let rnd = |shape: &[usize], seed: u64, scale: f32| -> Tensor {
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| {
                    (((i as u64).wrapping_mul(2_654_435_761).wrapping_add(seed)) as f32 * 1e-6)
                        .sin()
                        * scale
                })
                .collect();
            Tensor::from_vec(data, shape, &dev).unwrap()
        };
        let mut w: HashMap<String, Tensor> = HashMap::new();
        let put_gn = |w: &mut HashMap<String, Tensor>, pfx: &str, c: usize| {
            w.insert(
                format!("{pfx}.weight"),
                Tensor::ones(c, DType::F32, &dev).unwrap(),
            );
            w.insert(
                format!("{pfx}.bias"),
                Tensor::zeros(c, DType::F32, &dev).unwrap(),
            );
        };
        let put_conv2 = |w: &mut HashMap<String, Tensor>,
                         pfx: &str,
                         out_c: usize,
                         in_c: usize,
                         k: usize,
                         seed: u64| {
            w.insert(
                format!("{pfx}.weight"),
                rnd(&[out_c, in_c, k, k], seed, 0.02),
            );
            w.insert(
                format!("{pfx}.bias"),
                Tensor::zeros(out_c, DType::F32, &dev).unwrap(),
            );
        };
        let put_tconv = |w: &mut HashMap<String, Tensor>,
                         pfx: &str,
                         out_c: usize,
                         in_c: usize,
                         kd: usize,
                         seed: u64| {
            w.insert(
                format!("{pfx}.weight"),
                rnd(&[out_c, in_c, kd, 1, 1], seed, 0.02),
            );
            w.insert(
                format!("{pfx}.bias"),
                Tensor::zeros(out_c, DType::F32, &dev).unwrap(),
            );
        };
        let put_lin = |w: &mut HashMap<String, Tensor>, pfx: &str, c: usize, seed: u64| {
            w.insert(format!("{pfx}.weight"), rnd(&[c, c], seed, 0.02));
            w.insert(
                format!("{pfx}.bias"),
                Tensor::zeros(c, DType::F32, &dev).unwrap(),
            );
        };
        let put_spatial_res = |w: &mut HashMap<String, Tensor>, pfx: &str, c: usize, seed: u64| {
            put_gn(w, &format!("{pfx}.norm1"), c);
            put_conv2(w, &format!("{pfx}.conv1"), c, c, 3, seed);
            put_gn(w, &format!("{pfx}.norm2"), c);
            put_conv2(w, &format!("{pfx}.conv2"), c, c, 3, seed + 1);
        };
        let put_st_res = |w: &mut HashMap<String, Tensor>, pfx: &str, c: usize, seed: u64| {
            put_spatial_res(w, &format!("{pfx}.spatial_res_block"), c, seed);
            put_gn(w, &format!("{pfx}.temporal_res_block.norm1"), c);
            put_tconv(
                w,
                &format!("{pfx}.temporal_res_block.conv1"),
                c,
                c,
                3,
                seed + 2,
            );
            put_gn(w, &format!("{pfx}.temporal_res_block.norm2"), c);
            put_tconv(
                w,
                &format!("{pfx}.temporal_res_block.conv2"),
                c,
                c,
                3,
                seed + 3,
            );
            w.insert(
                format!("{pfx}.time_mixer.mix_factor"),
                Tensor::from_vec(vec![0.0f32], 1, &dev).unwrap(),
            );
        };
        let put_attn = |w: &mut HashMap<String, Tensor>, pfx: &str, c: usize, seed: u64| {
            put_gn(w, &format!("{pfx}.group_norm"), c);
            put_lin(w, &format!("{pfx}.to_q"), c, seed);
            put_lin(w, &format!("{pfx}.to_k"), c, seed + 1);
            put_lin(w, &format!("{pfx}.to_v"), c, seed + 2);
            put_lin(w, &format!("{pfx}.to_out.0"), c, seed + 3);
        };

        let c = 32usize;
        let moments = 2 * cfg.latent_channels;
        put_conv2(&mut w, "quant_conv", moments, moments, 1, 1);

        // Encoder
        put_conv2(&mut w, "encoder.conv_in", c, cfg.in_channels, 3, 10);
        for i in 0..4 {
            for j in 0..cfg.layers_per_block {
                put_spatial_res(
                    &mut w,
                    &format!("encoder.down_blocks.{i}.resnets.{j}"),
                    c,
                    100 + (i * 10 + j) as u64,
                );
            }
            if i < 3 {
                put_conv2(
                    &mut w,
                    &format!("encoder.down_blocks.{i}.downsamplers.0.conv"),
                    c,
                    c,
                    3,
                    200 + i as u64,
                );
            }
        }
        put_spatial_res(&mut w, "encoder.mid_block.resnets.0", c, 300);
        put_attn(&mut w, "encoder.mid_block.attentions.0", c, 310);
        put_spatial_res(&mut w, "encoder.mid_block.resnets.1", c, 320);
        put_gn(&mut w, "encoder.conv_norm_out", c);
        put_conv2(&mut w, "encoder.conv_out", moments, c, 3, 330);

        // TemporalDecoder
        put_conv2(&mut w, "decoder.conv_in", c, cfg.latent_channels, 3, 400);
        put_st_res(&mut w, "decoder.mid_block.resnets.0", c, 410);
        put_attn(&mut w, "decoder.mid_block.attentions.0", c, 420);
        put_st_res(&mut w, "decoder.mid_block.resnets.1", c, 430);
        for i in 0..4 {
            for j in 0..(cfg.layers_per_block + 1) {
                put_st_res(
                    &mut w,
                    &format!("decoder.up_blocks.{i}.resnets.{j}"),
                    c,
                    500 + (i * 20 + j * 5) as u64,
                );
            }
            if i < 3 {
                put_conv2(
                    &mut w,
                    &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
                    c,
                    c,
                    3,
                    700 + i as u64,
                );
            }
        }
        put_gn(&mut w, "decoder.conv_norm_out", c);
        put_conv2(&mut w, "decoder.conv_out", cfg.out_channels, c, 3, 750);
        put_tconv(
            &mut w,
            "decoder.time_conv_out",
            cfg.out_channels,
            cfg.out_channels,
            3,
            760,
        );

        let image = rnd(&[1, 3, 48, 48], 900, 0.5);
        let cancel = CancelFlag::new();

        // Resident path: encode and untiled decode on one resident VAE instance.
        let resident_vae =
            SvdVae::new(&cfg, VarBuilder::from_tensors(w.clone(), DType::F32, &dev)).unwrap();
        let lat_res = resident_vae.encode_mode(&image).unwrap();
        let lat_2f = Tensor::cat(&[&lat_res, &lat_res], 0).unwrap();
        let out_res = resident_vae.decode(&lat_2f, 2).unwrap();

        // Optimized staged + spatially tiled path:
        // Phase 1: encode conditioning -> explicitly drop encoder VAE + synchronize.
        let lat_staged = {
            let phase1_vae =
                SvdVae::new(&cfg, VarBuilder::from_tensors(w.clone(), DType::F32, &dev)).unwrap();
            let lat = phase1_vae.encode_mode(&image).unwrap();
            drop(phase1_vae);
            let exec = candle_gen::exec_policy::CandleExecPolicy::new(dev.clone());
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(&exec).unwrap();
            Tensor::cat(&[&lat, &lat], 0).unwrap()
        };
        // Phase 2: reload decoder and verify both exact staged untiled decode AND spatially tiled
        // decode (32px tile with 8px overlap over 48x48 output -> 2x2 tiles).
        let phase2_vae = SvdVae::new(&cfg, VarBuilder::from_tensors(w, DType::F32, &dev)).unwrap();
        let out_staged_untiled = phase2_vae.decode(&lat_staged, 2).unwrap();
        let staged_diff = (&out_res - &out_staged_untiled)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(
            staged_diff, 0.0,
            "staged untiled decode must be bit-identical"
        );

        let out_tiled = phase2_vae
            .decode_budgeted_with_spatial_cap(&lat_staged, 2, Some((32, 8)), &cancel, &mut |_| {})
            .unwrap();
        assert_eq!(out_tiled.dims(), out_res.dims());
        assert!(out_tiled
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|x| x.is_finite()));
        let tiled_diff = (&out_res - &out_tiled)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            tiled_diff < 5e-2,
            "SVD resident vs staged+tiled decode max_diff={tiled_diff:.3e}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::budget_tests::resident_vs_optimized_staged_and_tiled_decode_parity");
    }
}
