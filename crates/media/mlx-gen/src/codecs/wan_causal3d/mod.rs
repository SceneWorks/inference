//! Shared Wan causal 3-D (and folded single-frame 2-D) VAE codec on MLX
//! (`ENG-10` / `COMP-2` / `MEM-1` / `DEC-7`).
//!
//! One parametric codec [`WanCausal3d`] behind [`LatentCodec`] and [`LatentDecoder`] covering:
//! - **Wan 2.1 (`Wan21`)**: z16 causal-3D video VAE (NCTHW, `8×` spatial / `4×` non-causal decode,
//!   fused `pad(silu(norm(x)))`, per-stage `DeadStageBuffers::Release`, used by `Wan 2.1/2.2-14B`,
//!   `Bernini`, `SCAIL2`, `Krea-Realtime`, and [`WanSingleFrameDecoder`] override).
//! - **Wan 2.2 (`Wan22`)**: z48 causal-3D residual video VAE (channels-last NTHWC, `16×` spatial
//!   with `2×2` patchify + `4×` causal temporal, `DupUp`/`AvgDown` parameter-free shortcuts, f32
//!   norm island).
//! - **Qwen-Image (`QwenImage`)**: z16 causal-3D still-image VAE (NCTHW `T=1`, `quant_conv` /
//!   `post_quant_conv`, iOS bounded decode quanta & query-chunked mid attention, used by
//!   `Qwen-Image`, `Krea`, and `Anima`).
//! - **Qwen-Image 2.1 (`QwenImage21`)**: z64 RGBA still-image VAE (NHWC folded 2-D convs,
//!   `16×` spatial, `DupUp`/`AvgDown`, `Trace` stage localization, `drop_encoder`, RGBA/RGB).

pub mod blocks;
pub mod config;

use std::path::Path;

use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{
    add, clip, concatenate_axis, divide, maximum, minimum, multiply, split, subtract,
};
use mlx_rs::{Array, Dtype};

use crate::attention::AttentionPlan;
use crate::decoder::LatentDecoder;
use crate::exec_policy::MlxExecPolicy;
use crate::gen_core::exec_policy::ExecPolicy as _;
use crate::tiling::{
    AxisTile, TilingConfig, VaeTiling, MIN_TEMPORAL_TILE_LATENT_FRAMES,
    MIN_TEMPORAL_TILE_LATENT_OVERLAP,
};
use crate::vae_tiling::{tiled_decode, tiled_decode_with_finalizer, tiled_decode_with_hooks};
use crate::weights::Weights;
use crate::{
    CancelFlag, Error, LoadSpec, ModelDescriptor, PinnedWeightsFile, Result, WeightsSource,
    VAE_COMPONENT,
};
use gen_core::latent::{
    LatentSpace, QWEN_IMAGE_2_1_Z64_LATENT_SPACE, QWEN_KREA_Z16_LATENT_SPACE, WAN_Z16_LATENT_SPACE,
    WAN_Z16_VIDEO_LATENT_SPACE, WAN_Z48_LATENT_SPACE,
};
use gen_core::latent_codec::TilingLaw;

use super::LatentCodec;
pub use blocks::{
    apply_channel_norm, block_release_count, channel_norm_bytes, element_bytes,
    final_normalize_bytes, last_t_axis, ncthw, rgba_to_rgb_over_white, rms_norm_channels,
    tile_fold_bytes, DeadStageBuffers, FeatCache, WanAttnBlock, WanAvgDown, WanConv,
    WanDecoderStage, WanDupUp, WanEncoderStage, WanHead, WanMidBlock, WanResBlock, WanResample,
    CACHE_T, DECODE_ATTENTION_QUANTUM, DECODE_ATTENTION_SCORE_ELEMENTS,
    DECODE_FINAL_NORMALIZE_QUANTUM, DECODE_HEAD_QUANTUM, DECODE_OUTPUT_QUANTUM,
    DECODE_RESNET_QUANTUM, DECODE_TILE_FOLD_QUANTUM, DECODE_UPSAMPLE_QUANTUM,
};
use blocks::{contiguous, decode_quantum, scalar, slice_axis};
pub use config::{
    production_wan22_weight_schema, Wan22TensorSpec, Wan22Topology, Wan22WeightSchema,
    WanCausal3dConfig, WanCausal3dKeyDialect, WanCausal3dVariant, WanChannelNormSpec,
    WanTensorLayout,
};

const WAN_TEMPORAL_UPSAMPLE: [bool; 3] = [true, true, false];
const WAN_TEMPORAL_DOWNSAMPLE: [bool; 3] = [false, true, true];

/// Optional per-stage NCHW f32 capture for `QwenImage21` parity diagnostics.
pub struct Trace<'a>(pub Option<&'a mut Vec<(String, Array)>>);

impl Trace<'_> {
    fn push_nhwc(&mut self, name: impl Into<String>, nhwc: &Array) -> Result<()> {
        if let Some(sink) = self.0.as_deref_mut() {
            sink.push((
                name.into(),
                nhwc.transpose_axes(&[0, 3, 1, 2])?
                    .as_dtype(Dtype::Float32)?,
            ));
        }
        Ok(())
    }
}

/// Parametric causal-3D decoder shared across all four Wan causal variants.
pub struct WanDecoder {
    conv1: WanConv,
    mid_block: WanMidBlock,
    stages: Vec<WanDecoderStage>,
    head: WanHead,
}

impl WanDecoder {
    pub fn from_weights(w: &Weights, cfg: &WanCausal3dConfig) -> Result<Self> {
        let (conv1_k, causal_override, pad_override) = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat => ("decoder.conv1", None, None),
            WanCausal3dKeyDialect::Wan22MlxSanitized => ("decoder.conv1", Some(2), Some((1, 1))),
            WanCausal3dKeyDialect::QwenImageInternal => ("decoder.conv_in", Some(2), Some((1, 1))),
            WanCausal3dKeyDialect::QwenImage21Diffusers => {
                ("decoder.conv_in", Some(0), Some((1, 1)))
            }
        };
        let conv1 = WanConv::from_weights(w, conv1_k, cfg, 1, causal_override, pad_override, 1)?;
        let mid_prefix = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat | WanCausal3dKeyDialect::Wan22MlxSanitized => {
                "decoder.middle"
            }
            WanCausal3dKeyDialect::QwenImageInternal
            | WanCausal3dKeyDialect::QwenImage21Diffusers => "decoder.mid_block",
        };
        let mid_block = WanMidBlock::from_weights(w, mid_prefix, cfg)?;

        let num_stages = cfg.dim_mult.len();
        let mut stages = Vec::with_capacity(num_stages);

        match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat => {
                let mut next = 0usize;
                for stage in 0..num_stages {
                    let mut resblocks = Vec::with_capacity(cfg.num_res_blocks + 1);
                    for _ in 0..=cfg.num_res_blocks {
                        resblocks.push(WanResBlock::from_weights(
                            w,
                            &format!("decoder.upsamples.{next}"),
                            cfg,
                        )?);
                        next += 1;
                    }
                    let upsample = if let Some(&temporal) = WAN_TEMPORAL_UPSAMPLE.get(stage) {
                        let up = WanResample::from_weights(
                            w,
                            &format!("decoder.upsamples.{next}"),
                            cfg,
                            true,
                            temporal,
                        )?;
                        next += 1;
                        Some(up)
                    } else {
                        None
                    };
                    stages.push(WanDecoderStage {
                        resblocks,
                        upsample,
                        shortcut: None,
                    });
                }
            }
            WanCausal3dKeyDialect::Wan22MlxSanitized => {
                let dims = Wan22Topology::from_i32(
                    cfg.decoder_base_dim as i32,
                    cfg.enc_dim as i32,
                    cfg.z_dim as i32,
                )?
                .decoder_stage_dims();
                for stage in 0..num_stages {
                    let in_c = dims[stage] as i32;
                    let out_c = dims[stage + 1] as i32;
                    let prefix = format!("decoder.upsamples.{stage}");
                    let up_flag = stage != num_stages - 1;
                    let temporal = WAN_TEMPORAL_UPSAMPLE.get(stage).copied().unwrap_or(false);
                    let res_count = cfg.num_res_blocks + 1;
                    let mut resblocks = Vec::with_capacity(res_count);
                    for i in 0..res_count {
                        resblocks.push(WanResBlock::from_weights(
                            w,
                            &format!("{prefix}.upsamples.{i}"),
                            cfg,
                        )?);
                    }
                    let upsample = if up_flag {
                        Some(WanResample::from_weights(
                            w,
                            &format!("{prefix}.upsamples.{res_count}"),
                            cfg,
                            true,
                            temporal,
                        )?)
                    } else {
                        None
                    };
                    let shortcut = if up_flag {
                        Some(WanDupUp::new(
                            in_c,
                            out_c,
                            if temporal { 2 } else { 1 },
                            2,
                            cfg.layout,
                        ))
                    } else {
                        None
                    };
                    stages.push(WanDecoderStage {
                        resblocks,
                        upsample,
                        shortcut,
                    });
                }
            }
            WanCausal3dKeyDialect::QwenImageInternal => {
                for stage in 0..num_stages {
                    let prefix = format!("decoder.up_block{stage}");
                    let res_count = cfg.num_res_blocks + 1;
                    let mut resblocks = Vec::with_capacity(res_count);
                    for i in 0..res_count {
                        resblocks.push(WanResBlock::from_weights(
                            w,
                            &format!("{prefix}.resnets.{i}"),
                            cfg,
                        )?);
                    }
                    let upsample = if stage + 1 < num_stages {
                        Some(WanResample::from_weights(
                            w,
                            &format!("{prefix}.upsamplers.0"),
                            cfg,
                            true,
                            false,
                        )?)
                    } else {
                        None
                    };
                    stages.push(WanDecoderStage {
                        resblocks,
                        upsample,
                        shortcut: None,
                    });
                }
            }
            WanCausal3dKeyDialect::QwenImage21Diffusers => {
                let dims: Vec<usize> = std::iter::once(*cfg.dim_mult.last().unwrap_or(&1))
                    .chain(cfg.dim_mult.iter().rev().copied())
                    .map(|m| cfg.decoder_base_dim * m)
                    .collect();
                let temporal_upsample: Vec<bool> =
                    cfg.temporal_downsample.iter().rev().copied().collect();
                let last = num_stages - 1;
                for stage in 0..num_stages {
                    let prefix = format!("decoder.up_blocks.{stage}");
                    let up_flag = stage != last;
                    let temporal =
                        up_flag && temporal_upsample.get(stage).copied().unwrap_or(false);
                    let resblocks = (0..=cfg.num_res_blocks)
                        .map(|j| {
                            WanResBlock::from_weights(w, &format!("{prefix}.resnets.{j}"), cfg)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let (in_dim, out_dim) = (dims[stage] as i32, dims[stage + 1] as i32);
                    let (upsample, shortcut) = if up_flag {
                        let factor = if temporal { 2 } else { 1 } * 4;
                        if (out_dim * factor) % in_dim != 0 {
                            return Err(Error::Msg(format!(
                                "qwen_image_2_1 vae: decoder stage {stage}: {out_dim}·{factor} is not divisible by {in_dim}"
                            )));
                        }
                        (
                            Some(WanResample::from_weights(
                                w,
                                &format!("{prefix}.upsampler"),
                                cfg,
                                true,
                                false,
                            )?),
                            Some(WanDupUp::new(
                                in_dim,
                                out_dim,
                                if temporal { 2 } else { 1 },
                                2,
                                cfg.layout,
                            )),
                        )
                    } else {
                        (None, None)
                    };
                    stages.push(WanDecoderStage {
                        resblocks,
                        upsample,
                        shortcut,
                    });
                }
            }
        }

        let head_prefix = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat | WanCausal3dKeyDialect::Wan22MlxSanitized => {
                "decoder.head"
            }
            WanCausal3dKeyDialect::QwenImageInternal
            | WanCausal3dKeyDialect::QwenImage21Diffusers => "decoder",
        };
        let head = WanHead::from_weights(w, head_prefix, cfg)?;

        Ok(Self {
            conv1,
            mid_block,
            stages,
            head,
        })
    }

    pub fn conv1(&self) -> &WanConv {
        &self.conv1
    }

    pub fn mid_block(&self) -> &WanMidBlock {
        &self.mid_block
    }

    pub fn stages(&self) -> &[WanDecoderStage] {
        &self.stages
    }

    pub fn head(&self) -> &WanHead {
        &self.head
    }

    /// Number of release boundaries per single tail pass (pinned by `Wan21` / `Wan22` tests).
    pub fn tail_release_count(&self, cfg: &WanCausal3dConfig) -> usize {
        match cfg.variant {
            WanCausal3dVariant::Wan21 => self
                .stages
                .iter()
                .map(|s| s.resblocks.len() + usize::from(s.upsample.is_some()))
                .sum(),
            WanCausal3dVariant::Wan22 => self
                .stages
                .iter()
                .map(|s| {
                    2 * s.resblocks.len()
                        + usize::from(s.upsample.is_some())
                        + usize::from(s.shortcut.is_some())
                        + 1
                })
                .sum(),
            WanCausal3dVariant::QwenImage | WanCausal3dVariant::QwenImage21 => 0,
        }
    }

    pub fn forward(&self, x: &Array, cfg: &WanCausal3dConfig) -> Result<Array> {
        let mut trace = Trace(None);
        let dead = match cfg.variant {
            WanCausal3dVariant::Wan21 | WanCausal3dVariant::Wan22 => DeadStageBuffers::Release,
            WanCausal3dVariant::QwenImage | WanCausal3dVariant::QwenImage21 => {
                DeadStageBuffers::Keep
            }
        };
        let mid = self.forward_middle_traced(x, cfg, &mut trace)?;
        self.forward_upsample_tail_traced(&mid, cfg, dead, &mut trace)
    }

    pub fn forward_middle(&self, x: &Array, cfg: &WanCausal3dConfig) -> Result<Array> {
        let mut trace = Trace(None);
        self.forward_middle_traced(x, cfg, &mut trace)
    }

    pub(super) fn forward_middle_traced(
        &self,
        x: &Array,
        cfg: &WanCausal3dConfig,
        trace: &mut Trace<'_>,
    ) -> Result<Array> {
        let mut h = if cfg.enable_ios_quanta {
            decode_quantum(
                DECODE_HEAD_QUANTUM,
                self.conv1.quantum_bytes(ncthw(x), element_bytes(x)),
                || self.conv1.forward(x, None),
            )?
        } else {
            self.conv1.forward(x, None)?
        };
        if cfg.variant == WanCausal3dVariant::QwenImage21 {
            trace.push_nhwc("decoder/conv_in", &h)?;
        }
        h = self.mid_block.forward(&h, cfg, DeadStageBuffers::Keep)?;
        if cfg.variant == WanCausal3dVariant::Wan22 {
            MlxExecPolicy::new().materialize(&h)?;
        }
        if cfg.variant == WanCausal3dVariant::QwenImage21 {
            trace.push_nhwc("decoder/mid_block", &h)?;
        }
        Ok(h)
    }

    pub fn forward_upsample_tail(
        &self,
        middle: &Array,
        cfg: &WanCausal3dConfig,
        dead: DeadStageBuffers,
    ) -> Result<Array> {
        let mut trace = Trace(None);
        self.forward_upsample_tail_traced(middle, cfg, dead, &mut trace)
    }

    pub(super) fn forward_upsample_tail_traced(
        &self,
        middle: &Array,
        cfg: &WanCausal3dConfig,
        dead: DeadStageBuffers,
        trace: &mut Trace<'_>,
    ) -> Result<Array> {
        let mut x = middle.clone();
        for (i, stage) in self.stages.iter().enumerate() {
            x = stage.forward(&x, true, cfg, dead)?;
            if cfg.variant == WanCausal3dVariant::Wan22 {
                dead.materialize(&x)?;
            }
            if cfg.variant == WanCausal3dVariant::QwenImage21 {
                trace.push_nhwc(format!("decoder/up_block_{i}"), &x)?;
            }
        }
        let out = self.head.forward(&x, cfg)?;
        if cfg.variant == WanCausal3dVariant::QwenImage21 {
            trace.push_nhwc("decoder/conv_out", &out)?;
        }
        Ok(out)
    }

    pub fn forward_output(&self, x: &Array, cfg: &WanCausal3dConfig) -> Result<Array> {
        let y = apply_channel_norm(x, self.head.norm(), cfg.layout, cfg.norm)?;
        self.head.conv().forward(&crate::nn::silu(&y)?, None)
    }

    pub fn output_quantum_bytes(&self, x: [u64; 5], eb: u64) -> u64 {
        self.head.quantum_bytes(x, eb)
    }
}

/// Parametric causal-3D encoder shared across all four Wan causal variants.
pub struct WanEncoder {
    conv1: WanConv,
    stages: Vec<WanEncoderStage>,
    mid_block: WanMidBlock,
    head: WanHead,
    cache_slots: usize,
}

impl WanEncoder {
    pub fn from_weights(w: &Weights, cfg: &WanCausal3dConfig) -> Result<Self> {
        let (conv1_k, causal_override, pad_override) = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat => ("encoder.conv1", None, None),
            WanCausal3dKeyDialect::Wan22MlxSanitized => ("encoder.conv1", Some(2), Some((1, 1))),
            WanCausal3dKeyDialect::QwenImageInternal => ("encoder.conv_in", Some(2), Some((1, 1))),
            WanCausal3dKeyDialect::QwenImage21Diffusers => {
                ("encoder.conv_in", Some(0), Some((1, 1)))
            }
        };
        let conv1 = WanConv::from_weights(w, conv1_k, cfg, 1, causal_override, pad_override, 1)?;
        let num_stages = cfg.dim_mult.len();
        let mut stages = Vec::with_capacity(num_stages);
        let mut cache_slots = 1usize; // conv1

        match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat => {
                let mut next = 0usize;
                for stage in 0..num_stages {
                    let mut resblocks = Vec::with_capacity(cfg.num_res_blocks);
                    for _ in 0..cfg.num_res_blocks {
                        resblocks.push(WanResBlock::from_weights(
                            w,
                            &format!("encoder.downsamples.{next}"),
                            cfg,
                        )?);
                        next += 1;
                        cache_slots += 2;
                    }
                    let downsample = if let Some(&temporal) = WAN_TEMPORAL_DOWNSAMPLE.get(stage) {
                        let d = WanResample::from_weights(
                            w,
                            &format!("encoder.downsamples.{next}"),
                            cfg,
                            false,
                            temporal,
                        )?;
                        next += 1;
                        if temporal {
                            cache_slots += 1;
                        }
                        Some(d)
                    } else {
                        None
                    };
                    stages.push(WanEncoderStage {
                        resblocks,
                        downsample,
                        shortcut: None,
                    });
                }
            }
            WanCausal3dKeyDialect::Wan22MlxSanitized => {
                let dims = Wan22Topology::from_i32(
                    cfg.decoder_base_dim as i32,
                    cfg.enc_dim as i32,
                    cfg.z_dim as i32,
                )?
                .encoder_stage_dims();
                for stage in 0..num_stages {
                    let in_c = dims[stage] as i32;
                    let out_c = dims[stage + 1] as i32;
                    let prefix = format!("encoder.downsamples.{stage}");
                    let down_flag = stage + 1 < num_stages;
                    let temporal = WAN_TEMPORAL_DOWNSAMPLE.get(stage).copied().unwrap_or(false);
                    let mut resblocks = Vec::with_capacity(cfg.num_res_blocks);
                    for i in 0..cfg.num_res_blocks {
                        resblocks.push(WanResBlock::from_weights(
                            w,
                            &format!("{prefix}.downsamples.{i}"),
                            cfg,
                        )?);
                    }
                    let downsample = if down_flag {
                        Some(WanResample::from_weights(
                            w,
                            &format!("{prefix}.downsamples.{}", cfg.num_res_blocks),
                            cfg,
                            false,
                            temporal,
                        )?)
                    } else {
                        None
                    };
                    let shortcut = Some(WanAvgDown::new(
                        in_c,
                        out_c,
                        if temporal { 2 } else { 1 },
                        if down_flag { 2 } else { 1 },
                        cfg.layout,
                    ));
                    let stage_obj = WanEncoderStage {
                        resblocks,
                        downsample,
                        shortcut,
                    };
                    cache_slots += stage_obj.cached_convs();
                    stages.push(stage_obj);
                }
            }
            WanCausal3dKeyDialect::QwenImageInternal => {
                for stage in 0..num_stages {
                    let prefix = format!("encoder.down_blocks.{stage}");
                    let mut resblocks = Vec::with_capacity(cfg.num_res_blocks);
                    for i in 0..cfg.num_res_blocks {
                        resblocks.push(WanResBlock::from_weights(
                            w,
                            &format!("{prefix}.resnets.{i}"),
                            cfg,
                        )?);
                    }
                    let downsample = if stage + 1 < num_stages {
                        Some(WanResample::from_weights(
                            w,
                            &format!("{prefix}.downsamplers.0"),
                            cfg,
                            false,
                            false,
                        )?)
                    } else {
                        None
                    };
                    stages.push(WanEncoderStage {
                        resblocks,
                        downsample,
                        shortcut: None,
                    });
                }
            }
            WanCausal3dKeyDialect::QwenImage21Diffusers => {
                let dims: Vec<usize> = std::iter::once(1)
                    .chain(cfg.dim_mult.iter().copied())
                    .map(|m| cfg.base_dim * m)
                    .collect();
                let last = num_stages - 1;
                for stage in 0..num_stages {
                    let prefix = format!("encoder.down_blocks.{stage}");
                    let down = stage != last;
                    let temporal =
                        down && cfg.temporal_downsample.get(stage).copied().unwrap_or(false);
                    let resblocks = (0..cfg.num_res_blocks)
                        .map(|j| {
                            WanResBlock::from_weights(w, &format!("{prefix}.resnets.{j}"), cfg)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let downsample = if down {
                        Some(WanResample::from_weights(
                            w,
                            &format!("{prefix}.downsampler"),
                            cfg,
                            false,
                            false,
                        )?)
                    } else {
                        None
                    };
                    let (in_dim, out_dim) = (dims[stage] as i32, dims[stage + 1] as i32);
                    let factor = if temporal { 2 } else { 1 } * if down { 4 } else { 1 };
                    if (in_dim * factor) % out_dim != 0 {
                        return Err(Error::Msg(format!(
                            "qwen_image_2_1 vae: encoder stage {stage}: {in_dim}·{factor} is not divisible by {out_dim}"
                        )));
                    }
                    stages.push(WanEncoderStage {
                        resblocks,
                        downsample,
                        shortcut: Some(WanAvgDown::new(
                            in_dim,
                            out_dim,
                            if temporal { 2 } else { 1 },
                            if down { 2 } else { 1 },
                            cfg.layout,
                        )),
                    });
                }
            }
        }
        cache_slots += 5; // middle: 2 resblocks × 2 convs + head conv

        let mid_prefix = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat | WanCausal3dKeyDialect::Wan22MlxSanitized => {
                "encoder.middle"
            }
            WanCausal3dKeyDialect::QwenImageInternal
            | WanCausal3dKeyDialect::QwenImage21Diffusers => "encoder.mid_block",
        };
        let mid_block = WanMidBlock::from_weights(w, mid_prefix, cfg)?;

        let head_prefix = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat | WanCausal3dKeyDialect::Wan22MlxSanitized => {
                "encoder.head"
            }
            WanCausal3dKeyDialect::QwenImageInternal
            | WanCausal3dKeyDialect::QwenImage21Diffusers => "encoder",
        };
        let head = WanHead::from_weights(w, head_prefix, cfg)?;

        Ok(Self {
            conv1,
            stages,
            mid_block,
            head,
            cache_slots,
        })
    }

    pub fn stages(&self) -> &[WanEncoderStage] {
        &self.stages
    }

    pub fn cache_slots(&self) -> usize {
        self.cache_slots
    }

    pub(super) fn forward_cached(
        &self,
        x: &Array,
        cfg: &WanCausal3dConfig,
        cache: &mut FeatCache,
    ) -> Result<Array> {
        let dead = DeadStageBuffers::Release;
        let t_axis = cfg.layout.cached_temporal_axis()?;
        let mut h = blocks::cached_conv(&self.conv1, x, t_axis, cache)?;
        dead.materialize_with_cache(&h, cache)?;
        for stage in &self.stages {
            h = stage.forward_cached(&h, cfg, cache)?;
            if cfg.variant == WanCausal3dVariant::Wan22 {
                dead.materialize_with_cache(&h, cache)?;
            }
        }
        h = self.mid_block.forward_cached(&h, cfg, cache)?;
        let out = self.head.forward_cached(&h, cfg, cache)?;
        dead.materialize_with_cache(&out, cache)?;
        Ok(out)
    }

    pub fn forward_uncached(
        &self,
        x: &Array,
        cfg: &WanCausal3dConfig,
        trace: &mut Trace<'_>,
    ) -> Result<Array> {
        let mut h = self.conv1.forward(x, None)?;
        if cfg.variant == WanCausal3dVariant::QwenImage21 {
            trace.push_nhwc("encoder/conv_in", &h)?;
        }
        for (i, stage) in self.stages.iter().enumerate() {
            h = stage.forward_uncached(&h, cfg)?;
            if cfg.variant == WanCausal3dVariant::QwenImage21 {
                trace.push_nhwc(format!("encoder/down_block_{i}"), &h)?;
            }
        }
        h = self.mid_block.forward(&h, cfg, DeadStageBuffers::Keep)?;
        if cfg.variant == WanCausal3dVariant::QwenImage21 {
            trace.push_nhwc("encoder/mid_block", &h)?;
        }
        let out = self.head.forward(&h, cfg)?;
        if cfg.variant == WanCausal3dVariant::QwenImage21 {
            trace.push_nhwc("encoder/conv_out", &out)?;
        }
        Ok(out)
    }
}

/// Spatial `2×2` patchify on NTHWC `[B, T, 2H, 2W, C] -> [B, T, H, W, 4C]`.
pub fn patchify_nthwc(x: &Array, p: i32) -> Result<Array> {
    if p == 1 {
        return Ok(x.clone());
    }
    let sh = x.shape();
    let (b, t, hf, wf, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    let (h, w) = (hf / p, wf / p);
    let x = x.reshape(&[b, t, h, p, w, p, c])?;
    let x = x.transpose_axes(&[0, 1, 2, 4, 6, 5, 3])?;
    Ok(x.reshape(&[b, t, h, w, c * p * p])?)
}

/// Inverse spatial `2×2` unpatchify on NTHWC `[B, T, H, W, 4C] -> [B, T, 2H, 2W, C]`.
pub fn unpatchify_nthwc(x: &Array, p: i32) -> Result<Array> {
    if p == 1 {
        return Ok(x.clone());
    }
    let sh = x.shape();
    let (b, t, h, w, cpacked) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    let c = cpacked / (p * p);
    let x = x.reshape(&[b, t, h, w, c, p, p])?;
    let x = x.transpose_axes(&[0, 1, 2, 6, 3, 5, 4])?;
    Ok(x.reshape(&[b, t, h * p, w * p, c])?)
}

/// `DiagonalGaussianDistribution.sample()`: `mean + exp(0.5·clamp(logvar, −30, 20))·eps`.
pub fn reparameterize(mean: &Array, logvar: &Array, eps: &Array) -> Result<Array> {
    let logvar = minimum(&maximum(logvar, scalar(-30.0))?, scalar(20.0))?;
    let std = multiply(&logvar, scalar(0.5))?.exp()?;
    Ok(add(mean, &multiply(&std, eps)?)?)
}

/// Validate a temporal tile policy before crossing a generic [`LatentDecoder`] seam (`sc-15325`).
pub fn validate_decoder_tiling(
    cfg: &TilingConfig,
    vae: VaeTiling,
    latent_frames: i32,
) -> Result<()> {
    let Some(temporal) = cfg.temporal else {
        return Ok(());
    };
    let scale = vae.temporal_scale.max(1);
    let tile_latent = temporal.tile_frames / scale;
    if latent_frames <= tile_latent {
        return Ok(());
    }
    let overlap_latent = temporal.overlap_frames / scale;
    if tile_latent < MIN_TEMPORAL_TILE_LATENT_FRAMES {
        return Err(Error::Msg(format!(
            "Wan tiled decoder requires at least {MIN_TEMPORAL_TILE_LATENT_FRAMES} latent frames per temporal tile; got {tile_latent}"
        )));
    }
    if overlap_latent < MIN_TEMPORAL_TILE_LATENT_OVERLAP || overlap_latent >= tile_latent {
        return Err(Error::Msg(format!(
            "Wan tiled decoder requires temporal overlap in [{MIN_TEMPORAL_TILE_LATENT_OVERLAP}, {tile_latent}) latent frames; got {overlap_latent}"
        )));
    }
    Ok(())
}

/// Shared tile-accumulate loop with dead-buffer release discipline for Wan video codecs (`Wan21`, `Wan22`).
pub fn tile_decode_accumulate(
    denorm: &Array,
    plan: &crate::tiling::TilePlan,
    axes: [i32; 3],
    cancel: Option<&CancelFlag>,
    decode_tile: impl Fn(&Array) -> Result<Array>,
) -> Result<Array> {
    tiled_decode_with_hooks(
        denorm,
        plan,
        axes,
        cancel,
        decode_tile,
        |accumulators| MlxExecPolicy::new().materialize_all(accumulators.iter().copied()),
        || DeadStageBuffers::Release.release(),
    )
}

/// Single parametric Wan causal-3D VAE codec on MLX (`DEC-1(b)` / `BACK-4`).
pub struct WanCausal3d {
    cfg: WanCausal3dConfig,
    quant_conv: Option<WanConv>,
    post_quant_conv: WanConv,
    decoder: WanDecoder,
    encoder: Option<WanEncoder>,
    mean: Array,
    std: Array,
    inv_std: Array,
    compute_dtype: Dtype,
}

impl WanCausal3d {
    /// Construct from loaded checkpoint [`Weights`] and declarative [`WanCausal3dConfig`].
    pub fn from_weights(w: &Weights, cfg: WanCausal3dConfig) -> Result<Self> {
        let z = cfg.z_dim as i32;
        let has_encoder = match cfg.variant {
            WanCausal3dVariant::Wan21 => w.get("encoder.conv1.weight").is_some(),
            WanCausal3dVariant::Wan22 => {
                let present = w.keys().any(|key| {
                    key == "conv1.weight" || key == "conv1.bias" || key.starts_with("encoder.")
                });
                Wan22Topology::from_i32(
                    cfg.decoder_base_dim as i32,
                    cfg.enc_dim as i32,
                    cfg.z_dim as i32,
                )?
                .validate_loaded_shapes(w, present)?;
                present
            }
            WanCausal3dVariant::QwenImage => true,
            WanCausal3dVariant::QwenImage21 => true,
        };

        let (mean, std) = Self::build_stats(w, &cfg, z)?;
        let inv_std = divide(scalar(1.0), &std)?;

        let (post_k, post_causal, post_pad) = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat => ("conv2", None, None),
            WanCausal3dKeyDialect::Wan22MlxSanitized => ("conv2", Some(0), Some((0, 0))),
            WanCausal3dKeyDialect::QwenImageInternal => ("post_quant_conv", Some(0), Some((0, 0))),
            WanCausal3dKeyDialect::QwenImage21Diffusers => {
                ("post_quant_conv", Some(0), Some((0, 0)))
            }
        };
        let post_quant_conv = WanConv::from_weights(w, post_k, &cfg, 1, post_causal, post_pad, 1)?;
        let compute_dtype = match cfg.variant {
            WanCausal3dVariant::Wan22 => post_quant_conv.dtype(),
            WanCausal3dVariant::QwenImage21 => w.require("quant_conv.weight")?.dtype(),
            WanCausal3dVariant::Wan21 | WanCausal3dVariant::QwenImage => Dtype::Float32,
        };

        let quant_conv = if has_encoder {
            let (q_k, q_causal, q_pad) = match cfg.key_dialect {
                WanCausal3dKeyDialect::WanMlxFlat => ("conv1", None, None),
                WanCausal3dKeyDialect::Wan22MlxSanitized => ("conv1", Some(0), Some((0, 0))),
                WanCausal3dKeyDialect::QwenImageInternal => ("quant_conv", Some(0), Some((0, 0))),
                WanCausal3dKeyDialect::QwenImage21Diffusers => {
                    ("quant_conv", Some(0), Some((0, 0)))
                }
            };
            Some(WanConv::from_weights(w, q_k, &cfg, 1, q_causal, q_pad, 1)?)
        } else {
            None
        };

        let decoder = WanDecoder::from_weights(w, &cfg)?;
        let encoder = if has_encoder {
            Some(WanEncoder::from_weights(w, &cfg)?)
        } else {
            None
        };

        if cfg.materialize_weights_on_load {
            w.materialize_accessed()?;
        }

        Ok(Self {
            cfg,
            quant_conv,
            post_quant_conv,
            decoder,
            encoder,
            mean,
            std,
            inv_std,
            compute_dtype,
        })
    }

    fn build_stats(w: &Weights, cfg: &WanCausal3dConfig, z: i32) -> Result<(Array, Array)> {
        if cfg.variant == WanCausal3dVariant::Wan22 && z != 48 {
            let mean = w.get("vae22_mean").ok_or_else(|| {
                Error::Msg(format!(
                    "vae22: z_dim={z} != 48 needs a 'vae22_mean' weight (test fixture)"
                ))
            })?;
            let std = w.require("vae22_std")?;
            return Ok((
                mean.reshape(&[1, 1, 1, 1, z])?,
                std.reshape(&[1, 1, 1, 1, z])?,
            ));
        }
        let shape: Vec<i32> = match cfg.layout {
            WanTensorLayout::Ncthw => vec![1, z, 1, 1, 1],
            WanTensorLayout::Nthwc => vec![1, 1, 1, 1, z],
            WanTensorLayout::Nhwc2d => vec![1, z, 1, 1],
        };
        Ok((
            Array::from_slice(&cfg.latent_mean, &shape),
            Array::from_slice(&cfg.latent_std, &shape),
        ))
    }

    pub fn config(&self) -> &WanCausal3dConfig {
        &self.cfg
    }

    pub fn compute_dtype(&self) -> Dtype {
        self.compute_dtype
    }

    pub fn decoder(&self) -> &WanDecoder {
        &self.decoder
    }

    pub fn encoder(&self) -> Option<&WanEncoder> {
        self.encoder.as_ref()
    }

    pub fn quant_conv(&self) -> Option<&WanConv> {
        self.quant_conv.as_ref()
    }

    pub fn post_quant_conv(&self) -> &WanConv {
        &self.post_quant_conv
    }

    pub fn mean(&self) -> &Array {
        &self.mean
    }

    pub fn std(&self) -> &Array {
        &self.std
    }

    pub fn inv_std(&self) -> &Array {
        &self.inv_std
    }

    pub fn drop_encoder(&mut self) {
        self.encoder = None;
    }

    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    pub fn tail_release_count(&self) -> usize {
        self.decoder.tail_release_count(&self.cfg)
    }

    /// Denormalize latents into VAE space matching each variant's exact arithmetic.
    pub fn denormalize_latents(&self, latents: &Array) -> Result<Array> {
        if self.cfg.invert_std_normalization {
            Ok(add(&divide(latents, &self.inv_std)?, &self.mean)?)
        } else if self.cfg.variant == WanCausal3dVariant::QwenImage21 {
            Ok(add(
                &multiply(&latents.as_dtype(Dtype::Float32)?, &self.std)?,
                &self.mean,
            )?)
        } else {
            Ok(add(&multiply(latents, &self.std)?, &self.mean)?)
        }
    }

    /// Normalize VAE-space latents into denoiser space matching each variant's exact arithmetic.
    pub fn normalize_latents(&self, latents: &Array) -> Result<Array> {
        if self.cfg.invert_std_normalization {
            contiguous(&multiply(&subtract(latents, &self.mean)?, &self.inv_std)?)
        } else if self.cfg.variant == WanCausal3dVariant::QwenImage21 {
            Ok(divide(
                &subtract(&latents.as_dtype(Dtype::Float32)?, &self.mean)?,
                &self.std,
            )?)
        } else if self.cfg.variant == WanCausal3dVariant::Wan22 {
            contiguous(&divide(&subtract(latents, &self.mean)?, &self.std)?)
        } else {
            Ok(divide(&subtract(latents, &self.mean)?, &self.std)?)
        }
    }

    fn to_5d_ncthw(x: &Array) -> Result<Array> {
        if x.shape().len() == 4 {
            let s = x.shape();
            Ok(x.reshape(&[s[0], s[1], 1, s[2], s[3]])?)
        } else {
            Ok(x.clone())
        }
    }

    fn ncthw_to_nthwc(x5: &Array) -> Result<Array> {
        let s = x5.shape();
        if s.len() != 5 {
            return Err(Error::Msg(format!(
                "wan_causal3d: expected 5-D [B, C, T, H, W], got {s:?}"
            )));
        }
        Ok(x5.transpose_axes(&[0, 2, 3, 4, 1])?)
    }

    fn nthwc_to_ncthw(x5: &Array) -> Result<Array> {
        let s = x5.shape();
        if s.len() != 5 {
            return Err(Error::Msg(format!(
                "wan_causal3d: expected 5-D [B, T, H, W, C], got {s:?}"
            )));
        }
        Ok(x5.transpose_axes(&[0, 4, 1, 2, 3])?)
    }

    fn czthw_to_nthwc(latent_czthw: &Array) -> Result<Array> {
        let s = latent_czthw.shape();
        if s.len() == 4 {
            Ok(latent_czthw.transpose_axes(&[1, 2, 3, 0])?.expand_dims(0)?)
        } else if s.len() == 5 {
            Ok(latent_czthw.transpose_axes(&[0, 2, 3, 4, 1])?)
        } else {
            Err(Error::Msg(format!(
                "wan_causal3d: Wan22 expects [z,T,H,W] or [B,z,T,H,W], got {s:?}"
            )))
        }
    }

    fn to_nhwc_2d(x: &Array, dtype: Dtype) -> Result<Array> {
        if x.shape().len() != 4 {
            return Err(Error::Msg(format!(
                "qwen_image_2_1 vae: expected an NCHW tensor, got shape {:?}",
                x.shape()
            )));
        }
        Ok(x.transpose_axes(&[0, 2, 3, 1])?.as_dtype(dtype)?)
    }

    fn to_nchw_f32(x: &Array) -> Result<Array> {
        Ok(x.transpose_axes(&[0, 3, 1, 2])?.as_dtype(Dtype::Float32)?)
    }

    // ─────────────────────────────────────────────────────────────────────────────────────────
    // NCTHW decode / encode (`Wan21`, `QwenImage`)
    // ─────────────────────────────────────────────────────────────────────────────────────────

    /// `Wan21` / `QwenImage`: normalized NCTHW (or NCHW lifted to `T=1`) → decoded NCTHW
    /// `[B, 3, T', 8H, 8W]`.
    pub fn decode_ncthw(&self, z: &Array) -> Result<Array> {
        match self.cfg.variant {
            WanCausal3dVariant::Wan21 => {
                let out = {
                    let denorm = self.denormalize_latents(z)?;
                    let x = self.post_quant_conv.forward(&denorm, None)?;
                    let out = self.decoder.forward(&x, &self.cfg)?;
                    contiguous(&minimum(&maximum(&out, scalar(-1.0))?, scalar(1.0))?)?
                };
                DeadStageBuffers::Release.materialize(&out)?;
                Ok(out)
            }
            WanCausal3dVariant::QwenImage => {
                let _quantum_scope = crate::ios_quantum::Scope::new();
                let pre = self.decode_pre_upsample(z)?;
                self.decode_upsample_tail(&pre)
            }
            _ => Err(Error::Unsupported(
                "decode_ncthw is only defined for Wan21 and QwenImage".into(),
            )),
        }
    }

    /// `QwenImage`: normalized NCHW/NCTHW → pre-upsample feature map at latent resolution.
    pub fn decode_pre_upsample(&self, latents: &Array) -> Result<Array> {
        let l = Self::to_5d_ncthw(latents)?;
        let x = decode_quantum(
            DECODE_HEAD_QUANTUM,
            self.head_quantum_bytes(ncthw(&l), element_bytes(&l)),
            || self.decode_head_qwen(&l),
        )?;
        self.decoder
            .mid_block
            .forward(&x, &self.cfg, DeadStageBuffers::Keep)
    }

    pub fn decode_head_qwen(&self, l5: &Array) -> Result<Array> {
        let l = self.denormalize_latents(l5)?;
        let l = self.post_quant_conv.forward(&l, None)?;
        self.decoder.conv1.forward(&l, None)
    }

    pub fn head_quantum_bytes(&self, l: [u64; 5], eb: u64) -> u64 {
        (2 * crate::ios_quantum::allocated_tensor_bytes(eb, &l))
            .saturating_add(self.post_quant_conv.quantum_bytes(l, eb))
            .saturating_add(self.decoder.conv1.quantum_bytes(l, eb))
    }

    pub fn decode_upsample_tail(&self, head: &Array) -> Result<Array> {
        self.decoder
            .forward_upsample_tail(head, &self.cfg, DeadStageBuffers::Keep)
    }

    pub fn decode_upsample_tail_with_dead(
        &self,
        head: &Array,
        dead: DeadStageBuffers,
    ) -> Result<Array> {
        self.decoder.forward_upsample_tail(head, &self.cfg, dead)
    }

    /// `Wan21` / `QwenImage` bounded tiled NCTHW decode.
    pub fn decode_ncthw_tiled(
        &self,
        latents: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        match self.cfg.variant {
            WanCausal3dVariant::Wan21 => {
                let sh = latents.shape();
                if sh.len() != 5 {
                    return Err(Error::Msg(format!(
                        "wan_causal3d: decode_ncthw_tiled(Wan21) expects [B, C, T, H, W], got {sh:?}"
                    )));
                }
                let (f, h, w) = (sh[2], sh[3], sh[4]);
                if !cfg.needs_tiling(self.cfg.vae_tiling, f, h, w) {
                    return self.decode_ncthw(latents);
                }
                let middle = {
                    let denorm = self.denormalize_latents(latents)?;
                    self.decoder
                        .forward_middle(&self.post_quant_conv.forward(&denorm, None)?, &self.cfg)?
                };
                DeadStageBuffers::Release.materialize(&middle)?;
                let plan = cfg.plan(self.cfg.vae_tiling, f, h, w);
                tile_decode_accumulate(&middle, &plan, [2, 3, 4], cancel, |tile| {
                    let dec = self.decoder.forward_upsample_tail(
                        tile,
                        &self.cfg,
                        DeadStageBuffers::Release,
                    )?;
                    Ok(minimum(&maximum(&dec, scalar(-1.0))?, scalar(1.0))?)
                })
            }
            WanCausal3dVariant::QwenImage => {
                let l = Self::to_5d_ncthw(latents)?;
                let shape = l.shape();
                let (f, h, w) = (shape[2], shape[3], shape[4]);
                if !cfg.needs_tiling(self.cfg.vae_tiling, f, h, w) {
                    return self.decode_ncthw(latents);
                }
                let _quantum_scope = crate::ios_quantum::Scope::new();
                let head = self.decode_pre_upsample(&l)?;
                let plan = cfg.plan(self.cfg.vae_tiling, f, h, w);
                if !crate::ios_quantum::enabled() {
                    return tiled_decode(&head, &plan, [2, 3, 4], cancel, |tile| {
                        self.decode_upsample_tail(tile)
                    });
                }
                let latent = ncthw(&l);
                let output_bytes = tile_fold_bytes(latent);
                let normalize_bytes = final_normalize_bytes(latent);
                let out = tiled_decode_with_finalizer(
                    &head,
                    &plan,
                    [2, 3, 4],
                    cancel,
                    |tile| {
                        let decoded = self.decode_upsample_tail(tile)?;
                        crate::ios_quantum::before(DECODE_TILE_FOLD_QUANTUM, output_bytes)?;
                        Ok(decoded)
                    },
                    |accumulators| {
                        crate::ios_quantum::finish(DECODE_TILE_FOLD_QUANTUM, accumulators)
                    },
                    || {
                        crate::residency::drain_allocator_cache();
                    },
                    |_| crate::ios_quantum::before(DECODE_FINAL_NORMALIZE_QUANTUM, normalize_bytes),
                )?;
                crate::ios_quantum::finish(DECODE_FINAL_NORMALIZE_QUANTUM, &[&out])?;
                Ok(out)
            }
            _ => Err(Error::Unsupported(
                "decode_ncthw_tiled is only defined for Wan21 and QwenImage".into(),
            )),
        }
    }

    pub fn decode_quanta(
        &self,
        latent: [u64; 5],
        tiling: Option<&TilingConfig>,
        attention: AttentionPlan<'_>,
        element_bytes: u64,
    ) -> Vec<(&'static str, u64)> {
        let eb = element_bytes;
        let [b, _, f, h, w] = latent;
        let mut out = vec![(DECODE_HEAD_QUANTUM, self.head_quantum_bytes(latent, eb))];
        let conv_in = self.decoder.conv1.out_channels().max(0) as u64;
        let mid =
            self.decoder
                .mid_block
                .decode_quanta([b, conv_in, f, h, w], eb, attention, &mut out);
        let dim = |x: u64| x.min(i32::MAX as u64) as i32;
        let tiled =
            tiling.filter(|cfg| cfg.needs_tiling(self.cfg.vae_tiling, dim(f), dim(h), dim(w)));
        let (th, tw) = match tiled {
            Some(cfg) => {
                let plan = cfg.plan(self.cfg.vae_tiling, dim(f), dim(h), dim(w));
                let largest = |tiles: &[AxisTile]| {
                    tiles
                        .iter()
                        .map(|t| (t.end - t.start).max(0) as u64)
                        .max()
                        .unwrap_or(0)
                };
                (largest(&plan.h), largest(&plan.w))
            }
            None => (h, w),
        };
        let mut x = [b, mid[1], f, th, tw];
        for stage in &self.decoder.stages {
            x = stage.decode_quanta(x, eb, &mut out);
        }
        out.push((
            DECODE_OUTPUT_QUANTUM,
            self.decoder.output_quantum_bytes(x, eb),
        ));
        if tiled.is_some() {
            out.push((DECODE_TILE_FOLD_QUANTUM, tile_fold_bytes(latent)));
            out.push((
                DECODE_FINAL_NORMALIZE_QUANTUM,
                final_normalize_bytes(latent),
            ));
        }
        out
    }

    pub fn ios_decode_attention_plan() -> AttentionPlan<'static> {
        WanAttnBlock::decode_plan(true)
    }

    // ─────────────────────────────────────────────────────────────────────────────────────────
    // NTHWC decode / encode (`Wan22`)
    // ─────────────────────────────────────────────────────────────────────────────────────────

    /// `Wan22`: `[z, T, H, W]` (or `[B, z, T, H, W]`) → channels-last `[1, T', 16H, 16W, 3]` in `[-1, 1]`.
    pub fn decode_czthw_to_nthwc(&self, latent_czthw: &Array) -> Result<Array> {
        let z = Self::czthw_to_nthwc(latent_czthw)?;
        self.decode_nthwc_cl(&z)
    }

    pub fn decode_nthwc_cl(&self, z: &Array) -> Result<Array> {
        let out = {
            let denorm = self.denormalize_latents(z)?.as_dtype(self.compute_dtype)?;
            let x = self.post_quant_conv.forward(&denorm, None)?;
            let out = unpatchify_nthwc(&self.decoder.forward(&x, &self.cfg)?, 2)?;
            contiguous(&minimum(&maximum(&out, scalar(-1.0))?, scalar(1.0))?)?
        };
        DeadStageBuffers::Release.materialize(&out)?;
        Ok(out)
    }

    /// `Wan22` bounded tiled decode from `[z, T, H, W]` (or `[B, z, T, H, W]`) → channels-last
    /// `[1, T', 16H, 16W, 3]`.
    pub fn decode_czthw_to_nthwc_tiled(
        &self,
        latent_czthw: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let z = Self::czthw_to_nthwc(latent_czthw)?;
        self.decode_nthwc_cl_tiled(&z, cfg, cancel)
    }

    /// `Wan22` bounded tiled decode from channels-last `[B, T, H, W, z]` → `[B, T', 16H, 16W, 3]`.
    pub fn decode_nthwc_cl_tiled(
        &self,
        z: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let sh = z.shape();
        if sh.len() != 5 {
            return Err(Error::Msg(format!(
                "wan_causal3d: decode_nthwc_cl_tiled expects [B, T, H, W, z], got {sh:?}"
            )));
        }
        let (f, h, w) = (sh[1], sh[2], sh[3]);
        if !cfg.needs_tiling(self.cfg.vae_tiling, f, h, w) {
            return self.decode_nthwc_cl(z);
        }
        let middle = {
            let denorm = self.denormalize_latents(z)?.as_dtype(self.compute_dtype)?;
            self.decoder
                .forward_middle(&self.post_quant_conv.forward(&denorm, None)?, &self.cfg)?
        };
        DeadStageBuffers::Release.materialize(&middle)?;
        let plan = cfg.plan(self.cfg.vae_tiling, f, h, w);
        tile_decode_accumulate(&middle, &plan, [1, 2, 3], cancel, |tile| {
            let dec =
                self.decoder
                    .forward_upsample_tail(tile, &self.cfg, DeadStageBuffers::Release)?;
            let dec = unpatchify_nthwc(&dec, 2)?;
            Ok(minimum(&maximum(&dec, scalar(-1.0))?, scalar(1.0))?)
        })
    }

    /// `Wan21` / `Wan22`: `[B, 3, T, H, W]` (for `Wan21`) or `[1, T, H, W, 3]` (for `Wan22`) →
    /// normalized latent in the variant's native layout.
    pub fn encode_native(&self, video: &Array) -> Result<Array> {
        match self.cfg.variant {
            WanCausal3dVariant::Wan21 => {
                let latent = {
                    let (mean, _logvar) = self.encode_wan21_moments(video)?;
                    self.normalize_latents(&mean)?
                };
                DeadStageBuffers::Release.materialize(&latent)?;
                Ok(latent)
            }
            WanCausal3dVariant::Wan22 => {
                let latent = self.encode_wan22_chunks(video)?;
                DeadStageBuffers::Release.materialize(&latent)?;
                Ok(latent)
            }
            WanCausal3dVariant::QwenImage => self.encode_qwen_ncthw(video),
            WanCausal3dVariant::QwenImage21 => {
                let mode = self.encode_mode(video)?;
                self.normalize_latents(&mode)
            }
        }
    }

    pub fn encode_wan21_moments(&self, video: &Array) -> Result<(Array, Array)> {
        let encoder = self
            .encoder
            .as_ref()
            .ok_or_else(|| Error::Msg("WanVae: encode requires encoder weights".into()))?;
        let post_conv1 = self
            .quant_conv
            .as_ref()
            .ok_or_else(|| Error::Msg("WanVae: encode requires encoder weights".into()))?;
        let t = video.shape()[2];
        let num_chunks = 1 + (t - 1) / 4;
        let mut cache = FeatCache::new(encoder.cache_slots);
        let mut out: Option<Array> = None;
        for i in 0..num_chunks {
            cache.idx = 0;
            let chunk = if i == 0 {
                slice_axis(video, 2, 0, 1)
            } else {
                slice_axis(video, 2, 1 + 4 * (i - 1), 1 + 4 * i)
            }?;
            let chunk_out = encoder.forward_cached(&chunk, &self.cfg, &mut cache)?;
            let joined = match out.take() {
                None => chunk_out,
                Some(o) => concatenate_axis(&[&o, &chunk_out], 2)?,
            };
            DeadStageBuffers::Release.materialize_with_cache(&joined, &cache)?;
            out = Some(joined);
        }
        let out = out.ok_or_else(|| Error::Msg("wan vae: encode produced no chunks".into()))?;
        let parts = split(&post_conv1.forward(&out, None)?, 2, 1)?;
        Ok((parts[0].clone(), parts[1].clone()))
    }

    pub fn encode_wan21_sample(&self, video: &Array, eps: &Array) -> Result<Array> {
        let latent = {
            let (mean, logvar) = self.encode_wan21_moments(video)?;
            self.normalize_latents(&reparameterize(&mean, &logvar, eps)?)?
        };
        DeadStageBuffers::Release.materialize(&latent)?;
        Ok(latent)
    }

    fn encode_wan22_chunks(&self, img_1thwc: &Array) -> Result<Array> {
        let encoder = self
            .encoder
            .as_ref()
            .ok_or_else(|| Error::Msg("vae22: encode requires encoder weights".into()))?;
        let top_conv1 = self
            .quant_conv
            .as_ref()
            .ok_or_else(|| Error::Msg("vae22: encode requires encoder weights".into()))?;
        let x = patchify_nthwc(img_1thwc, 2)?;
        let t = x.shape()[1];
        let num_chunks = 1 + (t - 1) / 4;
        let mut cache = FeatCache::new(encoder.cache_slots);
        let mut out: Option<Array> = None;
        for i in 0..num_chunks {
            cache.idx = 0;
            let chunk = if i == 0 {
                slice_axis(&x, 1, 0, 1)?
            } else {
                slice_axis(&x, 1, 1 + 4 * (i - 1), 1 + 4 * i)?
            };
            let chunk_out = encoder.forward_cached(&chunk, &self.cfg, &mut cache)?;
            let joined = match out.take() {
                None => chunk_out,
                Some(o) => concatenate_axis(&[&o, &chunk_out], 1)?,
            };
            DeadStageBuffers::Release.materialize_with_cache(&joined, &cache)?;
            out = Some(joined);
        }
        let out = out.ok_or_else(|| Error::Msg("wan vae22: encode produced no chunks".into()))?;
        let out = top_conv1.forward(&out, None)?;
        let mu = slice_axis(&out, 4, 0, self.cfg.z_dim as i32)?;
        self.normalize_latents(&mu)
    }

    /// `QwenImage`: encode `(B, 3, H, W)` or NCTHW → scaled 16-ch latent `(B, 16, 1, H/8, W/8)`.
    pub fn encode_qwen_ncthw(&self, image: &Array) -> Result<Array> {
        let encoder = self
            .encoder
            .as_ref()
            .ok_or_else(|| Error::Msg("qwen vae: encoder weights not loaded".into()))?;
        let quant_conv = self
            .quant_conv
            .as_ref()
            .ok_or_else(|| Error::Msg("qwen vae: quant_conv weights not loaded".into()))?;
        let x = Self::to_5d_ncthw(image)?;
        let mut trace = Trace(None);
        let e = encoder.forward_uncached(&x, &self.cfg, &mut trace)?;
        let e = quant_conv.forward(&e, None)?;
        let e16 = split(&e, 2, 1)?.swap_remove(0);
        self.normalize_latents(&e16)
    }

    // ─────────────────────────────────────────────────────────────────────────────────────────
    // Qwen-Image 2.1 RGBA NCHW 2-D entry points (`QwenImage21`)
    // ─────────────────────────────────────────────────────────────────────────────────────────

    pub fn encode_moments(&self, image: &Array) -> Result<Array> {
        self.encode_moments_inner(image, Trace(None))
    }

    pub fn encode_moments_traced(&self, image: &Array) -> Result<(Array, Vec<(String, Array)>)> {
        let mut trace = Vec::new();
        let moments = self.encode_moments_inner(image, Trace(Some(&mut trace)))?;
        Ok((moments, trace))
    }

    fn encode_moments_inner(&self, image: &Array, mut trace: Trace<'_>) -> Result<Array> {
        let encoder = self.encoder.as_ref().ok_or_else(|| {
            Error::Msg(
                "qwen_image_2_1 vae: the encoder was dropped (the trainer frees it once its \
                 dataset latents are cached); reload the VAE to encode"
                    .into(),
            )
        })?;
        let quant_conv = self
            .quant_conv
            .as_ref()
            .ok_or_else(|| Error::Msg("qwen_image_2_1 vae: quant_conv not loaded".into()))?;
        let x = Self::to_nhwc_2d(image, self.compute_dtype)?;
        let encoded = encoder.forward_uncached(&x, &self.cfg, &mut trace)?;
        let moments = quant_conv.forward(&encoded, None)?;
        trace.push_nhwc("quant_conv", &moments)?;
        Self::to_nchw_f32(&moments)
    }

    pub fn encode_mode(&self, image: &Array) -> Result<Array> {
        let moments = self.encode_moments(image)?;
        let z = self.cfg.z_dim as i32;
        Ok(moments.index((.., 0..z, .., ..)))
    }

    pub fn decode_rgba(&self, latents_vae_space: &Array) -> Result<Array> {
        self.decode_rgba_inner(latents_vae_space, Trace(None))
    }

    pub fn decode_rgba_traced(
        &self,
        latents_vae_space: &Array,
    ) -> Result<(Array, Vec<(String, Array)>)> {
        let mut trace = Vec::new();
        let rgba = self.decode_rgba_inner(latents_vae_space, Trace(Some(&mut trace)))?;
        Ok((rgba, trace))
    }

    fn decode_rgba_inner(&self, latents_vae_space: &Array, mut trace: Trace<'_>) -> Result<Array> {
        let z = Self::to_nhwc_2d(latents_vae_space, self.compute_dtype)?;
        let z = self.post_quant_conv.forward(&z, None)?;
        trace.push_nhwc("post_quant_conv", &z)?;
        let mid = self
            .decoder
            .forward_middle_traced(&z, &self.cfg, &mut trace)?;
        let x = self.decoder.forward_upsample_tail_traced(
            &mid,
            &self.cfg,
            DeadStageBuffers::Keep,
            &mut trace,
        )?;
        let x = clip(&x, (-1.0f32, 1.0f32))?;
        Self::to_nchw_f32(&x)
    }

    pub fn decode_head_2d(&self, latents_vae_space: &Array) -> Result<Array> {
        let z = Self::to_nhwc_2d(latents_vae_space, self.compute_dtype)?;
        let z = self.post_quant_conv.forward(&z, None)?;
        let head = self
            .decoder
            .forward_middle_traced(&z, &self.cfg, &mut Trace(None))?;
        Ok(head.transpose_axes(&[0, 3, 1, 2])?)
    }

    pub fn decode_tail_2d(&self, head: &Array) -> Result<Array> {
        let x = head.transpose_axes(&[0, 2, 3, 1])?;
        let x = self.decoder.forward_upsample_tail_traced(
            &x,
            &self.cfg,
            DeadStageBuffers::Keep,
            &mut Trace(None),
        )?;
        let x = clip(&x, (-1.0f32, 1.0f32))?;
        Self::to_nchw_f32(&x)
    }

    pub fn decode_rgba_tiled(
        &self,
        latents_vae_space: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let shape = latents_vae_space.shape().to_vec();
        if shape.len() != 4 {
            return Err(Error::Msg(format!(
                "qwen_image_2_1 vae: decode_rgba_tiled expects [B, C, h, w], got {shape:?}"
            )));
        }
        let (h, w) = (shape[2], shape[3]);
        if !cfg.needs_tiling(self.cfg.vae_tiling, 1, h, w) {
            return self.decode_rgba(latents_vae_space);
        }
        let head = self.decode_head_2d(latents_vae_space)?;
        let hs = head.shape().to_vec();
        let head5 = head.reshape(&[hs[0], hs[1], 1, hs[2], hs[3]])?;
        let plan = cfg.plan(self.cfg.vae_tiling, 1, h, w);
        let out5 = tiled_decode(&head5, &plan, [2, 3, 4], cancel, |tile| {
            let ts = tile.shape().to_vec();
            let tile4 = tile.reshape(&[ts[0], ts[1], ts[3], ts[4]])?;
            let dec = self.decode_tail_2d(&tile4)?;
            let ds = dec.shape().to_vec();
            Ok(dec.reshape(&[ds[0], ds[1], 1, ds[2], ds[3]])?)
        })?;
        let os = out5.shape().to_vec();
        Ok(out5.reshape(&[os[0], os[1], os[3], os[4]])?)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CodecInputRank {
    Rank4Nchw,
    Rank5Ncthw,
}

fn normalize_ncthw_codec_input(
    x: &Array,
    require_singleton_t: bool,
    who: &str,
) -> Result<(Array, CodecInputRank)> {
    let s = x.shape();
    match s.len() {
        4 => Ok((
            x.reshape(&[s[0], s[1], 1, s[2], s[3]])?,
            CodecInputRank::Rank4Nchw,
        )),
        5 => {
            if require_singleton_t && s[2] != 1 {
                return Err(Error::Msg(format!(
                    "{who}: expected singleton temporal dimension T=1 for 5-D NCTHW input, got {s:?}"
                )));
            }
            Ok((x.clone(), CodecInputRank::Rank5Ncthw))
        }
        _ => Err(Error::Msg(format!(
            "{who}: expected rank-4 NCHW [B, C, H, W] or rank-5 NCTHW [B, C, T, H, W], got {s:?}"
        ))),
    }
}

fn restore_ncthw_codec_output(
    out5: &Array,
    rank: CodecInputRank,
    take_first_frame_if_expanded: bool,
    who: &str,
) -> Result<Array> {
    match rank {
        CodecInputRank::Rank5Ncthw => Ok(out5.clone()),
        CodecInputRank::Rank4Nchw => {
            let s = out5.shape();
            if s.len() != 5 || s[2] < 1 {
                return Err(Error::Msg(format!(
                    "{who}: expected 5-D [B, C, T, H, W] output with T >= 1, got {s:?}"
                )));
            }
            if s[2] == 1 {
                Ok(out5.reshape(&[s[0], s[1], s[3], s[4]])?)
            } else if take_first_frame_if_expanded {
                let first = slice_axis(out5, 2, 0, 1)?;
                let fs = first.shape();
                Ok(first.reshape(&[fs[0], fs[1], fs[3], fs[4]])?)
            } else {
                Err(Error::Msg(format!(
                    "{who}: expected singleton temporal output T=1 for 4-D NCHW input, got {s:?}"
                )))
            }
        }
    }
}

fn validate_video_encode_ncthw_shape(
    cfg: &WanCausal3dConfig,
    img5: &Array,
    who: &str,
) -> Result<()> {
    let sh = img5.shape();
    if sh.len() != 5 || sh[1] != cfg.out_channels as i32 {
        return Err(Error::Msg(format!(
            "{who} expects [B, {}, T, H, W], got {sh:?}",
            cfg.out_channels
        )));
    }
    let t = sh[2];
    if t <= 0 || (t - 1) % 4 != 0 {
        return Err(Error::Msg(format!(
            "{who}: frame count must be 1 + 4·k (got {t})"
        )));
    }
    let p = cfg.spatial_patch_size as i32;
    if p > 1 && (sh[3] % p != 0 || sh[4] % p != 0) {
        return Err(Error::Msg(format!(
            "{who}: spatial dimensions must be divisible by patch size {p}, got {}x{}",
            sh[4], sh[3]
        )));
    }
    Ok(())
}

impl AsRef<WanCausal3d> for WanCausal3d {
    fn as_ref(&self) -> &WanCausal3d {
        self
    }
}

impl LatentCodec for WanCausal3d {
    fn latent_space(&self) -> Option<&LatentSpace> {
        match self.cfg.variant {
            WanCausal3dVariant::Wan21 => Some(&WAN_Z16_VIDEO_LATENT_SPACE),
            WanCausal3dVariant::Wan22 => (self.cfg.z_dim == 48).then_some(&WAN_Z48_LATENT_SPACE),
            WanCausal3dVariant::QwenImage => Some(&QWEN_KREA_Z16_LATENT_SPACE),
            WanCausal3dVariant::QwenImage21 => (self.cfg.z_dim
                == QWEN_IMAGE_2_1_Z64_LATENT_SPACE.channels as usize
                && self.cfg.spatial_scale
                    == QWEN_IMAGE_2_1_Z64_LATENT_SPACE.spatial_compression.height as usize)
                .then_some(&QWEN_IMAGE_2_1_Z64_LATENT_SPACE),
        }
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.cfg.tiling_law
    }

    fn supports_encode(&self) -> bool {
        self.encoder.is_some()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        match self.cfg.variant {
            WanCausal3dVariant::Wan21 => {
                let (l5, rank) =
                    normalize_ncthw_codec_input(latents, false, "WanCausal3d(Wan21)::decode")?;
                let out5 = self.decode_ncthw(&l5)?;
                restore_ncthw_codec_output(
                    &out5,
                    rank,
                    !self.cfg.temporal_causal_decode,
                    "WanCausal3d(Wan21)::decode",
                )
            }
            WanCausal3dVariant::Wan22 => {
                let (l5, rank) =
                    normalize_ncthw_codec_input(latents, false, "WanCausal3d(Wan22)::decode")?;
                let z_cl = Self::ncthw_to_nthwc(&l5)?;
                let out_cl = self.decode_nthwc_cl(&z_cl)?;
                let out5 = Self::nthwc_to_ncthw(&out_cl)?;
                restore_ncthw_codec_output(&out5, rank, false, "WanCausal3d(Wan22)::decode")
            }
            WanCausal3dVariant::QwenImage => {
                let (l5, rank) =
                    normalize_ncthw_codec_input(latents, true, "WanCausal3d(QwenImage)::decode")?;
                let out5 = self.decode_ncthw(&l5)?;
                restore_ncthw_codec_output(&out5, rank, false, "WanCausal3d(QwenImage)::decode")
            }
            WanCausal3dVariant::QwenImage21 => {
                if latents.shape().len() != 4 {
                    return Err(Error::Msg(format!(
                        "qwen_image_2_1 vae: expected an NCHW tensor, got shape {:?}",
                        latents.shape()
                    )));
                }
                let rgba = self.decode_rgba(&self.denormalize_latents(latents)?)?;
                rgba_to_rgb_over_white(&rgba)
            }
        }
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        match self.cfg.variant {
            WanCausal3dVariant::Wan21 => {
                let (l5, rank) = normalize_ncthw_codec_input(
                    latents,
                    false,
                    "WanCausal3d(Wan21)::decode_tiled",
                )?;
                validate_decoder_tiling(tiling, self.cfg.vae_tiling, l5.shape()[2])?;
                let out5 = self.decode_ncthw_tiled(&l5, tiling, cancel)?;
                restore_ncthw_codec_output(
                    &out5,
                    rank,
                    !self.cfg.temporal_causal_decode,
                    "WanCausal3d(Wan21)::decode_tiled",
                )
            }
            WanCausal3dVariant::Wan22 => {
                let (l5, rank) = normalize_ncthw_codec_input(
                    latents,
                    false,
                    "WanCausal3d(Wan22)::decode_tiled",
                )?;
                validate_decoder_tiling(tiling, self.cfg.vae_tiling, l5.shape()[2])?;
                let z_cl = Self::ncthw_to_nthwc(&l5)?;
                let out_cl = self.decode_nthwc_cl_tiled(&z_cl, tiling, cancel)?;
                let out5 = Self::nthwc_to_ncthw(&out_cl)?;
                restore_ncthw_codec_output(&out5, rank, false, "WanCausal3d(Wan22)::decode_tiled")
            }
            WanCausal3dVariant::QwenImage => {
                let (l5, rank) = normalize_ncthw_codec_input(
                    latents,
                    true,
                    "WanCausal3d(QwenImage)::decode_tiled",
                )?;
                let out5 = self.decode_ncthw_tiled(&l5, tiling, cancel)?;
                restore_ncthw_codec_output(
                    &out5,
                    rank,
                    false,
                    "WanCausal3d(QwenImage)::decode_tiled",
                )
            }
            WanCausal3dVariant::QwenImage21 => {
                if latents.shape().len() != 4 {
                    return Err(Error::Msg(format!(
                        "qwen_image_2_1 vae: expected an NCHW tensor, got shape {:?}",
                        latents.shape()
                    )));
                }
                let rgba =
                    self.decode_rgba_tiled(&self.denormalize_latents(latents)?, tiling, cancel)?;
                rgba_to_rgb_over_white(&rgba)
            }
        }
    }

    fn encode(&self, image: &Array) -> Result<Array> {
        match self.cfg.variant {
            WanCausal3dVariant::Wan21 => {
                let (img5, rank) =
                    normalize_ncthw_codec_input(image, false, "WanCausal3d(Wan21)::encode")?;
                validate_video_encode_ncthw_shape(&self.cfg, &img5, "WanCausal3d(Wan21)::encode")?;
                let out5 = self.encode_native(&img5)?;
                restore_ncthw_codec_output(&out5, rank, false, "WanCausal3d(Wan21)::encode")
            }
            WanCausal3dVariant::Wan22 => {
                let (img5, rank) =
                    normalize_ncthw_codec_input(image, false, "WanCausal3d(Wan22)::encode")?;
                validate_video_encode_ncthw_shape(&self.cfg, &img5, "WanCausal3d(Wan22)::encode")?;
                let nthwc = Self::ncthw_to_nthwc(&img5)?;
                let latent_cl = self.encode_native(&nthwc)?;
                let out5 = Self::nthwc_to_ncthw(&latent_cl)?;
                restore_ncthw_codec_output(&out5, rank, false, "WanCausal3d(Wan22)::encode")
            }
            WanCausal3dVariant::QwenImage => {
                let (img5, rank) =
                    normalize_ncthw_codec_input(image, true, "WanCausal3d(QwenImage)::encode")?;
                let out5 = self.encode_qwen_ncthw(&img5)?;
                restore_ncthw_codec_output(&out5, rank, false, "WanCausal3d(QwenImage)::encode")
            }
            WanCausal3dVariant::QwenImage21 => {
                let mode = self.encode_mode(image)?;
                self.normalize_latents(&mode)
            }
        }
    }
}

impl LatentDecoder for WanCausal3d {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.latent_space()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        LatentCodec::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::decode_tiled(self, latents, tiling, cancel)
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Shared Video & Single-Frame Alternate Decoder Seams
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Video decoder adapter for Wan z16 NCTHW latents (`[B, C, T, H, W]`).
pub struct WanVideoDecoder<'a, T: AsRef<WanCausal3d> + ?Sized = WanCausal3d> {
    vae: &'a T,
}

impl<'a, T: AsRef<WanCausal3d> + ?Sized> WanVideoDecoder<'a, T> {
    pub fn new(vae: &'a T) -> Self {
        Self { vae }
    }
}

impl<T: AsRef<WanCausal3d> + ?Sized> LatentDecoder for WanVideoDecoder<'_, T> {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        Some(&WAN_Z16_VIDEO_LATENT_SPACE)
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        if latents.shape().len() != 5 {
            return Err(Error::Msg(format!(
                "Wan z16 video decoder expects [B,C,T,H,W], got {:?}",
                latents.shape()
            )));
        }
        self.vae.as_ref().decode_ncthw(latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        if latents.shape().len() != 5 {
            return Err(Error::Msg(format!(
                "Wan z16 video decoder expects [B,C,T,H,W], got {:?}",
                latents.shape()
            )));
        }
        let codec = self.vae.as_ref();
        validate_decoder_tiling(tiling, codec.cfg.vae_tiling, latents.shape()[2])?;
        codec.decode_ncthw_tiled(latents, tiling, cancel)
    }
}

/// Video decoder adapter for Wan 2.2 z48 (`[C, T, H, W]` → NCTHW output `[1, 3, T', H', W']`).
pub struct Wan22VideoDecoder<'a, T: AsRef<WanCausal3d> + ?Sized = WanCausal3d> {
    vae: &'a T,
}

impl<'a, T: AsRef<WanCausal3d> + ?Sized> Wan22VideoDecoder<'a, T> {
    pub fn new(vae: &'a T) -> Self {
        Self { vae }
    }

    fn to_ncthw(decoded: &Array) -> Result<Array> {
        let shape = decoded.shape();
        if shape.len() != 5 || shape[4] != 3 {
            return Err(Error::Msg(format!(
                "Wan z48 decoder produced invalid [B,T,H,W,3] output {shape:?}"
            )));
        }
        Ok(decoded.transpose_axes(&[0, 4, 1, 2, 3])?)
    }
}

impl<T: AsRef<WanCausal3d> + ?Sized> LatentDecoder for Wan22VideoDecoder<'_, T> {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        Some(&WAN_Z48_LATENT_SPACE)
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        Self::to_ncthw(&self.vae.as_ref().decode_czthw_to_nthwc(latents)?)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let shape = latents.shape();
        if shape.len() != 4 {
            return Err(Error::Msg(format!(
                "Wan z48 video decoder expects [C,T,H,W], got {shape:?}"
            )));
        }
        let codec = self.vae.as_ref();
        validate_decoder_tiling(tiling, codec.cfg.vae_tiling, shape[1])?;
        Self::to_ncthw(&codec.decode_czthw_to_nthwc_tiled(latents, tiling, cancel)?)
    }
}

/// Single-image z16 adapter used by image pipelines (`qwen-image`, `krea`) that optionally
/// substitute a standalone Wan 2.1 z16 VAE for decoding.
pub struct WanSingleFrameDecoder<'a, T: AsRef<WanCausal3d> + ?Sized = WanCausal3d> {
    vae: &'a T,
}

impl<'a, T: AsRef<WanCausal3d> + ?Sized> WanSingleFrameDecoder<'a, T> {
    pub fn new(vae: &'a T) -> Self {
        Self { vae }
    }

    fn input_5d(latents: &Array) -> Result<Array> {
        let shape = latents.shape();
        if shape.len() != 4 {
            return Err(Error::Msg(format!(
                "Wan z16 single-frame decoder expects [B,C,H,W], got {shape:?}"
            )));
        }
        Ok(latents.reshape(&[shape[0], shape[1], 1, shape[2], shape[3]])?)
    }

    fn first_frame(decoded: &Array) -> Result<Array> {
        let shape = decoded.shape();
        if shape.len() != 5 || shape[2] < 1 {
            return Err(Error::Msg(format!(
                "Wan z16 single-frame decoder produced invalid [B,3,T,H,W] output {shape:?}"
            )));
        }
        slice_axis(decoded, 2, 0, 1)
    }
}

impl<T: AsRef<WanCausal3d> + ?Sized> LatentDecoder for WanSingleFrameDecoder<'_, T> {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        Some(&WAN_Z16_LATENT_SPACE)
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        Self::first_frame(&self.vae.as_ref().decode_ncthw(&Self::input_5d(latents)?)?)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let latents = Self::input_5d(latents)?;
        let codec = self.vae.as_ref();
        validate_decoder_tiling(tiling, codec.cfg.vae_tiling, 1)?;
        Self::first_frame(&codec.decode_ncthw_tiled(&latents, tiling, cancel)?)
    }
}

/// Owned, mutation-pinned form of [`WanSingleFrameDecoder`] for cross-model decoder substitution.
pub struct OwnedWanSingleFrameDecoder {
    vae: WanCausal3d,
    source: PinnedWeightsFile,
}

impl OwnedWanSingleFrameDecoder {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_pinned(PinnedWeightsFile::pin(path)?)
    }

    pub fn from_pinned(source: PinnedWeightsFile) -> Result<Self> {
        let vae = source.read_unchanged(|path| {
            let weights = Weights::from_file(path)?;
            WanCausal3d::from_weights(&weights, WanCausal3dConfig::wan21())
        })?;
        Ok(Self { vae, source })
    }

    pub fn source(&self) -> &PinnedWeightsFile {
        &self.source
    }
}

impl AsRef<WanCausal3d> for OwnedWanSingleFrameDecoder {
    fn as_ref(&self) -> &WanCausal3d {
        &self.vae
    }
}

impl LatentDecoder for OwnedWanSingleFrameDecoder {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        Some(&WAN_Z16_LATENT_SPACE)
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        self.source.ensure_unchanged()?;
        WanSingleFrameDecoder::new(&self.vae).decode(latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        self.source.ensure_unchanged()?;
        WanSingleFrameDecoder::new(&self.vae).decode_tiled(latents, tiling, cancel)
    }
}

/// Load the request-selected Wan z16 image decoder from `LoadSpec.components["vae"]`.
pub fn load_selected_single_frame_decoder(
    spec: &LoadSpec,
    descriptor: &ModelDescriptor,
) -> Result<Option<OwnedWanSingleFrameDecoder>> {
    let Some(path) = validate_selected_single_frame_decoder(spec, descriptor)? else {
        return Ok(None);
    };
    let source = spec.file_pin_for(path)?;
    Ok(Some(OwnedWanSingleFrameDecoder::from_pinned(source)?))
}

/// Validate an alternate Wan decoder selection without opening its weights.
pub fn validate_selected_single_frame_decoder<'a>(
    spec: &'a LoadSpec,
    descriptor: &ModelDescriptor,
) -> Result<Option<&'a Path>> {
    let Some(source) = spec.components.get(VAE_COMPONENT) else {
        return Ok(None);
    };
    if spec.pid.is_some() {
        return Err(Error::Unsupported(format!(
            "{}: alternate decoder component '{VAE_COMPONENT}' cannot be combined with PiD; select exactly one decoder",
            descriptor.id
        )));
    }
    let path = match source {
        WeightsSource::File(path) => path,
        WeightsSource::Dir(path) => {
            return Err(Error::Unsupported(format!(
                "{}: alternate decoder component '{VAE_COMPONENT}' must be the standalone pinned Wan z16 .safetensors file, got directory {}",
                descriptor.id,
                path.display()
            )))
        }
    };
    if !gen_core::latent_spaces_compatible(
        descriptor.denoiser_output_latent_space,
        Some(&WAN_Z16_LATENT_SPACE),
    ) {
        return Err(Error::Unsupported(format!(
            "{}: Wan 2.1 VAE decoder is incompatible with the provider's declared latent space",
            descriptor.id
        )));
    }
    if !descriptor
        .compatible_decoder_options()
        .iter()
        .any(|option| option.id == gen_core::WAN_2_1_VAE_DECODER_ID)
    {
        return Err(Error::Unsupported(format!(
            "{}: decoder '{}' is not registered for this provider",
            descriptor.id,
            gen_core::WAN_2_1_VAE_DECODER_ID
        )));
    }
    Ok(Some(path.as_path()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::latent_codec::{
        QWEN_IMAGE_2_1_TILING_LAW, QWEN_IMAGE_TILING_LAW, SCAIL2_TILING_LAW, WAN_VAE16_TILING_LAW,
        WAN_VAE22_TILING_LAW,
    };

    #[test]
    fn variant_configs_bind_exact_tiling_laws_and_layouts() {
        let wan21 = WanCausal3dConfig::wan21();
        assert_eq!(
            wan21.tiling_law.codec_family,
            WAN_VAE16_TILING_LAW.codec_family
        );
        assert_eq!(wan21.layout, WanTensorLayout::Ncthw);
        assert!(wan21.norm.use_fused_norm_silu_pad);
        assert!(wan21.invert_std_normalization);

        let scail2 = WanCausal3dConfig::wan21_scail2();
        assert_eq!(
            scail2.tiling_law.codec_family,
            SCAIL2_TILING_LAW.codec_family
        );
        assert_eq!(scail2.tiling_law.temporal.min_latent_overlap, 4);

        let wan22 = WanCausal3dConfig::wan22();
        assert_eq!(
            wan22.tiling_law.codec_family,
            WAN_VAE22_TILING_LAW.codec_family
        );
        assert_eq!(wan22.layout, WanTensorLayout::Nthwc);
        assert_eq!(wan22.spatial_patch_size, 2);
        assert!(wan22.temporal_causal_decode);

        let qwen = WanCausal3dConfig::qwen_image();
        assert_eq!(
            qwen.tiling_law.codec_family,
            QWEN_IMAGE_TILING_LAW.codec_family
        );
        assert!(qwen.enable_ios_quanta);
        assert!(!qwen.materialize_weights_on_load);

        let qwen21 = WanCausal3dConfig::qwen_image_2_1_production();
        assert_eq!(
            qwen21.tiling_law.codec_family,
            QWEN_IMAGE_2_1_TILING_LAW.codec_family
        );
        assert_eq!(qwen21.layout, WanTensorLayout::Nhwc2d);
        assert_eq!(qwen21.out_channels, 4);
        assert_eq!(qwen21.spatial_scale, 16);
    }

    #[test]
    fn wan22_production_schema_counts_and_dimensions_are_stable() {
        let schema = production_wan22_weight_schema();
        assert!(!schema.decoder.is_empty());
        assert!(!schema.encoder.is_empty());
        assert!(schema
            .decoder
            .iter()
            .any(|s| s.name == "conv2.weight" && s.shape == [48, 1, 1, 1, 48]));
        assert!(schema
            .encoder
            .iter()
            .any(|s| s.name == "conv1.weight" && s.shape == [96, 1, 1, 1, 96]));
    }

    #[test]
    fn validate_decoder_tiling_rejects_temporal_starvation_but_allows_spatial_only() {
        let starved = TilingConfig {
            spatial: None,
            temporal: Some(crate::tiling::TemporalTiling {
                tile_frames: 16,
                overlap_frames: 8,
            }),
        };
        assert!(validate_decoder_tiling(&starved, VaeTiling::WAN, 9).is_err());
        assert!(validate_decoder_tiling(&starved, VaeTiling::WAN, 4).is_ok());
        assert!(
            validate_decoder_tiling(&TilingConfig::spatial_only(512, 64), VaeTiling::WAN, 257)
                .is_ok()
        );
    }

    #[test]
    fn alternate_decoder_validation_rejects_dir_pid_and_z48() {
        let mut desc = ModelDescriptor {
            id: "wan2_2_ti2v_5b",
            backend: "mlx",
            family: "wan",
            modality: gen_core::Modality::Video,
            capabilities: Default::default(),
            encoder_contract: None,
            denoiser_output_latent_space: Some(&WAN_Z48_LATENT_SPACE),
            control_kinds: None,
            required_components: &[],
        };
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/base".into())).with_component(
            VAE_COMPONENT,
            WeightsSource::File("/nonexistent/vae.safetensors".into()),
        );
        assert!(validate_selected_single_frame_decoder(&spec, &desc).is_err());

        desc.id = "qwen_image";
        desc.denoiser_output_latent_space = Some(&QWEN_KREA_Z16_LATENT_SPACE);
        assert!(validate_selected_single_frame_decoder(&spec, &desc).is_ok());
    }

    #[test]
    fn codec_rank_normalization_lifts_nchw_preserves_ncthw_and_separates_wan22_czthw() {
        // 4-D NCHW [B=1, C=48, H=4, W=6] lifts to [1, 48, 1, 4, 6] and converts to NTHWC
        // [1, 1, 4, 6, 48] without treating B=1 as channel dim (unlike inherent czthw_to_nthwc).
        let nchw = Array::zeros::<f32>(&[1, 48, 4, 6]).unwrap();
        let (lifted, rank) =
            normalize_ncthw_codec_input(&nchw, false, "WanCausal3d(Wan22)::decode").unwrap();
        assert_eq!(rank, CodecInputRank::Rank4Nchw);
        assert_eq!(lifted.shape(), &[1, 48, 1, 4, 6]);

        let nthwc = WanCausal3d::ncthw_to_nthwc(&lifted).unwrap();
        assert_eq!(nthwc.shape(), &[1, 1, 4, 6, 48]);
        assert_eq!(
            WanCausal3d::nthwc_to_ncthw(&nthwc).unwrap().shape(),
            &[1, 48, 1, 4, 6]
        );

        // Inherent Wan22Vae czthw_to_nthwc preserves [z, T, H, W] -> [1, T, H, W, z] for legacy callers.
        let czthw = Array::zeros::<f32>(&[48, 2, 4, 6]).unwrap();
        assert_eq!(
            WanCausal3d::czthw_to_nthwc(&czthw).unwrap().shape(),
            &[1, 2, 4, 6, 48]
        );
        // Contrast: czthw_to_nthwc on [1, 48, 4, 6] puts 1 into channel dim, proving why LatentCodec
        // must NOT route rank-4 NCHW through czthw_to_nthwc.
        assert_eq!(
            WanCausal3d::czthw_to_nthwc(&nchw).unwrap().shape(),
            &[1, 48, 4, 6, 1]
        );

        // 5-D NCTHW preserves rank and requires singleton T=1 when requested (QwenImage).
        let ncthw_singleton = Array::zeros::<f32>(&[2, 16, 1, 4, 6]).unwrap();
        let (same, rank5) =
            normalize_ncthw_codec_input(&ncthw_singleton, true, "WanCausal3d(QwenImage)::decode")
                .unwrap();
        assert_eq!(rank5, CodecInputRank::Rank5Ncthw);
        assert_eq!(same.shape(), &[2, 16, 1, 4, 6]);

        let ncthw_multi = Array::zeros::<f32>(&[1, 16, 2, 4, 6]).unwrap();
        assert!(
            normalize_ncthw_codec_input(&ncthw_multi, true, "WanCausal3d(QwenImage)::decode")
                .is_err()
        );
        let (multi_video, rank5_video) =
            normalize_ncthw_codec_input(&ncthw_multi, false, "WanCausal3d(Wan21)::decode").unwrap();
        assert_eq!(rank5_video, CodecInputRank::Rank5Ncthw);
        assert_eq!(multi_video.shape(), &[1, 16, 2, 4, 6]);

        // Rank-3 and rank-6 are rejected.
        assert!(normalize_ncthw_codec_input(
            &Array::zeros::<f32>(&[3, 4, 6]).unwrap(),
            false,
            "bad"
        )
        .is_err());
        assert!(normalize_ncthw_codec_input(
            &Array::zeros::<f32>(&[1, 3, 1, 1, 4, 6]).unwrap(),
            false,
            "bad"
        )
        .is_err());
    }

    #[test]
    fn codec_rank_restoration_preserves_input_rank_and_guards_unexpected_frames() {
        let out_t1 = Array::zeros::<f32>(&[2, 3, 1, 8, 8]).unwrap();
        assert_eq!(
            restore_ncthw_codec_output(&out_t1, CodecInputRank::Rank4Nchw, false, "test")
                .unwrap()
                .shape(),
            &[2, 3, 8, 8]
        );
        assert_eq!(
            restore_ncthw_codec_output(&out_t1, CodecInputRank::Rank5Ncthw, false, "test")
                .unwrap()
                .shape(),
            &[2, 3, 1, 8, 8]
        );

        // Non-causal MLX Wan21 decode emits 4 frames for T_lat=1; Rank4Nchw extracts frame 0 only
        // when take_first_frame_if_expanded=true and rejects multi-frame expansion when false.
        let out_t4 = Array::from_slice(
            &(0..12).map(|v| v as f32).collect::<Vec<_>>(),
            &[1, 3, 4, 1, 1],
        );
        let first =
            restore_ncthw_codec_output(&out_t4, CodecInputRank::Rank4Nchw, true, "wan21").unwrap();
        assert_eq!(first.shape(), &[1, 3, 1, 1]);
        assert_eq!(first.as_slice::<f32>(), &[0.0, 4.0, 8.0]);
        assert!(
            restore_ncthw_codec_output(&out_t4, CodecInputRank::Rank4Nchw, false, "wan22").is_err()
        );
        assert_eq!(
            restore_ncthw_codec_output(&out_t4, CodecInputRank::Rank5Ncthw, true, "wan21")
                .unwrap()
                .shape(),
            &[1, 3, 4, 1, 1]
        );
    }

    #[test]
    fn layout_temporal_axis_and_causal_upsample_plan_match_wan21_wan22_and_2d() {
        assert_eq!(WanTensorLayout::Ncthw.temporal_axis(), Some(2));
        assert_eq!(WanTensorLayout::Nthwc.temporal_axis(), Some(1));
        assert_eq!(WanTensorLayout::Nhwc2d.temporal_axis(), None);
        assert_eq!(WanTensorLayout::Ncthw.cached_temporal_axis().unwrap(), 2);
        assert_eq!(WanTensorLayout::Nthwc.cached_temporal_axis().unwrap(), 1);
        assert!(WanTensorLayout::Nhwc2d.cached_temporal_axis().is_err());

        assert_eq!(
            blocks::TemporalUpsamplePlan::for_chunk(true, true, 1),
            blocks::TemporalUpsamplePlan::KeepSingleFrame
        );
        assert_eq!(
            blocks::TemporalUpsamplePlan::for_chunk(true, true, 2),
            blocks::TemporalUpsamplePlan::KeepFirstDoubleRest
        );
        assert_eq!(
            blocks::TemporalUpsamplePlan::for_chunk(true, false, 1),
            blocks::TemporalUpsamplePlan::DoubleAll
        );
        assert_eq!(
            blocks::TemporalUpsamplePlan::for_chunk(false, true, 1),
            blocks::TemporalUpsamplePlan::DoubleAll
        );
    }

    #[test]
    fn video_encode_shape_validation_checks_channels_alignment_and_patch_size() {
        let wan21 = WanCausal3dConfig::wan21();
        let wan22 = WanCausal3dConfig::wan22();

        let (lifted, _) = normalize_ncthw_codec_input(
            &Array::zeros::<f32>(&[1, 3, 16, 16]).unwrap(),
            false,
            "enc",
        )
        .unwrap();
        assert!(validate_video_encode_ncthw_shape(&wan21, &lifted, "enc").is_ok());
        assert!(validate_video_encode_ncthw_shape(&wan22, &lifted, "enc").is_ok());

        let aligned_5 = Array::zeros::<f32>(&[1, 3, 5, 16, 16]).unwrap();
        assert!(validate_video_encode_ncthw_shape(&wan21, &aligned_5, "enc").is_ok());

        let unaligned_t = Array::zeros::<f32>(&[1, 3, 2, 16, 16]).unwrap();
        assert!(validate_video_encode_ncthw_shape(&wan21, &unaligned_t, "enc").is_err());

        let bad_ch = Array::zeros::<f32>(&[1, 4, 1, 16, 16]).unwrap();
        assert!(validate_video_encode_ncthw_shape(&wan21, &bad_ch, "enc").is_err());

        let odd_hw = Array::zeros::<f32>(&[1, 3, 1, 15, 16]).unwrap();
        assert!(validate_video_encode_ncthw_shape(&wan22, &odd_hw, "enc").is_err());
    }

    fn roundtrip_blend(denorm: &Array, axes: [i32; 3], t_full: i32) -> Vec<f32> {
        let half = t_full / 2;
        let tile = |start, out_start| crate::tiling::AxisTile {
            start,
            end: start + half,
            out_start,
            out_stop: out_start + half,
            mask: vec![1.0; half as usize],
        };
        let unit = crate::tiling::AxisTile {
            start: 0,
            end: 2,
            out_start: 0,
            out_stop: 2,
            mask: vec![1.0; 2],
        };
        let plan = crate::tiling::TilePlan {
            t: vec![tile(0, 0), tile(half, half)],
            h: vec![unit.clone()],
            w: vec![unit],
            out_f: t_full,
            out_h: 2,
            out_w: 2,
        };
        let out =
            tile_decode_accumulate(denorm, &plan, axes, None, |tile| Ok(tile.clone())).unwrap();
        out.eval().unwrap();
        out.as_slice::<f32>().to_vec()
    }

    #[test]
    fn identity_roundtrip_ncthw() {
        let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let denorm = Array::from_slice(&vals, &[1, 1, 4, 2, 2]);
        assert_eq!(roundtrip_blend(&denorm, [2, 3, 4], 4), vals);
    }

    #[test]
    fn identity_roundtrip_channels_last() {
        let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let denorm = Array::from_slice(&vals, &[1, 4, 2, 2, 1]);
        assert_eq!(roundtrip_blend(&denorm, [1, 2, 3], 4), vals);
    }

    #[test]
    fn tile_decode_honors_pretripped_cancel() {
        let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let denorm = Array::from_slice(&vals, &[1, 1, 4, 2, 2]);
        let tile = |start, out_start| crate::tiling::AxisTile {
            start,
            end: start + 2,
            out_start,
            out_stop: out_start + 2,
            mask: vec![1.0; 2],
        };
        let unit = crate::tiling::AxisTile {
            start: 0,
            end: 2,
            out_start: 0,
            out_stop: 2,
            mask: vec![1.0; 2],
        };
        let plan = crate::tiling::TilePlan {
            t: vec![tile(0, 0), tile(2, 2)],
            h: vec![unit.clone()],
            w: vec![unit],
            out_f: 4,
            out_h: 2,
            out_w: 2,
        };
        let cancel = CancelFlag::new();
        cancel.cancel();
        let res =
            tile_decode_accumulate(&denorm, &plan, [2, 3, 4], Some(&cancel), |t| Ok(t.clone()));
        assert!(matches!(res, Err(crate::Error::Canceled)));
    }

    fn repeat_upsample(x: &Array, axes: [i32; 3], scales: [i32; 3]) -> Array {
        let mut y = x.clone();
        for (&ax, &s) in axes.iter().zip(scales.iter()) {
            if s > 1 {
                y = Array::repeat_axis::<f32>(y, s, ax).unwrap();
            }
        }
        y
    }

    fn assert_combined_reconstructs(
        shape: [i32; 5],
        axes: [i32; 3],
        cfg: &TilingConfig,
        label: &str,
    ) {
        let vae = VaeTiling::WAN;
        let scales = [vae.temporal_scale, vae.spatial_scale, vae.spatial_scale];
        let (f, h, w) = (
            shape[axes[0] as usize],
            shape[axes[1] as usize],
            shape[axes[2] as usize],
        );
        assert!(cfg.needs_tiling(vae, f, h, w), "{label}: must tile");
        let plan = cfg.plan(vae, f, h, w);
        let n: i32 = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|i| (i as f32 * 0.137).sin()).collect();
        let denorm = Array::from_slice(&vals, &shape);

        let expected = repeat_upsample(&denorm, axes, scales);
        let got = tile_decode_accumulate(&denorm, &plan, axes, None, |t| {
            Ok(repeat_upsample(t, axes, scales))
        })
        .unwrap();
        got.eval().unwrap();
        assert_eq!(got.shape(), expected.shape(), "{label}: shape");
        let (g, e) = (got.as_slice::<f32>(), expected.as_slice::<f32>());
        let max = g
            .iter()
            .zip(e)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max < 1e-4, "{label}: max|Δ|={max:.3e}");
    }

    fn small_wan_blend_cfg() -> TilingConfig {
        TilingConfig {
            spatial: Some(crate::tiling::SpatialTiling {
                tile_px: 64,
                overlap_px: 32,
            }),
            temporal: Some(crate::tiling::TemporalTiling {
                tile_frames: 16,
                overlap_frames: 8,
            }),
        }
    }

    #[test]
    fn combined_axes_reconstruct_ncthw() {
        let cfg = small_wan_blend_cfg();
        assert_combined_reconstructs([1, 2, 6, 8, 12], [2, 3, 4], &cfg, "asym t+w (h single)");
        assert_combined_reconstructs([1, 2, 6, 12, 8], [2, 3, 4], &cfg, "asym t+h (w single)");
        assert_combined_reconstructs([1, 2, 6, 12, 12], [2, 3, 4], &cfg, "symmetric t+h+w");
        assert_combined_reconstructs([1, 2, 7, 13, 13], [2, 3, 4], &cfg, "ragged 3x3x3");
    }

    #[test]
    fn combined_axes_reconstruct_channels_last() {
        let cfg = small_wan_blend_cfg();
        assert_combined_reconstructs([1, 6, 8, 12, 2], [1, 2, 3], &cfg, "cl asym t+w (h single)");
        assert_combined_reconstructs([1, 6, 12, 12, 2], [1, 2, 3], &cfg, "cl symmetric t+h+w");
        assert_combined_reconstructs([1, 7, 13, 13, 2], [1, 2, 3], &cfg, "cl ragged 3x3x3");
    }
}
