//! Shared `Kl2dHooks` bridge wiring Z-Image/FLUX.1/SD3/Chroma iOS quanta into `AutoencoderKl2d`.

use mlx_rs::Array;

use mlx_gen::attention::AttentionPlan;
use mlx_gen::codecs::{
    kl2d::{bounded_vae_attention_plan, Kl2dResnet, Kl2dShortcut},
    Kl2dAttention, Kl2dHooks,
};
use mlx_gen::ios_quantum::Backend;
use mlx_gen::vae_tiling::downsample_tiled_nhwc;
use mlx_gen::{CancelFlag, Result};

/// Z-Image family iOS execution-quantum hooks injected into [`mlx_gen::codecs::AutoencoderKl2d`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ZImageKl2dHooks {
    pub(crate) encode_latent_mean_bytes: u64,
}

impl ZImageKl2dHooks {
    pub(crate) fn for_encode_image(image4: &Array) -> Self {
        Self {
            encode_latent_mean_bytes: super::Vae::latent_mean_bytes(image4),
        }
    }
}

pub(crate) fn resnet_quantum_scratch(
    resnet: &Kl2dResnet,
    nhwc_shape: &[i32],
    act_bytes: u64,
    backend: Backend,
) -> u64 {
    let shortcut = resnet
        .shortcut()
        .and_then(Kl2dShortcut::conv_weight_pair)
        .map_or(0, |(w, _)| {
            mlx_gen::ios_quantum::ConvCall::new(nhwc_shape, act_bytes, w, 1, 0).transient(backend)
        });
    mlx_gen::ios_quantum::resnet_bytes(
        nhwc_shape,
        act_bytes,
        act_bytes,
        resnet.conv1().0,
        resnet.conv2().0,
        backend,
    )
    .saturating_add(shortcut)
}

impl Kl2dHooks for ZImageKl2dHooks {
    fn is_ios_quantum_enabled(&self) -> bool {
        mlx_gen::ios_quantum::enabled()
    }

    fn attention_plan(&self, _is_encoder: bool, _bounded: bool) -> AttentionPlan<'static> {
        if mlx_gen::ios_quantum::enabled() {
            bounded_vae_attention_plan()
        } else {
            AttentionPlan::UNBOUNDED
        }
    }

    fn run_decode_in(
        &self,
        z: &Array,
        conv_in_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        crate::quantum::conv_quantum(
            crate::quantum::VAE_DECODE_IN,
            |backend| {
                let call = mlx_gen::ios_quantum::ConvCall::new(
                    z.shape(),
                    z.item_size().max(4) as u64,
                    conv_in_w,
                    1,
                    1,
                );
                mlx_gen::ios_quantum::single_conv_bytes(&call, 0, 0, backend)
                    .saturating_add(super::Vae::denorm_bytes(z.size() as u64))
            },
            build,
        )
    }

    fn run_decode_out(
        &self,
        h: &Array,
        conv_out_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        crate::quantum::conv_quantum(
            crate::quantum::VAE_DECODE_OUT,
            |backend| {
                let call = mlx_gen::ios_quantum::ConvCall::new(
                    h.shape(),
                    h.item_size() as u64,
                    conv_out_w,
                    1,
                    1,
                );
                mlx_gen::ios_quantum::norm_conv_bytes(&call, backend)
            },
            build,
        )
    }

    fn run_encode_in(
        &self,
        x: &Array,
        conv_in_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        crate::quantum::conv_quantum(
            crate::quantum::VAE_ENCODE_IN,
            |backend| {
                let call = mlx_gen::ios_quantum::ConvCall::new(
                    x.shape(),
                    x.item_size() as u64,
                    conv_in_w,
                    1,
                    1,
                );
                mlx_gen::ios_quantum::single_conv_bytes(&call, 0, 0, backend)
            },
            build,
        )
    }

    fn run_encode_out(
        &self,
        body: &Array,
        conv_out_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        crate::quantum::conv_quantum(
            crate::quantum::VAE_ENCODE_OUT,
            |backend| {
                let call = mlx_gen::ios_quantum::ConvCall::new(
                    body.shape(),
                    body.item_size() as u64,
                    conv_out_w,
                    1,
                    1,
                );
                mlx_gen::ios_quantum::norm_conv_bytes(&call, backend)
                    .saturating_add(self.encode_latent_mean_bytes)
            },
            build,
        )
    }

    fn run_resnet(
        &self,
        is_encoder: bool,
        resnet: &Kl2dResnet,
        x: &Array,
        _evaluated: bool,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        let label = if is_encoder {
            crate::quantum::VAE_ENCODE_RESNET
        } else {
            crate::quantum::VAE_DECODE_RESNET
        };
        crate::quantum::conv_quantum(
            label,
            |backend| resnet_quantum_scratch(resnet, x.shape(), x.item_size() as u64, backend),
            build,
        )
    }

    fn run_attention(
        &self,
        is_encoder: bool,
        _attn: &Kl2dAttention,
        x: &Array,
        plan: AttentionPlan<'_>,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        let label = if is_encoder {
            crate::quantum::VAE_ENCODE_ATTENTION
        } else {
            crate::quantum::VAE_DECODE_ATTENTION
        };
        crate::quantum::conv_quantum(
            label,
            |backend| {
                let s = x.shape();
                let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
                let n = h * w;
                mlx_gen::ios_quantum::vae_attention_bytes(
                    b,
                    n,
                    c,
                    plan.budget.query_block(b, 1, n, n),
                    x.item_size() as u64,
                    backend,
                )
            },
            build,
        )
    }

    fn run_upsample(
        &self,
        x: &Array,
        cw: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        crate::quantum::conv_quantum(
            crate::quantum::VAE_UPSAMPLE,
            |backend| {
                let s = x.shape();
                let call = mlx_gen::ios_quantum::ConvCall::new(
                    &[s[0], 2 * s[1], 2 * s[2], s[3]],
                    x.item_size() as u64,
                    cw,
                    1,
                    1,
                );
                mlx_gen::ios_quantum::single_conv_bytes(&call, 1, 0, backend)
            },
            build,
        )
    }

    fn run_downsample(
        &self,
        x: &Array,
        cw: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        crate::quantum::conv_quantum(
            crate::quantum::VAE_DOWNSAMPLE,
            |backend| {
                let s = x.shape();
                let call = mlx_gen::ios_quantum::ConvCall::new(
                    &[s[0], s[1] + 1, s[2] + 1, s[3]],
                    x.item_size() as u64,
                    cw,
                    2,
                    0,
                );
                mlx_gen::ios_quantum::single_conv_bytes(&call, 1, 0, backend)
            },
            build,
        )
    }

    fn before_tiled_stage(
        &self,
        is_encoder: bool,
        out_shape: &[i32],
        act_bytes: u64,
        weight: &Array,
        _bias: Option<&Array>,
        second_conv: bool,
        _f32_accum: bool,
    ) -> Result<()> {
        let label = if is_encoder {
            crate::quantum::VAE_ENCODE_TILED_STAGE
        } else {
            crate::quantum::VAE_DECODE_TILED_STAGE
        };
        crate::quantum::before_tiled_stage(label, out_shape, act_bytes, weight, second_conv)
    }

    fn before_tiled_conv_tile(
        &self,
        is_encoder: bool,
        tile: &Array,
        full_width: i32,
        normalized: bool,
        weight: &Array,
        _f32_accum: bool,
    ) -> Result<()> {
        let label = if is_encoder {
            crate::quantum::VAE_ENCODE_TILE
        } else {
            crate::quantum::VAE_DECODE_TILE
        };
        crate::quantum::before_tile(
            label,
            tile,
            mlx_gen::ios_quantum::TileSource {
                full_width,
                normalized,
            },
            weight,
        )
    }

    fn finish_tiled_stage(&self, is_encoder: bool, out: &Array) -> Result<()> {
        if mlx_gen::ios_quantum::enabled() {
            let label = if is_encoder {
                crate::quantum::VAE_ENCODE_TILED_STAGE
            } else {
                crate::quantum::VAE_DECODE_TILED_STAGE
            };
            mlx_gen::ios_quantum::finish(label, &[out])?;
        }
        Ok(())
    }

    fn downsample_tiled(
        &self,
        x: &Array,
        weight: &Array,
        bias: &Array,
        tile: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        downsample_tiled_nhwc(
            x,
            weight,
            bias,
            tile,
            cancel,
            crate::quantum::VAE_ENCODE_TILED_STAGE,
            crate::quantum::VAE_ENCODE_TILE,
        )
    }
}
