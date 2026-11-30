//! SDXL VAE (autoencoder) — delegates to shared [`mlx_gen::codecs::AutoencoderKl2d`] (`SW-6997`
//! / `ENG-10`) while preserving SDXL's iOS execution quanta (`sc-26270`), decode stage tracing, and
//! NCHW [`SdxlLatentDecoder`] adapter. SDXL's `scaling_factor` is **0.13025** (Supra2 overrides to
//! **0.18215**); latents are scaled by it on encode and divided by it on decode.

pub(crate) mod pricing;

use mlx_rs::{Array, Dtype};

use mlx_gen::attention::AttentionPlan;
use mlx_gen::codecs::kl2d::{
    bounded_vae_attention_plan, nchw_to_nhwc_tensor, nhwc_to_nchw_tensor, AutoencoderKl2d,
    Kl2dConfig, Kl2dHooks, Kl2dResnet, Kl2dShortcut,
};
#[cfg(test)]
use mlx_gen::codecs::kl2d::{upsample_tiled_nhwc, Kl2dAttention, NoopKl2dHooks};
use mlx_gen::codecs::{LatentCodec, TilingLaw};
use mlx_gen::gen_core::tiling::TilingConfig;
use mlx_gen::gen_core::LatentSpace;
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, LatentDecoder, Result};

use crate::config::VaeConfig;

#[cfg(test)]
const GN_GROUPS: i32 = 32;
const GN_EPS: f32 = 1e-5;

thread_local! {
    static TRACE_DECODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Opt-in diagnostics for one tiled decode, restored even on error. An unset variable does not
/// evaluate or modify the graph. `SDXL_VAE_TRACE_TILE=256` traces precisely that tile edge,
/// including the global head; it can be combined with the parity test's single-cell selectors.
struct DecodeTraceGuard(bool);

impl DecodeTraceGuard {
    fn for_tile(tile: i32) -> Self {
        let enabled = std::env::var("SDXL_VAE_TRACE_TILE")
            .ok()
            .is_some_and(|v| v.parse::<i32>() == Ok(tile));
        Self(TRACE_DECODE.with(|active| active.replace(enabled)))
    }
}

impl Drop for DecodeTraceGuard {
    fn drop(&mut self) {
        TRACE_DECODE.with(|active| active.set(self.0));
    }
}

#[derive(Debug)]
struct DecodeStageStats {
    min: f32,
    max: f32,
    nan: u64,
    inf: u64,
}

/// Bounded diagnostic reductions, never a full activation copied/upcast to the host. Reducing
/// each row chunk before casting its scalar min/max avoids f16 sum overflow and bounds scratch.
fn decode_stage_stats(x: &Array) -> Result<DecodeStageStats> {
    use mlx_rs::ops::indexing::IndexOp;
    let sh = x.shape();
    let row_elems = i64::from(sh[0]) * i64::from(sh[2]) * i64::from(sh[3]);
    let rows = ((1 << 20) / row_elems.max(1)).clamp(1, i64::from(sh[1])) as i32;
    let mut stats = DecodeStageStats {
        min: f32::INFINITY,
        max: f32::NEG_INFINITY,
        nan: 0,
        inf: 0,
    };
    for y in (0..sh[1]).step_by(rows as usize) {
        let end = (y + rows).min(sh[1]);
        // A contiguous row range, not a gather: the diagnostic does not allocate a full copy.
        let part = x.index((.., y..end, .., ..));
        let count = |a: Array| -> Result<u64> {
            Ok(u64::from(
                a.as_dtype(Dtype::Uint32)?.sum(None)?.item::<u32>(),
            ))
        };
        stats.nan += count(part.is_nan()?)?;
        stats.inf += count(part.is_inf()?)?;
        let finite = part.is_finite()?;
        let minimum = mlx_rs::ops::r#where(&finite, &part, mlx_gen::array::scalar(f32::INFINITY))?;
        let maximum =
            mlx_rs::ops::r#where(&finite, &part, mlx_gen::array::scalar(f32::NEG_INFINITY))?;
        stats.min = stats
            .min
            .min(minimum.min(None)?.as_dtype(Dtype::Float32)?.item::<f32>());
        stats.max = stats
            .max
            .max(maximum.max(None)?.as_dtype(Dtype::Float32)?.item::<f32>());
    }
    Ok(stats)
}

pub(crate) fn trace_decode_stage(label: &str, x: &Array) -> Result<()> {
    if TRACE_DECODE.with(|active| active.get()) {
        let stats = decode_stage_stats(x)?;
        eprintln!(
            "[sdxl VAE trace] {label} {:?} {:?}: min={} max={} nan={} inf={} active={} cache={} peak={}",
            x.shape(), x.dtype(), stats.min, stats.max, stats.nan, stats.inf,
            mlx_rs::memory::get_active_memory(), mlx_rs::memory::get_cache_memory(),
            mlx_rs::memory::get_peak_memory()
        );
    }
    Ok(())
}

/// The SDXL VAE's tiling geometry for ladder rung 2, derived from [`mlx_gen::codecs::KL2D_SDXL_TILING_LAW`].
const VAE_TILING: mlx_gen::tiling::VaeTiling =
    match mlx_gen::codecs::KL2D_SDXL_TILING_LAW.to_vae_tiling() {
        Some(tiling) => tiling,
        None => unreachable!(),
    };

/// The largest crop `mlx_gen::vae_tiling::tiled_conv2d_3x3_nhwc` hands its per-tile hook over an
/// `[h, w]` input at `max_tile_edge`: the whole input when it fits one tile, else the widest
/// halo-expanded crop along each axis (header-only pricing of the per-tile check).
pub(crate) fn max_conv_tile(h: i32, w: i32, max_tile_edge: i32) -> (i32, i32) {
    if h <= max_tile_edge && w <= max_tile_edge {
        return (h, w);
    }
    let widest = |n: i32| {
        let core = max_tile_edge - 2;
        let (mut start, mut widest) = (0, 0);
        while start < n {
            let end = (start + core).min(n);
            widest = widest.max((end + 1).min(n) - (start - 1).max(0));
            start = end;
        }
        widest
    };
    (widest(h), widest(w))
}

/// iOS scratch of a nearest-2x upsample + convolution over `x`.
fn upsample_scratch(x: &Array, weight: &Array) -> u64 {
    let s = x.shape();
    let call = crate::quantum::ConvCall::new(
        &[s[0], 2 * s[1], 2 * s[2], s[3]],
        crate::quantum::element_bytes(x),
        weight,
        1,
        1,
    );
    crate::quantum::single_conv_bytes(&call, 1, 0, crate::quantum::backend())
}

/// Activation element bytes of `x` (the divisor that turns an activation-width byte count into
/// elements, for the f32 output-cast terms).
fn call_act(x: &Array) -> u64 {
    crate::quantum::element_bytes(x).max(1)
}

fn kl2d_resnet_facts(resnet: &Kl2dResnet) -> crate::unet::pricing::ResnetFacts {
    let (norm1_w, norm1_b) = resnet.norm1();
    let (norm2_w, norm2_b) = resnet.norm2();
    let (conv1_w, conv1_b) = resnet.conv1();
    let (conv2_w, conv2_b) = resnet.conv2();
    let conv_work = |w: &Array, b: &Array| crate::quantum::ConvWork {
        weight: crate::quantum::activation_facts(w),
        bias: Some(crate::quantum::activation_facts(b)),
    };
    crate::unet::pricing::ResnetFacts {
        norm1_w: crate::quantum::activation_facts(norm1_w),
        norm1_b: crate::quantum::activation_facts(norm1_b),
        conv1: conv_work(conv1_w, conv1_b),
        norm2_w: crate::quantum::activation_facts(norm2_w),
        norm2_b: crate::quantum::activation_facts(norm2_b),
        conv2: conv_work(conv2_w, conv2_b),
        time_emb_proj: None,
        shortcut: resnet
            .shortcut()
            .and_then(Kl2dShortcut::as_adaptable)
            .map(crate::quantum::LinearWork::of),
    }
}

/// SDXL iOS-quantum & trace hooks injected into shared [`AutoencoderKl2d`] passes.
#[derive(Clone, Copy, Default)]
struct SdxlKl2dHooks {
    pending_decode_input: u64,
}

impl SdxlKl2dHooks {
    fn encode_out_scratch(body: &Array, conv_out_w: &Array) -> u64 {
        let call = crate::quantum::ConvCall::new(
            body.shape(),
            crate::quantum::element_bytes(body),
            conv_out_w,
            1,
            1,
        );
        crate::quantum::norm_conv_bytes(&call, crate::quantum::backend())
            .saturating_add(call.out_bytes() / call_act(body) * 4 * 4)
    }
}

impl Kl2dHooks for SdxlKl2dHooks {
    fn on_trace_stage(&self, label: &str, x: &Array) -> Result<()> {
        trace_decode_stage(label, x)
    }

    fn is_ios_quantum_enabled(&self) -> bool {
        mlx_gen::ios_quantum::enabled()
    }

    fn attention_plan(&self, is_encoder: bool, bounded: bool) -> AttentionPlan<'static> {
        if (is_encoder && bounded) || mlx_gen::ios_quantum::enabled() {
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
        let call = crate::quantum::ConvCall::new(
            z.shape(),
            crate::quantum::element_bytes(z),
            conv_in_w,
            1,
            1,
        );
        let scratch = crate::quantum::single_conv_bytes(&call, 2, 0, crate::quantum::backend())
            .saturating_add(self.pending_decode_input);
        mlx_gen::ios_quantum::run(crate::quantum::VAE_DECODE_IN, scratch, build)
    }

    fn run_decode_out(
        &self,
        x: &Array,
        conv_out_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        let call = crate::quantum::ConvCall::new(
            x.shape(),
            crate::quantum::element_bytes(x),
            conv_out_w,
            1,
            1,
        );
        let scratch = crate::quantum::norm_conv_bytes(&call, crate::quantum::backend());
        mlx_gen::ios_quantum::run(crate::quantum::VAE_DECODE_OUT, scratch, build)
    }

    fn run_encode_in(
        &self,
        x: &Array,
        conv_in_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        let call = crate::quantum::ConvCall::new(
            x.shape(),
            crate::quantum::element_bytes(x),
            conv_in_w,
            1,
            1,
        );
        let scratch = crate::quantum::single_conv_bytes(&call, 1, 1, crate::quantum::backend());
        mlx_gen::ios_quantum::run(crate::quantum::VAE_ENCODE_IN, scratch, build)
    }

    fn run_encode_out(
        &self,
        body: &Array,
        conv_out_w: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        mlx_gen::ios_quantum::run(
            crate::quantum::VAE_ENCODE_OUT,
            Self::encode_out_scratch(body, conv_out_w),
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
            crate::quantum::VAE_RESNET
        };
        let scratch = kl2d_resnet_facts(resnet)
            .quantum_scratch_with_effects(
                &crate::quantum::activation_facts(x),
                None,
                &crate::quantum::EffectScope::native(),
            )
            .expect("native KL-2D resnet facts are infallible");
        mlx_gen::ios_quantum::run(label, scratch, build)
    }

    fn run_attention(
        &self,
        is_encoder: bool,
        _attn: &mlx_gen::codecs::Kl2dAttention,
        x: &Array,
        plan: AttentionPlan<'_>,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        let label = if is_encoder {
            crate::quantum::VAE_ENCODE_ATTENTION
        } else {
            crate::quantum::VAE_ATTENTION
        };
        let scratch = pricing::attention_scratch(x.shape(), x.dtype(), plan);
        mlx_gen::ios_quantum::run(label, scratch, build)
    }

    fn run_upsample(
        &self,
        x: &Array,
        cw: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        mlx_gen::ios_quantum::run(crate::quantum::VAE_UPSAMPLE, upsample_scratch(x, cw), build)
    }

    fn run_downsample(
        &self,
        x: &Array,
        cw: &Array,
        build: &mut dyn FnMut() -> Result<Array>,
    ) -> Result<Array> {
        let s = x.shape();
        let padded = [s[0], s[1] + 1, s[2] + 1, s[3]];
        let call =
            crate::quantum::ConvCall::new(&padded, crate::quantum::element_bytes(x), cw, 2, 0);
        let scratch = crate::quantum::single_conv_bytes(&call, 1, 0, crate::quantum::backend());
        mlx_gen::ios_quantum::run(crate::quantum::VAE_DOWNSAMPLE, scratch, build)
    }

    fn before_tiled_stage(
        &self,
        is_encoder: bool,
        out_shape: &[i32],
        act_bytes: u64,
        weight: &Array,
        bias: Option<&Array>,
        second_conv: bool,
        f32_accum: bool,
    ) -> Result<()> {
        let label = if is_encoder {
            crate::quantum::VAE_ENCODE_TILED_STAGE
        } else {
            crate::quantum::VAE_TILED_STAGE
        };
        let bytes = if f32_accum {
            let bias =
                bias.ok_or_else(|| Error::Msg("f32_accum tiled stage requires conv bias".into()))?;
            crate::quantum::tiled_stage_f32_accum(out_shape, weight, bias, act_bytes)
        } else {
            let (cin, cout) = crate::quantum::conv_channels(weight);
            crate::quantum::tiled_stage_bytes(out_shape, cin, cout, act_bytes, second_conv)
        };
        mlx_gen::ios_quantum::before(label, bytes)
    }

    fn before_tiled_conv_tile(
        &self,
        is_encoder: bool,
        tile: &Array,
        full_width: i32,
        normalized: bool,
        weight: &Array,
        f32_accum: bool,
    ) -> Result<()> {
        let label = if is_encoder {
            crate::quantum::VAE_ENCODE_TILE
        } else {
            crate::quantum::VAE_TILE
        };
        crate::quantum::before_tile(
            label,
            tile,
            crate::quantum::TileSource {
                full_width,
                normalized,
            },
            weight,
            f32_accum,
        )
    }

    fn finish_tiled_stage(&self, is_encoder: bool, out: &Array) -> Result<()> {
        let label = if is_encoder {
            crate::quantum::VAE_ENCODE_TILED_STAGE
        } else {
            crate::quantum::VAE_TILED_STAGE
        };
        mlx_gen::ios_quantum::finish(label, &[out])
    }

    fn downsample_tiled(
        &self,
        x: &Array,
        weight: &Array,
        bias: &Array,
        tile: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        downsample_tiled(x, weight, bias, tile, cancel)
    }
}

/// The VAE upsample convolution with shared iOS quantum guards and optional f32 accumulation.
#[cfg(test)]
pub(crate) fn upsample_tiled(
    x: &Array,
    weight: &Array,
    bias: &Array,
    tile: i32,
    cancel: Option<&CancelFlag>,
) -> Result<Array> {
    upsample_tiled_nhwc(
        x,
        weight,
        bias,
        tile,
        true,
        cancel,
        &SdxlKl2dHooks::default(),
    )
}

/// The encoder's asymmetric-pad stride-2 downsample over output cores of at most `tile` pixels a
/// side, as the bounded encode runs it (sc-26270): the shared
/// [`mlx_gen::vae_tiling::downsample_tiled_nhwc`] under SDXL's stage / tile quantum labels.
pub(crate) fn downsample_tiled(
    x: &Array,
    weight: &Array,
    bias: &Array,
    tile: i32,
    cancel: Option<&CancelFlag>,
) -> Result<Array> {
    mlx_gen::vae_tiling::downsample_tiled_nhwc(
        x,
        weight,
        bias,
        tile,
        cancel,
        crate::quantum::VAE_ENCODE_TILED_STAGE,
        crate::quantum::VAE_ENCODE_TILE,
    )
}

/// The input-pixel tile edge of the bounded encode on iOS (sc-26270): every full-resolution encoder
/// convolution works on at most this many pixels a side (plus its halo) at a time.
pub const IOS_ENCODE_TILE_PX: i32 = 256;

/// The SDXL autoencoder (`decode` reconstructs an image from latents; `encode` produces the latent
/// mean), backed by [`AutoencoderKl2d`].
pub struct Autoencoder {
    codec: AutoencoderKl2d,
}

impl Autoencoder {
    pub fn from_weights(w: &Weights, cfg: &VaeConfig) -> Result<Self> {
        let kl_cfg = Kl2dConfig::sdxl(cfg.scaling_factor)
            .with_latent_channels(cfg.latent_channels_in)
            .with_block_out_channels(cfg.block_out_channels.clone())
            .with_layers_per_block(cfg.layers_per_block as usize)
            .with_norm(cfg.norm_num_groups, GN_EPS);
        Ok(Self {
            codec: AutoencoderKl2d::from_weights(w, kl_cfg)?,
        })
    }

    /// Borrow the underlying shared [`AutoencoderKl2d`] codec implementation.
    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    /// The compute dtype this VAE runs at (the dtype of its weights).
    pub fn dtype(&self) -> Dtype {
        self.codec.dtype()
    }

    /// Decode latents `[B, H/8, W/8, 4]` (NHWC) → image tensor `[B, H, W, 3]` in roughly `[-1, 1]`.
    pub fn decode(&self, latents: &Array) -> Result<Array> {
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        let pending_decode_input =
            self.decode_input_retained_bytes(latents) - crate::quantum::bytes(latents);
        self.codec.decode_nhwc(
            latents,
            &SdxlKl2dHooks {
                pending_decode_input,
            },
        )
    }

    /// Untiled, evaluated inference decode. Uses exactly [`decode`](Self::decode)'s full-image
    /// convolutions, global normalization and attention, but materializes the head and every tail
    /// convolution before constructing the next. Intended for memory-bounded dense reference
    /// generation; this is NOT a tiled reference and does not change convolution geometry.
    /// Do not use under autograd (evaluation intentionally releases the lazy graph).
    pub fn decode_evaluated(&self, latents: &Array) -> Result<Array> {
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        let pending_decode_input =
            self.decode_input_retained_bytes(latents) - crate::quantum::bytes(latents);
        self.codec.decode_nhwc_evaluated(
            latents,
            &SdxlKl2dHooks {
                pending_decode_input,
            },
        )
    }

    /// Ladder rung 2 — **bounded decode** (SC-15525): the same decode with each tail convolution
    /// evaluated on halo-expanded tiles and assembled from non-overlapping output cores, bounding
    /// convolution work without changing full-image GroupNorm statistics.
    pub fn decode_tiled(
        &self,
        latents: &Array,
        cfg: &mlx_gen::tiling::TilingConfig,
        cancel: Option<&mlx_gen::CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(mlx_gen::CancelFlag::is_cancelled) {
            return Err(mlx_gen::Error::Canceled);
        }
        let _trace = DecodeTraceGuard::for_tile(cfg.spatial.as_ref().map_or(0, |s| s.tile_px));
        let sh = latents.shape();
        if sh.len() != 4 {
            return Err(mlx_gen::Error::Msg(format!(
                "sdxl tiled decode expects NHWC latents [B, H, W, C], got {sh:?}"
            )));
        }
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        let pending_decode_input =
            self.decode_input_retained_bytes(latents) - crate::quantum::bytes(latents);
        self.codec.decode_nhwc_tiled(
            latents,
            cfg,
            cancel,
            &SdxlKl2dHooks {
                pending_decode_input,
            },
        )
    }

    /// Encode an RGB `[-1, 1]` NHWC `[B, H, W, 3]` image → latent **mean** `[B, H/8, W/8, 4]`.
    pub fn encode_mean(&self, x: &Array) -> Result<Array> {
        if mlx_gen::ios_quantum::enabled() {
            return self.encode_tiled(x, IOS_ENCODE_TILE_PX, None);
        }
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        self.codec
            .encode_mean_nhwc(x, false, &SdxlKl2dHooks::default())
    }

    /// The **bounded encode** (sc-26270), the encoder twin of [`decode_tiled`](Self::decode_tiled).
    pub fn encode_tiled(
        &self,
        x: &Array,
        tile_px: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let s = x.shape();
        if s.len() != 4 {
            return Err(Error::Msg(format!(
                "sdxl tiled encode expects NHWC images [B, H, W, C], got {s:?}"
            )));
        }
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        self.codec
            .encode_mean_nhwc_tiled(x, tile_px, cancel, false, &SdxlKl2dHooks::default())
    }

    /// The encoder's output head over the body's output (proof test helper).
    #[cfg(test)]
    pub(crate) fn encode_out(&self, body: &Array) -> Result<Array> {
        let encoder = self
            .codec
            .encoder()
            .ok_or_else(|| Error::Msg("sdxl VAE loaded without encoder".into()))?;
        self.codec
            .encode_out_nhwc(body, encoder, false, &SdxlKl2dHooks::default())
    }

    /// Caller-owned decode input plus its distinct compute copy, if any. The latent is held
    /// across every decoder quantum; an identity to_compute is an alias, never a second buffer.
    pub(crate) fn decode_input_retained_bytes(&self, latents: &Array) -> u64 {
        pricing::input_retained_bytes(
            self.codec.dtype(),
            &crate::quantum::activation_facts(latents),
        )
    }

    /// The encoder body (through the mid block) and the encode-out quantum's price over it
    /// (sc-26270 proof tests).
    #[cfg(test)]
    pub(crate) fn encode_body_for_test(&self, x: &Array) -> Result<(Array, u64)> {
        let encoder = self
            .codec
            .encoder()
            .ok_or_else(|| Error::Msg("sdxl VAE loaded without encoder".into()))?;
        let x = self.codec.to_compute(x)?;
        let body = encoder.forward_body(&x, false, &SdxlKl2dHooks::default())?;
        let scratch = SdxlKl2dHooks::encode_out_scratch(&body, &encoder.conv_out.0);
        Ok((body, scratch))
    }

    /// Test helper computing the `VAE_DECODE_IN` header price for `quantum_tests`.
    #[cfg(test)]
    pub(crate) fn price_decode(
        &self,
        latents: &Array,
        _tiling: Option<&mlx_gen::tiling::TilingConfig>,
        out: &mut crate::quantum::Quanta,
    ) -> Result<()> {
        let sh = latents.shape();
        let compute_in = if self.dtype() == Dtype::Float32 {
            latents.dtype()
        } else {
            self.dtype()
        };
        let scale = if self.dtype() == Dtype::Float32 {
            Dtype::Float32
        } else {
            self.dtype()
        };
        let z_dtype = Dtype::from_promoting_types(compute_in, scale);
        let pqc = self
            .codec
            .post_quant_conv()
            .and_then(|p| p.as_adaptable())
            .ok_or_else(|| Error::Msg("sdxl VAE missing post_quant_conv".into()))?;
        let z = crate::quantum::shaped(sh, crate::quantum::linear_output_dtype(pqc, z_dtype))?;
        let pending_input =
            self.decode_input_retained_bytes(latents) - crate::quantum::bytes(latents);
        let decoder = self
            .codec
            .decoder()
            .ok_or_else(|| Error::Msg("sdxl VAE missing decoder".into()))?;
        let call = crate::quantum::ConvCall::new(
            z.shape(),
            crate::quantum::element_bytes(&z),
            &decoder.conv_in.0,
            1,
            1,
        );
        out.push((
            crate::quantum::VAE_DECODE_IN,
            crate::quantum::single_conv_bytes(&call, 2, 0, crate::quantum::backend())
                .saturating_add(pending_input),
        ));
        Ok(())
    }
}

/// Thin test wrapper around [`Kl2dAttention`] keeping existing `quantum_tests` paths intact.
#[cfg(test)]
pub(crate) struct VaeAttention(Kl2dAttention);

#[cfg(test)]
impl VaeAttention {
    pub(crate) fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        let cfg = Kl2dConfig::sdxl(0.13025).with_norm(GN_GROUPS, GN_EPS);
        Ok(Self(Kl2dAttention::from_weights(w, prefix, &cfg)?))
    }

    pub(crate) fn plan() -> AttentionPlan<'static> {
        if mlx_gen::ios_quantum::enabled() {
            bounded_vae_attention_plan()
        } else {
            AttentionPlan::UNBOUNDED
        }
    }

    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_planned(x, AttentionPlan::UNBOUNDED)
    }

    pub(crate) fn forward_planned(&self, x: &Array, plan: AttentionPlan<'_>) -> Result<Array> {
        self.0.forward(x, plan, false, &NoopKl2dHooks)
    }
}

impl LatentCodec for Autoencoder {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn normalization(&self) -> Option<&mlx_gen::codecs::LatentNormalization> {
        self.codec.normalization()
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    fn supports_encode(&self) -> bool {
        self.codec.supports_encode()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        let expected_c = self.codec.config().latent_channels;
        let sh = latents.shape();
        if sh.len() != 4 || sh[1] != expected_c {
            return Err(Error::Msg(format!(
                "SDXL decoder expects NCHW [B,{expected_c},H,W], got {sh:?}"
            )));
        }
        let out_nhwc = self.decode(&nchw_to_nhwc_tensor(latents)?)?;
        nhwc_to_nchw_tensor(&out_nhwc)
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
        let expected_c = self.codec.config().latent_channels;
        let sh = latents.shape();
        if sh.len() != 4 || sh[1] != expected_c {
            return Err(Error::Msg(format!(
                "SDXL decoder expects NCHW [B,{expected_c},H,W], got {sh:?}"
            )));
        }
        let out_nhwc = self.decode_tiled(&nchw_to_nhwc_tensor(latents)?, tiling, cancel)?;
        nhwc_to_nchw_tensor(&out_nhwc)
    }

    fn encode(&self, image: &Array) -> Result<Array> {
        let nhwc = nchw_to_nhwc_tensor(image)?;
        let mean_nhwc = self.encode_mean(&nhwc)?;
        nhwc_to_nchw_tensor(&mean_nhwc)
    }

    fn encode_tiled(
        &self,
        image: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let tile_px = tiling.spatial.as_ref().map_or(i32::MAX, |s| s.tile_px);
        let nhwc = nchw_to_nhwc_tensor(image)?;
        let mean_nhwc = self.encode_tiled(&nhwc, tile_px, cancel)?;
        nhwc_to_nchw_tensor(&mean_nhwc)
    }
}

impl LatentDecoder for Autoencoder {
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

/// NCHW adapter for the backend-generic decode seam. The native SDXL VAE is internally NHWC, so the
/// wrapper performs only the two layout transposes around its established decode methods; the VAE
/// still owns SDXL's `1 / scaling_factor` de-normalization and all native tile geometry.
pub struct SdxlLatentDecoder<'a> {
    vae: &'a Autoencoder,
}

impl<'a> SdxlLatentDecoder<'a> {
    pub fn new(vae: &'a Autoencoder) -> Self {
        Self { vae }
    }

    #[cfg(test)]
    fn to_nhwc(latents: &Array) -> Result<Array> {
        let shape = latents.shape();
        if shape.len() != 4 || shape[1] != mlx_gen::gen_core::SDXL_LATENT_SPACE.channels as i32 {
            return Err(Error::Msg(format!(
                "SDXL decoder expects NCHW [B,4,H,W], got {shape:?}"
            )));
        }
        nchw_to_nhwc_tensor(latents)
    }

    #[cfg(test)]
    fn to_nchw(decoded: &Array) -> Result<Array> {
        let shape = decoded.shape();
        if shape.len() != 4 || shape[3] != 3 {
            return Err(Error::Msg(format!(
                "SDXL decoder produced invalid NHWC [B,H,W,3] output {shape:?}"
            )));
        }
        nhwc_to_nchw_tensor(decoded)
    }
}

impl LatentDecoder for SdxlLatentDecoder<'_> {
    fn input_latent_space(&self) -> Option<&mlx_gen::gen_core::LatentSpace> {
        self.vae.latent_space()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        LatentCodec::decode(self.vae, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &mlx_gen::tiling::TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::decode_tiled(self.vae, latents, tiling, cancel)
    }
}

#[cfg(test)]
mod decoder_seam_tests {
    use super::*;

    /// SC-18309 N1's weight-free layout gate. The engine historically passed NHWC latents directly
    /// to the VAE while the generic seam accepts NCHW; decoded output travels back as RGB NHWC and
    /// the seam returns RGB NCHW. Distinct values in every axis prove both production transposes
    /// preserve bytes without weakening the decoded-output RGB shape guard.
    #[test]
    fn sdxl_seam_layout_transposes_are_byte_exact() {
        let nchw_values = (0..(2 * 4 * 3 * 5))
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        let nchw = Array::from_slice(&nchw_values, &[2, 4, 3, 5]);
        let nhwc = SdxlLatentDecoder::to_nhwc(&nchw).unwrap();
        assert_eq!(nhwc.shape(), &[2, 3, 5, 4]);
        let mut expected_nhwc = Vec::with_capacity(nchw_values.len());
        for batch in 0..2 {
            for height in 0..3 {
                for width in 0..5 {
                    for channel in 0..4 {
                        expected_nhwc
                            .push(nchw_values[((batch * 4 + channel) * 3 + height) * 5 + width]);
                    }
                }
            }
        }
        assert_eq!(
            nhwc.reshape(&[-1]).unwrap().as_slice::<f32>(),
            expected_nhwc
        );

        let rgb_nhwc_values = (0..(2 * 3 * 5 * 3))
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        let rgb_nhwc = Array::from_slice(&rgb_nhwc_values, &[2, 3, 5, 3]);
        let rgb_nchw = SdxlLatentDecoder::to_nchw(&rgb_nhwc).unwrap();
        assert_eq!(rgb_nchw.shape(), &[2, 3, 3, 5]);
        let mut expected_nchw = Vec::with_capacity(rgb_nhwc_values.len());
        for batch in 0..2 {
            for channel in 0..3 {
                for height in 0..3 {
                    for width in 0..5 {
                        expected_nchw.push(
                            rgb_nhwc_values[((batch * 3 + height) * 5 + width) * 3 + channel],
                        );
                    }
                }
            }
        }
        assert_eq!(
            rgb_nchw.reshape(&[-1]).unwrap().as_slice::<f32>(),
            expected_nchw
        );
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use super::*;
    use mlx_gen::array::scalar;
    use mlx_gen::nn::{conv2d, upsample_nearest};
    use mlx_gen::tiling::TilingConfig;
    use mlx_gen::{CancelFlag, Error};
    use mlx_rs::ops::{add, multiply};

    const CHANNELS: i32 = 32;

    /// A synthetic tensor generator: `(shape, phase, scale) -> Array`.
    type Gen = fn(&[i32], f32, f32) -> Array;

    /// Smooth, position-correlated values (period ~88 elements). Neighbouring taps are nearly
    /// equal, so this fixture's convolutions act as smoothing filters — exactly what makes per-crop
    /// GroupNorm statistics drift, which is the geometry test's subject.
    fn values(shape: &[i32], phase: f32, scale: f32) -> Array {
        let count = shape.iter().product::<i32>();
        let values = (0..count)
            .map(|i| ((i as f32 + phase) * 0.071).sin() * scale)
            .collect::<Vec<_>>();
        Array::from_slice(&values, shape)
    }

    /// Decorrelated values (a fixed hash per element). A trained decoder's filters are not
    /// smoothing kernels, and the smooth generator above leaves every GroupNorm input nearly
    /// constant across space — a catastrophic-cancellation case no trained VAE presents, which
    /// would make a precision tolerance measure the fixture rather than the arithmetic.
    fn decorrelated(shape: &[i32], phase: f32, scale: f32) -> Array {
        let count = shape.iter().product::<i32>();
        let values = (0..count)
            .map(|i| {
                let h = ((i as f32) * 12.9898 + phase * 78.233).sin() * 43_758.547;
                (h - h.floor()) * 2.0 - 1.0
            })
            .map(|v| v * scale)
            .collect::<Vec<_>>();
        Array::from_slice(&values, shape)
    }

    fn insert_conv(
        gen: Gen,
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        input: i32,
        output: i32,
        kernel: i32,
        phase: f32,
    ) {
        tensors.insert(
            format!("{prefix}.weight"),
            gen(&[output, input, kernel, kernel], phase, 0.025),
        );
        tensors.insert(format!("{prefix}.bias"), gen(&[output], phase + 3.0, 0.01));
    }

    fn insert_resnet(gen: Gen, tensors: &mut HashMap<String, Array>, prefix: &str, phase: f32) {
        for (name, offset) in [("norm1", 0.0), ("norm2", 1.0)] {
            tensors.insert(
                format!("{prefix}.{name}.weight"),
                add(gen(&[CHANNELS], phase + offset, 0.15), Array::from_f32(1.0)).unwrap(),
            );
            tensors.insert(
                format!("{prefix}.{name}.bias"),
                gen(&[CHANNELS], phase + offset + 2.0, 0.05),
            );
        }
        insert_conv(
            gen,
            tensors,
            &format!("{prefix}.conv1"),
            CHANNELS,
            CHANNELS,
            3,
            phase + 4.0,
        );
        insert_conv(
            gen,
            tensors,
            &format!("{prefix}.conv2"),
            CHANNELS,
            CHANNELS,
            3,
            phase + 5.0,
        );
    }

    fn insert_attention(gen: Gen, tensors: &mut HashMap<String, Array>, prefix: &str, phase: f32) {
        tensors.insert(
            format!("{prefix}.group_norm.weight"),
            Array::ones::<f32>(&[CHANNELS]).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.group_norm.bias"),
            gen(&[CHANNELS], phase, 0.03),
        );
        for (index, name) in ["to_q", "to_k", "to_v", "to_out.0"].iter().enumerate() {
            tensors.insert(
                format!("{prefix}.{name}.weight"),
                gen(&[CHANNELS, CHANNELS], phase + index as f32 + 1.0, 0.02),
            );
            tensors.insert(
                format!("{prefix}.{name}.bias"),
                gen(&[CHANNELS], phase + index as f32 + 5.0, 0.005),
            );
        }
    }

    fn insert_mid(gen: Gen, tensors: &mut HashMap<String, Array>, prefix: &str, phase: f32) {
        insert_resnet(gen, tensors, &format!("{prefix}.resnets.0"), phase);
        insert_attention(
            gen,
            tensors,
            &format!("{prefix}.attentions.0"),
            phase + 10.0,
        );
        insert_resnet(gen, tensors, &format!("{prefix}.resnets.1"), phase + 20.0);
    }

    /// A tiny synthetic SDXL-layout VAE (32 channels, one upsample) and its config.
    pub(crate) fn fixture() -> (Weights, VaeConfig) {
        fixture_with(values)
    }

    /// Same small channel widths, but the production 8x spatial scale. ControlNet's fixed
    /// three downsampling convolutions and the VAE now agree on request-pixel geometry.
    pub(crate) fn fixture_scale_eight() -> (Weights, VaeConfig) {
        let (weights, mut cfg) = fixture();
        let mut tensors = weights.into_tensors();
        let originals: Vec<_> = tensors
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (key, value) in originals {
            for prefix in ["decoder.up_blocks", "encoder.down_blocks"] {
                if let Some(suffix) = key.strip_prefix(&format!("{prefix}.0.")) {
                    for block in 1..4 {
                        // Every block has resnets, all but the last have a resampler.
                        if block < 3 || suffix.starts_with("resnets.") {
                            tensors.insert(format!("{prefix}.{block}.{suffix}"), value.clone());
                        }
                    }
                }
            }
        }
        cfg.block_out_channels = vec![CHANNELS; 4];
        (Weights::from_map(tensors), cfg)
    }

    /// [`fixture`] over the [`decorrelated`] generator — the precision tests' fixture.
    fn decorrelated_fixture() -> (Weights, VaeConfig) {
        fixture_with(decorrelated)
    }

    fn fixture_with(gen: Gen) -> (Weights, VaeConfig) {
        let cfg = VaeConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels_out: 8,
            latent_channels_in: 4,
            block_out_channels: vec![CHANNELS, CHANNELS],
            layers_per_block: 1,
            norm_num_groups: 32,
            scaling_factor: 0.13025,
        };
        let mut tensors = HashMap::new();

        insert_conv(gen, &mut tensors, "decoder.conv_in", 4, CHANNELS, 3, 1.0);
        insert_mid(gen, &mut tensors, "decoder.mid_block", 10.0);
        for block in 0..2 {
            for resnet in 0..2 {
                insert_resnet(
                    gen,
                    &mut tensors,
                    &format!("decoder.up_blocks.{block}.resnets.{resnet}"),
                    40.0 + (block * 10 + resnet) as f32,
                );
            }
        }
        insert_conv(
            gen,
            &mut tensors,
            "decoder.up_blocks.0.upsamplers.0.conv",
            CHANNELS,
            CHANNELS,
            3,
            70.0,
        );
        tensors.insert(
            "decoder.conv_norm_out.weight".into(),
            Array::ones::<f32>(&[CHANNELS]).unwrap(),
        );
        tensors.insert(
            "decoder.conv_norm_out.bias".into(),
            gen(&[CHANNELS], 72.0, 0.04),
        );
        insert_conv(gen, &mut tensors, "decoder.conv_out", CHANNELS, 3, 3, 74.0);

        insert_conv(gen, &mut tensors, "encoder.conv_in", 3, CHANNELS, 3, 80.0);
        for block in 0..2 {
            insert_resnet(
                gen,
                &mut tensors,
                &format!("encoder.down_blocks.{block}.resnets.0"),
                90.0 + block as f32 * 10.0,
            );
        }
        insert_conv(
            gen,
            &mut tensors,
            "encoder.down_blocks.0.downsamplers.0.conv",
            CHANNELS,
            CHANNELS,
            3,
            112.0,
        );
        insert_mid(gen, &mut tensors, "encoder.mid_block", 120.0);
        tensors.insert(
            "encoder.conv_norm_out.weight".into(),
            Array::ones::<f32>(&[CHANNELS]).unwrap(),
        );
        tensors.insert(
            "encoder.conv_norm_out.bias".into(),
            gen(&[CHANNELS], 145.0, 0.04),
        );
        insert_conv(gen, &mut tensors, "encoder.conv_out", CHANNELS, 8, 3, 150.0);
        insert_conv(gen, &mut tensors, "quant_conv", 8, 8, 1, 160.0);
        insert_conv(gen, &mut tensors, "post_quant_conv", 4, 4, 1, 170.0);

        (Weights::from_map(tensors), cfg)
    }

    fn latent() -> Array {
        let shape = [1, 8, 9, 4];
        let count = shape.iter().product::<i32>();
        let values = (0..count)
            .map(|i| {
                let y = (i / shape[3] / shape[2]) as f32;
                let x = (i / shape[3] % shape[2]) as f32;
                (i as f32 * 0.037).sin() + y * 0.11 - x * 0.07
            })
            .collect::<Vec<_>>();
        Array::from_slice(&values, &shape)
    }

    /// This test crosses the public autoencoder seam. The synthetic input is deliberately
    /// position-dependent so replacing global GroupNorm statistics with per-crop statistics makes
    /// the assertion fail even though both paths retain the same shape.
    #[ignore = "model inference; explicit model-proof workflow"]
    #[test]
    fn tiled_autoencoder_decode_tracks_dense_with_global_group_norm() {
        let (weights, cfg) = fixture();
        let vae = Autoencoder::from_weights(&weights, &cfg).unwrap();
        let latent = latent();
        let dense = (
            crate::test_device::record_model_inference_device(),
            vae.decode(&latent),
        )
            .1
            .unwrap();
        let tiled = (
            crate::test_device::record_model_inference_device(),
            vae.decode_tiled(&latent, &TilingConfig::spatial_only(8, 0), None),
        )
            .1
            .unwrap();
        dense.eval().unwrap();
        tiled.eval().unwrap();
        assert_eq!(tiled.shape(), dense.shape());

        let max_delta = dense
            .as_slice::<f32>()
            .iter()
            .zip(tiled.as_slice::<f32>())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_delta < 3e-3,
            "layer-wise tiled SDXL VAE diverged from dense decode: max|delta|={max_delta:.3e}"
        );

        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::tiled_autoencoder_decode_tracks_dense_with_global_group_norm");
    }

    /// Evaluated reference keeps the untiled arithmetic, byte for byte, while cutting the lazy
    /// graph's lifetime. This compares both output and allocator high-water on a decorrelated
    /// tiny VAE: replacing `decode_evaluated` with the lazy decode must fail the peak comparison.
    #[ignore = "model inference; explicit model-proof workflow"]
    #[test]
    fn evaluated_untiled_decode_preserves_pixels_and_reduces_peak() {
        let _cpu = crate::test_device::cpu_only();
        let (weights, cfg) = decorrelated_fixture();
        let vae = f32_reference(&weights, &cfg);
        let z = latent();
        z.eval().unwrap();
        let run = |evaluated| {
            mlx_rs::memory::clear_cache();
            mlx_rs::memory::reset_peak_memory();
            let out = if evaluated {
                (
                    crate::test_device::record_model_inference_device(),
                    vae.decode_evaluated(&z),
                )
                    .1
                    .unwrap()
            } else {
                (
                    crate::test_device::record_model_inference_device(),
                    vae.decode(&z),
                )
                    .1
                    .unwrap()
            };
            out.eval().unwrap();
            let peak = mlx_rs::memory::get_peak_memory();
            (f32_values(&out), peak)
        };
        // Warm the weight casts before measuring activation peaks.
        drop(run(false));
        let (dense, lazy_peak) = run(false);
        let (evaluated, evaluated_peak) = run(true);
        eprintln!("dense reference peak bytes: lazy={lazy_peak} evaluated={evaluated_peak}");
        assert_eq!(
            dense, evaluated,
            "evaluating must not alter dense arithmetic"
        );
        assert!(
            evaluated_peak < lazy_peak,
            "evaluation must release transients: evaluated {evaluated_peak}, lazy {lazy_peak}"
        );

        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::evaluated_untiled_decode_preserves_pixels_and_reduces_peak");
    }

    /// The declared tolerance for a **half-precision** decode against the f32 untiled decode of
    /// the same weights (sc-26268), as a fraction of the reference output's peak magnitude: 1%.
    /// f16 carries an 11-bit significand (relative rounding 4.9e-4 per op); a decoder chains ~20
    /// normalized conv/attention stages, so a few ulps of compounding is the expected class, and a
    /// promotion or overflow defect (the failure this guards) lands orders of magnitude above it.
    /// On SDXL's real `[-1, 1]` output 1% is 1.3/255 — below one 8-bit level in the worst pixel.
    const FP16_RELATIVE_TOLERANCE: f32 = 1e-2;

    /// The declared tolerance for an **f32** tiled decode against the f32 untiled decode: the same
    /// arithmetic up to float reassociation of the halo-cropped convolutions, so 1e-4 of peak.
    const F32_TILED_RELATIVE_TOLERANCE: f32 = 1e-4;

    /// Output tile edges for the synthetic fixture (its output is 16×18): one that does not tile,
    /// even and ragged splits, and the 3-pixel floor `tiled_conv2d_3x3_nhwc` accepts.
    const SYNTHETIC_EDGES: [i32; 5] = [32, 9, 8, 5, 3];

    fn f32_values(a: &Array) -> Vec<f32> {
        let a = a.as_dtype(Dtype::Float32).unwrap();
        a.eval().unwrap();
        a.as_slice::<f32>().to_vec()
    }

    /// `max|a - b| / max|reference|`.
    fn relative_max_delta(reference: &Array, candidate: &Array) -> f32 {
        assert_eq!(reference.shape(), candidate.shape());
        let reference = f32_values(reference);
        let candidate = f32_values(candidate);
        let peak = reference.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        assert!(
            peak > 0.0,
            "a zero reference cannot ground a relative tolerance"
        );
        let delta = reference
            .iter()
            .zip(&candidate)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        delta / peak
    }

    fn fp16_vae(weights: &Weights, cfg: &VaeConfig) -> Autoencoder {
        let mut half = weights.clone();
        half.cast_all(Dtype::Float16).unwrap();
        Autoencoder::from_weights(&half, cfg).unwrap()
    }

    /// The f32 reference for a half-precision VAE: the **same** f16-stored weights, computed at
    /// f32 — exactly the comparison the real fp16-fix checkpoint (stored f16) is held to, so the
    /// tolerance measures compute precision rather than the weights' storage rounding.
    fn f32_reference(weights: &Weights, cfg: &VaeConfig) -> Autoencoder {
        let mut rounded = weights.clone();
        rounded.cast_all(Dtype::Float16).unwrap();
        rounded.cast_all(Dtype::Float32).unwrap();
        Autoencoder::from_weights(&rounded, cfg).unwrap()
    }

    /// sc-26268 AC: the **fp16 VAE decode** matches the f32 untiled decode of the same weights
    /// within [`FP16_RELATIVE_TOLERANCE`], runs at f16 (no silent promotion back to f32), and hands
    /// its output back at f32.
    #[ignore = "model inference; explicit model-proof workflow"]
    #[test]
    fn fp16_decode_matches_the_f32_untiled_decode_within_the_declared_tolerance() {
        let _cpu = crate::test_device::cpu_only();
        let (weights, cfg) = decorrelated_fixture();
        let reference = f32_reference(&weights, &cfg);
        assert_eq!(reference.dtype(), Dtype::Float32);
        let half = fp16_vae(&weights, &cfg);
        assert_eq!(half.dtype(), Dtype::Float16);

        // The production latent arrives at the U-Net's f16.
        let latent = latent().as_dtype(Dtype::Float16).unwrap();
        let dense = (
            crate::test_device::record_model_inference_device(),
            reference.decode(&latent),
        )
            .1
            .unwrap();
        assert_eq!(dense.dtype(), Dtype::Float32);
        let decoded = (
            crate::test_device::record_model_inference_device(),
            half.decode(&latent),
        )
            .1
            .unwrap();
        assert_eq!(decoded.dtype(), Dtype::Float32, "callers receive f32");
        let delta = relative_max_delta(&dense, &decoded);
        assert!(
            delta <= FP16_RELATIVE_TOLERANCE,
            "fp16 decode drifted {delta:.3e} of peak from the f32 decode (tolerance \
             {FP16_RELATIVE_TOLERANCE:.0e})"
        );
        // Non-vacuity: f16 rounding is real, so an identical output would mean the "f16" VAE never
        // ran at f16 (a promotion back to f32 that forfeits the memory saving).
        assert!(delta > 0.0, "the f16 decode must actually compute at f16");

        // The img2img encode follows the same contract.
        let image = values(&[1, 16, 18, 3], 3.0, 0.8);
        let encoded = (
            crate::test_device::record_model_inference_device(),
            half.encode_mean(&image),
        )
            .1
            .unwrap();
        assert_eq!(encoded.dtype(), Dtype::Float32);
        let delta = relative_max_delta(
            &(
                crate::test_device::record_model_inference_device(),
                reference.encode_mean(&image),
            )
                .1
                .unwrap(),
            &encoded,
        );
        assert!(
            delta <= FP16_RELATIVE_TOLERANCE,
            "fp16 encode drifted {delta:.3e}"
        );

        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::fp16_decode_matches_the_f32_untiled_decode_within_the_declared_tolerance");
    }

    /// sc-26268 AC: the **fixed tiled decode** (layer-wise halo tiling + full-image GroupNorm)
    /// matches the f32 untiled decode — within [`F32_TILED_RELATIVE_TOLERANCE`] at f32 and within
    /// [`FP16_RELATIVE_TOLERANCE`] on the fp16 VAE — at every edge, including ragged splits. The
    /// pre-SC-19753 per-crop normalization moved this position-dependent fixture by orders of
    /// magnitude more (see `tiled_autoencoder_decode_tracks_dense_with_global_group_norm`).
    #[ignore = "model inference; explicit model-proof workflow"]
    #[test]
    fn tiled_decode_matches_the_f32_untiled_decode_across_edges() {
        let _cpu = crate::test_device::cpu_only();
        let (weights, cfg) = decorrelated_fixture();
        let reference = f32_reference(&weights, &cfg);
        let half = fp16_vae(&weights, &cfg);
        let latent = latent().as_dtype(Dtype::Float16).unwrap();
        let dense = (
            crate::test_device::record_model_inference_device(),
            reference.decode(&latent),
        )
            .1
            .unwrap();
        for edge in SYNTHETIC_EDGES {
            let tiling = TilingConfig::spatial_only(edge, 0);
            let tiled = (
                crate::test_device::record_model_inference_device(),
                reference.decode_tiled(&latent, &tiling, None),
            )
                .1
                .unwrap();
            let delta = relative_max_delta(&dense, &tiled);
            assert!(
                delta <= F32_TILED_RELATIVE_TOLERANCE,
                "f32 tiled decode at edge {edge} drifted {delta:.3e} of peak"
            );
            let tiled_half = (
                crate::test_device::record_model_inference_device(),
                half.decode_tiled(&latent, &tiling, None),
            )
                .1
                .unwrap();
            assert_eq!(tiled_half.dtype(), Dtype::Float32);
            let delta = relative_max_delta(&dense, &tiled_half);
            assert!(
                delta <= FP16_RELATIVE_TOLERANCE,
                "fp16 tiled decode at edge {edge} drifted {delta:.3e} of peak"
            );
        }

        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::tiled_decode_matches_the_f32_untiled_decode_across_edges");
    }

    /// The tracer must distinguish finite corruption, NaN and infinity before RGB conversion
    /// clips or casts them away. Explicit trace state avoids process-environment mutation in tests.
    #[ignore = "model inference; explicit model-proof workflow"]
    #[test]
    fn decode_trace_counts_nonfinite_values_and_restores_scope() {
        let _cpu = crate::test_device::cpu_only();
        let x = Array::from_slice(
            &[-2.0f32, 3.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            &[1, 1, 5, 1],
        );
        let stats = decode_stage_stats(&x).unwrap();
        assert_eq!(
            (stats.min, stats.max, stats.nan, stats.inf),
            (-2.0, 3.0, 1, 2)
        );
        TRACE_DECODE.with(|active| active.set(false));
        {
            let _guard = DecodeTraceGuard(TRACE_DECODE.with(|active| active.replace(true)));
            assert!(TRACE_DECODE.with(|active| active.get()));
            trace_decode_stage("test.nonfinite", &x).unwrap();
        }
        assert!(!TRACE_DECODE.with(|active| active.get()));
        // A traced finite synthetic decode has exactly the same output as the untraced call.
        let (weights, cfg) = decorrelated_fixture();
        let half = fp16_vae(&weights, &cfg);
        let z = latent().as_dtype(Dtype::Float16).unwrap();
        let decode = || {
            let decoder = half.codec.decoder().unwrap();
            let hooks = SdxlKl2dHooks::default();
            (
                crate::test_device::record_model_inference_device(),
                decoder.tail_tiled(
                    &(
                        crate::test_device::record_model_inference_device(),
                        decoder.head(&z, &hooks),
                    )
                        .1
                        .unwrap(),
                    8,
                    None,
                    &hooks,
                ),
            )
                .1
                .unwrap()
        };
        let plain = f32_values(&decode());
        let _guard = DecodeTraceGuard(TRACE_DECODE.with(|active| active.replace(true)));
        let traced = f32_values(&decode());
        assert_eq!(
            plain, traced,
            "stage observation must not change the output"
        );

        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::decode_trace_counts_nonfinite_values_and_restores_scope");
    }

    /// Real failing kernel geometry with synthetic weights: the upsample feeds a 256²×256 half
    /// activation to a 256-channel 3×3 convolution. Positive partial sums exceed f16's range
    /// before negative terms cancel them; the mathematical result (including bias) is one.
    #[ignore = "model inference; explicit model workflow only"]
    #[test]
    fn half_upsample_conv_keeps_cancelling_high_range_dot_products_finite() {
        for cpu in [true, false] {
            let _guard = cpu.then(crate::test_device::cpu_only);
            let x = Array::full::<f32>(&[1, 128, 128, 256], scalar(1954.0))
                .unwrap()
                .as_dtype(Dtype::Float16)
                .unwrap();
            let v = (0..256 * 3 * 3 * 256)
                .map(|i| if i % 256 < 128 { 0.5f32 } else { -0.5 })
                .collect::<Vec<_>>();
            let weight = Array::from_slice(&v, &[256, 3, 3, 256])
                .as_dtype(Dtype::Float16)
                .unwrap();
            let bias = Array::ones::<f32>(&[256])
                .unwrap()
                .as_dtype(Dtype::Float16)
                .unwrap();
            let up = upsample_nearest(&x, 2).unwrap();
            let up_stats = decode_stage_stats(&up).unwrap();
            assert_eq!(
                (up_stats.nan, up_stats.inf),
                (0, 0),
                "nearest-neighbor must stay finite"
            );
            // Same kernel geometry and weights at low amplitude: no nonfinite values. This
            // distinguishes high-range accumulation from an unconditional shape/indexing defect.
            let low = conv2d(
                &multiply(&up, scalar(1.0 / 1954.0).as_dtype(Dtype::Float16).unwrap()).unwrap(),
                &weight,
                Some(&bias),
                1,
                1,
            )
            .unwrap();
            let low_stats = decode_stage_stats(&low).unwrap();
            assert_eq!((low_stats.nan, low_stats.inf), (0, 0));
            let expected = conv2d(
                &up.as_dtype(Dtype::Float32).unwrap(),
                &weight.as_dtype(Dtype::Float32).unwrap(),
                Some(&bias.as_dtype(Dtype::Float32).unwrap()),
                1,
                1,
            )
            .unwrap()
            .as_dtype(Dtype::Float16)
            .unwrap();
            let got = upsample_tiled(&x, &weight, &bias, 256, None).unwrap();
            assert_eq!(got.dtype(), Dtype::Float16, "storage must remain half");
            let stats = decode_stage_stats(&got).unwrap();
            eprintln!("cpu={cpu}: high-range upsample conv {stats:?}");
            assert_eq!(
                (stats.nan, stats.inf),
                (0, 0),
                "finite cancellation cannot overflow a partial sum"
            );
            assert!(
                relative_max_delta(&expected, &got) <= 1e-3,
                "wide accumulation must match the f32 convolution"
            );
        }
    }

    /// Scaled analogue of the failing real-weight cell: 4×4+ragged core grids at half precision,
    /// after other decode sizes have populated/released allocator buffers. Tiny synthetic weights,
    /// CPU only; retains a tight decoded-float comparison, not a clipped RGB-only comparison.
    #[ignore = "model inference; explicit model-proof workflow"]
    #[test]
    fn fp16_tiled_ragged_grids_remain_finite_after_cache_reuse() {
        let _cpu = crate::test_device::cpu_only();
        let (weights, cfg) = decorrelated_fixture();
        let half = fp16_vae(&weights, &cfg);
        for edge in [16, 32, 64, 32] {
            let z = values(&[1, edge, edge, 4], 1.7, 0.2);
            let reference = f32_values(
                &(
                    crate::test_device::record_model_inference_device(),
                    half.decode_evaluated(&z),
                )
                    .1
                    .unwrap(),
            );
            for tile in [56, 48, 40, 32, 24, 16] {
                let decoded = (
                    crate::test_device::record_model_inference_device(),
                    half.decode_tiled(&z, &TilingConfig::spatial_only(tile, 0), None),
                )
                    .1
                    .unwrap();
                let got = f32_values(&decoded);
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "edge={edge} tile={tile}: non-finite"
                );
                let peak = reference.iter().fold(0f32, |m, v| m.max(v.abs()));
                let max = reference
                    .iter()
                    .zip(&got)
                    .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    max <= 1e-2 * peak,
                    "edge={edge} tile={tile}: drift {max} peak {peak}"
                );
                drop(decoded);
                mlx_rs::memory::clear_cache();
            }
        }

        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::fp16_tiled_ragged_grids_remain_finite_after_cache_reuse");
    }

    #[test]
    fn tiled_autoencoder_decode_honors_pretripped_cancel() {
        let (weights, cfg) = fixture();
        let vae = Autoencoder::from_weights(&weights, &cfg).unwrap();
        let cancel = CancelFlag::new();
        cancel.cancel();
        let malformed = Array::from_slice(&[1.0_f32], &[1]);
        for tiling in [
            TilingConfig::spatial_only(8, 0),
            TilingConfig::spatial_only(4096, 64),
        ] {
            let result = vae.decode_tiled(&malformed, &tiling, Some(&cancel));
            assert!(matches!(result, Err(Error::Canceled)));
        }
    }
}
