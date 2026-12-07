//! The FLUX 3 image autoencoder — inference/decode/encode delegate to shared
//! [`candle_gen::codecs::AutoencoderKl2d`] (`Kl2dConfig::flux3_dynamic`, `SW-6997` / `ENG-10`)
//! behind [`LatentCodec`], paired with [`FrozenTrainingEncoder`] for BF16/F16-storage F32-opmath
//! training latents using [`candle_gen::codecs::bounded`] launch bounds.

use std::path::Path;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::ops::softmax_last_dim;
use candle_gen::candle_nn::{Conv2dConfig, VarBuilder};
use candle_gen::codecs::bounded::{
    self, training_cast_before_upload, BoundedConv2d as Conv2d, BoundedGroupNorm as GroupNorm,
};
use candle_gen::codecs::kl2d::{AutoencoderKl2d, Kl2dConfig, NoopKl2dHooks};
use candle_gen::codecs::{LatentCodec, TilingLaw};
use candle_gen::gen_core::tiling::TilingConfig;
use candle_gen::gen_core::{CancelFlag, LatentSpace};
use candle_gen::{CandleError as Error, Result};

/// Pixels per packed token on each side (`DOWNSAMPLING_RATIO`): 8× VAE × 2×2 patchify.
pub const DOWNSAMPLING_RATIO: usize = gen_core_flux3::DOWNSAMPLING_RATIO as usize;
/// GroupNorm groups of every norm in the autoencoder.
pub const GN_GROUPS: usize = 32;
/// GroupNorm eps.
pub const GN_EPS: f64 = 1e-6;
/// BatchNorm eps of the packed-latent normalization (`AutoEncoder.bn_eps`).
pub const BN_EPS: f64 = 1e-4;

/// Side of the patchify square (`reshape(.., h, 2, w, 2)`); `DOWNSAMPLING_RATIO / 8`.
const PATCH: usize = 2;
/// Spatial downsampling of the VAE alone (three stride-2 `Downsample`s in the release geometry).
const RELEASE_VAE_RATIO: usize = 8;

fn layout_error(msg: impl Into<String>) -> Error {
    Error::Msg(format!("flux3 autoencoder: {}", msg.into()))
}

/// The loaded FLUX.3 autoencoder backed by shared [`AutoencoderKl2d`] (`SW-6997`).
pub struct Flux3AutoEncoder {
    codec: AutoencoderKl2d,
}

impl Flux3AutoEncoder {
    /// Build from the `ae.safetensors` at `path` (upstream key names, any float dtype; every
    /// parameter is cast to f32) onto `device`. Every width is read from the tensors; a missing
    /// key is an error naming it (`missing tensor: <key>`), a shape the layout cannot explain a
    /// named error.
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        if !path.is_file() {
            return Err(Error::Msg(format!(
                "flux3: the autoencoder file {} does not exist",
                path.display()
            )));
        }
        let plan = crate::weight_plan::autoencoder_load_plan();
        let source = candle_gen::gen_core::WeightsSource::File(path.to_path_buf());
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
        let (ae, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            "autoencoder",
            &source,
            None,
            None,
            &cancel,
            &mut hooks,
            |_compiled| candle_gen::mmap_var_builder(&[path.to_path_buf()], DType::F32, device),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| {
                Self::from_var_builder(&vb, device)
                    .map_err(|e| candle_gen::CandleError::Msg(e.to_string()))
            },
            |_compiled, ae| Ok(ae),
            |ae, receipt| Ok((ae, receipt)),
        )
        .map_err(|e| Error::Msg(format!("flux3: loading {}: {e}", path.display())))?;
        Ok(ae)
    }

    /// [`Self::load`] over an already-mapped checkpoint.
    pub fn from_var_builder(vb: &VarBuilder<'static>, _device: &Device) -> Result<Self> {
        let codec = AutoencoderKl2d::from_var_builder(vb, Kl2dConfig::flux3_dynamic())?;
        let vae_ratio = codec.vae_spatial_scale();
        if vae_ratio * PATCH != DOWNSAMPLING_RATIO {
            let levels = codec.config().block_out_channels.len();
            return Err(layout_error(format!(
                "{levels} levels give a {vae_ratio}x VAE ({}x with the {PATCH}x{PATCH} patchify), \
                 the contract is {DOWNSAMPLING_RATIO}x ({RELEASE_VAE_RATIO}x VAE)",
                vae_ratio * PATCH
            )));
        }
        Ok(Self { codec })
    }

    /// Borrow the underlying shared [`AutoencoderKl2d`] codec.
    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    /// Channels of one packed token: `4 · EMBED_DIM` (128 in the release).
    pub fn latent_channels(&self) -> usize {
        self.codec.packed_latent_channels()
    }

    pub fn device(&self) -> &Device {
        self.codec.device()
    }

    /// `AutoEncoder.encode`: `image` `[1, 3, H, W]` f32 in `[−1, 1]` → `(tokens [h·w, 4·EMBED_DIM]
    /// f32, (h, w))` in row-major order.
    pub fn encode(&self, image: &Tensor) -> Result<(Tensor, (usize, usize))> {
        self.codec.encode_tokens_f32(image, &NoopKl2dHooks)
    }

    /// `AutoEncoder.decode`: `tokens` `[h·w, 4·EMBED_DIM]` in row-major order → `[1, 3, H, W]` f32,
    /// **unclamped**.
    pub fn decode(&self, tokens: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        self.codec.decode_tokens_f32(tokens, h, w, &NoopKl2dHooks)
    }

    /// Bounded tiled counterpart of [`Self::decode`]: when `tiling` is `Some`, routes through
    /// shared [`AutoencoderKl2d`]'s [`LatentCodec::decode_tiled`] over the `[1, 4·EMBED_DIM, h, w]`
    /// packed latent grid; otherwise decodes whole.
    pub fn decode_with_tiling(
        &self,
        tokens: &Tensor,
        h: usize,
        w: usize,
        tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        let Some(tiling) = tiling else {
            return self.decode(tokens, h, w);
        };
        let c = self.latent_channels();
        let dims = tokens.dims().to_vec();
        if h == 0 || w == 0 || dims != [h * w, c] {
            return Err(Error::Msg(format!(
                "flux3 autoencoder: decode expects tokens [{}, {c}] for a {h}x{w} grid, got {dims:?}",
                h * w
            )));
        }
        let grid = tokens
            .to_dtype(DType::F32)?
            .to_device(self.device())?
            .reshape((h, w, c))?
            .permute((2, 0, 1))?
            .contiguous()?
            .unsqueeze(0)?;
        LatentCodec::decode_tiled(&self.codec, &grid, tiling, cancel)
    }
}

impl LatentCodec for Flux3AutoEncoder {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn normalization(&self) -> Option<&candle_gen::codecs::LatentNormalization> {
        self.codec.normalization()
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    fn supports_encode(&self) -> bool {
        self.codec.supports_encode()
    }

    fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        LatentCodec::decode(&self.codec, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        LatentCodec::decode_tiled(&self.codec, latents, tiling, cancel)
    }

    fn encode(&self, image: &Tensor) -> Result<Tensor> {
        LatentCodec::encode(&self.codec, image)
    }

    fn encode_tiled(
        &self,
        image: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Tensor> {
        LatentCodec::encode_tiled(&self.codec, image, tiling, cancel)
    }
}

// ---- Training-only BF16/F16-storage encoder with strict F32 opmath ---------------------------

struct Loader<'a> {
    vb: &'a VarBuilder<'static>,
    training: Option<(DType, Device)>,
}

impl Loader<'_> {
    fn has(&self, key: &str) -> bool {
        self.vb.contains_tensor(key)
    }

    fn take(&self, key: &str) -> Result<Tensor> {
        if !self.vb.contains_tensor(key) {
            return Err(Error::Msg(format!("missing tensor: {key}")));
        }
        if let Some((compute, device)) = &self.training {
            return training_cast_before_upload(
                &self.vb.get_unchecked(key)?,
                *compute,
                |rounded| Ok(rounded.to_device(device)?),
            );
        }
        Ok(self.vb.get_unchecked(key)?.to_dtype(DType::F32)?)
    }

    fn conv(&self, name: &str, padding: usize, stride: usize) -> Result<Conv2d> {
        let weight = self.take(&format!("{name}.weight"))?;
        let dims = weight.dims().to_vec();
        if dims.len() != 4 || dims[2] != 3 || dims[3] != 3 {
            return Err(layout_error(format!(
                "{name}.weight: expected a 3x3 conv weight [O, I, 3, 3], got shape {dims:?}"
            )));
        }
        let bias = self.take(&format!("{name}.bias"))?;
        Ok(Conv2d::new(
            weight,
            Some(bias),
            Conv2dConfig {
                padding,
                stride,
                ..Default::default()
            },
        ))
    }

    fn conv1x1(&self, name: &str) -> Result<Conv2d> {
        let weight = self.take(&format!("{name}.weight"))?;
        let dims = weight.dims().to_vec();
        if dims.len() != 4 || dims[2] != 1 || dims[3] != 1 {
            return Err(layout_error(format!(
                "{name}.weight: expected a 1x1 conv weight [O, I, 1, 1], got shape {dims:?}"
            )));
        }
        let bias = self.take(&format!("{name}.bias"))?;
        Ok(Conv2d::new(weight, Some(bias), Conv2dConfig::default()))
    }

    fn norm(&self, prefix: &str) -> Result<GroupNorm> {
        let weight = self.take(&format!("{prefix}.weight"))?;
        let bias = self.take(&format!("{prefix}.bias"))?;
        let channels = weight.dim(0)?;
        if !channels.is_multiple_of(GN_GROUPS) {
            return Err(layout_error(format!(
                "{prefix} normalizes {channels} channels, not a multiple of GroupNorm({GN_GROUPS})"
            )));
        }
        GroupNorm::new(weight, bias, channels, GN_GROUPS, GN_EPS)
    }
}

fn training_swish(x: &Tensor) -> Result<Tensor> {
    let out = bounded::silu(&bounded::training_cast(x, DType::F32)?)?;
    bounded::training_cast(&out, x.dtype())
}

fn count_blocks(l: &Loader<'_>, prefix: &str) -> Result<usize> {
    let mut n = 0;
    while l.has(&format!("{prefix}.{n}.conv1.weight")) {
        n += 1;
    }
    if n == 0 {
        return Err(Error::Msg(format!(
            "missing tensor: {prefix}.0.conv1.weight"
        )));
    }
    Ok(n)
}

fn count_levels(l: &Loader<'_>, prefix: &str) -> Result<usize> {
    let mut n = 0;
    while l.has(&format!("{prefix}.{n}.block.0.conv1.weight")) {
        n += 1;
    }
    if n == 0 {
        return Err(Error::Msg(format!(
            "missing tensor: {prefix}.0.block.0.conv1.weight"
        )));
    }
    Ok(n)
}

struct TrainResnetBlock {
    norm1: GroupNorm,
    conv1: Conv2d,
    norm2: GroupNorm,
    conv2: Conv2d,
    nin_shortcut: Option<Conv2d>,
}

impl TrainResnetBlock {
    fn load(l: &Loader<'_>, prefix: &str) -> Result<Self> {
        let conv1 = l.conv(&format!("{prefix}.conv1"), 1, 1)?;
        let (out_ch, in_ch, _, _) = conv1.weight().dims4()?;
        let shortcut_key = format!("{prefix}.nin_shortcut");
        let nin_shortcut = if in_ch != out_ch {
            Some(l.conv1x1(&shortcut_key)?)
        } else {
            if l.has(&format!("{shortcut_key}.weight")) {
                return Err(layout_error(format!(
                    "{shortcut_key}: present although in == out == {in_ch} channels"
                )));
            }
            None
        };
        Ok(Self {
            norm1: l.norm(&format!("{prefix}.norm1"))?,
            conv1,
            norm2: l.norm(&format!("{prefix}.norm2"))?,
            conv2: l.conv(&format!("{prefix}.conv2"), 1, 1)?,
            nin_shortcut,
        })
    }

    fn training_forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = training_swish(&self.norm1.training_forward_f32_opmath(x)?)?;
        let h = bounded::training_conv_f32_opmath(&h, &self.conv1, false)?;
        let h = training_swish(&self.norm2.training_forward_f32_opmath(&h)?)?;
        let h = bounded::training_conv_f32_opmath(&h, &self.conv2, false)?;
        let res = match &self.nin_shortcut {
            Some(conv) => bounded::training_conv_f32_opmath(x, conv, false)?,
            None => x.clone(),
        };
        bounded::add(&res, &h)
    }
}

struct TrainAttnBlock {
    norm: GroupNorm,
    q: Conv2d,
    k: Conv2d,
    v: Conv2d,
    proj_out: Conv2d,
}

impl TrainAttnBlock {
    fn load(l: &Loader<'_>, prefix: &str) -> Result<Self> {
        Ok(Self {
            norm: l.norm(&format!("{prefix}.norm"))?,
            q: l.conv1x1(&format!("{prefix}.q"))?,
            k: l.conv1x1(&format!("{prefix}.k"))?,
            v: l.conv1x1(&format!("{prefix}.v"))?,
            proj_out: l.conv1x1(&format!("{prefix}.proj_out"))?,
        })
    }

    fn training_forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let y = self.norm.training_forward_f32_opmath(x)?;
        let seq = |conv: &Conv2d| -> Result<Tensor> {
            Ok(bounded::training_conv_f32_opmath(&y, conv, false)?
                .to_dtype(DType::F32)?
                .reshape((b, c, h * w))?
                .transpose(1, 2)?
                .unsqueeze(1)?
                .contiguous()?)
        };
        let (q, k, v) = (seq(&self.q)?, seq(&self.k)?, seq(&self.v)?);
        let out = candle_gen::sdpa_budgeted_bhsd(
            &q,
            &k,
            &v,
            1.0 / (c as f64).sqrt(),
            None,
            softmax_last_dim,
            candle_gen::ATTN_SCORES_BUDGET,
        )?;
        let out = out
            .squeeze(1)?
            .transpose(1, 2)?
            .reshape((b, c, h, w))?
            .contiguous()?;
        let out = bounded::training_cast(&out, x.dtype())?;
        bounded::add(
            x,
            &bounded::training_conv_f32_opmath(&out, &self.proj_out, false)?,
        )
    }
}

struct TrainMid {
    block_1: TrainResnetBlock,
    attn_1: TrainAttnBlock,
    block_2: TrainResnetBlock,
}

impl TrainMid {
    fn load(l: &Loader<'_>, prefix: &str) -> Result<Self> {
        Ok(Self {
            block_1: TrainResnetBlock::load(l, &format!("{prefix}.block_1"))?,
            attn_1: TrainAttnBlock::load(l, &format!("{prefix}.attn_1"))?,
            block_2: TrainResnetBlock::load(l, &format!("{prefix}.block_2"))?,
        })
    }
}

struct TrainDownLevel {
    blocks: Vec<TrainResnetBlock>,
    downsample: Option<Conv2d>,
}

struct TrainEncoder {
    conv_in: Conv2d,
    down: Vec<TrainDownLevel>,
    mid: TrainMid,
    norm_out: GroupNorm,
    conv_out: Conv2d,
    quant_conv: Conv2d,
}

impl TrainEncoder {
    fn load(l: &Loader<'_>) -> Result<(Self, usize)> {
        let levels = count_levels(l, "encoder.down")?;
        let num_res_blocks = count_blocks(l, "encoder.down.0.block")?;
        let mut down = Vec::with_capacity(levels);
        for level in 0..levels {
            let prefix = format!("encoder.down.{level}");
            let n = count_blocks(l, &format!("{prefix}.block"))?;
            if n != num_res_blocks {
                return Err(layout_error(format!(
                    "{prefix}.block has {n} resnets, level 0 has {num_res_blocks}"
                )));
            }
            let blocks = (0..n)
                .map(|j| TrainResnetBlock::load(l, &format!("{prefix}.block.{j}")))
                .collect::<Result<Vec<_>>>()?;
            let downsample = if level != levels - 1 {
                Some(l.conv(&format!("{prefix}.downsample.conv"), 0, 2)?)
            } else {
                if l.has(&format!("{prefix}.downsample.conv.weight")) {
                    return Err(layout_error(format!(
                        "{prefix}.downsample present on the last level"
                    )));
                }
                None
            };
            down.push(TrainDownLevel { blocks, downsample });
        }
        let encoder = Self {
            conv_in: l.conv("encoder.conv_in", 1, 1)?,
            down,
            mid: TrainMid::load(l, "encoder.mid")?,
            norm_out: l.norm("encoder.norm_out")?,
            conv_out: l.conv("encoder.conv_out", 1, 1)?,
            quant_conv: l.conv1x1("encoder.quant_conv")?,
        };
        Ok((encoder, levels))
    }

    fn training_forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = bounded::training_conv_f32_opmath(x, &self.conv_in, false)?;
        for level in &self.down {
            for block in &level.blocks {
                h = block.training_forward(&h)?;
            }
            if let Some(conv) = &level.downsample {
                h = bounded::training_conv_f32_opmath(&h, conv, true)?;
            }
        }
        h = self.mid.block_1.training_forward(&h)?;
        h = self.mid.attn_1.training_forward(&h)?;
        h = self.mid.block_2.training_forward(&h)?;
        let h = training_swish(&self.norm_out.training_forward_f32_opmath(&h)?)?;
        let h = bounded::training_conv_f32_opmath(&h, &self.conv_out, false)?;
        bounded::training_conv_f32_opmath(&h, &self.quant_conv, false)
    }
}

/// Encoder-only frozen training AE; selected-dtype retained parameters and
/// operation writes, with original F32 BN statistics. Convolution, GroupNorm
/// and SDPA use explicit F32 opmath. CPU half convolution is EMULATION, not a
/// native BF16/CUDA-kernel claim. No decoder is loaded or uploaded.
pub struct FrozenTrainingEncoder {
    encoder: TrainEncoder,
    bn_mean: Tensor,
    bn_std: Tensor,
    embed_dim: usize,
    compute: DType,
    device: Device,
}

impl FrozenTrainingEncoder {
    pub fn load(path: &Path, compute: DType, device: &Device) -> Result<Self> {
        let vb = candle_gen::mmap_var_builder(&[path.to_path_buf()], DType::F32, &Device::Cpu)?;
        Self::from_var_builder(&vb, compute, device)
    }

    /// A CPU builder is mandatory: selected parameters round BEFORE upload,
    /// without a retained full-F32 device map beside the selected representation.
    pub fn from_var_builder(
        vb: &VarBuilder<'static>,
        compute: DType,
        device: &Device,
    ) -> Result<Self> {
        if !matches!(compute, DType::F32 | DType::BF16 | DType::F16) {
            return Err(layout_error("training compute must be F32, BF16 or F16"));
        }
        if !vb.device().is_cpu() {
            return Err(layout_error(
                "training weights must be CPU-backed before upload",
            ));
        }
        let original = Loader { vb, training: None };
        let mean = original.take("bn.running_mean")?;
        let var = original.take("bn.running_var")?;
        let std = (var + BN_EPS)?.sqrt()?;
        let l = Loader {
            vb,
            training: Some((compute, device.clone())),
        };
        let (encoder, levels) = TrainEncoder::load(&l)?;
        let (two_e, qin, _, _) = encoder.quant_conv.weight().dims4()?;
        if two_e == 0
            || !two_e.is_multiple_of(2)
            || qin != two_e
            || encoder.conv_out.weight().dim(0)? != two_e
        {
            return Err(layout_error(
                "training encoder requires matching [2E,2E,1,1] quant_conv",
            ));
        }
        if levels != 4 {
            return Err(layout_error(
                "training encoder requires source four-level packed geometry",
            ));
        }
        let embed_dim = two_e / 2;
        let channels = embed_dim * PATCH * PATCH;
        if mean.dims() != [channels] || std.dims() != [channels] {
            return Err(layout_error(
                "training original BN statistics must have 4E channels",
            ));
        }
        Ok(Self {
            encoder,
            bn_mean: mean.reshape((1, channels, 1, 1))?.to_device(device)?,
            bn_std: std.reshape((1, channels, 1, 1))?.to_device(device)?,
            embed_dim,
            compute,
            device: device.clone(),
        })
    }

    pub fn compute_dtype(&self) -> DType {
        self.compute
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn latent_channels(&self) -> usize {
        self.embed_dim * PATCH * PATCH
    }

    /// HOST F32 NCHW input -> deterministic mean -> packed -> original-F32-BN
    /// normalized F32 row-major tokens. Never patchify or normalize again.
    pub fn encode(&self, image: &Tensor) -> Result<(Tensor, (usize, usize))> {
        let dims = image.dims();
        if !image.device().is_cpu() || image.dtype() != DType::F32 {
            return Err(layout_error(
                "training input must be host CPU F32 before upload",
            ));
        }
        if dims.len() != 4
            || dims[0] != 1
            || dims[1] != 3
            || dims[2] == 0
            || dims[3] == 0
            || !dims[2].is_multiple_of(DOWNSAMPLING_RATIO)
            || !dims[3].is_multiple_of(DOWNSAMPLING_RATIO)
        {
            return Err(layout_error(
                "training encode requires [1,3,H,W], positive sides multiple16",
            ));
        }
        let (h, w) = (dims[2] / DOWNSAMPLING_RATIO, dims[3] / DOWNSAMPLING_RATIO);
        let e = self.embed_dim;
        let c = self.latent_channels();
        let image = training_cast_before_upload(image, self.compute, |rounded| {
            Ok(rounded.to_device(&self.device)?)
        })?;
        let moments = __model_proof_output!(self.encoder.training_forward(&image))?;
        if moments.dims() != [1, 2 * e, h * PATCH, w * PATCH] {
            return Err(layout_error(
                "training encoder moments differ from expected geometry",
            ));
        }
        let mean = moments.narrow(1, 0, e)?.to_dtype(DType::F32)?;
        let packed = mean
            .reshape((1, e, h, PATCH, w, PATCH))?
            .permute((0, 1, 3, 5, 2, 4))?
            .contiguous()?
            .reshape((1, c, h, w))?;
        let normalized = packed
            .broadcast_sub(&self.bn_mean)?
            .broadcast_div(&self.bn_std)?;
        let tokens = normalized
            .squeeze(0)?
            .permute((1, 2, 0))?
            .contiguous()?
            .reshape((h * w, c))?;
        Ok((tokens, (h, w)))
    }
}

#[cfg(test)]
mod training_precision_tests {
    use super::*;

    #[test]
    fn training_silu_has_one_half_write_not_bfl_split_rounding() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../mlx-gen/mlx-gen-flux3/tests/fixtures/flux3_ae_training_precision.safetensors",
        );
        let g = candle_gen::candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
        let values = |x: &Tensor| {
            x.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let got = training_swish(&g["silu_input"]).unwrap();
        assert_eq!(got.dtype(), DType::BF16);
        assert_eq!(values(&got), values(&g["silu_fused"]));
        assert_ne!(values(&got), values(&g["silu_wrong_split"]));
    }

    #[test]
    fn selected_cast_is_observed_before_upload_callback() {
        let host = Tensor::from_vec(vec![1.001f32, -0.3333], 2, &Device::Cpu).unwrap();
        for compute in [DType::F32, DType::BF16, DType::F16] {
            let expected = host
                .to_dtype(compute)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let mut called = false;
            let out = training_cast_before_upload(&host, compute, |at_upload| {
                called = true;
                assert!(at_upload.device().is_cpu());
                assert_eq!(at_upload.dtype(), compute);
                assert_eq!(at_upload.to_dtype(DType::F32)?.to_vec1::<f32>()?, expected);
                Ok(at_upload.clone())
            })
            .unwrap();
            assert!(called);
            assert_eq!(out.dtype(), compute);
        }
    }

    #[test]
    fn retained_encoder_weights_and_original_bn_are_distinct_precisions() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures/tiny-snapshot/ae.safetensors");
        let mut tensors = candle_gen::candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
        // Construct from an inventory that has NO decoder at all.
        tensors.retain(|name, _| name.starts_with("encoder.") || name.starts_with("bn."));
        let mean = tensors["bn.running_mean"]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
        let ae = FrozenTrainingEncoder::from_var_builder(&vb, DType::BF16, &Device::Cpu).unwrap();
        assert_eq!(ae.encoder.conv_in.weight().dtype(), DType::BF16);
        assert_eq!(ae.encoder.quant_conv.weight().dtype(), DType::BF16);
        assert_eq!(ae.encoder.mid.attn_1.q.weight().dtype(), DType::BF16);
        for level in &ae.encoder.down {
            for block in &level.blocks {
                assert_eq!(block.conv1.weight().dtype(), DType::BF16);
                assert_eq!(block.conv2.weight().dtype(), DType::BF16);
                if let Some(sc) = &block.nin_shortcut {
                    assert_eq!(sc.weight().dtype(), DType::BF16);
                }
            }
            if let Some(conv) = &level.downsample {
                assert_eq!(conv.weight().dtype(), DType::BF16);
            }
        }
        assert_eq!(ae.bn_mean.dtype(), DType::F32);
        assert_eq!(ae.bn_std.dtype(), DType::F32);
        assert_eq!(
            ae.bn_mean.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            mean
        );
        let rounded = ae
            .bn_mean
            .to_dtype(DType::BF16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        assert_ne!(
            rounded.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            mean
        );
    }
}
