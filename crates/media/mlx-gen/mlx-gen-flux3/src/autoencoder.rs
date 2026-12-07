//! The FLUX 3 image autoencoder — inference/decode/encode delegate to shared
//! [`mlx_gen::codecs::AutoencoderKl2d`] (`Kl2dConfig::flux3_dynamic`, `SW-6997` / `ENG-10`),
//! paired with [`FrozenTrainingEncoder`] for BF16/F16-storage F32-opmath training latents.

use mlx_rs::ops::{add, divide, pad, sqrt, subtract};
use mlx_rs::{Array, Dtype};

use mlx_gen::array::scalar;
use mlx_gen::attention::{AttentionOp, AttnMask, AttnPolicy};
use mlx_gen::codecs::kl2d::{AutoencoderKl2d, Kl2dConfig, NoopKl2dHooks};
use mlx_gen::codecs::{LatentCodec, TilingLaw};
use mlx_gen::nn::{conv2d, group_norm, linear, silu};
use mlx_gen::tiling::TilingConfig;
use mlx_gen::weights::Weights;
use mlx_gen::{gen_core::LatentSpace, CancelFlag, Error, Result};

/// Pixels per packed token on each side (`DOWNSAMPLING_RATIO`): 8× VAE × 2×2 patchify.
pub const DOWNSAMPLING_RATIO: i32 = gen_core_flux3::DOWNSAMPLING_RATIO as i32;
/// GroupNorm groups of every norm in the autoencoder.
pub const GN_GROUPS: i32 = 32;
/// GroupNorm eps.
pub const GN_EPS: f32 = 1e-6;
/// BatchNorm eps of the packed-latent normalization (`AutoEncoder.bn_eps`).
pub const BN_EPS: f32 = 1e-4;

/// Side of the patchify square (`reshape(.., h, 2, w, 2)`); `DOWNSAMPLING_RATIO / 8`.
const PATCH: i32 = 2;
/// Spatial downsampling of the VAE alone.
const RELEASE_VAE_RATIO: i32 = 8;

fn layout_error(msg: impl Into<String>) -> Error {
    Error::Msg(format!("flux3 autoencoder: {}", msg.into()))
}

fn conv_w(w: &Weights, key: &str) -> Result<Array> {
    let t = w.require(key)?;
    if t.ndim() != 4 {
        return Err(layout_error(format!(
            "{key}: expected a rank-4 conv weight, got shape {:?}",
            t.shape()
        )));
    }
    Ok(t.transpose_axes(&[0, 2, 3, 1])?.as_dtype(Dtype::Float32)?)
}

fn f32w(w: &Weights, key: &str) -> Result<Array> {
    Ok(w.require(key)?.as_dtype(Dtype::Float32)?)
}

fn conv(w: &Weights, name: &str) -> Result<(Array, Array)> {
    Ok((
        conv_w(w, &format!("{name}.weight"))?,
        f32w(w, &format!("{name}.bias"))?,
    ))
}

fn squeeze_linear(w: &Weights, name: &str) -> Result<(Array, Array)> {
    let key = format!("{name}.weight");
    let cw = w.require(&key)?;
    let sh = cw.shape();
    if sh.len() != 4 || sh[2] != 1 || sh[3] != 1 {
        return Err(layout_error(format!(
            "{key}: expected a 1x1 conv weight [O, I, 1, 1], got shape {sh:?}"
        )));
    }
    Ok((
        cw.reshape(&[sh[0], sh[1]])?.as_dtype(Dtype::Float32)?,
        f32w(w, &format!("{name}.bias"))?,
    ))
}

fn conv_out_channels(w: &Weights, key: &str) -> Result<i32> {
    let t = w.require(key)?;
    let sh = t.shape();
    if sh.len() != 4 {
        return Err(layout_error(format!(
            "{key}: expected a rank-4 conv weight, got shape {sh:?}"
        )));
    }
    Ok(sh[0])
}

fn count_blocks(w: &Weights, prefix: &str) -> Result<i32> {
    let mut n = 0;
    while w.get(&format!("{prefix}.{n}.conv1.weight")).is_some() {
        n += 1;
    }
    if n == 0 {
        return Err(Error::MissingTensor(format!("{prefix}.0.conv1.weight")));
    }
    Ok(n)
}

fn count_levels(w: &Weights, prefix: &str) -> Result<i32> {
    let mut n = 0;
    while w
        .get(&format!("{prefix}.{n}.block.0.conv1.weight"))
        .is_some()
    {
        n += 1;
    }
    if n == 0 {
        return Err(Error::MissingTensor(format!(
            "{prefix}.0.block.0.conv1.weight"
        )));
    }
    Ok(n)
}

fn check_resnet_shortcut_contract(w: &Weights, prefix: &str) -> Result<()> {
    let conv1_w = w.require(&format!("{prefix}.conv1.weight"))?;
    let sh = conv1_w.shape();
    if sh.len() != 4 {
        return Err(layout_error(format!(
            "{prefix}.conv1.weight: expected rank-4 conv weight, got {sh:?}"
        )));
    }
    let (out_ch, in_ch) = (sh[0], sh[1]);
    let shortcut_key = format!("{prefix}.nin_shortcut.weight");
    if in_ch != out_ch {
        let _ = w.require(&shortcut_key)?;
    } else if w.get(&shortcut_key).is_some() {
        return Err(layout_error(format!(
            "{prefix}.nin_shortcut: present although in == out == {in_ch} channels"
        )));
    }
    Ok(())
}

fn validate_flux3_bfl_weights(w: &Weights) -> Result<()> {
    let levels = count_levels(w, "encoder.down")?;
    let num_res_blocks = count_blocks(w, "encoder.down.0.block")?;
    for l in 0..levels {
        let prefix = format!("encoder.down.{l}");
        let n = count_blocks(w, &format!("{prefix}.block"))?;
        if n != num_res_blocks {
            return Err(layout_error(format!(
                "{prefix}.block has {n} resnets, level 0 has {num_res_blocks}"
            )));
        }
        for j in 0..n {
            check_resnet_shortcut_contract(w, &format!("{prefix}.block.{j}"))?;
        }
        if l == levels - 1 && w.get(&format!("{prefix}.downsample.conv.weight")).is_some() {
            return Err(layout_error(format!(
                "{prefix}.downsample present on the last level"
            )));
        }
    }
    check_resnet_shortcut_contract(w, "encoder.mid.block_1")?;
    check_resnet_shortcut_contract(w, "encoder.mid.block_2")?;

    for l in 0..levels {
        let prefix = format!("decoder.up.{l}");
        let n = count_blocks(w, &format!("{prefix}.block"))?;
        if n != num_res_blocks + 1 {
            return Err(layout_error(format!(
                "{prefix}.block has {n} resnets, expected NUM_RES_BLOCKS + 1 = {}",
                num_res_blocks + 1
            )));
        }
        for j in 0..n {
            check_resnet_shortcut_contract(w, &format!("{prefix}.block.{j}"))?;
        }
        if l == 0 && w.get(&format!("{prefix}.upsample.conv.weight")).is_some() {
            return Err(layout_error(format!(
                "{prefix}.upsample present on level 0"
            )));
        }
    }
    if w.get(&format!("decoder.up.{levels}.block.0.conv1.weight"))
        .is_some()
    {
        return Err(layout_error(format!(
            "decoder has more than the encoder's {levels} levels"
        )));
    }
    check_resnet_shortcut_contract(w, "decoder.mid.block_1")?;
    check_resnet_shortcut_contract(w, "decoder.mid.block_2")?;

    let ch = conv_out_channels(w, "encoder.conv_in.weight")?;
    if ch % GN_GROUPS != 0 {
        return Err(layout_error(format!(
            "encoder.conv_in has {ch} out channels, not a multiple of GroupNorm({GN_GROUPS})"
        )));
    }
    let qc = w.require("encoder.quant_conv.weight")?.shape().to_vec();
    let two_e = qc[0];
    if two_e % 2 != 0 || qc.get(1).copied() != Some(two_e) {
        return Err(layout_error(format!(
            "encoder.quant_conv.weight must be [2E, 2E, 1, 1], got {qc:?}"
        )));
    }
    let enc_out_ch = conv_out_channels(w, "encoder.conv_out.weight")?;
    if enc_out_ch != two_e {
        return Err(layout_error(format!(
            "encoder.conv_out has {enc_out_ch} out channels, quant_conv expects {two_e}"
        )));
    }
    let embed_dim = two_e / 2;
    let pqc = w
        .require("decoder.post_quant_conv.weight")?
        .shape()
        .to_vec();
    if pqc.first().copied() != Some(embed_dim) || pqc.get(1).copied() != Some(embed_dim) {
        return Err(layout_error(format!(
            "decoder.post_quant_conv.weight must be [E, E, 1, 1] with E = {embed_dim}, got {pqc:?}"
        )));
    }
    let vae_ratio = 1i32 << (levels - 1);
    if vae_ratio * PATCH != DOWNSAMPLING_RATIO {
        return Err(layout_error(format!(
            "{levels} levels give a {vae_ratio}x VAE ({}x with the {PATCH}x{PATCH} patchify), \
             the contract is {DOWNSAMPLING_RATIO}x ({RELEASE_VAE_RATIO}x VAE)",
            vae_ratio * PATCH
        )));
    }
    Ok(())
}

/// The loaded FLUX.3 autoencoder backed by shared [`AutoencoderKl2d`] (`SW-6997`).
pub struct Flux3AutoEncoder {
    codec: AutoencoderKl2d,
}

impl Flux3AutoEncoder {
    /// Build from the `ae.safetensors` tensors (upstream key names, any float dtype; every
    /// parameter is cast to f32).
    pub fn from_weights(w: &Weights) -> Result<Self> {
        validate_flux3_bfl_weights(w)?;
        Ok(Self {
            codec: AutoencoderKl2d::from_weights(w, Kl2dConfig::flux3_dynamic())?,
        })
    }

    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    /// Channels of one packed token: `4 · EMBED_DIM` (128 in the release).
    pub fn latent_channels(&self) -> i32 {
        self.codec.config().latent_channels * PATCH * PATCH
    }

    /// `AutoEncoder.encode`: NHWC `[1, H, W, 3]` → `(tokens [h·w, 4·EMBED_DIM] f32, (h, w))`.
    pub fn encode(&self, image: &Array) -> Result<(Array, (i32, i32))> {
        self.codec.encode_tokens_nhwc(image, &NoopKl2dHooks)
    }

    /// `AutoEncoder.decode`: `tokens [h·w, 4·EMBED_DIM]` → NHWC `[1, H, W, 3]` f32, unclamped.
    pub fn decode(&self, tokens: &Array, h: i32, w: i32) -> Result<Array> {
        self.codec.decode_tokens_nhwc(tokens, h, w, &NoopKl2dHooks)
    }

    /// Bounded tiled counterpart of [`Self::decode`]: when `tiling` is `Some`, decodes through
    /// shared [`AutoencoderKl2d::decode_packed_nhwc_tiled`]; otherwise decodes whole.
    pub fn decode_with_tiling(
        &self,
        tokens: &Array,
        h: i32,
        w: i32,
        tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let Some(tiling) = tiling else {
            return self.decode(tokens, h, w);
        };
        let packed_ch = self.latent_channels();
        let sh = tokens.shape();
        if h <= 0 || w <= 0 || sh != [h * w, packed_ch] {
            return Err(layout_error(format!(
                "decode expects tokens [{}, {packed_ch}] for a {h}x{w} grid, got {sh:?}",
                h.max(0) * w.max(0)
            )));
        }
        let grid = tokens.reshape(&[1, h, w, packed_ch])?;
        self.codec
            .decode_packed_nhwc_tiled(&grid, tiling, cancel, &NoopKl2dHooks)
    }

    /// Every parameter array, for the load-time evaluation sweep.
    pub fn arrays(&self) -> Vec<&Array> {
        self.codec.arrays()
    }
}

impl LatentCodec for Flux3AutoEncoder {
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
        LatentCodec::decode(&self.codec, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::decode_tiled(&self.codec, latents, tiling, cancel)
    }

    fn encode(&self, image: &Array) -> Result<Array> {
        LatentCodec::encode(&self.codec, image)
    }

    fn encode_tiled(
        &self,
        image: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::encode_tiled(&self.codec, image, tiling, cancel)
    }
}

// ---- Training-only BF16/F16-storage encoder with strict F32 opmath ---------------------------

fn training_pair_cast(p: &mut (Array, Array), dtype: Dtype) -> Result<()> {
    p.0 = p.0.as_dtype(dtype)?;
    p.1 = p.1.as_dtype(dtype)?;
    Ok(())
}

fn training_conv(x: &Array, p: &(Array, Array), stride: i32, padding: i32) -> Result<Array> {
    Ok(conv2d(
        &x.as_dtype(Dtype::Float32)?,
        &p.0.as_dtype(Dtype::Float32)?,
        Some(&p.1.as_dtype(Dtype::Float32)?),
        stride,
        padding,
    )?
    .as_dtype(x.dtype())?)
}

fn training_linear(x: &Array, p: &(Array, Array)) -> Result<Array> {
    Ok(linear(
        &x.as_dtype(Dtype::Float32)?,
        &p.0.as_dtype(Dtype::Float32)?,
        &p.1.as_dtype(Dtype::Float32)?,
    )?
    .as_dtype(x.dtype())?)
}

fn training_silu(x: &Array) -> Result<Array> {
    Ok(silu(&x.as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())?)
}

struct TrainNorm {
    weight: Array,
    bias: Array,
}

impl TrainNorm {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight: f32w(w, &format!("{prefix}.weight"))?,
            bias: f32w(w, &format!("{prefix}.bias"))?,
        })
    }
    fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.weight);
        out.push(&self.bias);
    }
    fn cast(&mut self, dtype: Dtype) -> Result<()> {
        self.weight = self.weight.as_dtype(dtype)?;
        self.bias = self.bias.as_dtype(dtype)?;
        Ok(())
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(group_norm(
            &x.as_dtype(Dtype::Float32)?,
            &self.weight.as_dtype(Dtype::Float32)?,
            &self.bias.as_dtype(Dtype::Float32)?,
            GN_GROUPS,
            GN_EPS,
        )?
        .as_dtype(x.dtype())?)
    }
}

struct TrainResnet {
    norm1: TrainNorm,
    conv1: (Array, Array),
    norm2: TrainNorm,
    conv2: (Array, Array),
    nin_shortcut: Option<(Array, Array)>,
}

impl TrainResnet {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        check_resnet_shortcut_contract(w, prefix)?;
        let conv1 = conv(w, &format!("{prefix}.conv1"))?;
        let (out_ch, in_ch) = (conv1.0.shape()[0], conv1.0.shape()[3]);
        let nin_shortcut = if in_ch != out_ch {
            Some(squeeze_linear(w, &format!("{prefix}.nin_shortcut"))?)
        } else {
            None
        };
        Ok(Self {
            norm1: TrainNorm::from_weights(w, &format!("{prefix}.norm1"))?,
            conv1,
            norm2: TrainNorm::from_weights(w, &format!("{prefix}.norm2"))?,
            conv2: conv(w, &format!("{prefix}.conv2"))?,
            nin_shortcut,
        })
    }
    fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        self.norm1.arrays(out);
        out.extend([&self.conv1.0, &self.conv1.1]);
        self.norm2.arrays(out);
        out.extend([&self.conv2.0, &self.conv2.1]);
        if let Some((lw, lb)) = &self.nin_shortcut {
            out.extend([lw, lb]);
        }
    }
    fn cast(&mut self, dtype: Dtype) -> Result<()> {
        self.norm1.cast(dtype)?;
        self.norm2.cast(dtype)?;
        training_pair_cast(&mut self.conv1, dtype)?;
        training_pair_cast(&mut self.conv2, dtype)?;
        if let Some(p) = &mut self.nin_shortcut {
            training_pair_cast(p, dtype)?;
        }
        Ok(())
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let h = training_conv(&training_silu(&self.norm1.forward(x)?)?, &self.conv1, 1, 1)?;
        let h = training_conv(&training_silu(&self.norm2.forward(&h)?)?, &self.conv2, 1, 1)?;
        let residual = match &self.nin_shortcut {
            Some(p) => training_linear(x, p)?,
            None => x.clone(),
        };
        Ok(add(&residual, &h)?)
    }
}

struct TrainAttn {
    norm: TrainNorm,
    q: (Array, Array),
    k: (Array, Array),
    v: (Array, Array),
    proj_out: (Array, Array),
}

impl TrainAttn {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            norm: TrainNorm::from_weights(w, &format!("{prefix}.norm"))?,
            q: squeeze_linear(w, &format!("{prefix}.q"))?,
            k: squeeze_linear(w, &format!("{prefix}.k"))?,
            v: squeeze_linear(w, &format!("{prefix}.v"))?,
            proj_out: squeeze_linear(w, &format!("{prefix}.proj_out"))?,
        })
    }
    fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        self.norm.arrays(out);
        for (lw, lb) in [&self.q, &self.k, &self.v, &self.proj_out] {
            out.extend([lw, lb]);
        }
    }
    fn cast(&mut self, dtype: Dtype) -> Result<()> {
        self.norm.cast(dtype)?;
        for p in [&mut self.q, &mut self.k, &mut self.v, &mut self.proj_out] {
            training_pair_cast(p, dtype)?;
        }
        Ok(())
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let sh = x.shape();
        let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
        let y = self.norm.forward(x)?;
        let seq = |p: &(Array, Array)| -> Result<Array> {
            Ok(training_linear(&y, p)?
                .as_dtype(Dtype::Float32)?
                .reshape(&[b, 1, h * w, c])?)
        };
        let (q, k, v) = (seq(&self.q)?, seq(&self.k)?, seq(&self.v)?);
        let o = AttentionOp::attend_bhsd(
            &q,
            &k,
            &v,
            1.0 / (c as f32).sqrt(),
            AttnMask::None,
            AttnPolicy::dense(),
        )?
        .reshape(&[b, h, w, c])?
        .as_dtype(x.dtype())?;
        Ok(add(x, &training_linear(&o, &self.proj_out)?)?)
    }
}

struct TrainDownLevel {
    blocks: Vec<TrainResnet>,
    downsample: Option<(Array, Array)>,
}

struct TrainEncoder {
    conv_in: (Array, Array),
    down: Vec<TrainDownLevel>,
    mid_block_1: TrainResnet,
    mid_attn_1: TrainAttn,
    mid_block_2: TrainResnet,
    norm_out: TrainNorm,
    conv_out: (Array, Array),
    quant_conv: (Array, Array),
}

impl TrainEncoder {
    fn from_weights(w: &Weights) -> Result<(Self, i32)> {
        let levels = count_levels(w, "encoder.down")?;
        let num_res_blocks = count_blocks(w, "encoder.down.0.block")?;
        let mut down = Vec::with_capacity(levels as usize);
        for l in 0..levels {
            let prefix = format!("encoder.down.{l}");
            let n = count_blocks(w, &format!("{prefix}.block"))?;
            if n != num_res_blocks {
                return Err(layout_error(format!(
                    "{prefix}.block has {n} resnets, level 0 has {num_res_blocks}"
                )));
            }
            let blocks = (0..n)
                .map(|j| TrainResnet::from_weights(w, &format!("{prefix}.block.{j}")))
                .collect::<Result<Vec<_>>>()?;
            let downsample = if l != levels - 1 {
                Some(conv(w, &format!("{prefix}.downsample.conv"))?)
            } else {
                None
            };
            down.push(TrainDownLevel { blocks, downsample });
        }
        Ok((
            Self {
                conv_in: conv(w, "encoder.conv_in")?,
                down,
                mid_block_1: TrainResnet::from_weights(w, "encoder.mid.block_1")?,
                mid_attn_1: TrainAttn::from_weights(w, "encoder.mid.attn_1")?,
                mid_block_2: TrainResnet::from_weights(w, "encoder.mid.block_2")?,
                norm_out: TrainNorm::from_weights(w, "encoder.norm_out")?,
                conv_out: conv(w, "encoder.conv_out")?,
                quant_conv: squeeze_linear(w, "encoder.quant_conv")?,
            },
            levels,
        ))
    }

    fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend([&self.conv_in.0, &self.conv_in.1]);
        for level in &self.down {
            for b in &level.blocks {
                b.arrays(out);
            }
            if let Some(d) = &level.downsample {
                out.extend([&d.0, &d.1]);
            }
        }
        self.mid_block_1.arrays(out);
        self.mid_attn_1.arrays(out);
        self.mid_block_2.arrays(out);
        self.norm_out.arrays(out);
        out.extend([
            &self.conv_out.0,
            &self.conv_out.1,
            &self.quant_conv.0,
            &self.quant_conv.1,
        ]);
    }

    fn cast(&mut self, dtype: Dtype) -> Result<()> {
        for p in [&mut self.conv_in, &mut self.conv_out, &mut self.quant_conv] {
            training_pair_cast(p, dtype)?;
        }
        for level in &mut self.down {
            for b in &mut level.blocks {
                b.cast(dtype)?;
            }
            if let Some(p) = &mut level.downsample {
                training_pair_cast(p, dtype)?;
            }
        }
        self.mid_block_1.cast(dtype)?;
        self.mid_attn_1.cast(dtype)?;
        self.mid_block_2.cast(dtype)?;
        self.norm_out.cast(dtype)
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut h = training_conv(x, &self.conv_in, 1, 1)?;
        for level in &self.down {
            for block in &level.blocks {
                h = block.forward(&h)?;
            }
            if let Some(p) = &level.downsample {
                h = pad(&h, &[(0, 0), (0, 1), (0, 1), (0, 0)][..], None, None)?;
                h = training_conv(&h, p, 2, 0)?;
            }
        }
        h = self.mid_block_1.forward(&h)?;
        h = self.mid_attn_1.forward(&h)?;
        h = self.mid_block_2.forward(&h)?;
        h = training_conv(
            &training_silu(&self.norm_out.forward(&h)?)?,
            &self.conv_out,
            1,
            1,
        )?;
        training_linear(&h, &self.quant_conv)
    }
}

/// Frozen encoder-only training view. Retains selected weights and runs F32 opmath.
pub struct FrozenTrainingEncoder {
    encoder: TrainEncoder,
    bn_mean: Array,
    bn_std: Array,
    embed_dim: i32,
    compute: Dtype,
}

impl FrozenTrainingEncoder {
    pub fn from_weights(w: &Weights, compute: Dtype) -> Result<Self> {
        if !matches!(compute, Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16) {
            return Err(layout_error("training compute must be F32, BF16 or F16"));
        }
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let bn_mean = f32w(w, "bn.running_mean")?;
            let bn_std = sqrt(&add(&f32w(w, "bn.running_var")?, scalar(BN_EPS))?)?;
            mlx_gen::exec_policy::materialize(&bn_mean)?;
            mlx_gen::exec_policy::materialize(&bn_std)?;
            let (mut encoder, levels) = TrainEncoder::from_weights(w)?;
            let two_e = encoder.quant_conv.0.shape()[0];
            if levels != 4
                || two_e <= 0
                || two_e % 2 != 0
                || encoder.quant_conv.0.shape()[1] != two_e
                || encoder.conv_out.0.shape()[0] != two_e
            {
                return Err(layout_error(
                    "training encoder requires source 16x geometry and matching 2E moments",
                ));
            }
            let embed_dim = two_e / 2;
            let c = embed_dim * PATCH * PATCH;
            if bn_mean.shape() != [c] || bn_std.shape() != [c] {
                return Err(layout_error(
                    "training original BN statistics must have 4E channels",
                ));
            }
            encoder.cast(compute)?;
            let mut arrays = Vec::new();
            encoder.arrays(&mut arrays);
            for array in arrays {
                mlx_gen::exec_policy::materialize(array)?;
            }
            Ok(Self {
                encoder,
                bn_mean,
                bn_std,
                embed_dim,
                compute,
            })
        })
    }

    pub fn compute_dtype(&self) -> Dtype {
        self.compute
    }
    pub fn latent_channels(&self) -> i32 {
        self.embed_dim * PATCH * PATCH
    }

    pub fn arrays(&self) -> Vec<&Array> {
        let mut out = Vec::new();
        self.encoder.arrays(&mut out);
        out.push(&self.bn_mean);
        out.push(&self.bn_std);
        out
    }

    pub fn encode(&self, image: &Array) -> Result<(Array, (i32, i32))> {
        let sh = image.shape();
        if image.dtype() != Dtype::Float32
            || sh.len() != 4
            || sh[0] != 1
            || sh[3] != 3
            || sh[1] <= 0
            || sh[2] <= 0
            || sh[1] % DOWNSAMPLING_RATIO != 0
            || sh[2] % DOWNSAMPLING_RATIO != 0
        {
            return Err(layout_error(
                "training input must be F32 [1,H,W,3], positive sides multiple16",
            ));
        }
        let (h, w) = (sh[1] / DOWNSAMPLING_RATIO, sh[2] / DOWNSAMPLING_RATIO);
        let image = mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || -> Result<Array> {
            let selected = image.as_dtype(self.compute)?;
            mlx_gen::exec_policy::materialize(&selected)?;
            Ok(selected)
        })?;
        let moments = self.encoder.forward(&image)?;
        let e = self.embed_dim;
        if moments.shape() != [1, h * PATCH, w * PATCH, 2 * e] {
            return Err(layout_error(
                "training encoder produced unexpected moments geometry",
            ));
        }
        let idx = Array::from_slice(&(0..e).collect::<Vec<i32>>(), &[e]);
        let mean = moments.take_axis(&idx, 3)?.as_dtype(Dtype::Float32)?;
        let packed = mean
            .reshape(&[1, h, PATCH, w, PATCH, e])?
            .transpose_axes(&[0, 1, 3, 5, 2, 4])?
            .reshape(&[1, h, w, self.latent_channels()])?;
        let normalized = divide(&subtract(&packed, &self.bn_mean)?, &self.bn_std)?;
        Ok((
            normalized.reshape(&[h * w, self.latent_channels()])?,
            (h, w),
        ))
    }
}
