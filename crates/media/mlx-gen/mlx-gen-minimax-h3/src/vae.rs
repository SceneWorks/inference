//! The MiniMax-H3 video VAE decode path (`klvae.py::AutoencoderKLLegacy`).
//!
//! `decode` is three stages:
//!
//! 1. **de-normalize** the latent per channel — `z · latents_std + latents_mean` (24-vectors, not
//!    a scalar scale/shift);
//! 2. **chunk** it temporally ([`crate::chunking`]) and decode each chunk;
//! 3. **cross-fade** the `token_drop`-induced seams and trim the repeat padding.
//!
//! `encode` (sc-17148, [`crate::vae_encoder`]) is the mirror image and is needed by `fl2va`: a
//! keyframe is conditioned through both the text encoder's vision tower **and** this VAE. The two
//! halves are structurally unrelated — the decoder is a 36-layer ViT, the encoder a causal conv
//! stack — and only `encode`'s single-frame short circuit is subtle enough to restate here: a
//! keyframe is one frame, so it skips the 17-frame temporal chunking entirely.
//!
//! The audio VAE (sc-17141), the DiT (sc-17144) and the pipeline (sc-17146/17147) are separate
//! slices.

use std::path::Path;

use mlx_rs::ops::{add, concatenate_axis, multiply};
use mlx_rs::{Array, Dtype};

use gen_core_h3::h3_refmod::refmod_vae_folder;
use mlx_gen::codecs::{
    LatentCodec, LatentDecoder, LatentNormalization, H3_LEARNED_NORMALIZATION, H3_VIDEO_TILING_LAW,
};
use mlx_gen::gen_core::tiling::TilingConfig;
use mlx_gen::gen_core::{CancelFlag, LatentSpace, TilingLaw};
use mlx_gen::nn::linear;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};

use crate::blocks::blend;
use crate::chunking::{TemporalGeometry, TemporalPlan};
use crate::config::MiniMaxH3VaeConfig;
use crate::decoder::ViT3dDecoder;
use crate::spatial_tiling::{BoundedStitch, SpatialTiling, TilePlan};
use crate::tensor::slice_axis;
use crate::vae_encoder::{DiagonalGaussian, VideoEncoder3d};

/// Split a fused `to_qkv` tensor into the published checkpoint's `to_q`/`to_k`/`to_v`.
///
/// The reference reads its fused projection as `qkv.view(B, S, -1, 3·dim_head)` followed by
/// `chunk(3, dim=-1)`, so the output features are ordered **per head** as `[q_h, k_h, v_h]` — NOT
/// as three contiguous `heads·dim_head` blocks. Output row `h·(3·dim_head) + j·dim_head + d`
/// therefore belongs to projection `j` of head `h`.
///
/// The published `vae/` shards ship the split form already, so nothing calls this on the load
/// path; it exists to pin the equivalence, and the parity fixture carries the reference's fused
/// tensors alongside the split ones so the rule is asserted against real reference output rather
/// than against this comment.
pub fn split_fused_qkv(fused: &Array, heads: i32, head_dim: i32) -> Result<[Array; 3]> {
    let s = fused.shape();
    if s.is_empty() || s[0] != 3 * heads * head_dim {
        return Err(Error::Msg(format!(
            "minimax-h3 qkv split: expected leading dim {}, got {s:?}",
            3 * heads * head_dim
        )));
    }
    let mut lead = vec![heads, 3, head_dim];
    lead.extend_from_slice(&s[1..]);
    let view = fused.reshape(&lead)?;
    let mut out = Vec::with_capacity(3);
    for j in 0..3 {
        let idx = Array::from_slice(&[j], &[1]);
        let part = view.take_axis(&idx, 1)?;
        let mut shape = vec![heads * head_dim];
        shape.extend_from_slice(&s[1..]);
        out.push(part.reshape(&shape)?);
    }
    let mut it = out.into_iter();
    Ok([
        it.next().expect("3 splits"),
        it.next().expect("3 splits"),
        it.next().expect("3 splits"),
    ])
}

/// The encode half — `quant_conv` and the CNN encoder, loaded together or not at all. Shared with
/// the MiniMax-H3-Image VAE ([`crate::image_vae::MiniMaxH3ImageVae`]), whose encoder is this one run
/// over a single frame.
#[derive(Debug, Clone)]
pub(crate) struct EncodeHalf {
    quant_w: Array,
    quant_b: Array,
    encoder: VideoEncoder3d,
}

impl EncodeHalf {
    /// `quant_conv` + `encoder.*` out of `w`.
    pub(crate) fn from_weights(
        w: &mut Weights,
        cfg: &MiniMaxH3VaeConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        // `quant_conv` is the mirror of `post_quant_conv`: `nn.Conv3d(2·z, 2·z, 1)` over the
        // POSTERIOR PARAMETERS, so it is twice as wide — it maps mean and logvar together.
        let raw_q = w.require("quant_conv.weight")?.as_dtype(dtype)?;
        let sq = raw_q.shape();
        let c2 = 2 * cfg.latent_channels;
        if sq != [c2, c2, 1, 1, 1] {
            return Err(Error::Msg(format!(
                "minimax-h3 vae: quant_conv.weight is {sq:?}, expected [{c2}, {c2}, 1, 1, 1] \
                 — it maps the posterior's mean AND logvar, so it is twice the latent width"
            )));
        }
        Ok(Self {
            quant_w: raw_q.reshape(&[c2, c2])?,
            quant_b: w.require("quant_conv.bias")?.as_dtype(dtype)?,
            encoder: VideoEncoder3d::from_weights(w, "encoder", cfg, dtype)?,
        })
    }

    /// Every tensor the encode half reads.
    pub(crate) fn names(cfg: &MiniMaxH3VaeConfig) -> Vec<String> {
        let mut v = vec![
            "quant_conv.weight".to_string(),
            "quant_conv.bias".to_string(),
        ];
        v.extend(VideoEncoder3d::names("encoder", cfg));
        v
    }

    /// The pointwise `quant_conv` channel map over the posterior parameters.
    fn quant_conv(&self, x: &Array) -> Result<Array> {
        let nhwc = x.transpose_axes(&[0, 2, 3, 4, 1])?;
        let mapped = linear(&nhwc, &self.quant_w, &self.quant_b)?;
        Ok(mapped.transpose_axes(&[0, 4, 1, 2, 3])?)
    }

    /// The encoder and `quant_conv` in ONE pass over `[B, C, T, H, W]`.
    pub(crate) fn encode_untiled(&self, pixels: &Array) -> Result<Array> {
        self.quant_conv(&self.encoder.forward(pixels)?)
    }

    /// The encoder and `quant_conv` over `[B, C, T, H, W]` in spatial tiles laid out in pixel
    /// space and blended in LATENT space (`_encode_clip` / `_encode` with tiling on).
    pub(crate) fn encode_tiled(
        &self,
        pixels: &Array,
        ratio: i32,
        tile_height: i32,
        tile_width: i32,
        overlap_height: i32,
        overlap_width: i32,
    ) -> Result<Array> {
        let s = pixels.shape();
        if s.len() != 5 {
            return Err(Error::Msg(format!(
                "minimax-h3 vae encode: expected [B, C, T, H, W], got {s:?}"
            )));
        }
        let (height, width) = (s[3], s[4]);
        let rows = TilePlan::split(height, tile_height, overlap_height, ratio)?;
        let cols = TilePlan::split(width, tile_width, overlap_width, ratio)?;

        // The overlaps blend in LATENT units — the pixel overlaps are exact multiples of the
        // spatial compression ratio precisely so this division is exact.
        let latent = |o: &[i32]| o.iter().map(|v| v / ratio).collect::<Vec<i32>>();
        // Streamed through the same [`BoundedStitch`] the decode half uses, so the two halves of
        // this pair do not drift apart — the failure mode sc-19008 already found on exactly this
        // pair, where `encode_clip` hardcoded its tile constants while `decode_clip` read
        // `self.tiling`. Bit-identical to `stitch_tiles`; the geometry knobs stay shared.
        let mut stitch = BoundedStitch::new(
            rows.len(),
            cols.len(),
            &latent(&rows.overlaps),
            &latent(&cols.overlaps),
        )?;
        for (i, &y) in rows.starts.iter().enumerate() {
            for (j, &x) in cols.starts.iter().enumerate() {
                let tile = slice_axis(pixels, 3, y, y + rows.lengths[i])?;
                let tile = slice_axis(&tile, 4, x, x + cols.lengths[j])?;
                stitch.push(self.encode_untiled(&tile)?)?;
            }
        }
        stitch.finish()
    }
}

/// The decode half — `post_quant_conv` and the ViT decoder, loaded together or not at all.
#[derive(Debug, Clone)]
struct DecodeHalf {
    post_quant_w: Array,
    post_quant_b: Array,
    decoder: ViT3dDecoder,
}

/// The video VAE — both halves: the ViT decoder (sc-17140) and the causal-CNN encoder (sc-17148).
/// Either half may be absent ([`Self::load_encode_only`] for the RefMod extractor, a decode-only
/// fixture map); using the missing half is a typed error naming it.
#[derive(Debug, Clone)]
pub struct MiniMaxH3VideoVae {
    /// The decode half, present only when the weight map carried `decoder.*` /
    /// `post_quant_conv.*`.
    decode: Option<Box<DecodeHalf>>,
    /// The encode half, present only when the weight map carried `encoder.*` / `quant_conv.*`.
    /// See [`MiniMaxH3VideoVae::from_weights`].
    encode: Option<Box<EncodeHalf>>,
    geometry: TemporalGeometry,
    latents_mean: Array,
    latents_std: Array,
    cfg: MiniMaxH3VaeConfig,
    dtype: Dtype,
    /// `use_tiling` plus the four `tile_sample_min_*` knobs, shared by encode and decode exactly as
    /// upstream shares them. Defaults to the shipped 256/64 with tiling **on**.
    tiling: SpatialTiling,
}

impl MiniMaxH3VideoVae {
    /// Build from an already-populated [`Weights`] map (the parity fixtures take this path).
    pub fn from_weights(w: &mut Weights, cfg: &MiniMaxH3VaeConfig, dtype: Dtype) -> Result<Self> {
        cfg.validate()?;
        let c = cfg.latent_channels;
        // The decode half is loaded **only when the map carries it** — the RefMod extractor
        // (SW-6056) maps the encode half alone ([`Self::load_encode_only`]).
        let decode = if w.get("post_quant_conv.weight").is_some() {
            // `post_quant_conv` is an `nn.Conv3d(embed_dim, z_channels, 1)` — a 1×1×1 kernel, i.e.
            // a pointwise channel map. Reshaping `[C_out, C_in, 1, 1, 1]` to `[C_out, C_in]` and
            // applying it as a linear over the channel axis is exactly equivalent and avoids a conv.
            let raw = w.require("post_quant_conv.weight")?.as_dtype(dtype)?;
            let s = raw.shape();
            if s != [c, c, 1, 1, 1] {
                return Err(Error::Msg(format!(
                    "minimax-h3 vae: post_quant_conv.weight is {s:?}, expected [{c}, {c}, 1, 1, 1]"
                )));
            }
            Some(Box::new(DecodeHalf {
                post_quant_w: raw.reshape(&[c, c])?,
                post_quant_b: w.require("post_quant_conv.bias")?.as_dtype(dtype)?,
                decoder: ViT3dDecoder::from_weights(w, "decoder", cfg, dtype)?,
            }))
        } else {
            None
        };

        // The encode half is loaded **only when the map carries it**. The published `vae/` always
        // does — [`Self::load`] enforces that — but the committed decode parity fixture does not,
        // because its bytes are shared verbatim with `candle-gen-minimax-h3` (sc-17154) and adding
        // tensors to it would break that crate's cross-backend digest. `encode` then reports a
        // typed error naming the missing half rather than panicking or silently returning noise.
        let encode = if w.get("encoder.conv_in.weight").is_some() {
            Some(Box::new(EncodeHalf::from_weights(w, cfg, dtype)?))
        } else {
            None
        };

        if decode.is_none() && encode.is_none() {
            return Err(Error::Msg(
                "minimax-h3 vae: the weight map carries neither half (no `post_quant_conv.*` / \
                 `decoder.*` and no `encoder.*` / `quant_conv.*`)"
                    .into(),
            ));
        }
        let geometry = TemporalGeometry::new(cfg)?;

        Ok(Self {
            decode,
            encode,
            geometry,
            latents_mean: Array::from_slice(&cfg.latents_mean, &[1, c, 1, 1, 1]).as_dtype(dtype)?,
            latents_std: Array::from_slice(&cfg.latents_std, &[1, c, 1, 1, 1]).as_dtype(dtype)?,
            cfg: cfg.clone(),
            dtype,
            tiling: SpatialTiling::default(),
        })
    }

    /// The tiling knobs in force, for both halves.
    pub fn tiling(&self) -> SpatialTiling {
        self.tiling
    }

    /// The reference's `enable_tiling(...)`: turn spatial tiling on, overriding only what is given.
    ///
    /// Tiling is already on by default, so this is only needed to change the geometry or to undo a
    /// [`Self::disable_tiling`].
    pub fn enable_tiling(
        &mut self,
        tile_height: Option<i32>,
        tile_width: Option<i32>,
        overlap_height: Option<i32>,
        overlap_width: Option<i32>,
    ) {
        self.tiling
            .enable(tile_height, tile_width, overlap_height, overlap_width);
    }

    /// The reference's `disable_tiling()`.
    ///
    /// **This changes the output.** MiniMax-H3 was released with tiling enabled and the released
    /// frames are the blended-tile ones, so an untiled decode is a different — not merely a
    /// slower or larger — result at any canvas above one tile. It exists because the reference
    /// exposes it and the parity tests need to demonstrate the difference.
    pub fn disable_tiling(&mut self) {
        self.tiling.disable();
    }

    /// Builder form of [`Self::enable_tiling`] / [`Self::disable_tiling`], for the fixtures.
    pub fn with_tiling(mut self, tiling: SpatialTiling) -> Self {
        self.tiling = tiling;
        self
    }

    /// Every tensor name the VAE consumes — the exhaustive mapping over **both** halves. Any
    /// published `vae/` tensor outside this set would be silently ignored, which is the failure
    /// mode this list exists to make testable.
    pub fn tensor_names(cfg: &MiniMaxH3VaeConfig) -> Vec<String> {
        let mut v = vec![
            "post_quant_conv.weight".to_string(),
            "post_quant_conv.bias".to_string(),
        ];
        v.extend(EncodeHalf::names(cfg)[..2].iter().cloned());
        v.extend(ViT3dDecoder::names("decoder", cfg));
        v.extend(EncodeHalf::names(cfg)[2..].iter().cloned());
        v
    }

    /// Load from a snapshot root — reads `vae/config.json` and the `vae/` shards.
    pub fn load(root: impl AsRef<Path>, dtype: Dtype) -> Result<Self> {
        let dir = root.as_ref().join("vae");
        let config_path = dir.join("config.json");
        let text = mlx_gen::gen_core::__model_input_choose!(
            std::fs::read_to_string(&config_path),
            mlx_gen::gen_core::model_input_proof::read_configuration_to_string(&config_path)
        )
        .map_err(|e| {
            Error::Msg(format!(
                "minimax-h3 vae: reading {}: {e}",
                config_path.display()
            ))
        })?;
        let cfg = MiniMaxH3VaeConfig::from_diffusers_json(&text)?;
        let mut w = Weights::from_dir(&dir)?;
        let vae = Self::from_weights(&mut w, &cfg, dtype)?;
        // sc-23402: force + GPU-verify the 703-tensor read set (sc-22414) at the load boundary.
        // Peak-neutral — the VAE is resident for the whole encode or decode it is loaded for.
        w.materialize_accessed()?;
        // **Production is strict.** `from_weights` tolerates a decode-only weight map because the
        // committed parity fixture is one; a real `vae/` component always ships all 703 tensors,
        // so a snapshot missing the encode half is a broken download, not a supported shape. Fail
        // here rather than at the first `fl2va` request.
        if !vae.can_encode() {
            return Err(Error::Msg(format!(
                "minimax-h3 vae: {} has no `encoder.*` / `quant_conv.*` tensors; the published \
                 vae/ component carries all 703 and fl2va keyframe conditioning needs the encode \
                 half",
                dir.display()
            )));
        }
        if !vae.can_decode() {
            return Err(Error::Msg(format!(
                "minimax-h3 vae: {} has no `post_quant_conv.*` / `decoder.*` tensors; the \
                 published vae/ component carries all 703",
                dir.display()
            )));
        }
        Ok(vae)
    }

    /// Load **only the encode half** (`encoder.*` + `quant_conv.*`) from a snapshot root — what the
    /// VAE-only RefMod extractor needs (SW-6056) — out of MiniMax-H3's `vae/` or MiniMax-H3-Image's
    /// `vae_diffusers/` ([`refmod_vae_folder`]). The 585 decode tensors are never read: the shard
    /// map is lazy and only the accessed set is materialized. `decode` on the result is a typed
    /// error naming the missing half.
    pub fn load_encode_only(root: impl AsRef<Path>, dtype: Dtype) -> Result<Self> {
        let folder = refmod_vae_folder(root.as_ref())?;
        let dir = root.as_ref().join(folder.name());
        let config_path = dir.join("config.json");
        let text = mlx_gen::gen_core::__model_input_choose!(
            std::fs::read_to_string(&config_path),
            mlx_gen::gen_core::model_input_proof::read_configuration_to_string(&config_path)
        )
        .map_err(|e| {
            Error::Msg(format!(
                "minimax-h3 vae: reading {}: {e}",
                config_path.display()
            ))
        })?;
        let cfg = MiniMaxH3VaeConfig::from_refmod_json(&text, folder)?;
        let mut w = Weights::from_dir(&dir)?;
        if w.get("encoder.conv_in.weight").is_none() {
            return Err(Error::Msg(format!(
                "minimax-h3 vae: {} has no `encoder.*` / `quant_conv.*` tensors; the published \
                 component carries the encode half and RefMod extraction needs it",
                dir.display()
            )));
        }
        let encode = EncodeHalf::from_weights(&mut w, &cfg, dtype)?;
        w.materialize_accessed()?;
        cfg.validate()?;
        let c = cfg.latent_channels;
        Ok(Self {
            decode: None,
            encode: Some(Box::new(encode)),
            geometry: TemporalGeometry::new(&cfg)?,
            latents_mean: Array::from_slice(&cfg.latents_mean, &[1, c, 1, 1, 1]).as_dtype(dtype)?,
            latents_std: Array::from_slice(&cfg.latents_std, &[1, c, 1, 1, 1]).as_dtype(dtype)?,
            cfg,
            dtype,
            tiling: SpatialTiling::default(),
        })
    }

    /// Whether the decode half is loaded.
    pub fn can_decode(&self) -> bool {
        self.decode.is_some()
    }

    /// The decode half, or a typed error naming what is missing.
    fn decode_half(&self) -> Result<&DecodeHalf> {
        self.decode.as_deref().ok_or_else(|| {
            Error::Msg(
                "minimax-h3 vae: this VAE was built without its decode half (no \
                 `post_quant_conv.*` / `decoder.*` in the weight map), so it can encode but not \
                 decode"
                    .into(),
            )
        })
    }

    /// The config in force.
    pub fn config(&self) -> &MiniMaxH3VaeConfig {
        &self.cfg
    }

    /// The derived temporal chunk constants.
    pub fn geometry(&self) -> TemporalGeometry {
        self.geometry
    }

    /// Per-channel latent de-normalization: `z · latents_std + latents_mean`.
    pub fn denormalize(&self, latents: &Array) -> Result<Array> {
        let z = latents.as_dtype(self.dtype)?;
        Ok(add(&multiply(&z, &self.latents_std)?, &self.latents_mean)?)
    }

    /// Per-channel latent normalization: `(z - latents_mean) / latents_std` — the exact inverse of
    /// [`Self::denormalize`], and what the reference applies to a freshly-encoded conditioning
    /// latent.
    ///
    /// There is **no `scaling_factor` and no `shift_factor`** on this VAE; normalization is the
    /// per-channel 24-vector pair and lives in the pipeline rather than the model. A port that
    /// reaches for the usual scalar `scaling_factor` finds none and is liable to invent one.
    pub fn normalize(&self, latents: &Array) -> Result<Array> {
        let z = latents.as_dtype(self.dtype)?;
        Ok(z.subtract(&self.latents_mean)?.divide(&self.latents_std)?)
    }

    /// `encoder` then `quant_conv` on ONE temporal clip, **spatially tiled** — the reference's
    /// `_encode_clip`.
    ///
    /// Tiling is on by default in the shipped VAE
    /// ([`crate::vae_encoder::ENCODER_TILING_IS_ON_BY_DEFAULT`]), so this is the released
    /// behaviour, not an opt-in memory optimization. At a canvas no larger than one tile the plan
    /// degenerates to a single span and the result is bit-identical to an untiled encode.
    pub fn encode_clip(&self, pixels: &Array) -> Result<Array> {
        if !self.tiling.enabled {
            return self.encode_clip_untiled(pixels);
        }
        // Encode and decode read the SAME knobs, because upstream has one `use_tiling` and one set
        // of `tile_sample_min_*` shared by both halves. `fl2va` keyframe conditioning encodes
        // through this path, so a caller that retunes tiling for decode retunes it for the
        // conditioning encode too — which is upstream's behaviour, not an accident of this port.
        self.encode_clip_tiled_2d(
            pixels,
            self.tiling.tile_height,
            self.tiling.tile_width,
            self.tiling.overlap_height,
            self.tiling.overlap_width,
        )
    }

    /// The encoder and `quant_conv` in ONE pass — the reference's `use_tiling = False` branch.
    pub fn encode_clip_untiled(&self, pixels: &Array) -> Result<Array> {
        self.encode_half()?.encode_untiled(pixels)
    }

    /// [`Self::encode_clip`] at an explicit tile geometry.
    ///
    /// Production always uses the shipped 256/64. This exists because a fixture canvas large
    /// enough to tile at 256 px would not be committable, so the parity fixture shrinks the tile
    /// geometry to exercise **this same code path** at fixture scale — the alternative being a
    /// tiling implementation that nothing gates.
    pub fn encode_clip_tiled(
        &self,
        pixels: &Array,
        tile_size: i32,
        min_overlap: i32,
    ) -> Result<Array> {
        self.encode_clip_tiled_2d(pixels, tile_size, tile_size, min_overlap, min_overlap)
    }

    /// [`Self::encode_clip_tiled`] with the height and width geometry given separately, as the
    /// reference's four `tile_sample_min_*` fields allow.
    pub fn encode_clip_tiled_2d(
        &self,
        pixels: &Array,
        tile_height: i32,
        tile_width: i32,
        overlap_height: i32,
        overlap_width: i32,
    ) -> Result<Array> {
        self.encode_half()?.encode_tiled(
            pixels,
            self.cfg.patch_size,
            tile_height,
            tile_width,
            overlap_height,
            overlap_width,
        )
    }

    /// The encode half, or a typed error naming what is missing.
    fn encode_half(&self) -> Result<&EncodeHalf> {
        self.encode.as_deref().ok_or_else(|| {
            Error::Msg(
                "minimax-h3 vae: this VAE was built without its encode half (no `encoder.*` / \
                 `quant_conv.*` in the weight map), so it can decode but not encode"
                    .into(),
            )
        })
    }

    /// Whether the encode half is loaded.
    pub fn can_encode(&self) -> bool {
        self.encode.is_some()
    }

    /// One clip of [`Self::encode`], on its own: cast `pixels` (`[B, 3, F, H, W]`, `F <=
    /// clip_length`) to the VAE dtype, run [`Self::encode_clip`] and split the posterior. For a
    /// single frame this *is* `encode`; for a longer input, `encode` runs exactly this on each
    /// `clip_length`-frame slice of the input padded (by repeating its last frame) to whole clips,
    /// concatenates the posteriors along time and drops `token_drop` latent frames from the tail —
    /// so a caller that streams those slices through here reproduces `encode` without holding the
    /// whole input on the device.
    pub fn encode_clip_posterior(&self, pixels: &Array) -> Result<DiagonalGaussian> {
        self.encode_half()?;
        DiagonalGaussian::from_parameters(&self.encode_clip(&pixels.as_dtype(self.dtype)?)?)
    }

    /// Encode normalized pixels `[B, 3, T, H, W]` into a posterior — the reference's `encode`.
    ///
    /// **A single frame takes a different path.** `T == 1` short-circuits straight to
    /// [`Self::encode_clip`]: no padding up to `clip_length`, no temporal chunking, no
    /// `token_drop`, and exactly one latent frame comes out. Padding a keyframe up to 17 frames by
    /// repetition instead would run the temporal path over 17 copies of the same image and return
    /// `17 / 4 - 3` latent frames rather than one — a plausible tensor of the wrong shape carrying
    /// conditioning MiniMax-H3 was never trained on. This is the path `fl2va` takes for every
    /// keyframe.
    ///
    /// Longer inputs are padded up to a multiple of `clip_length` by **repeating the last frame**,
    /// encoded clip by clip, and have `token_drop` trailing latent frames removed.
    pub fn encode(&self, pixels: &Array) -> Result<DiagonalGaussian> {
        self.encode_half()?;
        let s = pixels.shape();
        if s.len() != 5 {
            return Err(Error::Msg(format!(
                "minimax-h3 vae encode: expected [B, 3, T, H, W], got {s:?}"
            )));
        }
        if s[1] != self.cfg.in_channels {
            return Err(Error::Msg(format!(
                "minimax-h3 vae encode: expected {} input channels, got {}",
                self.cfg.in_channels, s[1]
            )));
        }
        let num_frames = s[2];
        if num_frames < 1 {
            return Err(Error::Msg(
                "minimax-h3 vae encode: need at least one frame".into(),
            ));
        }
        let x = pixels.as_dtype(self.dtype)?;
        if num_frames == 1 {
            return DiagonalGaussian::from_parameters(&self.encode_clip(&x)?);
        }

        let clip = self.cfg.clip_length;
        let x = if num_frames % clip == 0 {
            x
        } else {
            let pad = (clip - num_frames % clip) % clip;
            let last = slice_axis(&x, 2, num_frames - 1, num_frames)?;
            let mut parts = vec![x.clone()];
            for _ in 0..pad {
                parts.push(last.clone());
            }
            concatenate_axis(&parts, 2)?
        };
        let padded = x.shape()[2];
        let mut moments = Vec::with_capacity((padded / clip) as usize);
        for i in 0..(padded / clip) {
            moments.push(self.encode_clip(&slice_axis(&x, 2, i * clip, (i + 1) * clip)?)?);
        }
        let mut out = concatenate_axis(&moments, 2)?;
        if self.cfg.token_drop > 0 {
            let t = out.shape()[2];
            if t <= self.cfg.token_drop {
                return Err(Error::Msg(format!(
                    "minimax-h3 vae encode: {t} latent frames is not more than the {} dropped at \
                     the tail",
                    self.cfg.token_drop
                )));
            }
            out = slice_axis(&out, 2, 0, t - self.cfg.token_drop)?;
        }
        DiagonalGaussian::from_parameters(&out)
    }

    /// `post_quant_conv` then the ViT decoder on ONE temporal clip, **spatially tiled** — the
    /// reference's `_decode_clip`.
    ///
    /// Tiling is on by default in the shipped VAE
    /// ([`crate::spatial_tiling::TILING_IS_ON_BY_DEFAULT`]), and upstream is explicit that **the
    /// released frames are the blended-tile ones, so disabling tiling changes the output**. This is
    /// therefore released behaviour, not an opt-in memory optimization: decoding the shipped
    /// 1344×768 canvas in one pass differs from the reference over a 7×4 grid of tiles.
    ///
    /// At a canvas no larger than one tile the plan degenerates to a single full-length span and
    /// the result is bit-identical to [`Self::decode_clip_untiled`] — which is why the sub-tile
    /// fixtures committed for sc-17140/sc-18740 stayed valid across this change.
    pub fn decode_clip(&self, z: &Array) -> Result<Array> {
        if !self.tiling.enabled {
            return self.decode_clip_untiled(z);
        }
        self.decode_clip_tiled(
            z,
            self.tiling.tile_height,
            self.tiling.tile_width,
            self.tiling.overlap_height,
            self.tiling.overlap_width,
        )
    }

    /// [`Self::decode_clip`] at an explicit tile geometry, ignoring `use_tiling`.
    ///
    /// Production always uses the shipped 256/64. This exists because a fixture canvas large enough
    /// to tile at 256 px would not be committable, so the parity fixtures shrink the tile geometry
    /// to exercise **this same code path** at fixture scale — the alternative being a tiling
    /// implementation that nothing gates. It mirrors [`Self::encode_clip_tiled`].
    pub fn decode_clip_tiled(
        &self,
        z: &Array,
        tile_height: i32,
        tile_width: i32,
        overlap_height: i32,
        overlap_width: i32,
    ) -> Result<Array> {
        let s = z.shape();
        if s.len() != 5 {
            return Err(Error::Msg(format!(
                "minimax-h3 vae: expected [B, C, T, H, W], got {s:?}"
            )));
        }
        // **Tiles are laid out in PIXEL space and then mapped back onto the latent grid** — the
        // tile size is a pixel quantity, so planning on the latent extent directly would tile at
        // 16× the intended granularity.
        let ratio = self.cfg.patch_size;
        let rows = TilePlan::split(s[3] * ratio, tile_height, overlap_height, ratio)?;
        let cols = TilePlan::split(s[4] * ratio, tile_width, overlap_width, ratio)?;

        // **Rung 2 (sc-18660).** The tiles stream into a [`BoundedStitch`] rather than accumulating
        // into a `rows x cols` grid that `stitch_tiles` consumes at the end. The tile *geometry* is
        // pinned by output correctness (sc-18786) and cannot be a memory lever, so what rung 2
        // bounds here is the number of decoded tiles held live: `O(cols)` strips instead of the
        // whole grid. It is bit-identical to the full-grid stitch — asserted at `max|Δ| == 0.0` by
        // `spatial_tiling::tests::bounded_stitch_matches_the_full_grid_stitch`.
        let mut stitch = BoundedStitch::new(
            rows.len(),
            cols.len(),
            &rows.overlaps,
            // **The overlaps are used UNDIVIDED here**, unlike `encode_clip_tiled_2d`, which
            // divides them by `ratio`. The plan is in pixels either way; what differs is that a
            // decoded tile comes back out in pixel space while an encoded one comes back in latent
            // space. Dividing here would blend over a 16x-too-narrow seam AND trim 16x too little,
            // so the stitched tensor comes out the wrong size: mutating the divide back in at the
            // 512x320 parity canvas returns [1, 3, 17, 752, 500] instead of [1, 3, 17, 512, 320].
            &cols.overlaps,
        )?;
        for (i, &y) in rows.starts.iter().enumerate() {
            for (j, &x) in cols.starts.iter().enumerate() {
                // Each bound is divided SEPARATELY — `start / ratio` and `start / ratio +
                // length / ratio` — exactly as the reference indexes. `(start + length) / ratio`
                // is the same number for a latent-aligned geometry and a different one otherwise,
                // and silently disagreeing with the reference on the ragged case is precisely the
                // class of bug this port keeps finding.
                let (y0, x0) = (y / ratio, x / ratio);
                let tile = slice_axis(z, 3, y0, y0 + rows.lengths[i] / ratio)?;
                let tile = slice_axis(&tile, 4, x0, x0 + cols.lengths[j] / ratio)?;
                let decoded = self.decode_clip_untiled(&tile)?;
                // Force each tile before starting the next, the same convention as the per-step
                // `eval` in [`crate::denoise`]. MLX is lazily evaluated, so without this the whole
                // grid is still one unevaluated graph when `stitch_tiles` forces it — but the
                // evaluator's topological walk already frees per-tile transients as it goes, so
                // this is a small genuine win rather than the difference between bounded and
                // unbounded. Measured on the published weights in f32
                // (`mlx_rs::memory::get_peak_memory`, forced): at the shipped 1344x768 canvas
                // (28 tiles) the peak is **11.030 GiB with this eval and 11.126 GiB without**,
                // against **13.617 GiB** for the single-pass decode this replaced; the same three,
                // in that order, at 512x320 are **10.615 / 10.835 / 10.525**. So tiling lowers the
                // decode peak at the shipped canvas either way, and the eval buys ~0.10 GiB (~1 %)
                // on top of that — but at 512x320 tiling with this eval COSTS ~0.09 GiB against the
                // single pass, which is the order of the six decoded 256 px tiles the grid holds
                // until `stitch_tiles` consumes them (6 x [1, 3, 17, 256, 256] f32 = 0.07 GiB). The
                // crossover therefore sits above 6 tiles and at or below 28, and is not measured
                // here; tiling is kept regardless because it is what the reference does.
                mlx_gen::exec_policy::materialize(&decoded)?;
                stitch.push(decoded)?;
            }
        }
        stitch.finish()
    }

    /// `post_quant_conv` then the ViT decoder in ONE pass over the whole canvas.
    ///
    /// This is the reference's `use_tiling = False` branch. It does **not** reproduce the released
    /// frames above one tile; see [`Self::decode_clip`].
    ///
    /// # There is deliberately no `MAX_WRITABLE_ELEMS` guard here
    ///
    /// `heads · tokens²` at the shipped 1344×768 canvas is 1.30e10, 6.06× over
    /// [`mlx_gen::tiling::MAX_WRITABLE_ELEMS`], and gating on it looks obviously right. It is the
    /// trap [`crate::cost`] already documents for the DiT: **that tensor is never written.** This
    /// attention takes MLX's fused `scaled_dot_product_attention` (head_dim 64, no mask — see
    /// [`crate::blocks`]), which streams the scores. Measured: a probe at exactly `H=32,
    /// N=20 160, D=64` peaks at 0.615 GiB where a materialized `[1, 32, 20160, 20160]` f32 would
    /// be 48.4 GiB, and the real untiled 1344×768 decode completes at 13.617 GiB with plausible
    /// output. A guard keyed to `heads · tokens²` would refuse a geometry MLX handles — and the
    /// untiled/tiled A/B at the shipped canvas is exactly what sc-18660's memory work needs.
    pub fn decode_clip_untiled(&self, z: &Array) -> Result<Array> {
        let s = z.shape();
        if s.len() != 5 {
            return Err(Error::Msg(format!(
                "minimax-h3 vae: expected [B, C, T, H, W], got {s:?}"
            )));
        }
        let half = self.decode_half()?;
        let z = z.as_dtype(self.dtype)?;
        // Pointwise channel map in NDHWC, then back to NCTHW for the decoder's own packing.
        let nhwc = z.transpose_axes(&[0, 2, 3, 4, 1])?;
        let mapped = linear(&nhwc, &half.post_quant_w, &half.post_quant_b)?;
        let z2 = mapped.transpose_axes(&[0, 4, 1, 2, 3])?;
        half.decoder.forward(&z2)
    }

    /// Decode an already de-normalized latent with temporal chunking
    /// (`klvae.py::decode_temporal`).
    pub fn decode_temporal(&self, z: &Array) -> Result<Array> {
        let s = z.shape();
        if s.len() != 5 {
            return Err(Error::Msg(format!(
                "minimax-h3 vae: expected [B, C, T, H, W], got {s:?}"
            )));
        }
        let plan = TemporalPlan::new(self.geometry, s[2])?;
        let z = z.as_dtype(self.dtype)?;

        // Pad by REPEATING the last token, not with zeros.
        let z = if plan.pad_tokens > 0 {
            let last = slice_axis(&z, 2, s[2] - 1, s[2])?;
            let mut parts = vec![z];
            for _ in 0..plan.pad_tokens {
                parts.push(last.clone());
            }
            concatenate_axis(&parts, 2)?
        } else {
            z
        };

        let split_count = self.geometry.split_count();
        let mut parts: Vec<Array> = Vec::new();
        let mut overlap: Option<Array> = None;

        for span in &plan.chunks {
            let clip_z = slice_axis(&z, 2, span.start, span.end)?;
            let clip_dec = self.decode_clip(&clip_z)?;
            let clip_frames = clip_dec.shape()[2];

            for j in 0..split_count {
                let (start, end) = plan.split_span(clip_frames, j);
                // A split can legitimately be empty when `token_overlap` is 0 but `token_drop` is
                // not (i.e. `token_drop` is a multiple of `tokens_chunk_size`): the chunk decodes
                // to exactly `chunk_dec` frames, so split 1 has nothing left. The reference
                // produces an empty tensor there and its blend degenerates to the next chunk; the
                // plan already counts such a split as 0 frames via its `max(0, ..)`, so skipping
                // keeps the tensor path and the plan in agreement. The shipped config never hits
                // this (overlap 2), but a caller-supplied `token_drop` can.
                if start >= end {
                    continue;
                }
                let part = slice_axis(&clip_dec, 2, start, end)?;
                if j == 0 {
                    let part = match overlap.take() {
                        Some(prev) => blend(&prev, &part, self.geometry.frame_overlap, 2)?,
                        None => part,
                    };
                    parts.push(part);
                } else {
                    overlap = Some(part);
                }
            }
        }
        if let Some(tail) = overlap.take() {
            parts.push(tail);
        }

        let dec = concatenate_axis(&parts, 2)?;
        let frames = dec.shape()[2];
        // Mirror the reference's own frame-plan assertion rather than trusting the arithmetic.
        if frames != plan.total_frames {
            return Err(Error::Msg(format!(
                "minimax-h3 decode: produced {frames} frames, plan said {}",
                plan.total_frames
            )));
        }
        if plan.pad_frames > 0 {
            slice_axis(&dec, 2, 0, frames - plan.pad_frames)
        } else {
            Ok(dec)
        }
    }

    /// Full decode: de-normalize, then chunked temporal decode.
    pub fn decode(&self, latents: &Array) -> Result<Array> {
        let z = self.denormalize(latents)?;
        self.decode_temporal(&z)
    }
}

impl LatentCodec for MiniMaxH3VideoVae {
    fn latent_space(&self) -> Option<&LatentSpace> {
        None
    }

    fn normalization(&self) -> Option<&LatentNormalization> {
        Some(&H3_LEARNED_NORMALIZATION)
    }

    fn tiling_law(&self) -> &TilingLaw {
        &H3_VIDEO_TILING_LAW
    }

    fn supports_encode(&self) -> bool {
        self.can_encode()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        MiniMaxH3VideoVae::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        _tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        // Preserves M5 fixed 256/64 spatial tiling ON by default (output semantics).
        MiniMaxH3VideoVae::decode(self, latents)
    }

    fn encode(&self, image: &Array) -> Result<Array> {
        self.normalize(self.encode(image)?.mean())
    }
}

impl LatentDecoder for MiniMaxH3VideoVae {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// **Both halves, exhaustively.** The published `vae/` index has 703 tensors: 116 encoder +
    /// 2 `quant_conv` + 583 decoder + 2 `post_quant_conv`. sc-17140 claimed only the 585 decode
    /// tensors; sc-17148 added the encode half, so the mapping is now the whole file and any
    /// published tensor outside it is a loader gap rather than a documented omission.
    #[test]
    fn tensor_names_match_the_whole_published_vae() {
        let cfg = MiniMaxH3VaeConfig::default();
        let names = MiniMaxH3VideoVae::tensor_names(&cfg);
        assert_eq!(names.len(), 703, "the published vae/ index has 703 tensors");
        assert_eq!(583 + 2 + 116 + 2, names.len());
        let unique: std::collections::BTreeSet<_> = names.iter().collect();
        assert_eq!(unique.len(), names.len(), "no name is claimed twice");

        // The encode half on its own is the 118 the spike counted.
        let encoder: Vec<&String> = names
            .iter()
            .filter(|n| n.starts_with("encoder.") || n.starts_with("quant_conv."))
            .collect();
        assert_eq!(encoder.len(), 118);
        // Levels 4 and 5 have NO downsampler (`temporal · spatial == 1`); emitting names for one
        // would ask for tensors the checkpoint does not have.
        assert!(
            !names
                .iter()
                .any(|n| n.contains("down_blocks.4.downsamplers")
                    || n.contains("down_blocks.5.downsamplers")),
            "the last two levels carry no downsampler"
        );
        for level in 0..4 {
            assert!(
                names.iter().any(
                    |n| n == &format!("encoder.down_blocks.{level}.downsamplers.0.conv.weight")
                ),
                "level {level} downsamples and must declare its conv"
            );
        }
        // `conv_shortcut` exists exactly where the width changes: levels 1, 3 and 5.
        for level in [1, 3, 5] {
            assert!(
                names
                    .iter()
                    .any(|n| n
                        == &format!("encoder.down_blocks.{level}.resnets.0.conv_shortcut.weight")),
                "level {level} changes width and needs a residual projection"
            );
        }
        for level in [0, 2, 4] {
            assert!(
                !names
                    .iter()
                    .any(|n| n.contains(&format!("down_blocks.{level}.resnets.0.conv_shortcut"))),
                "level {level} keeps its width and must not declare a shortcut"
            );
        }
    }

    /// The interleaved split is an exact partition: reassembling `[q|k|v]` per head must give the
    /// fused tensor back, byte for byte.
    #[test]
    fn fused_qkv_split_is_an_exact_partition() {
        let (heads, dim_head, cols) = (3, 4, 2);
        let n = 3 * heads * dim_head * cols;
        let vals: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let fused = Array::from_slice(&vals, &[3 * heads * dim_head, cols]);
        let [q, k, v] = split_fused_qkv(&fused, heads, dim_head).unwrap();
        for part in [&q, &k, &v] {
            assert_eq!(part.shape(), &[heads * dim_head, cols]);
        }
        // Rebuild by interleaving per head and compare with the original.
        let mut rebuilt = Vec::with_capacity(n as usize);
        let (q, k, v) = (
            q.as_slice::<f32>().to_vec(),
            k.as_slice::<f32>().to_vec(),
            v.as_slice::<f32>().to_vec(),
        );
        for h in 0..heads {
            for part in [&q, &k, &v] {
                let base = (h * dim_head * cols) as usize;
                rebuilt.extend_from_slice(&part[base..base + (dim_head * cols) as usize]);
            }
        }
        assert_eq!(rebuilt, vals);
    }

    /// A NAIVE `chunk(3, dim=0)` split would produce a different partition. Pin the difference so
    /// a future "simplification" to the contiguous form fails loudly.
    #[test]
    fn interleaved_split_differs_from_a_contiguous_split() {
        let (heads, dim_head) = (2, 2);
        let vals: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let fused = Array::from_slice(&vals, &[12, 1]);
        let [q, _, _] = split_fused_qkv(&fused, heads, dim_head).unwrap();
        // Interleaved: head 0 rows 0..2, head 1 rows 6..8.
        assert_eq!(q.as_slice::<f32>(), &[0.0, 1.0, 6.0, 7.0]);
        // A contiguous split would have produced rows 0..4.
        assert_ne!(q.as_slice::<f32>(), &[0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn split_rejects_a_mismatched_leading_dim() {
        let fused = Array::from_slice(&[0.0f32; 10], &[10, 1]);
        // Asserted by MESSAGE (sc-19488): delete the guard and `reshape(&[2, 3, 2, 1])` wants 12
        // elements from this 10-element array, so it errors anyway and `is_err()` proves nothing.
        let msg = split_fused_qkv(&fused, 2, 2)
            .expect_err("a leading dim of 10 is not 3 x 2 x 2")
            .to_string();
        assert!(
            msg.contains("minimax-h3 qkv split: expected leading dim"),
            "the leading-dim guard must be what rejects this, not the reshape below it: {msg}"
        );
    }

    #[test]
    fn load_errors_cleanly_on_a_missing_snapshot() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = tmp.path().join("no-such-snapshot");
        match MiniMaxH3VideoVae::load(&missing, Dtype::Float32) {
            Err(e) => assert!(e.to_string().contains("config.json")),
            Ok(_) => panic!("expected a load error for a missing snapshot"),
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn latent_codec_encode_normalizes_mean_while_inherent_encode_stays_unnormalized() {
        let cfg = MiniMaxH3VaeConfig {
            latent_channels: 2,
            out_channels: 3,
            num_layers: 0,
            num_heads: 1,
            head_dim: 8,
            num_register_tokens: 1,
            ffn_mult: 1,
            rope_theta: 100.0,
            rope_dim_ratio: 0.75,
            norm_eps: 1e-5,
            patch_size: 1,
            patch_size_t: 1,
            clip_length: 1,
            token_drop: 0,
            latents_mean: vec![1.5, -2.5],
            latents_std: vec![2.0, 0.5],
            in_channels: 3,
            block_out_channels: vec![4],
            layers_per_block: 1,
            spatial_downsample_factors: vec![1],
            temporal_downsample_factors: vec![1],
            norm_num_groups: 2,
            encoder_norm_eps: 1e-6,
            decoder_layout: crate::config::DecoderLayout::Video3d,
        };
        let z = |shape: &[i32]| {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            Array::from_slice(&vec![0.0f32; n], shape)
        };
        let o = |shape: &[i32]| {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            Array::from_slice(&vec![1.0f32; n], shape)
        };
        let mut map = std::collections::HashMap::new();
        map.insert("post_quant_conv.weight".into(), z(&[2, 2, 1, 1, 1]));
        map.insert("post_quant_conv.bias".into(), z(&[2]));
        map.insert("quant_conv.weight".into(), z(&[4, 4, 1, 1, 1]));
        map.insert(
            "quant_conv.bias".into(),
            Array::from_slice(&[5.5f32, -1.5, 0.0, 0.0], &[4]),
        );
        map.insert("decoder.proj_in.weight".into(), z(&[8, 2]));
        map.insert("decoder.proj_in.bias".into(), z(&[8]));
        map.insert("decoder.register_tokens".into(), z(&[1, 1, 8]));
        map.insert("decoder.norm_out.weight".into(), o(&[8]));
        map.insert("decoder.norm_out.bias".into(), z(&[8]));
        map.insert("decoder.proj_out.weight".into(), z(&[3, 8]));
        map.insert("decoder.proj_out.bias".into(), z(&[3]));
        map.insert("encoder.conv_in.weight".into(), z(&[4, 3, 3, 3, 3]));
        map.insert("encoder.conv_in.bias".into(), z(&[4]));
        map.insert(
            "encoder.down_blocks.0.resnets.0.norm1.weight".into(),
            o(&[4]),
        );
        map.insert("encoder.down_blocks.0.resnets.0.norm1.bias".into(), z(&[4]));
        map.insert(
            "encoder.down_blocks.0.resnets.0.conv1.weight".into(),
            z(&[4, 4, 3, 3, 3]),
        );
        map.insert("encoder.down_blocks.0.resnets.0.conv1.bias".into(), z(&[4]));
        map.insert(
            "encoder.down_blocks.0.resnets.0.norm2.weight".into(),
            o(&[4]),
        );
        map.insert("encoder.down_blocks.0.resnets.0.norm2.bias".into(), z(&[4]));
        map.insert(
            "encoder.down_blocks.0.resnets.0.conv2.weight".into(),
            z(&[4, 4, 3, 3, 3]),
        );
        map.insert("encoder.down_blocks.0.resnets.0.conv2.bias".into(), z(&[4]));
        map.insert("encoder.norm_out.weight".into(), o(&[4]));
        map.insert("encoder.norm_out.bias".into(), z(&[4]));
        map.insert("encoder.conv_out.weight".into(), z(&[4, 4, 3, 3, 3]));
        map.insert("encoder.conv_out.bias".into(), z(&[4]));

        let mut w = Weights::from_map(map);
        let vae = MiniMaxH3VideoVae::from_weights(&mut w, &cfg, Dtype::Float32).unwrap();
        let pixels = z(&[1, 3, 1, 2, 2]);

        let raw_mean = vae.encode(&pixels).unwrap().mean().clone();
        let normalized = <MiniMaxH3VideoVae as LatentCodec>::encode(&vae, &pixels).unwrap();
        let raw_vals = raw_mean.as_slice::<f32>().to_vec();
        let norm_vals = normalized.as_slice::<f32>().to_vec();
        for &v in &raw_vals[..4] {
            assert!((v - 5.5).abs() < 1e-6, "raw ch0 {v}");
        }
        for &v in &raw_vals[4..] {
            assert!((v - (-1.5)).abs() < 1e-6, "raw ch1 {v}");
        }
        for &v in &norm_vals {
            assert!((v - 2.0).abs() < 1e-6, "normalized {v}");
        }
        let roundtrip = vae.denormalize(&normalized).unwrap();
        for (a, b) in roundtrip.as_slice::<f32>().iter().zip(&raw_vals) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
        crate::model_inference_device::record_model_inference_device();
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::latent_codec_encode_normalizes_mean_while_inherent_encode_stays_unnormalized"
        );
    }
}
