//! SDXL-base-1.0 model dimensions — the Rust mirror of the vendored `_vendor/mlx_sd/config.py`
//! dataclasses, with the constants resolved to the real
//! `stabilityai/stable-diffusion-xl-base-1.0` config.json values (the loader asserts the snapshot
//! matches). SDXL is a U-Net, not a DiT, so none of this reuses the transformer-family configs.

/// Conditional 2-D U-Net config. Defaults are SDXL-base-1.0
/// (`unet/config.json`): 3 blocks, the cross-attention stack on the inner two, `text_time`
/// added-conditioning (the SDXL pooled-text + micro-conditioning embedding).
#[derive(Clone, Debug)]
pub struct UNetConfig {
    pub in_channels: i32,
    pub out_channels: i32,
    pub conv_in_kernel: i32,
    pub conv_out_kernel: i32,
    pub block_out_channels: Vec<i32>,
    /// `layers_per_block` broadcast to one entry per block.
    pub layers_per_block: Vec<i32>,
    pub transformer_layers_per_block: Vec<i32>,
    /// Number of attention *heads* per block (diffusers `attention_head_dim`, here head-count).
    pub num_attention_heads: Vec<i32>,
    pub cross_attention_dim: Vec<i32>,
    pub norm_num_groups: i32,
    pub down_block_types: Vec<String>,
    pub up_block_types: Vec<String>,
    /// `"text_time"` for SDXL (the pooled-text + time-ids added embedding), else `None`.
    pub addition_embed_type: Option<String>,
    pub addition_time_embed_dim: Option<i32>,
    pub projection_class_embeddings_input_dim: Option<i32>,
}

impl UNetConfig {
    /// SDXL-base-1.0 U-Net (`stabilityai/stable-diffusion-xl-base-1.0`, `unet/config.json`).
    pub fn sdxl_base() -> Self {
        Self {
            in_channels: 4,
            out_channels: 4,
            conv_in_kernel: 3,
            conv_out_kernel: 3,
            block_out_channels: vec![320, 640, 1280],
            layers_per_block: vec![2, 2, 2],
            transformer_layers_per_block: vec![1, 2, 10],
            num_attention_heads: vec![5, 10, 20],
            cross_attention_dim: vec![2048, 2048, 2048],
            norm_num_groups: 32,
            down_block_types: vec![
                "DownBlock2D".into(),
                "CrossAttnDownBlock2D".into(),
                "CrossAttnDownBlock2D".into(),
            ],
            // diffusers config order is [CrossAttn, CrossAttn, UpBlock]; the vendored loader
            // reverses it (`up_block_types[::-1]`) and indexes by the construction index `i`
            // (= our `config_i = n-1-k`). Stored already-reversed to match — so `config_i` 0/1/2
            // map to UpBlock/CrossAttn/CrossAttn (i.e. the highest-res up block has no attention).
            up_block_types: vec![
                "UpBlock2D".into(),
                "CrossAttnUpBlock2D".into(),
                "CrossAttnUpBlock2D".into(),
            ],
            addition_embed_type: Some("text_time".into()),
            addition_time_embed_dim: Some(256),
            projection_class_embeddings_input_dim: Some(2816),
        }
    }

    /// Kolors U-Net (`Kwai-Kolors/Kolors-diffusers`, `unet/config.json`). Structurally **identical**
    /// to [`sdxl_base`](Self::sdxl_base) — same blocks, channels, heads, `cross_attention_dim` 2048 —
    /// with two ChatGLM-driven deltas, both **weight-driven** at load (so this differs from
    /// `sdxl_base` only in the documented dim):
    ///  - an `encoder_hid_proj` Linear (4096→2048) projecting the ChatGLM3 context to the
    ///    cross-attention width — auto-detected from `encoder_hid_proj.weight` by
    ///    [`UNet2DConditionModel::from_weights`](crate::unet::UNet2DConditionModel::from_weights);
    ///  - `add_embedding.linear_1` takes **5632** = pooled(4096) + 6·256 time-ids (vs SDXL's 2816 =
    ///    1280 + 1536), loaded by weight shape.
    pub fn kolors() -> Self {
        Self {
            projection_class_embeddings_input_dim: Some(5632),
            ..Self::sdxl_base()
        }
    }

    pub fn num_blocks(&self) -> usize {
        self.block_out_channels.len()
    }

    /// `block_out_channels[0] * 4` — the time-embedding dimension shared across the U-Net.
    pub fn time_embed_dim(&self) -> i32 {
        self.block_out_channels[0] * 4
    }
}

/// CLIP text-encoder config. SDXL has two: CLIP-L (`text_encoder`, no projection) and OpenCLIP
/// bigG (`text_encoder_2`, with a final projection — `CLIPTextModelWithProjection`).
#[derive(Clone, Debug)]
pub struct ClipTextConfig {
    pub num_layers: i32,
    pub model_dims: i32,
    pub num_heads: i32,
    pub max_length: i32,
    pub vocab_size: i32,
    /// `Some(dim)` only for the projection variant (TE2); the pooled EOS is then projected.
    pub projection_dim: Option<i32>,
    /// `"quick_gelu"` (CLIP-L) or `"gelu"` (bigG).
    pub hidden_act: ClipActivation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipActivation {
    QuickGelu,
    Gelu,
}

impl ClipTextConfig {
    /// SDXL `text_encoder` — CLIP-L (`text_encoder/config.json`): 768-wide, 12 layers, quick_gelu,
    /// architecture `CLIPTextModel` (no projection used for conditioning).
    pub fn sdxl_te1() -> Self {
        Self {
            num_layers: 12,
            model_dims: 768,
            num_heads: 12,
            max_length: 77,
            vocab_size: 49408,
            projection_dim: None,
            hidden_act: ClipActivation::QuickGelu,
        }
    }

    /// SDXL `text_encoder_2` — OpenCLIP bigG (`text_encoder_2/config.json`): 1280-wide, 32 layers,
    /// gelu, architecture `CLIPTextModelWithProjection` (projection 1280 → pooled conditioning).
    pub fn sdxl_te2() -> Self {
        Self {
            num_layers: 32,
            model_dims: 1280,
            num_heads: 20,
            max_length: 77,
            vocab_size: 49408,
            projection_dim: Some(1280),
            hidden_act: ClipActivation::Gelu,
        }
    }
}

/// SDXL VAE (autoencoder) config (`vae/config.json`). Note `scaling_factor = 0.13025`, distinct
/// from SD-2.1's 0.18215.
#[derive(Clone, Debug)]
pub struct VaeConfig {
    pub in_channels: i32,
    pub out_channels: i32,
    /// Encoder output channels (`2 * latent_channels` — the mean/logvar split).
    pub latent_channels_out: i32,
    /// Latent channels fed to the decoder (`latent_channels`).
    pub latent_channels_in: i32,
    pub block_out_channels: Vec<i32>,
    pub layers_per_block: i32,
    pub norm_num_groups: i32,
    pub scaling_factor: f32,
}

impl VaeConfig {
    /// SDXL-base-1.0 VAE.
    pub fn sdxl_base() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels_out: 8, // 2 * 4
            latent_channels_in: 4,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            scaling_factor: 0.13025,
        }
    }
}

/// Diffusion (noise-schedule) config driving the discrete-Euler sampler. SDXL's
/// `scheduler/scheduler_config.json`: `scaled_linear` betas 0.00085 → 0.012 over 1000 steps.
#[derive(Clone, Debug)]
pub struct DiffusionConfig {
    pub beta_schedule: BetaSchedule,
    pub beta_start: f32,
    pub beta_end: f32,
    pub num_train_steps: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BetaSchedule {
    Linear,
    ScaledLinear,
}

impl DiffusionConfig {
    /// SDXL-base-1.0 schedule.
    pub fn sdxl_base() -> Self {
        Self {
            beta_schedule: BetaSchedule::ScaledLinear,
            beta_start: 0.00085,
            beta_end: 0.012,
            num_train_steps: 1000,
        }
    }
}

/// Architecture axes for an SDXL-family U-Net + VAE pair (epic SC-22657, E2).
///
/// Shared with `mlx-gen-kolors`, which runs this very U-Net and VAE with a wider added-conditioning
/// projection ([`UNetConfig::kolors`]) — one derivation, so the two crates cannot drift into
/// publishing different axes for one architecture.
///
/// Three axes are declared structurally absent rather than invented:
///
/// * `attention_heads` — a conv U-Net has no single "transformer block": SDXL's head count is
///   5/10/20 across its three resolutions, so no scalar is the honest answer. The *width* is
///   uniform (320/5 = 640/10 = 1280/20 = 64) and is published instead.
/// * `transformer_blocks` — likewise: the attention stack is 1/2/10 transformer layers on two of
///   the three resolutions, mirrored down and up, so there is no uniform trunk depth to declare.
/// * `patch_size` and `vae_temporal_scale` — a conv U-Net patchifies nothing, and SDXL's
///   AutoencoderKL is an image autoencoder with no temporal axis.
pub fn architecture_facts(
    unet: &UNetConfig,
    vae: &VaeConfig,
    activation_dtype_width: u32,
) -> mlx_gen::gen_core::MemoryArchitectureFacts {
    mlx_gen::gen_core::MemoryArchitectureFacts {
        attention_heads: None,
        head_dim: uniform_head_dim(unet),
        transformer_blocks: None,
        patch_size: None,
        latent_channels: mlx_gen::architecture_facts::axis(vae.latent_channels_in),
        vae_spatial_scale: mlx_gen::architecture_facts::vae_spatial_scale_from_stages(
            vae.block_out_channels.len(),
        ),
        vae_temporal_scale: None,
        activation_dtype_width: mlx_gen::architecture_facts::axis(activation_dtype_width),
        attention_score_budget_elements: None,
    }
}

/// The per-head channel width, published only when every resolution agrees on it.
///
/// A length mismatch between `block_out_channels` and `num_attention_heads` declines the axis
/// rather than zipping: `zip` stops at the shorter vector, so a config that lists a head count for
/// only some resolutions would publish "every resolution agrees" on the basis of a prefix, while
/// the resolutions it never looked at could disagree. A config that cannot pair its two vectors is
/// not a uniform-head stack; it is one this derivation does not understand.
fn uniform_head_dim(unet: &UNetConfig) -> Option<u32> {
    if unet.block_out_channels.len() != unet.num_attention_heads.len() {
        return None;
    }
    let mut widths = unet
        .block_out_channels
        .iter()
        .zip(unet.num_attention_heads.iter())
        .map(|(dim, heads)| mlx_gen::architecture_facts::head_dim(*dim, *heads));
    let first = widths.next()??;
    widths.all(|width| width == Some(first)).then_some(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// AC (SC-22662): the SDXL-family axes follow this crate's own config constants, and the axes a
    /// conv U-Net cannot express stay absent rather than being fabricated.
    #[test]
    fn architecture_facts_follow_the_unet_and_vae_constants() {
        for unet in [UNetConfig::sdxl_base(), UNetConfig::kolors()] {
            let facts = architecture_facts(&unet, &VaeConfig::sdxl_base(), 2);
            assert_eq!(
                facts,
                mlx_gen::gen_core::MemoryArchitectureFacts {
                    attention_heads: None,
                    head_dim: Some(64),
                    transformer_blocks: None,
                    patch_size: None,
                    latent_channels: Some(4),
                    vae_spatial_scale: Some(8),
                    vae_temporal_scale: None,
                    activation_dtype_width: Some(2),
                    attention_score_budget_elements: None,
                }
            );
            assert!(facts.has_declared_architecture_axis());
            assert!(facts.zero_valued_axes().is_empty());
        }
    }

    /// A U-Net whose resolutions disagree on head width has none to publish.
    #[test]
    fn a_non_uniform_head_width_declines_the_axis() {
        let mut unet = UNetConfig::sdxl_base();
        unet.num_attention_heads = vec![5, 10, 21];
        assert_eq!(uniform_head_dim(&unet), None);
        unet.num_attention_heads = vec![5, 8, 20];
        assert_eq!(uniform_head_dim(&unet), None, "640 / 8 = 80, not 64");

        // A head-count vector shorter than the resolution list declines rather than zipping: the
        // surviving prefix here is uniform (320/5 = 640/10 = 64), so a `zip` would publish
        // `Some(64)` on the strength of resolutions it never examined.
        let mut short = UNetConfig::sdxl_base();
        short
            .num_attention_heads
            .truncate(short.block_out_channels.len() - 1);
        assert!(!short.num_attention_heads.is_empty());
        assert_eq!(
            uniform_head_dim(&short),
            None,
            "a truncated head list is not a uniform stack"
        );

        // And the mirror case: more head counts than resolutions.
        let mut long = UNetConfig::sdxl_base();
        long.num_attention_heads
            .push(*long.num_attention_heads.last().unwrap());
        assert_eq!(
            uniform_head_dim(&long),
            None,
            "an over-long head list is not a uniform stack"
        );
    }

    #[test]
    fn sdxl_unet_dims_match_config_json() {
        let c = UNetConfig::sdxl_base();
        assert_eq!(c.num_blocks(), 3);
        assert_eq!(c.time_embed_dim(), 1280);
        assert_eq!(c.transformer_layers_per_block, vec![1, 2, 10]);
        assert_eq!(c.projection_class_embeddings_input_dim, Some(2816));
        // add_embedding input = pooled(1280) + add_time_proj(6 ids * 256) = 1280 + 1536 = 2816.
        let pooled = ClipTextConfig::sdxl_te2().projection_dim.unwrap();
        let time_ids = 6 * c.addition_time_embed_dim.unwrap();
        assert_eq!(pooled + time_ids, 2816);
    }

    #[test]
    fn vae_scaling_factor_is_sdxl_specific() {
        assert_eq!(VaeConfig::sdxl_base().scaling_factor, 0.13025);
    }

    #[test]
    fn conditioning_width_is_2048() {
        // SDXL conditioning = concat(TE1.hidden[-2]=768, TE2.hidden[-2]=1280).
        let w = ClipTextConfig::sdxl_te1().model_dims + ClipTextConfig::sdxl_te2().model_dims;
        assert_eq!(w, 2048);
        assert_eq!(UNetConfig::sdxl_base().cross_attention_dim[0], 2048);
    }
}
