//! Native Candle implementation of [`KandinskyImageSRBakedTransformer3DModel`].
//!
//! Mirrors frozen upstream `kandinsky_image_sr/baked_transformer.py` and Diffusers
//! `Kandinsky5Transformer3DModel`:
//! - channel-innermost 3D patchify (`(B, T, H, W, C)` -> `(B, gt*gh*gw, pt*ph*pw*C)`),
//! - 50 baked visual blocks with FP32 AdaLN, QK RMSNorm (`eps = f32::EPSILON`), 3D interleaved
//!   RoPE in FP32, unified [`AttentionOp`](candle_layers::attention::AttentionOp) self-attention,
//!   FP32 residual updates, FP32 baked cross-attention bias, and exact erf GELU FeedForward,
//! - both `baked_visual_modulation = true` (`visual_modulation_table`) and
//!   `baked_visual_modulation = false` (`visual_modulation.out_layer`) paths,
//! - `OutLayer` with FP32 modulation (`shift` first, `scale` second) and channel-outermost
//!   unpatchify.

use std::path::Path;
use std::sync::Mutex;

use candle_gen::attention::{sdpa_planned_bhsd, AttentionPlan};
use candle_gen::candle_core::{DType, Device, Module, Tensor, D};
use candle_gen::candle_nn::Linear;
use candle_gen::gen_core::exec_policy::{CancelPoint, ExecPolicy};
use candle_gen::gen_core::CancelFlag;
use candle_gen::modulate::{adaln_chain, AdaLnChain};
use candle_gen::rope::{RopeLayout, RopeSpec};
use candle_gen::weights::Weights;
use candle_gen::{CandleError as Error, Result};
use candle_layers::exec_policy::CandleExecPolicy;
use candle_layers::mlp::{gelu_exact, silu};
use candle_layers::norm::rms_norm_f32;
use gen_core_kandinsky_imagesr::{
    build_rope_3d_cos_sin, TransformerConfig, LAYER_NORM_EPS, MODEL_ID, RMS_NORM_EPS,
    ROPE_MAX_PERIOD,
};

/// Shared FP32 AdaLN (`(LayerNorm(x.f32) * (1 + scale.f32) + shift.f32).to(out_dtype)`),
/// routing through the fused CUDA `adaln_chain` kernel when available and bit-identical reference
/// otherwise.
fn adaln_f32(
    x: &Tensor,
    scale_f32: &Tensor,
    shift_f32: &Tensor,
    out_dtype: DType,
) -> Result<Tensor> {
    let spec = AdaLnChain::layer(f64::from(LAYER_NORM_EPS))
        .modulate_in(DType::F32)
        .output(out_dtype);
    Ok(adaln_chain(x, &spec, scale_f32, shift_f32)?)
}

/// Returns `true` for checkpoint keys that must remain in `F32` even when the main model loads
/// in `BF16` (matching upstream `KandinskyImageSRBakedTransformer3DModel._keep_in_fp32_modules`).
pub fn is_fp32_module_key(key: &str) -> bool {
    key == "time_embed_table"
        || key.ends_with(".xattn_bias_table")
        || key.starts_with("out_layer.modulation.")
        || key.contains(".visual_modulation.")
}

enum BlockModulation {
    /// Pre-baked `[num_timesteps, 6 * model_dim]` table (BF16 on GPU, F32 on CPU/FP32).
    BakedTable(Tensor),
    /// Unbaked `Kandinsky5Modulation(time_dim, model_dim, 9)` F32 linear projection.
    UnbakedLinear(Linear),
}

struct KandinskyImageSRBakedBlock {
    modulation: BlockModulation,
    to_query: Linear,
    to_key: Linear,
    to_value: Linear,
    query_norm: Tensor,
    key_norm: Tensor,
    attn_out: Linear,
    /// `[num_timesteps, model_dim]` F32 baked zero-text cross-attention bias.
    xattn_bias_table: Tensor,
    ff_in: Linear,
    ff_out: Linear,
    num_heads: usize,
    head_dim: usize,
    model_dim: usize,
}

impl KandinskyImageSRBakedBlock {
    fn from_weights(w: &Weights, prefix: &str, cfg: &TransformerConfig) -> Result<Self> {
        let num_timesteps = cfg.baked_timesteps.len();
        let model_dim = cfg.model_dim;
        let head_dim = cfg.head_dim();
        let num_heads = cfg.num_heads();
        let ff_dim = cfg.ff_dim;
        let time_dim = cfg.time_dim;

        let modulation = if cfg.baked_visual_modulation {
            let key = format!("{prefix}.visual_modulation_table");
            let table = w.require(&key)?;
            require_shape(&table, &[num_timesteps, 6 * model_dim], &key)?;
            BlockModulation::BakedTable(table)
        } else {
            let base = format!("{prefix}.visual_modulation.out_layer");
            let linear = require_linear(w, &base, true, 9 * model_dim, time_dim, Some(DType::F32))?;
            BlockModulation::UnbakedLinear(linear)
        };

        let to_query = require_linear(
            w,
            &format!("{prefix}.self_attention.to_query"),
            true,
            model_dim,
            model_dim,
            None,
        )?;
        let to_key = require_linear(
            w,
            &format!("{prefix}.self_attention.to_key"),
            true,
            model_dim,
            model_dim,
            None,
        )?;
        let to_value = require_linear(
            w,
            &format!("{prefix}.self_attention.to_value"),
            true,
            model_dim,
            model_dim,
            None,
        )?;

        let qn_key = format!("{prefix}.self_attention.query_norm.weight");
        let query_norm = w.require(&qn_key)?.to_dtype(DType::F32)?.contiguous()?;
        require_shape(&query_norm, &[head_dim], &qn_key)?;

        let kn_key = format!("{prefix}.self_attention.key_norm.weight");
        let key_norm = w.require(&kn_key)?.to_dtype(DType::F32)?.contiguous()?;
        require_shape(&key_norm, &[head_dim], &kn_key)?;

        let attn_out = require_linear(
            w,
            &format!("{prefix}.self_attention.out_layer"),
            true,
            model_dim,
            model_dim,
            None,
        )?;

        let xattn_key = format!("{prefix}.xattn_bias_table");
        let xattn_bias_table = w.require(&xattn_key)?.to_dtype(DType::F32)?.contiguous()?;
        require_shape(&xattn_bias_table, &[num_timesteps, model_dim], &xattn_key)?;

        let ff_in = require_linear(
            w,
            &format!("{prefix}.feed_forward.in_layer"),
            false,
            ff_dim,
            model_dim,
            None,
        )?;
        let ff_out = require_linear(
            w,
            &format!("{prefix}.feed_forward.out_layer"),
            false,
            model_dim,
            ff_dim,
            None,
        )?;

        Ok(Self {
            modulation,
            to_query,
            to_key,
            to_value,
            query_norm,
            key_norm,
            attn_out,
            xattn_bias_table,
            ff_in,
            ff_out,
            num_heads,
            head_dim,
            model_dim,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        visual_embed: &Tensor,
        time_embed_f32: &Tensor,
        rope_cos: &Tensor,
        rope_sin: &Tensor,
        timestep_index: usize,
        compute_dtype: DType,
        attention_plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        let (b, s, _) = visual_embed.dims3()?;

        // 1. Resolve self-attention and feed-forward modulation vectors `[1, 1, 3 * D]`.
        let (self_attn_params, ff_params) = match &self.modulation {
            BlockModulation::BakedTable(table) => {
                let row = table.narrow(0, timestep_index, 1)?.unsqueeze(1)?;
                let chunks = row.chunk(2, D::Minus1)?;
                (chunks[0].clone(), chunks[1].clone())
            }
            BlockModulation::UnbakedLinear(linear) => {
                let modulated = linear.forward(&silu(time_embed_f32)?)?.unsqueeze(1)?;
                let chunks = modulated.chunk(3, D::Minus1)?;
                (chunks[0].clone(), chunks[2].clone())
            }
        };

        // 2. Self-attention FP32 AdaLN: (LayerNorm(x.f32) * (scale.f32 + 1) + shift.f32).to(dtype).
        let sa_chunks = self_attn_params.chunk(3, D::Minus1)?;
        let sa_shift = sa_chunks[0].to_dtype(DType::F32)?;
        let sa_scale = sa_chunks[1].to_dtype(DType::F32)?;
        let sa_gate = sa_chunks[2].to_dtype(DType::F32)?;

        let x_f32 = visual_embed.to_dtype(DType::F32)?;
        let sa_in = adaln_f32(visual_embed, &sa_scale, &sa_shift, compute_dtype)?;

        // 3. Self-attention: QKV -> QK RMSNorm (F32) -> 3D interleaved RoPE (F32) -> AttentionOp.
        let q = self
            .to_query
            .forward(&sa_in)?
            .reshape((b, s, self.num_heads, self.head_dim))?;
        let k = self
            .to_key
            .forward(&sa_in)?
            .reshape((b, s, self.num_heads, self.head_dim))?;
        let v = self
            .to_value
            .forward(&sa_in)?
            .reshape((b, s, self.num_heads, self.head_dim))?;

        let q = rms_norm_f32(&q, &self.query_norm, f64::from(RMS_NORM_EPS))?;
        let k = rms_norm_f32(&k, &self.key_norm, f64::from(RMS_NORM_EPS))?;

        let rope_spec = RopeSpec::interleaved(RopeLayout::Bshd);
        let q = candle_gen::rope::apply_rope(&q, rope_cos, rope_sin, &rope_spec)?;
        let k = candle_gen::rope::apply_rope(&k, rope_cos, rope_sin, &rope_spec)?;

        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;

        let scale = (self.head_dim as f64).powf(-0.5);
        let attn = sdpa_planned_bhsd(
            &q,
            &k,
            &v,
            scale,
            None,
            candle_gen::candle_nn::ops::softmax_last_dim,
            attention_plan,
        )?;
        let attn = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.model_dim))?;
        let attn_out = self.attn_out.forward(&attn)?;

        // 4. FP32 self-attention residual update + round-trip to compute_dtype.
        let visual_embed = x_f32
            .broadcast_add(&sa_gate.broadcast_mul(&attn_out.to_dtype(DType::F32)?)?)?
            .to_dtype(compute_dtype)?;

        // 5. FP32 baked zero-text cross-attention bias + round-trip to compute_dtype.
        let baked_bias = self
            .xattn_bias_table
            .narrow(0, timestep_index, 1)?
            .unsqueeze(1)?;
        let visual_embed = visual_embed
            .to_dtype(DType::F32)?
            .broadcast_add(&baked_bias)?
            .to_dtype(compute_dtype)?;

        // 6. FeedForward FP32 AdaLN + exact erf GELU MLP + FP32 residual.
        let ff_chunks = ff_params.chunk(3, D::Minus1)?;
        let ff_shift = ff_chunks[0].to_dtype(DType::F32)?;
        let ff_scale = ff_chunks[1].to_dtype(DType::F32)?;
        let ff_gate = ff_chunks[2].to_dtype(DType::F32)?;

        let x_f32 = visual_embed.to_dtype(DType::F32)?;
        let ff_in = adaln_f32(&visual_embed, &ff_scale, &ff_shift, compute_dtype)?;
        let ff_hidden = gelu_exact(&self.ff_in.forward(&ff_in)?)?;
        let ff_out = self.ff_out.forward(&ff_hidden)?;

        Ok(x_f32
            .broadcast_add(&ff_gate.broadcast_mul(&ff_out.to_dtype(DType::F32)?)?)?
            .to_dtype(compute_dtype)?)
    }
}

struct CachedRope {
    grid: (usize, usize, usize),
    cos: Tensor,
    sin: Tensor,
}

/// Native Candle `KandinskyImageSRBakedTransformer3DModel`.
pub struct KandinskyImageSRBakedTransformer3DModel {
    config: TransformerConfig,
    scale_factor: [f32; 3],
    compute_dtype: DType,
    device: Device,
    /// `[num_timesteps, time_dim]` F32 baked timestep/pooled-text embedding table.
    time_embed_table: Tensor,
    visual_embeddings_in: Linear,
    blocks: Vec<KandinskyImageSRBakedBlock>,
    /// F32 `out_layer.modulation.out_layer` (`time_dim -> 2 * model_dim`).
    out_modulation: Linear,
    out_proj: Linear,
    rope_cache: Mutex<Option<CachedRope>>,
}

impl KandinskyImageSRBakedTransformer3DModel {
    /// Load `KandinskyImageSRBakedTransformer3DModel` from a local safetensors file through
    /// `candle-gen`'s audited [`Weights`] loader, keeping `_keep_in_fp32_modules` in `F32`.
    pub fn from_file(
        path: &Path,
        config: &TransformerConfig,
        scale_factor: [f32; 3],
        compute_dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let w = Weights::from_file_with_key_dtype(path, device, compute_dtype, |key| {
            is_fp32_module_key(key).then_some(DType::F32)
        })?;
        Self::from_weights(&w, config, scale_factor, compute_dtype, device)
    }

    /// Build `KandinskyImageSRBakedTransformer3DModel` from an already-loaded [`Weights`] table.
    pub fn from_weights(
        w: &Weights,
        config: &TransformerConfig,
        scale_factor: [f32; 3],
        compute_dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        config.validate()?;
        let num_timesteps = config.baked_timesteps.len();
        let patch_prod = config.patch_size[0] * config.patch_size[1] * config.patch_size[2];
        let in_patch_dim = patch_prod * config.visual_embed_dim();
        let out_patch_dim = patch_prod * config.out_visual_dim;

        let time_embed_table = w
            .require("time_embed_table")?
            .to_dtype(DType::F32)?
            .contiguous()?;
        require_shape(
            &time_embed_table,
            &[num_timesteps, config.time_dim],
            "time_embed_table",
        )?;

        let visual_embeddings_in = require_linear(
            w,
            "visual_embeddings.in_layer",
            true,
            config.model_dim,
            in_patch_dim,
            None,
        )?;

        let mut blocks = Vec::with_capacity(config.num_visual_blocks);
        for idx in 0..config.num_visual_blocks {
            let prefix = format!("visual_transformer_blocks.{idx}");
            blocks.push(KandinskyImageSRBakedBlock::from_weights(
                w, &prefix, config,
            )?);
        }

        let out_modulation = require_linear(
            w,
            "out_layer.modulation.out_layer",
            true,
            2 * config.model_dim,
            config.time_dim,
            Some(DType::F32),
        )?;
        let out_proj = require_linear(
            w,
            "out_layer.out_layer",
            true,
            out_patch_dim,
            config.model_dim,
            None,
        )?;

        Ok(Self {
            config: config.clone(),
            scale_factor,
            compute_dtype,
            device: device.clone(),
            time_embed_table,
            visual_embeddings_in,
            blocks,
            out_modulation,
            out_proj,
            rope_cache: Mutex::new(None),
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn compute_dtype(&self) -> DType {
        self.compute_dtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn rope_tables(&self, gt: usize, gh: usize, gw: usize) -> Result<(Tensor, Tensor)> {
        let mut guard = candle_layers::lock_recover(&self.rope_cache);
        if let Some(cached) = guard.as_ref() {
            if cached.grid == (gt, gh, gw) {
                return Ok((cached.cos.clone(), cached.sin.clone()));
            }
        }
        let (cos_vec, sin_vec) = build_rope_3d_cos_sin(
            gt,
            gh,
            gw,
            self.config.axes_dims,
            self.scale_factor,
            ROPE_MAX_PERIOD,
        )?;
        let seq_len = gt * gh * gw;
        let half_dim = self.config.head_dim() / 2;
        let cos = Tensor::from_vec(cos_vec, (1, seq_len, half_dim), &self.device)?;
        let sin = Tensor::from_vec(sin_vec, (1, seq_len, half_dim), &self.device)?;
        *guard = Some(CachedRope {
            grid: (gt, gh, gw),
            cos: cos.clone(),
            sin: sin.clone(),
        });
        Ok((cos, sin))
    }

    /// Run the baked 3D transformer on `hidden_states` of shape `[B, T, H, W, C_in]` for
    /// `timestep_index` in `0..config.baked_timesteps.len()`.
    ///
    /// Returns `[B, T, H, W, out_visual_dim]` in `self.compute_dtype`.
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        timestep_index: usize,
        attention_plan: AttentionPlan<'_>,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        let exec_policy = CandleExecPolicy::new(self.device.clone());
        exec_policy.cancel_point(cancel, CancelPoint::StepBoundary)?;

        let (b, t, h, w, c) = hidden_states.dims5()?;
        let expected_c = self.config.visual_embed_dim();
        if c != expected_c {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: transformer expected {expected_c} visual input channels, got {c}"
            )));
        }
        if let Some(baked_lat) = self.config.baked_latent_size {
            if h != baked_lat || w != baked_lat {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: baked transformer expects {baked_lat}x{baked_lat} latents, got {h}x{w}"
                )));
            }
        }
        let [pt, ph, pw] = self.config.patch_size;
        if !t.is_multiple_of(pt) || !h.is_multiple_of(ph) || !w.is_multiple_of(pw) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: latent shape ({t}, {h}, {w}) is not divisible by patch_size {:?}",
                self.config.patch_size
            )));
        }
        if timestep_index >= self.config.baked_timesteps.len() {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: timestep_index {timestep_index} out of range (baked_timesteps len = {})",
                self.config.baked_timesteps.len()
            )));
        }

        let (gt, gh, gw) = (t / pt, h / ph, w / pw);
        let seq_len = gt * gh * gw;
        let patch_in_dim = pt * ph * pw * c;

        // 1. Patchify (channel INNERMOST) and embed.
        let hs = if hidden_states.dtype() == self.compute_dtype {
            hidden_states.clone()
        } else {
            hidden_states.to_dtype(self.compute_dtype)?
        };
        let patched = hs
            .reshape(&[b, gt, pt, gh, ph, gw, pw, c][..])?
            .permute(vec![0, 1, 3, 5, 2, 4, 6, 7])?
            .contiguous()?
            .reshape((b, seq_len, patch_in_dim))?;
        let mut x = self.visual_embeddings_in.forward(&patched)?;

        // 2. Fetch scalar F32 time embedding `[1, time_dim]` and cached 3D RoPE tables.
        let time_embed_f32 = self.time_embed_table.narrow(0, timestep_index, 1)?;
        let (rope_cos, rope_sin) = self.rope_tables(gt, gh, gw)?;

        // 3. Run all baked visual transformer blocks.
        for block in &self.blocks {
            exec_policy.cancel_point(cancel, CancelPoint::BlockBoundary)?;
            x = block.forward(
                &x,
                &time_embed_f32,
                &rope_cos,
                &rope_sin,
                timestep_index,
                self.compute_dtype,
                attention_plan,
            )?;
        }

        // 4. Output layer: FP32 modulation (shift FIRST, scale SECOND) -> AdaLN -> linear ->
        //    channel-OUTERMOST unpatchify.
        let out_mod = self
            .out_modulation
            .forward(&silu(&time_embed_f32)?)?
            .unsqueeze(1)?;
        let out_chunks = out_mod.chunk(2, D::Minus1)?;
        let out_shift = out_chunks[0].to_dtype(DType::F32)?;
        let out_scale = out_chunks[1].to_dtype(DType::F32)?;

        let x_norm = adaln_f32(&x, &out_scale, &out_shift, self.compute_dtype)?;
        let projected = self.out_proj.forward(&x_norm)?;

        let out = projected
            .reshape(&[b, gt, gh, gw, self.config.out_visual_dim, pt, ph, pw][..])?
            .permute(vec![0, 1, 5, 2, 6, 3, 7, 4])?
            .contiguous()?
            .reshape((b, t, h, w, self.config.out_visual_dim))?;

        __model_proof_output!(Ok(out))
    }
}

fn require_shape(tensor: &Tensor, expected: &[usize], name: &str) -> Result<()> {
    if tensor.dims() != expected {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: tensor `{name}` has shape {:?}, expected {expected:?}",
            tensor.dims()
        )));
    }
    Ok(())
}

fn require_linear(
    w: &Weights,
    base: &str,
    has_bias: bool,
    out_dim: usize,
    in_dim: usize,
    force_dtype: Option<DType>,
) -> Result<Linear> {
    let layer = w.linear(base, has_bias)?;
    require_shape(
        layer.weight(),
        &[out_dim, in_dim],
        &format!("{base}.weight"),
    )?;
    if let Some(bias) = layer.bias() {
        require_shape(bias, &[out_dim], &format!("{base}.bias"))?;
    }
    if let Some(dt) = force_dtype {
        let weight = if layer.weight().dtype() == dt {
            layer.weight().clone()
        } else {
            layer.weight().to_dtype(dt)?
        };
        let bias = layer
            .bias()
            .map(|b| {
                if b.dtype() == dt {
                    Ok(b.clone())
                } else {
                    b.to_dtype(dt)
                }
            })
            .transpose()?;
        Ok(Linear::new(weight, bias))
    } else {
        Ok(layer)
    }
}
