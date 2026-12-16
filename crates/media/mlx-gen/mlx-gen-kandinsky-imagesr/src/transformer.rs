//! Native MLX implementation of `KandinskyImageSRBakedTransformer3DModel` (SW-7278).
//!
//! Faithfully mirrors frozen upstream:
//! - `kandinsky_image_sr/baked_transformer.py` (`KandinskyImageSRBakedBlock`,
//!   `KandinskyImageSRBakedTransformer3DModel`)
//! - Diffusers `transformer_kandinsky.py` (`Kandinsky5VisualEmbeddings`, `Kandinsky5RoPE3D`,
//!   `Kandinsky5Attention`, `Kandinsky5FeedForward`, `Kandinsky5Modulation`, `Kandinsky5OutLayer`)
//!
//! All attention calls route through [`mlx_layers::attention::AttentionOp`], all evaluation and
//! synchronization route through [`mlx_layers::exec_policy::MlxExecPolicy`], and all linear layers
//! bind through [`mlx_gen::quant::lin`].

use gen_core::exec_policy::ExecPolicy as _;
use gen_core_kandinsky_imagesr::{
    build_rope_3d_cos_sin, TransformerConfig, LAYER_NORM_EPS, MODEL_ID, RMS_NORM_EPS,
    ROPE_MAX_PERIOD,
};
use mlx_gen::adapters::AdaptableLinear;
use mlx_gen::quant::DEFAULT_GROUP_SIZE;
use mlx_gen::weights::Weights;
use mlx_gen::{AttentionPlan, Error, Result};
use mlx_layers::attention::{AttentionOp, AttnInputs, AttnPolicy};
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::mlp::{gelu_exact, silu};
use mlx_layers::norm::{layer_norm_no_affine, rms_norm_f32};
use mlx_layers::rope::{apply_rope, RopeDtype, RopeStyle, RopeTables, RotationAxes};
use mlx_layers::slice_axis;
use mlx_rs::ops::{add, multiply, split};
use mlx_rs::{Array, Dtype};

/// Materialize intermediate hidden states every `MATERIALIZE_BLOCK_INTERVAL` blocks and flush
/// MLX's Metal allocator cache every `CLEAR_CACHE_BLOCK_INTERVAL` blocks to keep lazy Metal
/// graphs and working memory bounded across all 50 visual DiT blocks (especially when `B > 1`)
/// and keep cooperative cancellation responsive.
const MATERIALIZE_BLOCK_INTERVAL: usize = 4;
const CLEAR_CACHE_BLOCK_INTERVAL: usize = 16;

fn load_linear_cast(w: &Weights, base: &str, bias: bool, dtype: Dtype) -> Result<AdaptableLinear> {
    let mut layer = mlx_gen::quant::lin(w, base, bias, DEFAULT_GROUP_SIZE)?;
    layer.cast_weights(dtype)?;
    Ok(layer)
}

fn require_shape(arr: &Array, expected: &[i32], name: &str) -> Result<()> {
    if arr.shape() != expected {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: tensor `{name}` has shape {:?}, expected {expected:?}",
            arr.shape()
        )));
    }
    Ok(())
}

fn build_rope_arrays(
    nt: usize,
    nh: usize,
    nw: usize,
    axes_dims: [usize; 3],
    scale_factor: [f32; 3],
) -> Result<(Array, Array)> {
    let (cos_vec, sin_vec) =
        build_rope_3d_cos_sin(nt, nh, nw, axes_dims, scale_factor, ROPE_MAX_PERIOD)?;
    let seq = (nt * nh * nw) as i32;
    let half = ((axes_dims[0] + axes_dims[1] + axes_dims[2]) / 2) as i32;
    Ok((
        Array::from_slice(&cos_vec, &[seq, half]),
        Array::from_slice(&sin_vec, &[seq, half]),
    ))
}

/// Block modulation source: either the pre-baked `[num_timesteps, 6 * model_dim]` table or the
/// unbaked FP32 `visual_modulation.out_layer` (`time_dim -> 9 * model_dim`).
enum BlockModulation {
    Baked(Array),
    Unbaked(AdaptableLinear),
}

/// Single `KandinskyImageSRBakedBlock` with pre-baked zero-text cross-attention bias table.
pub struct KandinskyImageSRBakedBlock {
    modulation: BlockModulation,
    to_query: AdaptableLinear,
    to_key: AdaptableLinear,
    to_value: AdaptableLinear,
    query_norm_weight: Array,
    key_norm_weight: Array,
    out_layer: AdaptableLinear,
    ff_in_layer: AdaptableLinear,
    ff_out_layer: AdaptableLinear,
    /// `[num_timesteps, model_dim]` FP32 pre-baked zero-text cross-attention bias.
    xattn_bias_table: Array,
    num_heads: i32,
    head_dim: i32,
    model_dim: i32,
}

impl KandinskyImageSRBakedBlock {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        config: &TransformerConfig,
        compute_dtype: Dtype,
    ) -> Result<Self> {
        let num_timesteps = config.baked_timesteps.len() as i32;
        let model_dim = config.model_dim as i32;
        let head_dim = config.head_dim() as i32;
        let num_heads = config.num_heads() as i32;

        let modulation = if config.baked_visual_modulation {
            let key = format!("{prefix}.visual_modulation_table");
            let table = w.require(&key)?.as_dtype(compute_dtype)?;
            require_shape(&table, &[num_timesteps, 6 * model_dim], &key)?;
            BlockModulation::Baked(table)
        } else {
            let key = format!("{prefix}.visual_modulation.out_layer");
            // Upstream `_keep_in_fp32_modules` keeps `visual_modulation` in FP32.
            let layer = load_linear_cast(w, &key, true, Dtype::Float32)?;
            BlockModulation::Unbaked(layer)
        };

        let sa = format!("{prefix}.self_attention");
        let to_query = load_linear_cast(w, &format!("{sa}.to_query"), true, compute_dtype)?;
        let to_key = load_linear_cast(w, &format!("{sa}.to_key"), true, compute_dtype)?;
        let to_value = load_linear_cast(w, &format!("{sa}.to_value"), true, compute_dtype)?;
        let out_layer = load_linear_cast(w, &format!("{sa}.out_layer"), true, compute_dtype)?;

        let q_norm_key = format!("{sa}.query_norm.weight");
        let k_norm_key = format!("{sa}.key_norm.weight");
        let query_norm_weight = w.require(&q_norm_key)?.as_dtype(compute_dtype)?;
        let key_norm_weight = w.require(&k_norm_key)?.as_dtype(compute_dtype)?;
        require_shape(&query_norm_weight, &[head_dim], &q_norm_key)?;
        require_shape(&key_norm_weight, &[head_dim], &k_norm_key)?;

        let ff = format!("{prefix}.feed_forward");
        let ff_in_layer = load_linear_cast(w, &format!("{ff}.in_layer"), false, compute_dtype)?;
        let ff_out_layer = load_linear_cast(w, &format!("{ff}.out_layer"), false, compute_dtype)?;

        let xattn_key = format!("{prefix}.xattn_bias_table");
        // Upstream `_keep_in_fp32_modules` keeps `xattn_bias_table` in FP32.
        let xattn_bias_table = w.require(&xattn_key)?.as_dtype(Dtype::Float32)?;
        require_shape(&xattn_bias_table, &[num_timesteps, model_dim], &xattn_key)?;

        Ok(Self {
            modulation,
            to_query,
            to_key,
            to_value,
            query_norm_weight,
            key_norm_weight,
            out_layer,
            ff_in_layer,
            ff_out_layer,
            xattn_bias_table,
            num_heads,
            head_dim,
            model_dim,
        })
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        match &self.modulation {
            BlockModulation::Baked(t) => out.push(t),
            BlockModulation::Unbaked(l) => out.extend(l.base_arrays()),
        }
        out.extend(self.to_query.base_arrays());
        out.extend(self.to_key.base_arrays());
        out.extend(self.to_value.base_arrays());
        out.push(&self.query_norm_weight);
        out.push(&self.key_norm_weight);
        out.extend(self.out_layer.base_arrays());
        out.extend(self.ff_in_layer.base_arrays());
        out.extend(self.ff_out_layer.base_arrays());
        out.push(&self.xattn_bias_table);
    }

    fn forward(
        &self,
        visual_embed: &Array,
        time_embed_f32: &Array,
        rope: RopeTables<'_>,
        timestep_index: usize,
        attention_plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        let in_dtype = visual_embed.dtype();
        let sh = visual_embed.shape();
        let (b, s) = (sh[0], sh[1]);

        let (sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate) = match &self.modulation {
            BlockModulation::Baked(table) => {
                // Slice row `timestep_index` -> `[1, 1, 6 * model_dim]`, broadcasts across B >= 1.
                let row = slice_axis(table, 0, timestep_index as i32, 1)?.expand_dims(1)?;
                let mut chunks = split(&row, 6, -1)?;
                let ff_gate = chunks.pop().unwrap();
                let ff_scale = chunks.pop().unwrap();
                let ff_shift = chunks.pop().unwrap();
                let sa_gate = chunks.pop().unwrap();
                let sa_scale = chunks.pop().unwrap();
                let sa_shift = chunks.pop().unwrap();
                (sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate)
            }
            BlockModulation::Unbaked(layer) => {
                // `visual_modulation(time_embed)` in FP32 -> `[1, 1, 9 * model_dim]`.
                // Middle 3 chunks (cross-attention params) are ignored in the baked block.
                let row = layer.forward(&silu(time_embed_f32)?)?.expand_dims(1)?;
                let mut chunks = split(&row, 9, -1)?;
                let ff_gate = chunks.pop().unwrap();
                let ff_scale = chunks.pop().unwrap();
                let ff_shift = chunks.pop().unwrap();
                let _ca_gate = chunks.pop().unwrap();
                let _ca_scale = chunks.pop().unwrap();
                let _ca_shift = chunks.pop().unwrap();
                let sa_gate = chunks.pop().unwrap();
                let sa_scale = chunks.pop().unwrap();
                let sa_shift = chunks.pop().unwrap();
                (sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate)
            }
        };

        // 1. Self-attention FP32 AdaLN: (layer_norm(x.f32) * (scale.f32 + 1.0) + shift.f32).type_as(x)
        let x_f32 = visual_embed.as_dtype(Dtype::Float32)?;
        let sa_normed = layer_norm_no_affine(&x_f32, LAYER_NORM_EPS)?;
        let sa_scale_p1 = add(&sa_scale.as_dtype(Dtype::Float32)?, Array::from_f32(1.0))?;
        let sa_in = add(
            &multiply(&sa_normed, &sa_scale_p1)?,
            &sa_shift.as_dtype(Dtype::Float32)?,
        )?
        .as_dtype(in_dtype)?;

        // 2. Self-attention: Q/K/V -> F32 QK RMSNorm -> F32 3D interleaved RoPE -> AttentionOp -> out
        let q = self
            .to_query
            .forward(&sa_in)?
            .reshape(&[b, s, self.num_heads, self.head_dim])?;
        let k = self
            .to_key
            .forward(&sa_in)?
            .reshape(&[b, s, self.num_heads, self.head_dim])?;
        let v = self
            .to_value
            .forward(&sa_in)?
            .reshape(&[b, s, self.num_heads, self.head_dim])?;

        let q = rms_norm_f32(&q, &self.query_norm_weight, RMS_NORM_EPS)?;
        let k = rms_norm_f32(&k, &self.key_norm_weight, RMS_NORM_EPS)?;

        let q = apply_rope(
            &q,
            rope,
            RopeStyle::AdjacentPair,
            RotationAxes::TokenMajor,
            None,
            RopeDtype::RestoreInput,
        )?;
        let k = apply_rope(
            &k,
            rope,
            RopeStyle::AdjacentPair,
            RotationAxes::TokenMajor,
            None,
            RopeDtype::RestoreInput,
        )?;

        let q = q.transpose_axes(&[0, 2, 1, 3])?;
        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;

        let attn = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v),
            AttnPolicy::dense().with_plan(attention_plan),
        )?;
        let attn = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, s, self.model_dim])?;
        let attn_out = self.out_layer.forward(&attn)?;

        // 3. Self-attention FP32 residual (matching upstream type_as round-trip).
        let after_sa = add(
            &x_f32,
            &multiply(
                &sa_gate.as_dtype(Dtype::Float32)?,
                &attn_out.as_dtype(Dtype::Float32)?,
            )?,
        )?
        .as_dtype(in_dtype)?;

        // 4. Baked zero-text cross-attention bias added in FP32.
        let baked_bias =
            slice_axis(&self.xattn_bias_table, 0, timestep_index as i32, 1)?.expand_dims(1)?;
        let after_bias =
            add(&after_sa.as_dtype(Dtype::Float32)?, &baked_bias)?.as_dtype(in_dtype)?;

        // 5. Feed-forward FP32 AdaLN.
        let x_ff_f32 = after_bias.as_dtype(Dtype::Float32)?;
        let ff_normed = layer_norm_no_affine(&x_ff_f32, LAYER_NORM_EPS)?;
        let ff_scale_p1 = add(&ff_scale.as_dtype(Dtype::Float32)?, Array::from_f32(1.0))?;
        let ff_in = add(
            &multiply(&ff_normed, &ff_scale_p1)?,
            &ff_shift.as_dtype(Dtype::Float32)?,
        )?
        .as_dtype(in_dtype)?;

        // 6. Feed-forward MLP: in_layer (no bias) -> exact erf GELU -> out_layer (no bias).
        let h = self.ff_in_layer.forward(&ff_in)?;
        let h = gelu_exact(&h)?;
        let ff_out = self.ff_out_layer.forward(&h)?;

        // 7. Feed-forward FP32 residual.
        Ok(add(
            &x_ff_f32,
            &multiply(
                &ff_gate.as_dtype(Dtype::Float32)?,
                &ff_out.as_dtype(Dtype::Float32)?,
            )?,
        )?
        .as_dtype(in_dtype)?)
    }
}

/// Final `Kandinsky5OutLayer`: FP32 AdaLN modulation (`shift` first, `scale` second) + linear
/// projection + channel-outermost unpatchify.
pub struct KandinskyImageSROutLayer {
    /// `out_layer.modulation.out_layer`: `time_dim -> 2 * model_dim` in FP32.
    modulation: AdaptableLinear,
    /// `out_layer.out_layer`: `model_dim -> pt * ph * pw * out_visual_dim` in `compute_dtype`.
    out_layer: AdaptableLinear,
    patch_size: [usize; 3],
    out_visual_dim: usize,
    model_dim: i32,
}

impl KandinskyImageSROutLayer {
    fn from_weights(w: &Weights, config: &TransformerConfig, compute_dtype: Dtype) -> Result<Self> {
        // Upstream `_keep_in_fp32_modules` keeps `out_layer.modulation` in FP32.
        let modulation =
            load_linear_cast(w, "out_layer.modulation.out_layer", true, Dtype::Float32)?;
        let out_layer = load_linear_cast(w, "out_layer.out_layer", true, compute_dtype)?;
        Ok(Self {
            modulation,
            out_layer,
            patch_size: config.patch_size,
            out_visual_dim: config.out_visual_dim,
            model_dim: config.model_dim as i32,
        })
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend(self.modulation.base_arrays());
        out.extend(self.out_layer.base_arrays());
    }

    fn forward(&self, visual_embed: &Array, time_embed_f32: &Array) -> Result<Array> {
        let in_dtype = visual_embed.dtype();
        // `shift, scale = torch.chunk(self.modulation(time_embed).unsqueeze(1), 2, dim=-1)`
        // Shift FIRST, scale SECOND!
        let mod_out = self.modulation.forward(&silu(time_embed_f32)?)?;
        let mut parts = split(&mod_out, 2, -1)?;
        let scale = parts.pop().unwrap().as_dtype(Dtype::Float32)?.reshape(&[
            1,
            1,
            1,
            1,
            self.model_dim,
        ])?;
        let shift = parts.pop().unwrap().as_dtype(Dtype::Float32)?.reshape(&[
            1,
            1,
            1,
            1,
            self.model_dim,
        ])?;

        let normed = layer_norm_no_affine(&visual_embed.as_dtype(Dtype::Float32)?, LAYER_NORM_EPS)?;
        let scale_p1 = add(&scale, Array::from_f32(1.0))?;
        let modulated = add(&multiply(&normed, &scale_p1)?, &shift)?.as_dtype(in_dtype)?;

        let x = self.out_layer.forward(&modulated)?;
        let sh = x.shape();
        let (b, nt, nh, nw) = (sh[0], sh[1], sh[2], sh[3]);
        let [pt, ph, pw] = [
            self.patch_size[0] as i32,
            self.patch_size[1] as i32,
            self.patch_size[2] as i32,
        ];
        let out_c = self.out_visual_dim as i32;

        // Unpatchify: channel OUTERMOST `(out_c, pt, ph, pw)` -> permute `(0,1,5,2,6,3,7,4)`.
        Ok(x.reshape(&[b, nt, nh, nw, out_c, pt, ph, pw])?
            .transpose_axes(&[0, 1, 5, 2, 6, 3, 7, 4])?
            .reshape(&[b, nt * pt, nh * ph, nw * pw, out_c])?)
    }
}

/// Native MLX `KandinskyImageSRBakedTransformer3DModel`.
pub struct KandinskyImageSRBakedTransformer3DModel {
    config: TransformerConfig,
    compute_dtype: Dtype,
    scale_factor: [f32; 3],
    visual_in_layer: AdaptableLinear,
    blocks: Vec<KandinskyImageSRBakedBlock>,
    out_layer: KandinskyImageSROutLayer,
    /// `[num_timesteps, time_dim]` FP32 pre-baked time+pooled-text embedding table.
    time_embed_table: Array,
    /// Precomputed F32 `(cos, sin)` `[S, head_dim/2]` for `baked_latent_size` when configured.
    cached_rope: Option<(usize, usize, Array, Array)>,
}

impl KandinskyImageSRBakedTransformer3DModel {
    /// Load `KandinskyImageSRBakedTransformer3DModel` from `w` under `config`.
    pub fn from_weights(
        w: &Weights,
        config: TransformerConfig,
        scale_factor: [f32; 3],
        compute_dtype: Dtype,
    ) -> Result<Self> {
        config.validate()?;
        if !matches!(compute_dtype, Dtype::Bfloat16 | Dtype::Float32) {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: transformer compute_dtype must be Bfloat16 or Float32, got {compute_dtype:?}"
            )));
        }
        let num_timesteps = config.baked_timesteps.len() as i32;
        let time_dim = config.time_dim as i32;

        let time_embed_table = w.require("time_embed_table")?.as_dtype(Dtype::Float32)?;
        require_shape(
            &time_embed_table,
            &[num_timesteps, time_dim],
            "time_embed_table",
        )?;

        let visual_in_layer =
            load_linear_cast(w, "visual_embeddings.in_layer", true, compute_dtype)?;

        let mut blocks = Vec::with_capacity(config.num_visual_blocks);
        for idx in 0..config.num_visual_blocks {
            let prefix = format!("visual_transformer_blocks.{idx}");
            blocks.push(KandinskyImageSRBakedBlock::from_weights(
                w,
                &prefix,
                &config,
                compute_dtype,
            )?);
        }

        let out_layer = KandinskyImageSROutLayer::from_weights(w, &config, compute_dtype)?;

        let cached_rope = if let Some(latent) = config.baked_latent_size {
            let nh = latent / config.patch_size[1];
            let nw = latent / config.patch_size[2];
            let (cos_arr, sin_arr) = build_rope_arrays(1, nh, nw, config.axes_dims, scale_factor)?;
            Some((nh, nw, cos_arr, sin_arr))
        } else {
            None
        };

        let model = Self {
            config,
            compute_dtype,
            scale_factor,
            visual_in_layer,
            blocks,
            out_layer,
            time_embed_table,
            cached_rope,
        };
        model.materialize_weights()?;
        Ok(model)
    }

    /// Materialize all transformer parameters and cached RoPE tables via [`MlxExecPolicy`].
    pub fn materialize_weights(&self) -> Result<()> {
        let mut arrays: Vec<&Array> = Vec::new();
        arrays.push(&self.time_embed_table);
        arrays.extend(self.visual_in_layer.base_arrays());
        for block in &self.blocks {
            block.collect_arrays(&mut arrays);
        }
        self.out_layer.collect_arrays(&mut arrays);
        if let Some((_, _, cos_arr, sin_arr)) = &self.cached_rope {
            arrays.push(cos_arr);
            arrays.push(sin_arr);
        }
        let policy = MlxExecPolicy::new();
        policy.materialize_pending_loads(arrays.iter().copied())?;
        policy.materialize_all(arrays)?;
        Ok(())
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn compute_dtype(&self) -> Dtype {
        self.compute_dtype
    }

    /// Forward pass for `hidden_states` of shape `[B, T, H, W, C_in]` (with `T = 1`) at a resolved
    /// `timestep_index` in `0..config.baked_timesteps.len()`.
    pub fn forward(
        &self,
        hidden_states: &Array,
        timestep_index: usize,
        attention_plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        if attention_plan.is_cancelled() {
            return Err(Error::Canceled);
        }
        if timestep_index >= self.config.baked_timesteps.len() {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: timestep_index {timestep_index} out of range for {} baked timesteps",
                self.config.baked_timesteps.len()
            )));
        }
        let sh = hidden_states.shape();
        if sh.len() != 5 {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: transformer expects rank-5 hidden_states [B, T, H, W, C], got {sh:?}"
            )));
        }
        let (b, t, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let expected_c = self.config.visual_embed_dim() as i32;
        if b <= 0 || t <= 0 || h <= 0 || w <= 0 || c != expected_c {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: invalid hidden_states shape {sh:?} (expected positive B/T/H/W and C={expected_c})"
            )));
        }
        if let Some(baked_size) = self.config.baked_latent_size {
            let baked = baked_size as i32;
            if h != baked || w != baked {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: baked transformer expects {baked}x{baked} latents, got {h}x{w}"
                )));
            }
        }
        let [pt, ph, pw] = [
            self.config.patch_size[0] as i32,
            self.config.patch_size[1] as i32,
            self.config.patch_size[2] as i32,
        ];
        if t % pt != 0 || h % ph != 0 || w % pw != 0 {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: hidden_states spatial shape ({t}, {h}, {w}) not divisible by patch_size ({pt}, {ph}, {pw})"
            )));
        }

        let (nt, nh, nw) = (t / pt, h / ph, w / pw);
        let x_in = if hidden_states.dtype() == self.compute_dtype {
            hidden_states.clone()
        } else {
            hidden_states.as_dtype(self.compute_dtype)?
        };

        // 1. Patchify: channel INNERMOST `(pt, ph, pw, C)`.
        let patch_dim = pt * ph * pw * c;
        let patches = x_in
            .reshape(&[b, nt, pt, nh, ph, nw, pw, c])?
            .transpose_axes(&[0, 1, 3, 5, 2, 4, 6, 7])?
            .reshape(&[b, nt, nh, nw, patch_dim])?;
        let visual_embed = self.visual_in_layer.forward(&patches)?;

        // 2. Flatten spatial tokens (`fractal_flatten(..., block_mask=False)`).
        let seq_len = nt * nh * nw;
        let model_dim = self.config.model_dim as i32;
        let mut hidden = visual_embed.reshape(&[b, seq_len, model_dim])?;

        // 3. Lookup scalar timestep embedding `[1, time_dim]` in FP32.
        let time_embed_f32 = slice_axis(&self.time_embed_table, 0, timestep_index as i32, 1)?;

        // 4. Fetch cached or freshly built 3D RoPE `(cos, sin)` tables `[S, head_dim/2]` in F32.
        let dynamic_rope;
        let rope_tables = match &self.cached_rope {
            Some((ch, cw, cos_arr, sin_arr))
                if nt == 1 && *ch == nh as usize && *cw == nw as usize =>
            {
                RopeTables::new(cos_arr, sin_arr)
            }
            _ => {
                dynamic_rope = build_rope_arrays(
                    nt as usize,
                    nh as usize,
                    nw as usize,
                    self.config.axes_dims,
                    self.scale_factor,
                )?;
                RopeTables::new(&dynamic_rope.0, &dynamic_rope.1)
            }
        };

        // 5. Run all visual DiT blocks with periodic MlxExecPolicy materialization + cancel checks.
        let policy = MlxExecPolicy::new();
        for (idx, block) in self.blocks.iter().enumerate() {
            if attention_plan.is_cancelled() {
                return Err(Error::Canceled);
            }
            hidden = block.forward(
                &hidden,
                &time_embed_f32,
                rope_tables,
                timestep_index,
                attention_plan,
            )?;
            if (idx + 1) % MATERIALIZE_BLOCK_INTERVAL == 0 && idx + 1 < self.blocks.len() {
                policy.materialize(&hidden)?;
                if (idx + 1) % CLEAR_CACHE_BLOCK_INTERVAL == 0 {
                    mlx_rs::memory::clear_cache();
                }
            }
        }
        if attention_plan.is_cancelled() {
            return Err(Error::Canceled);
        }

        // 6. Unflatten spatial tokens -> OutLayer + channel-outermost unpatchify.
        let grid = hidden.reshape(&[b, nt, nh, nw, model_dim])?;
        let output = self.out_layer.forward(&grid, &time_embed_f32)?;
        Ok(output)
    }

    /// Resolve `timestep` against `config.baked_timesteps` and run [`Self::forward`].
    pub fn forward_for_timestep(
        &self,
        hidden_states: &Array,
        timestep: f32,
        attention_plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        let (_, idx) = self.config.find_baked_timestep_index(timestep)?;
        self.forward(hidden_states, idx, attention_plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn tiny_config(baked_visual_modulation: bool) -> TransformerConfig {
        TransformerConfig {
            class_name: Some("KandinskyImageSRBakedTransformer3DModel".into()),
            diffusers_version: Some("0.41.0".into()),
            attention_type: "regular".into(),
            axes_dims: [2, 2, 2],
            baked_latent_size: Some(4),
            baked_timesteps: vec![0.1, 0.15, 0.2],
            ff_dim: 24,
            in_visual_dim: 2,
            model_dim: 12,
            num_visual_blocks: 2,
            out_visual_dim: 2,
            patch_size: [1, 2, 2],
            time_dim: 8,
            visual_cond: false,
            baked_visual_modulation,
        }
    }

    fn det_tensor(shape: &[i32], seed: u64, scale: f32) -> Array {
        let count: usize = shape.iter().map(|&d| d as usize).product();
        let mut data = Vec::with_capacity(count);
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        for _ in 0..count {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            data.push(u * scale);
        }
        Array::from_slice(&data, shape)
    }

    fn build_tiny_weights(
        cfg: &TransformerConfig,
        bake_from_unbaked: bool,
    ) -> HashMap<String, Array> {
        let mut map = HashMap::new();
        let nt = cfg.baked_timesteps.len() as i32;
        let td = cfg.time_dim as i32;
        let md = cfg.model_dim as i32;
        let ff = cfg.ff_dim as i32;
        let hd = cfg.head_dim() as i32;
        let patch_in =
            (cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2] * cfg.visual_embed_dim())
                as i32;
        let patch_out =
            (cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2] * cfg.out_visual_dim) as i32;

        let time_table = det_tensor(&[nt, td], 11, 0.5);
        map.insert("time_embed_table".into(), time_table.clone());
        map.insert(
            "visual_embeddings.in_layer.weight".into(),
            det_tensor(&[md, patch_in], 12, 0.25),
        );
        map.insert(
            "visual_embeddings.in_layer.bias".into(),
            det_tensor(&[md], 13, 0.05),
        );
        map.insert(
            "out_layer.modulation.out_layer.weight".into(),
            det_tensor(&[2 * md, td], 14, 0.15),
        );
        map.insert(
            "out_layer.modulation.out_layer.bias".into(),
            det_tensor(&[2 * md], 15, 0.02),
        );
        map.insert(
            "out_layer.out_layer.weight".into(),
            det_tensor(&[patch_out, md], 16, 0.25),
        );
        map.insert(
            "out_layer.out_layer.bias".into(),
            det_tensor(&[patch_out], 17, 0.05),
        );

        let silu_time = silu(&time_table).unwrap();
        for i in 0..cfg.num_visual_blocks {
            let p = format!("visual_transformer_blocks.{i}");
            let base = (i as u64 + 1) * 100;
            let vm_w = det_tensor(&[9 * md, td], base + 1, 0.12);
            let vm_b = det_tensor(&[9 * md], base + 2, 0.02);
            if bake_from_unbaked {
                let full_mod = mlx_gen::nn::linear(&silu_time, &vm_w, &vm_b).unwrap();
                let parts = split(&full_mod, 3, -1).unwrap();
                let baked = mlx_rs::ops::concatenate_axis(&[&parts[0], &parts[2]], -1).unwrap();
                map.insert(format!("{p}.visual_modulation_table"), baked);
            } else {
                map.insert(format!("{p}.visual_modulation.out_layer.weight"), vm_w);
                map.insert(format!("{p}.visual_modulation.out_layer.bias"), vm_b);
            }
            for (j, proj) in ["to_query", "to_key", "to_value", "out_layer"]
                .iter()
                .enumerate()
            {
                map.insert(
                    format!("{p}.self_attention.{proj}.weight"),
                    det_tensor(&[md, md], base + 10 + j as u64 * 2, 0.2),
                );
                map.insert(
                    format!("{p}.self_attention.{proj}.bias"),
                    det_tensor(&[md], base + 11 + j as u64 * 2, 0.03),
                );
            }
            map.insert(
                format!("{p}.self_attention.query_norm.weight"),
                Array::ones::<f32>(&[hd]).unwrap(),
            );
            map.insert(
                format!("{p}.self_attention.key_norm.weight"),
                Array::ones::<f32>(&[hd]).unwrap(),
            );
            map.insert(
                format!("{p}.feed_forward.in_layer.weight"),
                det_tensor(&[ff, md], base + 30, 0.2),
            );
            map.insert(
                format!("{p}.feed_forward.out_layer.weight"),
                det_tensor(&[md, ff], base + 31, 0.2),
            );
            map.insert(
                format!("{p}.xattn_bias_table"),
                det_tensor(&[nt, md], base + 40, 0.08),
            );
        }
        map
    }

    #[test]
    fn rope_3d_arrays_match_expected_shape_for_baked_grid() {
        let (cos_arr, sin_arr) =
            build_rope_arrays(1, 64, 64, [32, 48, 48], [1.0, 1.0, 1.0]).unwrap();
        assert_eq!(cos_arr.shape(), &[4096, 64]);
        assert_eq!(sin_arr.shape(), &[4096, 64]);
        assert_eq!(cos_arr.dtype(), Dtype::Float32);
        assert_eq!(sin_arr.dtype(), Dtype::Float32);
    }

    #[test]
    fn from_weights_rejects_missing_required_tables() {
        let cfg = tiny_config(true);
        let empty = Weights::from_map(HashMap::new());
        assert!(KandinskyImageSRBakedTransformer3DModel::from_weights(
            &empty,
            cfg,
            [1.0, 1.0, 1.0],
            Dtype::Bfloat16,
        )
        .is_err());
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn synthetic_tiny_baked_transformer_and_pipeline_parity() {
        let policy = MlxExecPolicy::new();

        // 1. Compare unbaked `visual_modulation` vs baked `visual_modulation_table` in F32.
        let cfg_unbaked = tiny_config(false);
        let cfg_baked = tiny_config(true);
        let w_unbaked = Weights::from_map(build_tiny_weights(&cfg_unbaked, false));
        let w_baked = Weights::from_map(build_tiny_weights(&cfg_baked, true));

        let m_unbaked = KandinskyImageSRBakedTransformer3DModel::from_weights(
            &w_unbaked,
            cfg_unbaked,
            [1.0, 1.0, 1.0],
            Dtype::Float32,
        )
        .unwrap();
        let m_baked = KandinskyImageSRBakedTransformer3DModel::from_weights(
            &w_baked,
            cfg_baked.clone(),
            [1.0, 1.0, 1.0],
            Dtype::Float32,
        )
        .unwrap();

        let tile0 = det_tensor(&[1, 1, 4, 4, 2], 501, 0.7);
        let tile1 = det_tensor(&[1, 1, 4, 4, 2], 502, 0.7);

        let out_unbaked = m_unbaked
            .forward_for_timestep(&tile0, 0.15, AttentionPlan::UNBOUNDED)
            .unwrap();
        let out_baked = m_baked
            .forward_for_timestep(&tile0, 0.15, AttentionPlan::UNBOUNDED)
            .unwrap();
        policy.materialize_all([&out_unbaked, &out_baked]).unwrap();

        assert_eq!(out_unbaked.shape(), &[1, 1, 4, 4, 2]);
        assert_eq!(out_baked.shape(), &[1, 1, 4, 4, 2]);

        let u_vals: Vec<f32> = out_unbaked
            .reshape(&[-1])
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        let b_vals: Vec<f32> = out_baked.reshape(&[-1]).unwrap().as_slice::<f32>().to_vec();
        assert!(u_vals.iter().all(|v| v.is_finite()));
        assert!(b_vals.iter().all(|v| v.is_finite()));
        let max_baked_diff = u_vals
            .iter()
            .zip(&b_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_baked_diff < 1e-5,
            "baked vs unbaked modulation parity exceeded 1e-5: {max_baked_diff:.3e}"
        );

        // 2. Verify tile_batch_size=2 vs tile_batch_size=1 parity in BF16 (the shipping dtype).
        let w_baked_bf16 = Weights::from_map(build_tiny_weights(&cfg_baked, true));
        let m_bf16 = KandinskyImageSRBakedTransformer3DModel::from_weights(
            &w_baked_bf16,
            cfg_baked,
            [1.0, 1.0, 1.0],
            Dtype::Bfloat16,
        )
        .unwrap();
        let single0 = m_bf16
            .forward_for_timestep(&tile0, 0.15, AttentionPlan::UNBOUNDED)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        let single1 = m_bf16
            .forward_for_timestep(&tile1, 0.15, AttentionPlan::UNBOUNDED)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        let batched_in = mlx_rs::ops::concatenate_axis(&[&tile0, &tile1], 0).unwrap();
        let batched_out = m_bf16
            .forward_for_timestep(&batched_in, 0.15, AttentionPlan::UNBOUNDED)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        policy
            .materialize_all([&single0, &single1, &batched_out])
            .unwrap();
        assert_eq!(batched_out.shape(), &[2, 1, 4, 4, 2]);
        let expected_cat = mlx_rs::ops::concatenate_axis(&[&single0, &single1], 0).unwrap();
        policy.materialize(&expected_cat).unwrap();
        let e_vals: Vec<f32> = expected_cat
            .reshape(&[-1])
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        let bat_vals: Vec<f32> = batched_out
            .reshape(&[-1])
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        assert!(bat_vals.iter().all(|v| v.is_finite()));
        let max_batch_diff = e_vals
            .iter()
            .zip(&bat_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_batch_diff < 2e-2,
            "BF16 batch=2 vs batch=1 parity diverged: {max_batch_diff:.3e}"
        );

        // 3. Verify one_step_t=0.15 matches x2 creativity=4 (`CREATIVITY_TIMESTEPS_X2[4] == 0.15`).
        let via_index = m_bf16
            .forward(&tile0, 1, AttentionPlan::UNBOUNDED)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        let via_creativity_t = m_bf16
            .forward_for_timestep(
                &tile0,
                gen_core_kandinsky_imagesr::CREATIVITY_TIMESTEPS_X2[4],
                AttentionPlan::UNBOUNDED,
            )
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        policy
            .materialize_all([&via_index, &via_creativity_t])
            .unwrap();
        assert_eq!(
            via_index.reshape(&[-1]).unwrap().as_slice::<f32>(),
            via_creativity_t.reshape(&[-1]).unwrap().as_slice::<f32>()
        );

        // 4. Verify unbaked timestep is explicitly rejected.
        assert!(m_bf16
            .forward_for_timestep(&tile0, 0.123, AttentionPlan::UNBOUNDED)
            .is_err());

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::synthetic_tiny_baked_transformer_and_pipeline_parity"
        );
    }
}
