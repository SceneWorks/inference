//! Backend-generic `SupraDiT` graph (`SGA Pilot A`, `SW-7023`) shared by `mlx-gen-supra2` and
//! `candle-gen-supra2`.
//!
//! Patchify → `x_embed` + learned `pos_embed`; sinusoidal timestep features (host-side, shared via
//! [`gen_core_checkpoint::supra2::timestep_features`]) → `t_embed` MLP; `ctx_proj` of Flan-T5
//! context; `depth` × [AdaLN-Zero self-attention, **unmodulated** cross-attention masked by the
//! text attention mask, AdaLN-Zero MLP]; AdaLN final layer; unpatchify.

use gen_backend::{ActivationKind, LayerBackend, NormDtype, PatchOrder};
use gen_core::error::Error as CoreError;
use gen_core_checkpoint::supra2::{timestep_features, Supra2Config};

/// LayerNorm epsilon matching the frozen upstream `SupraDiT` checkpoint.
pub const LN_EPS: f64 = 1e-6;

/// Transformer block layer projections supplied by the backend weight loader.
pub struct SupraBlockParts<L> {
    pub qkv: L,
    pub self_proj: L,
    pub q: L,
    pub kv: L,
    pub cross_proj: L,
    pub mlp0: L,
    pub mlp2: L,
    pub adaln: L,
}

/// Complete denoiser projections and learned position embedding supplied by the backend weight
/// loader.
pub struct SupraDitParts<B: LayerBackend> {
    pub config: Supra2Config,
    pub device: B::Device,
    pub x_embed: B::Linear,
    pub pos_embed: B::Tensor,
    pub t_mlp0: B::Linear,
    pub t_mlp2: B::Linear,
    pub ctx_proj: B::Linear,
    pub blocks: Vec<SupraBlockParts<B::Linear>>,
    pub final_linear: B::Linear,
    pub final_adaln: B::Linear,
}

struct Block<B: LayerBackend> {
    qkv: B::Linear,
    self_proj: B::Linear,
    q: B::Linear,
    kv: B::Linear,
    cross_proj: B::Linear,
    mlp0: B::Linear,
    mlp2: B::Linear,
    adaln: B::Linear,
    heads: usize,
}

impl<B: LayerBackend> Block<B> {
    fn from_parts(parts: SupraBlockParts<B::Linear>, heads: usize) -> Self {
        Self {
            qkv: parts.qkv,
            self_proj: parts.self_proj,
            q: parts.q,
            kv: parts.kv,
            cross_proj: parts.cross_proj,
            mlp0: parts.mlp0,
            mlp2: parts.mlp2,
            adaln: parts.adaln,
            heads,
        }
    }

    fn run(
        &self,
        b: &B,
        x: &B::Tensor,
        c: &B::Tensor,
        ctx: &B::Tensor,
        mask: &B::Tensor,
    ) -> Result<B::Tensor, B::Error> {
        run_block_linears_with_sdpa(
            b,
            &self.qkv,
            &self.self_proj,
            &self.q,
            &self.kv,
            &self.cross_proj,
            &self.mlp0,
            &self.mlp2,
            &self.adaln,
            self.heads,
            x,
            c,
            ctx,
            mask,
            &mut |q, k, v, m| b.sdpa_bhsd(q, k, v, None, m),
        )
    }

    fn run_with_sdpa<S>(
        &self,
        b: &B,
        x: &B::Tensor,
        c: &B::Tensor,
        ctx: &B::Tensor,
        mask: &B::Tensor,
        sdpa: &mut S,
    ) -> Result<B::Tensor, B::Error>
    where
        S: FnMut(
            &B::Tensor,
            &B::Tensor,
            &B::Tensor,
            Option<&B::Tensor>,
        ) -> Result<B::Tensor, B::Error>,
    {
        run_block_linears_with_sdpa(
            b,
            &self.qkv,
            &self.self_proj,
            &self.q,
            &self.kv,
            &self.cross_proj,
            &self.mlp0,
            &self.mlp2,
            &self.adaln,
            self.heads,
            x,
            c,
            ctx,
            mask,
            sdpa,
        )
    }
}

/// Execute one [`SupraBlockParts`] through an explicit SDPA implementation (used by streamed
/// block execution and budgeted attention without duplicating block math).
#[allow(clippy::too_many_arguments)]
pub fn run_block_parts_with_sdpa<B: LayerBackend, S>(
    b: &B,
    parts: &SupraBlockParts<B::Linear>,
    heads: usize,
    x: &B::Tensor,
    c: &B::Tensor,
    ctx: &B::Tensor,
    mask: &B::Tensor,
    sdpa: &mut S,
) -> Result<B::Tensor, B::Error>
where
    S: FnMut(&B::Tensor, &B::Tensor, &B::Tensor, Option<&B::Tensor>) -> Result<B::Tensor, B::Error>,
{
    run_block_linears_with_sdpa(
        b,
        &parts.qkv,
        &parts.self_proj,
        &parts.q,
        &parts.kv,
        &parts.cross_proj,
        &parts.mlp0,
        &parts.mlp2,
        &parts.adaln,
        heads,
        x,
        c,
        ctx,
        mask,
        sdpa,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_block_linears_with_sdpa<B: LayerBackend, S>(
    b: &B,
    qkv_lin: &B::Linear,
    self_proj: &B::Linear,
    q_lin: &B::Linear,
    kv_lin: &B::Linear,
    cross_proj: &B::Linear,
    mlp0: &B::Linear,
    mlp2: &B::Linear,
    adaln: &B::Linear,
    heads: usize,
    x: &B::Tensor,
    c: &B::Tensor,
    ctx: &B::Tensor,
    mask: &B::Tensor,
    sdpa: &mut S,
) -> Result<B::Tensor, B::Error>
where
    S: FnMut(&B::Tensor, &B::Tensor, &B::Tensor, Option<&B::Tensor>) -> Result<B::Tensor, B::Error>,
{
    let m = b.modulation_project(adaln, c, 6)?;
    let (shift_sa, scale_sa, gate_sa, shift_mlp, scale_mlp, gate_mlp) =
        (&m[0], &m[1], &m[2], &m[3], &m[4], &m[5]);

    // Self-attention (no mask), AdaLN-Zero gated.
    let y = b.adaln_layer_no_affine(x, shift_sa, scale_sa, LN_EPS, NormDtype::Native)?;
    let qkv = b.apply_linear(qkv_lin, &y)?;
    let [q, k, v] = b.split_qkv(&qkv, heads)?;
    let attn = b.merge_heads(&sdpa(&q, &k, &v, None)?)?;
    let self_out = b.apply_linear(self_proj, &attn)?;
    let x = b.gated_residual(x, gate_sa, &self_out)?;

    // Cross-attention on the text context: plain LayerNorm, no modulation, no gate.
    let normed = b.layer_norm_no_affine(&x, LN_EPS, NormDtype::Native)?;
    let q = b.split_heads(&b.apply_linear(q_lin, &normed)?, heads)?;
    let [k, v] = b.split_kv(&b.apply_linear(kv_lin, ctx)?, heads)?;
    let cross = b.merge_heads(&sdpa(&q, &k, &v, Some(mask))?)?;
    let x = b.add(&x, &b.apply_linear(cross_proj, &cross)?)?;

    // MLP, AdaLN-Zero gated.
    let y = b.adaln_layer_no_affine(&x, shift_mlp, scale_mlp, LN_EPS, NormDtype::Native)?;
    let y = b.feed_forward(mlp0, mlp2, &y, ActivationKind::GeluTanh)?;
    b.gated_residual(&x, gate_mlp, &y)
}

/// Backend-generic Supra2 rectified-flow denoiser graph.
pub struct SupraDit<B: LayerBackend> {
    backend: B,
    config: Supra2Config,
    device: B::Device,
    x_embed: B::Linear,
    pos_embed: B::Tensor,
    t_mlp0: B::Linear,
    t_mlp2: B::Linear,
    ctx_proj: B::Linear,
    blocks: Vec<Block<B>>,
    final_linear: B::Linear,
    final_adaln: B::Linear,
}

impl<B: LayerBackend> SupraDit<B> {
    /// Construct from pre-validated backend linear layers and position embedding.
    pub fn from_parts(backend: B, parts: SupraDitParts<B>) -> Result<Self, B::Error> {
        Self::from_parts_inner(backend, parts, false)
    }

    /// Construct a streamed-block denoiser (only stem and final head resident; blocks are driven
    /// through [`Self::forward_with_blocks`]).
    pub fn from_parts_streamed(backend: B, parts: SupraDitParts<B>) -> Result<Self, B::Error> {
        Self::from_parts_inner(backend, parts, true)
    }

    fn from_parts_inner(
        backend: B,
        parts: SupraDitParts<B>,
        streamed: bool,
    ) -> Result<Self, B::Error> {
        let pos_dims = backend.dims(&parts.pos_embed)?;
        let expected_pos = [1, parts.config.num_tokens(), parts.config.d_model];
        if pos_dims.as_slice() != expected_pos {
            return Err(CoreError::Msg(format!(
                "supra2: pos_embed shape {pos_dims:?} does not match the geometry"
            ))
            .into());
        }
        if !streamed && parts.blocks.len() != parts.config.depth {
            return Err(CoreError::Msg(format!(
                "supra2: expected {} transformer blocks, got {}",
                parts.config.depth,
                parts.blocks.len()
            ))
            .into());
        }
        Ok(Self {
            backend,
            config: parts.config,
            device: parts.device,
            x_embed: parts.x_embed,
            pos_embed: parts.pos_embed,
            t_mlp0: parts.t_mlp0,
            t_mlp2: parts.t_mlp2,
            ctx_proj: parts.ctx_proj,
            blocks: parts
                .blocks
                .into_iter()
                .map(|blk| Block::from_parts(blk, parts.config.num_heads))
                .collect(),
            final_linear: parts.final_linear,
            final_adaln: parts.final_adaln,
        })
    }

    /// Construct by invoking `load_linear(prefix, [out, in])` for each upstream-named layer in
    /// exact geometry order, validating `pos_embed` shape `[1, num_tokens, d_model]`.
    pub fn from_linear_loader<F>(
        backend: B,
        config: Supra2Config,
        device: B::Device,
        pos_embed: B::Tensor,
        mut load_linear: F,
    ) -> Result<Self, B::Error>
    where
        F: FnMut(&str, [usize; 2]) -> Result<B::Linear, B::Error>,
    {
        let pos_dims = backend.dims(&pos_embed)?;
        let d = config.d_model;
        if pos_dims.as_slice() != [1, config.num_tokens(), d] {
            return Err(CoreError::Msg(format!(
                "supra2: pos_embed shape {pos_dims:?} does not match the geometry"
            ))
            .into());
        }

        let x_embed = load_linear("x_embed", [d, config.patch_dim()])?;
        let t_mlp0 = load_linear("t_embed.mlp.0", [d, config.freq_dim])?;
        let t_mlp2 = load_linear("t_embed.mlp.2", [d, d])?;
        let ctx_proj = load_linear("ctx_proj", [d, config.ctx_dim])?;
        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            let p = |s: &str| format!("blocks.{i}.{s}");
            blocks.push(SupraBlockParts {
                qkv: load_linear(&p("self_attn.qkv"), [3 * d, d])?,
                self_proj: load_linear(&p("self_attn.proj"), [d, d])?,
                q: load_linear(&p("cross_attn.q"), [d, d])?,
                kv: load_linear(&p("cross_attn.kv"), [2 * d, d])?,
                cross_proj: load_linear(&p("cross_attn.proj"), [d, d])?,
                mlp0: load_linear(&p("mlp.0"), [config.mlp_hidden, d])?,
                mlp2: load_linear(&p("mlp.2"), [d, config.mlp_hidden])?,
                adaln: load_linear(&p("adaln.1"), [6 * d, d])?,
            });
        }
        let final_linear = load_linear("final.linear", [config.patch_dim(), d])?;
        let final_adaln = load_linear("final.adaln.1", [2 * d, d])?;

        Self::from_parts(
            backend,
            SupraDitParts {
                config,
                device,
                x_embed,
                pos_embed,
                t_mlp0,
                t_mlp2,
                ctx_proj,
                blocks,
                final_linear,
                final_adaln,
            },
        )
    }

    /// Borrow the underlying backend adapter.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Model geometry configuration.
    pub fn config(&self) -> &Supra2Config {
        &self.config
    }

    /// Device on which the position embedding and model parameters reside.
    pub fn device(&self) -> &B::Device {
        &self.device
    }

    /// Host sinusoidal features for a batch of timesteps → `[B, freq_dim]` on [`Self::device`].
    pub fn timestep_features(&self, t: &[f32]) -> Result<B::Tensor, B::Error> {
        let f = self.config.freq_dim;
        let host: Vec<f32> = t.iter().flat_map(|&t| timestep_features(t, f)).collect();
        self.backend
            .tensor_from_f32(&host, &[t.len(), f], &self.device)
    }

    /// Additive cross-attention mask `[B, 1, 1, M]` from a `0/1` text mask (`1` = attend, as
    /// upstream's boolean `scaled_dot_product_attention` mask).
    pub fn additive_mask(
        backend: &B,
        mask01: &[f32],
        batch: usize,
        len: usize,
        device: &B::Device,
    ) -> Result<B::Tensor, B::Error> {
        if mask01.len() != batch * len {
            return Err(CoreError::Msg(format!(
                "supra2: mask has {} values, expected {batch}×{len}",
                mask01.len()
            ))
            .into());
        }
        let data: Vec<f32> = mask01
            .iter()
            .map(|&m| if m != 0.0 { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        backend.tensor_from_f32(&data, &[batch, 1, 1, len], device)
    }

    /// Velocity `v(z, t | ctx)`: `z` NCHW `[B, C, S, S]` f32, `t_features` `[B, freq_dim]`,
    /// `ctx` `[B, M, ctx_dim]`, `mask` additive `[B, 1, 1, M]` → `[B, C, S, S]`.
    pub fn forward(
        &self,
        z: &B::Tensor,
        t_features: &B::Tensor,
        ctx: &B::Tensor,
        mask: &B::Tensor,
    ) -> Result<B::Tensor, B::Error> {
        let b = &self.backend;
        self.forward_with_blocks(z, t_features, ctx, mask, |mut x, cond, ctx, mask| {
            for block in &self.blocks {
                x = block.run(b, &x, cond, ctx, mask)?;
            }
            Ok(x)
        })
    }

    /// Resident forward using a custom SDPA callback (e.g., request-scoped attention chunking).
    pub fn forward_with_sdpa<S>(
        &self,
        z: &B::Tensor,
        t_features: &B::Tensor,
        ctx: &B::Tensor,
        mask: &B::Tensor,
        mut sdpa: S,
    ) -> Result<B::Tensor, B::Error>
    where
        S: FnMut(
            &B::Tensor,
            &B::Tensor,
            &B::Tensor,
            Option<&B::Tensor>,
        ) -> Result<B::Tensor, B::Error>,
    {
        let b = &self.backend;
        self.forward_with_blocks(z, t_features, ctx, mask, |mut x, cond, ctx, mask| {
            for block in &self.blocks {
                x = block.run_with_sdpa(b, &x, cond, ctx, mask, &mut sdpa)?;
            }
            Ok(x)
        })
    }

    /// Forward with caller-driven block execution (used by streamed `BlockStack` execution).
    pub fn forward_with_blocks<F>(
        &self,
        z: &B::Tensor,
        t_features: &B::Tensor,
        ctx: &B::Tensor,
        mask: &B::Tensor,
        run_blocks: F,
    ) -> Result<B::Tensor, B::Error>
    where
        F: FnOnce(B::Tensor, &B::Tensor, &B::Tensor, &B::Tensor) -> Result<B::Tensor, B::Error>,
    {
        let b = &self.backend;
        let c = &self.config;
        let dims = b.dims(z)?;
        if dims.len() != 4 {
            return Err(CoreError::Msg(format!(
                "supra2: expected 4-D latent [B, C, H, W], got {dims:?}"
            ))
            .into());
        }
        let (ch, hh, ww) = (dims[1], dims[2], dims[3]);
        let p = c.patch;
        let (h, w) = (hh / p, ww / p);

        let x = b.patchify_2d(z, p, PatchOrder::ChannelFirst)?;
        let x = b.add(&b.apply_linear(&self.x_embed, &x)?, &self.pos_embed)?;
        let cond = b.apply_linear(
            &self.t_mlp2,
            &b.silu(&b.apply_linear(&self.t_mlp0, t_features)?)?,
        )?;
        let ctx = b.apply_linear(&self.ctx_proj, ctx)?;
        let x = run_blocks(x, &cond, &ctx, mask)?;
        let m = b.modulation_project(&self.final_adaln, &cond, 2)?;
        let normed = b.adaln_layer_no_affine(&x, &m[0], &m[1], LN_EPS, NormDtype::Native)?;
        let x = b.apply_linear(&self.final_linear, &normed)?;
        b.unpatchify_2d(&x, h, w, p, ch, PatchOrder::ChannelFirst)
    }
}
