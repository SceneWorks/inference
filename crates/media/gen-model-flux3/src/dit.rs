//! Backend-generic FLUX 3 `[klein]` DiT graph (`SGA Pilot B`, `SW-7024`) shared by
//! `mlx-gen-flux3` and `candle-gen-flux3`.
//!
//! Per-mode input projections (`image`, `image_cond`, `text`), timestep + optional flow-map
//! target-time MLP embedders, per-mode `early` and `single` modulations, `depth` per-mode blocks,
//! `depth_single` shared single-stream blocks over `[image, image_cond, text]`, and `LastLayer`
//! over the leading image tokens.
//!
//! Single forward path across generation, PAG perturbation, and `OpMode::Composable` LoRA
//! training (`WGT-4`).

use gen_backend::{promote_dtype, DType, OpMode};
use gen_core::error::Error as CoreError;
use gen_core::nag::{NagLayout, NagSpan};
use gen_core::NagConfig;
use gen_core_flux3::{DitConfig, MODES};

use crate::pipeline::TextTokens;
use crate::Flux3Backend;

/// How one block's packed attention is guided.
#[derive(Clone, Copy)]
enum BlockGuidance<'a> {
    /// Perturbed-attention guidance over each sample's leading image rows.
    Pag(&'a [(usize, usize)]),
    /// Normalized attention guidance: one layout per sample bound.
    Nag(&'a [NagLayout], &'a NagConfig),
}

/// The negative captions of active NAG for one [`Flux3Dit::forward_guided`] call: one per sample.
pub struct Flux3Nag<'a, T> {
    /// Raw negative caption tokens and ids, in sample order (same width as the positive text).
    pub negatives: &'a [TextTokens<'a, T>],
    /// The request's NAG settings.
    pub config: &'a NagConfig,
}

impl<T> Clone for Flux3Nag<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Flux3Nag<'_, T> {}

/// The NAG declaration of one single-stream sample `[image, image_cond, text, negative text]`:
/// only the generated image rows are guided; the reference (`image_cond`) rows are context of both
/// branches.
pub fn single_stream_nag_layout(
    image: usize,
    image_cond: usize,
    text: usize,
    negative: usize,
) -> Result<NagLayout, CoreError> {
    NagLayout::joint([
        NagSpan::target(image),
        NagSpan::shared(image_cond),
        NagSpan::positive(text),
        NagSpan::negative(negative),
    ])
}

/// Upstream `checkpoint.FLOW_MAP_KEY` (`ref_time_in`): the target-time embedder pair carried by the
/// distilled flow-map checkpoint and absent from the undistilled CFG base checkpoint.
pub const REF_TIME_KEYS: [&str; 2] = [
    "ref_time_in.in_layer.weight",
    "ref_time_in.out_layer.weight",
];

/// Validate `ref_time_in` presence against resolved `cfg.flow_map` before any weight tensor is
/// decoded: both projections or neither, present iff `cfg.flow_map`.
pub fn check_ref_time_pair(
    cfg: &DitConfig,
    contains: impl Fn(&str) -> bool,
) -> Result<bool, CoreError> {
    let [has_in, has_out] = REF_TIME_KEYS.map(contains);
    if has_in != has_out {
        let [present, absent] = if has_in {
            REF_TIME_KEYS
        } else {
            [REF_TIME_KEYS[1], REF_TIME_KEYS[0]]
        };
        return Err(CoreError::Unsupported(format!(
            "flux3: the checkpoint carries half a `ref_time_in` pair ({present} present, \
             {absent} absent); flow_map cannot be resolved from a partial target-time embedder"
        )));
    }
    if has_in != cfg.flow_map {
        return Err(CoreError::Unsupported(format!(
            "flux3: the resolved checkpoint config has flow_map = {} but the DiT weights {} \
             `ref_time_in` (the flow-map key `checkpoint.FLOW_MAP_KEY`)",
            cfg.flow_map,
            if has_in {
                "carry (and unexpectedly carries)"
            } else {
                "lack (and checkpoint lacks)"
            }
        )));
    }
    Ok(has_in)
}

#[inline]
fn to_dtype_if_needed<B: Flux3Backend>(
    b: &B,
    t: &B::Tensor,
    target: DType,
) -> Result<B::Tensor, B::Error> {
    if b.dtype(t)? == target {
        Ok(t.clone())
    } else {
        b.to_dtype(t, target)
    }
}

#[inline]
pub(crate) fn promote_add<B: Flux3Backend>(
    b: &B,
    lhs: &B::Tensor,
    rhs: &B::Tensor,
) -> Result<B::Tensor, B::Error> {
    let dt_l = b.dtype(lhs)?;
    let dt_r = b.dtype(rhs)?;
    if dt_l == dt_r {
        b.add(lhs, rhs)
    } else {
        let dt = promote_dtype(dt_l, dt_r);
        let l = to_dtype_if_needed(b, lhs, dt)?;
        let r = to_dtype_if_needed(b, rhs, dt)?;
        b.add(&l, &r)
    }
}

#[inline]
pub(crate) fn promote_mul<B: Flux3Backend>(
    b: &B,
    lhs: &B::Tensor,
    rhs: &B::Tensor,
) -> Result<B::Tensor, B::Error> {
    let dt_l = b.dtype(lhs)?;
    let dt_r = b.dtype(rhs)?;
    if dt_l == dt_r {
        b.mul(lhs, rhs)
    } else {
        let dt = promote_dtype(dt_l, dt_r);
        let l = to_dtype_if_needed(b, lhs, dt)?;
        let r = to_dtype_if_needed(b, rhs, dt)?;
        b.mul(&l, &r)
    }
}

pub(crate) fn promote_cat<B: Flux3Backend>(
    b: &B,
    parts: &[&B::Tensor],
    axis: usize,
) -> Result<B::Tensor, B::Error> {
    if parts.is_empty() {
        return Err(CoreError::Msg("flux3: cat over empty tensor slice".into()).into());
    }
    if parts.len() == 1 {
        let dt = b.dtype(parts[0])?;
        let _ = dt;
        return b.cat(parts, axis);
    }
    let first_dt = b.dtype(parts[0])?;
    let mut target = first_dt;
    let mut mixed = false;
    for p in &parts[1..] {
        let dt = b.dtype(p)?;
        if dt != target {
            mixed = true;
            target = promote_dtype(target, dt);
        }
    }
    if !mixed {
        return b.cat(parts, axis);
    }
    let cast: Vec<B::Tensor> = parts
        .iter()
        .map(|p| to_dtype_if_needed(b, p, target))
        .collect::<Result<Vec<_>, _>>()?;
    let refs: Vec<&B::Tensor> = cast.iter().collect();
    b.cat(&refs, axis)
}

#[inline]
fn chunk_last<B: Flux3Backend>(b: &B, x: &B::Tensor, n: usize) -> Result<Vec<B::Tensor>, B::Error> {
    let rank = b.rank(x)?;
    b.chunk(x, n, rank - 1)
}

/// `MLPEmbedder`: `out_layer(silu(in_layer(x)))`, bias-free.
pub struct MlpParts<L> {
    pub in_layer: L,
    pub out_layer: L,
}

struct MlpEmbedder<B: Flux3Backend> {
    in_layer: B::Flux3Linear,
    out_layer: B::Flux3Linear,
}

impl<B: Flux3Backend> MlpEmbedder<B> {
    fn from_parts(parts: MlpParts<B::Flux3Linear>) -> Self {
        Self {
            in_layer: parts.in_layer,
            out_layer: parts.out_layer,
        }
    }

    fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor, B::Error> {
        let h = b.apply_flux3_linear(&self.in_layer, x)?;
        let h = b.silu(&h)?;
        b.apply_flux3_linear(&self.out_layer, &h)
    }
}

/// `ModeModulation`: `lin(silu(vec)).chunk(3)` -> `(shift, scale, gate)`.
struct ModeModulation<B: Flux3Backend> {
    lin: B::Flux3Linear,
}

impl<B: Flux3Backend> ModeModulation<B> {
    fn forward(&self, b: &B, vec: &B::Tensor) -> Result<[B::Tensor; 3], B::Error> {
        let h = b.silu(vec)?;
        let proj = b.apply_flux3_linear(&self.lin, &h)?;
        let mut parts = chunk_last(b, &proj, 3)?;
        let gate = parts.pop().expect("three chunks");
        let scale = parts.pop().expect("three chunks");
        let shift = parts.pop().expect("three chunks");
        Ok([shift, scale, gate])
    }
}

/// Projections and QK-norm weights for one FLUX.3 transformer block.
pub struct BlockParts<L, T> {
    pub q_proj: L,
    pub k_proj: L,
    pub v_proj: L,
    pub mlp_in: L,
    pub attn_out: L,
    pub mlp_out: L,
    pub query_norm: T,
    pub key_norm: T,
}

/// Identifies one streamable FLUX.3 transformer block across early per-mode and shared
/// single-stream stacks (`SW-7433`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Flux3BlockId {
    Early { mode: usize, block: usize },
    Single { block: usize },
}

impl Flux3BlockId {
    /// Canonical native safetensors key prefix for this block (without trailing dot).
    pub fn prefix(self) -> String {
        match self {
            Self::Early { mode: 0, block } => format!("content_mode_blocks.image.{block}"),
            Self::Early { mode: 1, block } => format!("content_mode_blocks.image_cond.{block}"),
            Self::Early { mode: 2, block } => format!("txt_mode_blocks.{block}"),
            Self::Early { mode, block } => format!("mode{mode}_blocks.{block}"),
            Self::Single { block } => format!("single_blocks.{block}"),
        }
    }
}

struct Block<B: Flux3Backend> {
    projection_pack: Option<B::ProjectionPack>,
    q_proj: B::Flux3Linear,
    k_proj: B::Flux3Linear,
    v_proj: B::Flux3Linear,
    mlp_in: B::Flux3Linear,
    attn_out: B::Flux3Linear,
    mlp_out: B::Flux3Linear,
    query_norm: B::Tensor,
    key_norm: B::Tensor,
}

struct Modulation<'a, T> {
    shift: &'a T,
    scale: &'a T,
    gate: &'a T,
}

impl<B: Flux3Backend> Block<B> {
    fn from_parts(parts: BlockParts<B::Flux3Linear, B::Tensor>) -> Self {
        Self {
            projection_pack: None,
            q_proj: parts.q_proj,
            k_proj: parts.k_proj,
            v_proj: parts.v_proj,
            mlp_in: parts.mlp_in,
            attn_out: parts.attn_out,
            mlp_out: parts.mlp_out,
            query_norm: parts.query_norm,
            key_norm: parts.key_norm,
        }
    }

    fn into_parts(self) -> BlockParts<B::Flux3Linear, B::Tensor> {
        BlockParts {
            q_proj: self.q_proj,
            k_proj: self.k_proj,
            v_proj: self.v_proj,
            mlp_in: self.mlp_in,
            attn_out: self.attn_out,
            mlp_out: self.mlp_out,
            query_norm: self.query_norm,
            key_norm: self.key_norm,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        rope: &B::RopeTable,
        bounds: &[(usize, usize)],
        m: Modulation<'_, B::Tensor>,
        heads: usize,
        compute: DType,
        guidance: Option<BlockGuidance<'_>>,
    ) -> Result<B::Tensor, B::Error> {
        forward_block_with_linears(
            b,
            [
                &self.q_proj,
                &self.k_proj,
                &self.v_proj,
                &self.mlp_in,
                &self.attn_out,
                &self.mlp_out,
            ],
            self.projection_pack.as_ref(),
            &self.query_norm,
            &self.key_norm,
            x,
            rope,
            bounds,
            m,
            heads,
            compute,
            guidance,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_checkpointed(
        &self,
        b: &B,
        x: &B::Tensor,
        rope: &B::RopeTable,
        bounds: &[(usize, usize)],
        m: Modulation<'_, B::Tensor>,
        heads: usize,
        compute: DType,
    ) -> Result<B::Tensor, B::Error> {
        let owned_bounds = bounds.to_vec();
        b.checkpoint_block(
            [
                &self.q_proj,
                &self.k_proj,
                &self.v_proj,
                &self.mlp_in,
                &self.attn_out,
                &self.mlp_out,
            ],
            &self.query_norm,
            &self.key_norm,
            x,
            rope,
            m.shift,
            m.scale,
            m.gate,
            move |b, linears, query_norm, key_norm, x, rope, shift, scale, gate| {
                forward_block_with_linears(
                    b,
                    linears,
                    None,
                    query_norm,
                    key_norm,
                    x,
                    rope,
                    &owned_bounds,
                    Modulation { shift, scale, gate },
                    heads,
                    compute,
                    None,
                )
            },
        )
    }

    fn projection_mut(
        &mut self,
        leaf: &str,
        full_target: &str,
    ) -> Result<&mut B::Flux3Linear, B::Error> {
        match leaf {
            "q_proj" => Ok(&mut self.q_proj),
            "k_proj" => Ok(&mut self.k_proj),
            "v_proj" => Ok(&mut self.v_proj),
            "attn_out" => Ok(&mut self.attn_out),
            "mlp_in" => Ok(&mut self.mlp_in),
            "mlp_out" => Ok(&mut self.mlp_out),
            _ => Err(CoreError::Unsupported(format!(
                "flux3 LoRA: unknown projection {full_target}"
            ))
            .into()),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_block_with_linears<B: Flux3Backend>(
    b: &B,
    linears: [&B::Flux3Linear; 6],
    projection_pack: Option<&B::ProjectionPack>,
    query_norm: &B::Tensor,
    key_norm: &B::Tensor,
    x: &B::Tensor,
    rope: &B::RopeTable,
    bounds: &[(usize, usize)],
    m: Modulation<'_, B::Tensor>,
    heads: usize,
    compute: DType,
    guidance: Option<BlockGuidance<'_>>,
) -> Result<B::Tensor, B::Error> {
    let [q_proj, k_proj, v_proj, mlp_in, attn_out, mlp_out] = linears;
    let x_mod = b.layernorm_modulation(x, m.scale, m.shift)?;
    let [q, k, v] = b.apply_qkv_projections(projection_pack, q_proj, k_proj, v_proj, &x_mod)?;
    let split = |t: B::Tensor| -> Result<B::Tensor, B::Error> {
        let batched = b.unsqueeze(&t, 0)?;
        b.split_heads(&batched, heads)
    };
    let q = b.rmsnorm_rope(&split(q)?, query_norm, rope)?;
    let k = b.rmsnorm_rope(&split(k)?, key_norm, rope)?;
    let v = split(v)?;
    let (pag_image_placements, nag) = match guidance {
        None => (None, None),
        Some(BlockGuidance::Pag(placements)) => (Some(placements), None),
        Some(BlockGuidance::Nag(layouts, config)) => (None, Some((layouts, config))),
    };
    let attn = b.packed_attention(&q, &k, &v, bounds, compute, pag_image_placements, nag)?;
    let mlp_in_out = b.apply_flux3_linear(mlp_in, &x_mod)?;
    let mut gate_up = chunk_last(b, &mlp_in_out, 2)?;
    let up = gate_up.pop().expect("two chunks");
    let gate_in = gate_up.pop().expect("two chunks");
    let gated_mlp = promote_mul(b, &b.silu(&gate_in)?, &up)?;
    let mlp = b.apply_flux3_linear(mlp_out, &gated_mlp)?;
    let attn_proj = b.apply_flux3_linear(attn_out, &attn)?;
    let delta = promote_add(b, &attn_proj, &mlp)?;
    let gated_delta = promote_mul(b, m.gate, &delta)?;
    promote_add(b, x, &gated_delta)
}

struct LastLayer<B: Flux3Backend> {
    linear: B::Flux3Linear,
    adaln: B::Flux3Linear,
}

impl<B: Flux3Backend> LastLayer<B> {
    fn forward(&self, b: &B, x: &B::Tensor, vec: &B::Tensor) -> Result<B::Tensor, B::Error> {
        let act = b.silu(vec)?;
        let mod_out = b.apply_flux3_linear(&self.adaln, &act)?;
        let mut parts = chunk_last(b, &mod_out, 2)?;
        let scale = parts.pop().expect("two chunks");
        let shift = parts.pop().expect("two chunks");
        let moded = b.layernorm_modulation(x, &scale, &shift)?;
        b.apply_flux3_linear(&self.linear, &moded)
    }
}

/// Complete FLUX.3 DiT component bundle supplied by backend weight loaders.
pub struct Flux3DitParts<B: Flux3Backend> {
    pub cfg: DitConfig,
    pub compute: DType,
    pub device: B::Device,
    pub state: B::State,
    pub emb_in_image: B::Flux3Linear,
    pub emb_in_image_cond: B::Flux3Linear,
    pub txt_in: B::Flux3Linear,
    pub time_in: MlpParts<B::Flux3Linear>,
    pub ref_time_in: Option<MlpParts<B::Flux3Linear>>,
    pub early_mod: [B::Flux3Linear; 3],
    pub single_mod: [B::Flux3Linear; 3],
    pub image_blocks: Vec<BlockParts<B::Flux3Linear, B::Tensor>>,
    pub image_cond_blocks: Vec<BlockParts<B::Flux3Linear, B::Tensor>>,
    pub txt_blocks: Vec<BlockParts<B::Flux3Linear, B::Tensor>>,
    pub single_blocks: Vec<BlockParts<B::Flux3Linear, B::Tensor>>,
    pub final_linear: B::Flux3Linear,
    pub final_adaln: B::Flux3Linear,
}

/// One sample of a packed forward: its text tokens, image tokens, optional reference tokens,
/// positional ids, and scalar timesteps.
pub struct SampleTokens<'a, T> {
    /// `[Lt, text_in_channels]` (or `[Lt, hidden]` when pre-projected training caption active).
    pub text: &'a T,
    /// `Lt` ids `(0, 0, 0, position)`.
    pub text_ids: &'a [[f32; 4]],
    /// `[Ni, image_in_channels]` — noisy image tokens.
    pub image: &'a T,
    /// `Ni` scaled ids `(0, row*0.5, col*0.5, 0)`.
    pub image_ids: &'a [[f32; 4]],
    /// Optional `image_cond` reference tokens and ids (`None` for text-to-image).
    pub image_cond: Option<(&'a T, &'a [[f32; 4]])>,
    /// Image tokens' time `t` (`text` and `image_cond` sit at `0.0`).
    pub timestep: f32,
    /// Flow map only: target timestep (`timesteps_ref`).
    pub target_timestep: Option<f32>,
}

/// Frozen pre-block embeddings, RoPE tables, modulations, and stream-merge indices prepared once
/// for a training micro-step so both segmented VJP (Candle) and in-graph functional checkpointing
/// (MLX) execute the exact same per-block and tail math as [`Flux3Dit::forward_training`].
pub struct PreparedTrainingForward<B: Flux3Backend> {
    active_modes: Vec<usize>,
    initial_streams: Vec<B::Tensor>,
    early_ropes: Vec<B::RopeTable>,
    early_mods: Vec<[B::Tensor; 3]>,
    early_bounds: Vec<Vec<(usize, usize)>>,
    merge_spans: Vec<(usize, usize, usize)>,
    single_rope: B::RopeTable,
    single_mod: [B::Tensor; 3],
    sample_bounds: Vec<(usize, usize)>,
    placement: Vec<(usize, usize)>,
    image_vecs: Vec<B::Tensor>,
    total_image_tokens: usize,
}

impl<B: Flux3Backend> PreparedTrainingForward<B> {
    /// Non-empty modes present in this packed micro-batch (`[0, 2]` for Captioned, `[0, 1, 2]`
    /// for PairedEdit).
    pub fn active_modes(&self) -> &[usize] {
        &self.active_modes
    }

    /// Index into [`Self::initial_streams`] / active-stream slice for `mode` (`0`, `1`, or `2`).
    pub fn mode_slot(&self, mode: usize) -> Option<usize> {
        self.active_modes.iter().position(|&m| m == mode)
    }

    /// Embedded initial streams in [`Self::active_modes`] order (all produced by frozen input
    /// projections).
    pub fn initial_streams(&self) -> &[B::Tensor] {
        &self.initial_streams
    }

    /// Total number of image tokens across all samples in this packed forward.
    pub fn total_image_tokens(&self) -> usize {
        self.total_image_tokens
    }

    /// Narrow and concatenate per-mode early-block outputs into the unified single-stream input.
    pub fn merge_streams(&self, b: &B, streams: &[B::Tensor]) -> Result<B::Tensor, B::Error> {
        if streams.len() != self.active_modes.len() {
            return Err(CoreError::Msg(format!(
                "flux3: merge_streams expected {} active mode streams, got {}",
                self.active_modes.len(),
                streams.len()
            ))
            .into());
        }
        let mut chunks = Vec::with_capacity(self.merge_spans.len());
        for &(slot, start, len) in &self.merge_spans {
            chunks.push(b.narrow(&streams[slot], 0, start, len)?);
        }
        let refs: Vec<&B::Tensor> = chunks.iter().collect();
        promote_cat(b, &refs, 0)
    }
}

/// Backend-generic FLUX.3 Diffusion Transformer (`FLUX.3 [klein]` flow-map and CFG base).
pub struct Flux3Dit<B: Flux3Backend> {
    backend: B,
    cfg: DitConfig,
    compute: DType,
    device: B::Device,
    state: B::State,
    emb_in_image: B::Flux3Linear,
    emb_in_image_cond: B::Flux3Linear,
    txt_in: B::Flux3Linear,
    time_in: MlpEmbedder<B>,
    ref_time_in: Option<MlpEmbedder<B>>,
    early_mod: [ModeModulation<B>; 3],
    single_mod: [ModeModulation<B>; 3],
    image_blocks: Vec<Block<B>>,
    image_cond_blocks: Vec<Block<B>>,
    txt_blocks: Vec<Block<B>>,
    single_blocks: Vec<Block<B>>,
    final_layer: LastLayer<B>,
}

fn push_mode<'a, B: Flux3Backend>(
    b: &B,
    mode: usize,
    data: &mut [Vec<&'a B::Tensor>; 3],
    ids: &mut [Vec<[f32; 4]>; 3],
    bounds: &mut [Vec<(usize, usize)>; 3],
    tokens: Option<(&'a B::Tensor, &[[f32; 4]])>,
) -> Result<(), B::Error> {
    let start = ids[mode].len();
    if let Some((t, i)) = tokens {
        let dims = b.dims(t)?;
        let len = dims.first().copied().unwrap_or(0);
        if len != i.len() {
            return Err(CoreError::Msg(format!(
                "flux3: {} ids for {} {} tokens",
                i.len(),
                len,
                MODES[mode]
            ))
            .into());
        }
        data[mode].push(t);
        ids[mode].extend_from_slice(i);
    }
    bounds[mode].push((start, ids[mode].len()));
    Ok(())
}

impl<B: Flux3Backend> Flux3Dit<B> {
    /// Construct from backend-validated projections and state.
    pub fn from_parts(backend: B, parts: Flux3DitParts<B>) -> Result<Self, B::Error> {
        Self::from_parts_inner(backend, parts, false)
    }

    /// Construct a streamed-block DiT whose early and single blocks are materialized on demand
    /// through [`Flux3Backend::run_streamed_early_blocks`] and
    /// [`Flux3Backend::run_streamed_single_blocks`].
    pub fn from_parts_streamed(backend: B, parts: Flux3DitParts<B>) -> Result<Self, B::Error> {
        Self::from_parts_inner(backend, parts, true)
    }

    fn from_parts_inner(
        backend: B,
        parts: Flux3DitParts<B>,
        streamed: bool,
    ) -> Result<Self, B::Error> {
        if parts.ref_time_in.is_some() != parts.cfg.flow_map {
            return Err(CoreError::Unsupported(format!(
                "flux3: ref_time_in presence ({}) disagrees with cfg.flow_map ({})",
                parts.ref_time_in.is_some(),
                parts.cfg.flow_map
            ))
            .into());
        }
        if !streamed {
            for (name, got, want) in [
                ("image_blocks", parts.image_blocks.len(), parts.cfg.depth),
                (
                    "image_cond_blocks",
                    parts.image_cond_blocks.len(),
                    parts.cfg.depth,
                ),
                ("txt_blocks", parts.txt_blocks.len(), parts.cfg.depth),
                (
                    "single_blocks",
                    parts.single_blocks.len(),
                    parts.cfg.depth_single,
                ),
            ] {
                if got != want {
                    return Err(CoreError::Msg(format!(
                        "flux3: {name} has {got} blocks, config implies {want}"
                    ))
                    .into());
                }
            }
        }
        let [em0, em1, em2] = parts.early_mod;
        let [sm0, sm1, sm2] = parts.single_mod;
        Ok(Self {
            backend,
            cfg: parts.cfg,
            compute: parts.compute,
            device: parts.device,
            state: parts.state,
            emb_in_image: parts.emb_in_image,
            emb_in_image_cond: parts.emb_in_image_cond,
            txt_in: parts.txt_in,
            time_in: MlpEmbedder::from_parts(parts.time_in),
            ref_time_in: parts.ref_time_in.map(MlpEmbedder::from_parts),
            early_mod: [
                ModeModulation { lin: em0 },
                ModeModulation { lin: em1 },
                ModeModulation { lin: em2 },
            ],
            single_mod: [
                ModeModulation { lin: sm0 },
                ModeModulation { lin: sm1 },
                ModeModulation { lin: sm2 },
            ],
            image_blocks: parts
                .image_blocks
                .into_iter()
                .map(Block::from_parts)
                .collect(),
            image_cond_blocks: parts
                .image_cond_blocks
                .into_iter()
                .map(Block::from_parts)
                .collect(),
            txt_blocks: parts
                .txt_blocks
                .into_iter()
                .map(Block::from_parts)
                .collect(),
            single_blocks: parts
                .single_blocks
                .into_iter()
                .map(Block::from_parts)
                .collect(),
            final_layer: LastLayer {
                linear: parts.final_linear,
                adaln: parts.final_adaln,
            },
        })
    }

    /// Borrow the underlying backend handle.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Model configuration.
    pub fn config(&self) -> &DitConfig {
        &self.cfg
    }

    /// DiT compute dtype.
    pub fn compute_dtype(&self) -> DType {
        self.compute
    }

    /// Backend execution device.
    pub fn device(&self) -> &B::Device {
        &self.device
    }

    /// True iff this DiT carries the flow-map `ref_time_in` embedder.
    pub fn is_flow_map(&self) -> bool {
        self.ref_time_in.is_some()
    }

    /// Borrow backend-owned state (training RoPE/caption cache / frequencies).
    pub fn backend_state(&self) -> &B::State {
        &self.state
    }

    /// Mutably borrow backend-owned state.
    pub fn backend_state_mut(&mut self) -> &mut B::State {
        &mut self.state
    }

    /// Borrow the text input projection (`txt_in`), used when pre-projecting frozen training text.
    pub fn txt_in(&self) -> &B::Flux3Linear {
        &self.txt_in
    }

    /// Borrow every linear projection in deterministic model order (for MLX eager eval).
    pub fn linears(&self) -> Vec<&B::Flux3Linear> {
        let mut out = vec![
            &self.emb_in_image,
            &self.emb_in_image_cond,
            &self.txt_in,
            &self.time_in.in_layer,
            &self.time_in.out_layer,
        ];
        if let Some(r) = &self.ref_time_in {
            out.push(&r.in_layer);
            out.push(&r.out_layer);
        }
        for m in self.early_mod.iter().chain(&self.single_mod) {
            out.push(&m.lin);
        }
        for b in self
            .image_blocks
            .iter()
            .chain(&self.image_cond_blocks)
            .chain(&self.txt_blocks)
            .chain(&self.single_blocks)
        {
            out.push(&b.q_proj);
            out.push(&b.k_proj);
            out.push(&b.v_proj);
            out.push(&b.mlp_in);
            out.push(&b.attn_out);
            out.push(&b.mlp_out);
        }
        out.push(&self.final_layer.linear);
        out.push(&self.final_layer.adaln);
        out
    }

    /// Borrow every raw QK-norm tensor across all blocks (for MLX eager eval).
    pub fn qk_norms(&self) -> Vec<&B::Tensor> {
        let mut out = Vec::new();
        for b in self
            .image_blocks
            .iter()
            .chain(&self.image_cond_blocks)
            .chain(&self.txt_blocks)
            .chain(&self.single_blocks)
        {
            out.push(&b.query_norm);
            out.push(&b.key_norm);
        }
        out
    }

    /// Mutable access to a single LoRA-targetable block projection by upstream path, refusing
    /// invalid/unknown/out-of-range targets with `Error::Unsupported`.
    pub fn projection_mut(&mut self, target: &str) -> Result<&mut B::Flux3Linear, B::Error> {
        let (parent, leaf) = target.rsplit_once('.').ok_or_else(|| {
            CoreError::Unsupported(format!("flux3 LoRA: invalid target {target}"))
        })?;
        let (blocks, index) = if let Some(index) = parent.strip_prefix("content_mode_blocks.image.")
        {
            (&mut self.image_blocks, index)
        } else if let Some(index) = parent.strip_prefix("content_mode_blocks.image_cond.") {
            (&mut self.image_cond_blocks, index)
        } else if let Some(index) = parent.strip_prefix("txt_mode_blocks.") {
            (&mut self.txt_blocks, index)
        } else if let Some(index) = parent.strip_prefix("single_blocks.") {
            (&mut self.single_blocks, index)
        } else {
            return Err(
                CoreError::Unsupported(format!("flux3 LoRA: unknown target {target}")).into(),
            );
        };
        let index: usize = index
            .parse()
            .map_err(|_| CoreError::Unsupported(format!("flux3 LoRA: invalid block {target}")))?;
        let block = blocks.get_mut(index).ok_or_else(|| {
            CoreError::Unsupported(format!("flux3 LoRA: block out of range {target}"))
        })?;
        block.projection_mut(leaf, target)
    }

    /// Prepare frozen QKV projection packs across all early and single-stream blocks (Candle training).
    pub fn prepare_block_packs(
        &mut self,
        mut prepare: impl FnMut(
            &mut B::Flux3Linear,
            &mut B::Flux3Linear,
            &mut B::Flux3Linear,
        ) -> Result<Option<B::ProjectionPack>, B::Error>,
    ) -> Result<(), B::Error> {
        for block in self
            .image_blocks
            .iter_mut()
            .chain(&mut self.image_cond_blocks)
            .chain(&mut self.txt_blocks)
            .chain(&mut self.single_blocks)
        {
            if block.projection_pack.is_none() {
                block.projection_pack =
                    prepare(&mut block.q_proj, &mut block.k_proj, &mut block.v_proj)?;
            }
        }
        Ok(())
    }

    /// Sinusoidal timestep embedding `emb(t, 256, 10000)` in compute dtype (`1000 * t` rounded in
    /// compute dtype before the F32 sinusoid).
    pub fn timestep_embedding(&self, t: f32) -> Result<B::Tensor, B::Error> {
        self.backend
            .timestep_embedding(&self.state, t, self.compute, &self.device)
    }

    fn mode_vec(&self, t: f32, t_ref: Option<f32>) -> Result<B::Tensor, B::Error> {
        let b = &self.backend;
        let t_emb = self.timestep_embedding(t)?;
        let mut vec = self.time_in.forward(b, &t_emb)?;
        if let Some(r) = &self.ref_time_in {
            let t_ref = t_ref.ok_or_else(|| {
                CoreError::Msg(
                    "flux3: a flow-map DiT needs the target timestep of every sample".into(),
                )
            })?;
            let ref_emb = self.timestep_embedding(t_ref)?;
            let ref_vec = r.forward(b, &ref_emb)?;
            vec = b.add(&vec, &ref_vec)?;
        } else if t_ref.is_some() {
            return Err(CoreError::Msg(
                "flux3: a CFG DiT takes no target timestep (timesteps_ref is a flow-map input)"
                    .into(),
            )
            .into());
        }
        Ok(vec)
    }

    fn rope(&self, ids: &[[f32; 4]]) -> Result<B::RopeTable, B::Error> {
        self.backend.build_rope_table(
            &self.state,
            ids,
            &self.cfg.axes_dim,
            self.cfg.theta,
            &self.device,
        )
    }

    /// Velocity prediction for the image tokens of every sample, `[Σ Ni, image_in_channels]` in
    /// compute dtype, in sample order.
    pub fn forward(&self, samples: &[SampleTokens<'_, B::Tensor>]) -> Result<B::Tensor, B::Error> {
        self.forward_pag(samples, None)
    }

    /// Training forward pass executed strictly under [`OpMode::Composable`] so backend autodiff
    /// routes through differentiable primitive ops while reusing the single shared [`Flux3Dit`]
    /// graph (`WGT-4`).
    ///
    /// Refuses distilled flow-map checkpoints ([`Self::is_flow_map`]); FLUX.3 LoRA training
    /// requires the undistilled base DiT.
    pub fn forward_training(
        &self,
        samples: &[SampleTokens<'_, B::Tensor>],
    ) -> Result<B::Tensor, B::Error> {
        if self.is_flow_map() {
            return Err(CoreError::Unsupported(
                "flux3 training: requires the undistilled base DiT".into(),
            )
            .into());
        }
        self.backend
            .with_op_mode(OpMode::Composable, || self.forward_pag(samples, None))
    }

    /// Checkpointed training forward pass executed under [`OpMode::Composable`]: runs each active
    /// early block and each single-stream block through [`Flux3Backend::checkpoint_block`] so
    /// functional-autodiff backends (MLX) discard per-block intermediates during forward and
    /// recompute them during backward.
    ///
    /// Refuses distilled flow-map checkpoints ([`Self::is_flow_map`]).
    pub fn forward_training_checkpointed(
        &self,
        samples: &[SampleTokens<'_, B::Tensor>],
    ) -> Result<B::Tensor, B::Error> {
        if self.is_flow_map() {
            return Err(CoreError::Unsupported(
                "flux3 training: requires the undistilled base DiT".into(),
            )
            .into());
        }
        self.backend.with_op_mode(OpMode::Composable, || {
            let plan = self.prepare_training_forward(samples)?;
            let mut early_outputs = Vec::with_capacity(plan.active_modes.len());
            for (slot, &mode) in plan.active_modes.iter().enumerate() {
                let mut x = plan.initial_streams[slot].clone();
                for block_idx in 0..self.cfg.depth {
                    x = self.forward_early_block_checkpointed(&plan, mode, block_idx, &x)?;
                }
                early_outputs.push(x);
            }
            let mut h = plan.merge_streams(&self.backend, &early_outputs)?;
            for block_idx in 0..self.cfg.depth_single {
                h = self.forward_single_block_checkpointed(&plan, block_idx, &h)?;
            }
            self.forward_final_layer(&plan, &h)
        })
    }

    /// Prepare frozen input projections, RoPE tables, modulations, and stream-merge layout for one
    /// training micro-step (`OpMode::Composable` must be active when called by an external
    /// segmented VJP driver such as Candle's `checkpointed_backward`).
    ///
    /// Refuses distilled flow-map checkpoints ([`Self::is_flow_map`]).
    pub fn prepare_training_forward(
        &self,
        samples: &[SampleTokens<'_, B::Tensor>],
    ) -> Result<PreparedTrainingForward<B>, B::Error> {
        if self.is_flow_map() {
            return Err(CoreError::Unsupported(
                "flux3 training: requires the undistilled base DiT".into(),
            )
            .into());
        }
        if samples.is_empty() {
            return Err(CoreError::Msg("flux3: forward over no samples".into()).into());
        }
        let b = &self.backend;
        let expected_txt_in = b.expected_text_in_channels(&self.state, &self.cfg);

        let mut data: [Vec<&B::Tensor>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut ids: [Vec<[f32; 4]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut bounds: [Vec<(usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut early: Vec<[[B::Tensor; 3]; 3]> = Vec::with_capacity(samples.len());
        let mut single: Vec<[[B::Tensor; 3]; 3]> = Vec::with_capacity(samples.len());
        let mut image_vecs: Vec<B::Tensor> = Vec::with_capacity(samples.len());
        let mut total_image_tokens = 0usize;

        for s in samples {
            let img_dims = b.dims(s.image)?;
            let txt_dims = b.dims(s.text)?;
            if img_dims.len() != 2 || txt_dims.len() != 2 {
                return Err(CoreError::Msg(format!(
                    "flux3: expected 2-D image/text tokens, got {img_dims:?} / {txt_dims:?}"
                ))
                .into());
            }
            let (n_img, c_img) = (img_dims[0], img_dims[1]);
            let (n_txt, c_txt) = (txt_dims[0], txt_dims[1]);
            if s.image_ids.len() != n_img || s.text_ids.len() != n_txt {
                return Err(CoreError::Msg(format!(
                    "flux3: ids ({} image, {} text) do not match the tokens ({n_img}, {n_txt})",
                    s.image_ids.len(),
                    s.text_ids.len()
                ))
                .into());
            }
            if c_img != self.cfg.image_in_channels || c_txt != expected_txt_in {
                return Err(CoreError::Msg(format!(
                    "flux3: token widths {img_dims:?} / {txt_dims:?} do not match the DiT ({} / {})",
                    self.cfg.image_in_channels, self.cfg.text_in_channels
                ))
                .into());
            }
            total_image_tokens += n_img;
            push_mode(
                b,
                0,
                &mut data,
                &mut ids,
                &mut bounds,
                Some((s.image, s.image_ids)),
            )?;
            push_mode(b, 1, &mut data, &mut ids, &mut bounds, s.image_cond)?;
            push_mode(
                b,
                2,
                &mut data,
                &mut ids,
                &mut bounds,
                Some((s.text, s.text_ids)),
            )?;

            let v_img = self.mode_vec(s.timestep, s.target_timestep)?;
            let v_zero = self.mode_vec(0.0, s.target_timestep)?;
            let v = [v_img, v_zero.clone(), v_zero];
            let mut e: Vec<[B::Tensor; 3]> = Vec::with_capacity(3);
            let mut g: Vec<[B::Tensor; 3]> = Vec::with_capacity(3);
            for (mode, vec) in v.iter().enumerate() {
                e.push(self.early_mod[mode].forward(b, vec)?);
                g.push(self.single_mod[mode].forward(b, vec)?);
            }
            early.push([e.remove(0), e.remove(0), e.remove(0)]);
            single.push([g.remove(0), g.remove(0), g.remove(0)]);
            image_vecs.push(v[0].clone());
        }

        let mut active_modes = Vec::with_capacity(3);
        let mut mode_to_slot = [None; 3];
        let mut initial_streams = Vec::with_capacity(3);
        let mut early_ropes = Vec::with_capacity(3);
        let mut early_mods = Vec::with_capacity(3);
        let mut early_bounds = Vec::with_capacity(3);
        for mode in 0..3 {
            if data[mode].is_empty() {
                continue;
            }
            let slot = active_modes.len();
            mode_to_slot[mode] = Some(slot);
            active_modes.push(mode);
            let x = promote_cat(b, &data[mode], 0)?;
            let x = match mode {
                0 => b.apply_flux3_linear(&self.emb_in_image, &x)?,
                1 => b.apply_flux3_linear(&self.emb_in_image_cond, &x)?,
                _ => b.project_text_tokens(&self.state, &self.txt_in, &x, &self.device)?,
            };
            initial_streams.push(x);
            early_ropes.push(self.rope(&ids[mode])?);
            early_mods.push(self.broadcast_modulation(&early, mode, &bounds[mode])?);
            early_bounds.push(bounds[mode].clone());
        }

        let hidden = self.cfg.hidden;
        let mut merge_spans = Vec::new();
        let mut id_chunks: Vec<[f32; 4]> = Vec::new();
        let mut mods: [Vec<B::Tensor>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut run_lengths: Vec<usize> = Vec::new();
        let mut sample_bounds: Vec<(usize, usize)> = Vec::with_capacity(samples.len());
        let mut placement: Vec<(usize, usize)> = Vec::with_capacity(samples.len());
        let mut offset = 0usize;
        for (s, single_rows) in single.iter().enumerate() {
            let start = offset;
            for (mode, slot) in mode_to_slot.iter().enumerate() {
                let (span_a, span_b) = bounds[mode][s];
                if span_b > span_a {
                    let slot = slot.expect("non-empty mode registered an active slot");
                    let len = span_b - span_a;
                    merge_spans.push((slot, span_a, len));
                    id_chunks.extend_from_slice(&ids[mode][span_a..span_b]);
                    for (i, m) in mods.iter_mut().enumerate() {
                        m.push(single_rows[mode][i].clone());
                    }
                    run_lengths.push(len);
                    if mode == 0 {
                        placement.push((offset, offset + len));
                    }
                    offset += len;
                }
            }
            sample_bounds.push((start, offset));
        }
        let single_rope = self.rope(&id_chunks)?;
        let expand = |rows: &[B::Tensor]| -> Result<B::Tensor, B::Error> {
            let mut parts = Vec::with_capacity(rows.len());
            for (row, &len) in rows.iter().zip(&run_lengths) {
                parts.push(b.expand_modulation_row(row, len, hidden)?);
            }
            let refs: Vec<&B::Tensor> = parts.iter().collect();
            promote_cat(b, &refs, 0)
        };
        let single_mod = [expand(&mods[0])?, expand(&mods[1])?, expand(&mods[2])?];

        Ok(PreparedTrainingForward {
            active_modes,
            initial_streams,
            early_ropes,
            early_mods,
            early_bounds,
            merge_spans,
            single_rope,
            single_mod,
            sample_bounds,
            placement,
            image_vecs,
            total_image_tokens,
        })
    }

    /// Execute one early per-mode block (`mode`: 0 = image, 1 = image_cond, 2 = text;
    /// `block_idx`: `0..cfg.depth`) against a [`PreparedTrainingForward`].
    pub fn forward_early_block(
        &self,
        plan: &PreparedTrainingForward<B>,
        mode: usize,
        block_idx: usize,
        x: &B::Tensor,
    ) -> Result<B::Tensor, B::Error> {
        let slot = plan.mode_slot(mode).ok_or_else(|| {
            CoreError::Msg(format!(
                "flux3: mode {mode} is inactive in prepared forward"
            ))
        })?;
        let block = self.early_block(mode, block_idx)?;
        let m = &plan.early_mods[slot];
        block.forward(
            &self.backend,
            x,
            &plan.early_ropes[slot],
            &plan.early_bounds[slot],
            Modulation {
                shift: &m[0],
                scale: &m[1],
                gate: &m[2],
            },
            self.cfg.heads,
            self.compute,
            None,
        )
    }

    fn forward_early_block_checkpointed(
        &self,
        plan: &PreparedTrainingForward<B>,
        mode: usize,
        block_idx: usize,
        x: &B::Tensor,
    ) -> Result<B::Tensor, B::Error> {
        let slot = plan.mode_slot(mode).ok_or_else(|| {
            CoreError::Msg(format!(
                "flux3: mode {mode} is inactive in prepared forward"
            ))
        })?;
        let block = self.early_block(mode, block_idx)?;
        let m = &plan.early_mods[slot];
        block.forward_checkpointed(
            &self.backend,
            x,
            &plan.early_ropes[slot],
            &plan.early_bounds[slot],
            Modulation {
                shift: &m[0],
                scale: &m[1],
                gate: &m[2],
            },
            self.cfg.heads,
            self.compute,
        )
    }

    fn early_block(&self, mode: usize, block_idx: usize) -> Result<&Block<B>, B::Error> {
        let blocks = match mode {
            0 => &self.image_blocks,
            1 => &self.image_cond_blocks,
            2 => &self.txt_blocks,
            _ => {
                return Err(CoreError::Msg(format!("flux3: invalid mode index {mode}")).into());
            }
        };
        blocks.get(block_idx).ok_or_else(|| {
            CoreError::Msg(format!(
                "flux3: early block {block_idx} out of range for mode {mode} (depth {})",
                blocks.len()
            ))
            .into()
        })
    }

    /// Execute one shared single-stream block (`block_idx`: `0..cfg.depth_single`) against a
    /// [`PreparedTrainingForward`].
    pub fn forward_single_block(
        &self,
        plan: &PreparedTrainingForward<B>,
        block_idx: usize,
        h: &B::Tensor,
    ) -> Result<B::Tensor, B::Error> {
        let block = self.single_blocks.get(block_idx).ok_or_else(|| {
            CoreError::Msg(format!(
                "flux3: single block {block_idx} out of range (depth_single {})",
                self.single_blocks.len()
            ))
        })?;
        block.forward(
            &self.backend,
            h,
            &plan.single_rope,
            &plan.sample_bounds,
            Modulation {
                shift: &plan.single_mod[0],
                scale: &plan.single_mod[1],
                gate: &plan.single_mod[2],
            },
            self.cfg.heads,
            self.compute,
            None,
        )
    }

    /// Execute one early block using caller-staged [`BlockParts`] (`SW-7433`).
    pub fn forward_early_block_parts(
        &self,
        plan: &PreparedTrainingForward<B>,
        mode: usize,
        parts: &BlockParts<B::Flux3Linear, B::Tensor>,
        x: &B::Tensor,
    ) -> Result<B::Tensor, B::Error> {
        let slot = plan.mode_slot(mode).ok_or_else(|| {
            CoreError::Msg(format!(
                "flux3: mode {mode} is inactive in prepared forward"
            ))
        })?;
        let m = &plan.early_mods[slot];
        forward_block_with_linears(
            &self.backend,
            [
                &parts.q_proj,
                &parts.k_proj,
                &parts.v_proj,
                &parts.mlp_in,
                &parts.attn_out,
                &parts.mlp_out,
            ],
            None,
            &parts.query_norm,
            &parts.key_norm,
            x,
            &plan.early_ropes[slot],
            &plan.early_bounds[slot],
            Modulation {
                shift: &m[0],
                scale: &m[1],
                gate: &m[2],
            },
            self.cfg.heads,
            self.compute,
            None,
        )
    }

    /// Execute one shared single-stream block using caller-staged [`BlockParts`] (`SW-7433`).
    pub fn forward_single_block_parts(
        &self,
        plan: &PreparedTrainingForward<B>,
        parts: &BlockParts<B::Flux3Linear, B::Tensor>,
        h: &B::Tensor,
    ) -> Result<B::Tensor, B::Error> {
        forward_block_with_linears(
            &self.backend,
            [
                &parts.q_proj,
                &parts.k_proj,
                &parts.v_proj,
                &parts.mlp_in,
                &parts.attn_out,
                &parts.mlp_out,
            ],
            None,
            &parts.query_norm,
            &parts.key_norm,
            h,
            &plan.single_rope,
            &plan.sample_bounds,
            Modulation {
                shift: &plan.single_mod[0],
                scale: &plan.single_mod[1],
                gate: &plan.single_mod[2],
            },
            self.cfg.heads,
            self.compute,
            None,
        )
    }

    /// Always-resident trunk projections outside early and single-stream blocks (`SW-7433`).
    pub fn trunk_linears(&self) -> Vec<&B::Flux3Linear> {
        let mut out = vec![
            &self.emb_in_image,
            &self.emb_in_image_cond,
            &self.txt_in,
            &self.time_in.in_layer,
            &self.time_in.out_layer,
            &self.final_layer.linear,
            &self.final_layer.adaln,
        ];
        if let Some(ref rt) = self.ref_time_in {
            out.push(&rt.in_layer);
            out.push(&rt.out_layer);
        }
        for m in &self.early_mod {
            out.push(&m.lin);
        }
        for m in &self.single_mod {
            out.push(&m.lin);
        }
        out
    }

    /// Inspect every resident block's 6 linear projections and 2 QK-norms (`SW-7433`).
    pub fn visit_resident_blocks(
        &self,
        mut f: impl FnMut(Flux3BlockId, [&B::Flux3Linear; 6], &B::Tensor, &B::Tensor),
    ) {
        for (mode, vec) in [
            (0usize, &self.image_blocks),
            (1usize, &self.image_cond_blocks),
            (2usize, &self.txt_blocks),
        ] {
            for (block, b) in vec.iter().enumerate() {
                f(
                    Flux3BlockId::Early { mode, block },
                    [
                        &b.q_proj,
                        &b.k_proj,
                        &b.v_proj,
                        &b.mlp_in,
                        &b.attn_out,
                        &b.mlp_out,
                    ],
                    &b.query_norm,
                    &b.key_norm,
                );
            }
        }
        for (block, b) in self.single_blocks.iter().enumerate() {
            f(
                Flux3BlockId::Single { block },
                [
                    &b.q_proj,
                    &b.k_proj,
                    &b.v_proj,
                    &b.mlp_in,
                    &b.attn_out,
                    &b.mlp_out,
                ],
                &b.query_norm,
                &b.key_norm,
            );
        }
    }

    /// Drain all resident early and single-stream blocks into owned `(Flux3BlockId, BlockParts)`
    /// pairs (leaving the DiT's internal block vecs empty so host-window streaming owns them,
    /// `SW-7433`).
    #[allow(clippy::type_complexity)]
    pub fn take_all_blocks(
        &mut self,
    ) -> Vec<(Flux3BlockId, BlockParts<B::Flux3Linear, B::Tensor>)> {
        let mut out = Vec::with_capacity(
            self.image_blocks.len()
                + self.image_cond_blocks.len()
                + self.txt_blocks.len()
                + self.single_blocks.len(),
        );
        for (block, b) in self.image_blocks.drain(..).enumerate() {
            out.push((Flux3BlockId::Early { mode: 0, block }, b.into_parts()));
        }
        for (block, b) in self.image_cond_blocks.drain(..).enumerate() {
            out.push((Flux3BlockId::Early { mode: 1, block }, b.into_parts()));
        }
        for (block, b) in self.txt_blocks.drain(..).enumerate() {
            out.push((Flux3BlockId::Early { mode: 2, block }, b.into_parts()));
        }
        for (block, b) in self.single_blocks.drain(..).enumerate() {
            out.push((Flux3BlockId::Single { block }, b.into_parts()));
        }
        out
    }

    /// Release all resident blocks on MLX once lazy safetensors streaming is armed (`SW-7433`).
    pub fn release_blocks(&mut self) -> usize {
        let count = self.image_blocks.len()
            + self.image_cond_blocks.len()
            + self.txt_blocks.len()
            + self.single_blocks.len();
        self.image_blocks.clear();
        self.image_cond_blocks.clear();
        self.txt_blocks.clear();
        self.single_blocks.clear();
        count
    }

    /// Clone a single resident block into [`BlockParts`] (`SW-7433`).
    pub fn clone_block_parts(
        &self,
        id: Flux3BlockId,
    ) -> Result<BlockParts<B::Flux3Linear, B::Tensor>, B::Error>
    where
        B::Flux3Linear: Clone,
        B::Tensor: Clone,
    {
        let block = match id {
            Flux3BlockId::Early { mode, block } => self.early_block(mode, block)?,
            Flux3BlockId::Single { block } => self.single_blocks.get(block).ok_or_else(|| {
                CoreError::Msg(format!(
                    "flux3: single block {block} out of range (depth_single {})",
                    self.single_blocks.len()
                ))
            })?,
        };
        Ok(BlockParts {
            q_proj: block.q_proj.clone(),
            k_proj: block.k_proj.clone(),
            v_proj: block.v_proj.clone(),
            mlp_in: block.mlp_in.clone(),
            attn_out: block.attn_out.clone(),
            mlp_out: block.mlp_out.clone(),
            query_norm: block.query_norm.clone(),
            key_norm: block.key_norm.clone(),
        })
    }

    fn forward_single_block_checkpointed(
        &self,
        plan: &PreparedTrainingForward<B>,
        block_idx: usize,
        h: &B::Tensor,
    ) -> Result<B::Tensor, B::Error> {
        let block = self.single_blocks.get(block_idx).ok_or_else(|| {
            CoreError::Msg(format!(
                "flux3: single block {block_idx} out of range (depth_single {})",
                self.single_blocks.len()
            ))
        })?;
        block.forward_checkpointed(
            &self.backend,
            h,
            &plan.single_rope,
            &plan.sample_bounds,
            Modulation {
                shift: &plan.single_mod[0],
                scale: &plan.single_mod[1],
                gate: &plan.single_mod[2],
            },
            self.cfg.heads,
            self.compute,
        )
    }

    /// Execute the frozen `LastLayer` over the leading image tokens of `h` for each sample.
    pub fn forward_final_layer(
        &self,
        plan: &PreparedTrainingForward<B>,
        h: &B::Tensor,
    ) -> Result<B::Tensor, B::Error> {
        let b = &self.backend;
        let mut outs = Vec::with_capacity(plan.placement.len());
        for (s, &(start, end)) in plan.placement.iter().enumerate() {
            let image = b.narrow(h, 0, start, end - start)?;
            outs.push(self.final_layer.forward(b, &image, &plan.image_vecs[s])?);
        }
        let refs: Vec<&B::Tensor> = outs.iter().collect();
        promote_cat(b, &refs, 0)
    }

    /// Single-path forward supporting generation, PAG perturbation over `pag_layers`, and
    /// `OpMode::Composable` differentiable execution (selected cleanly through `Backend::OpMode`
    /// and backend state rather than a duplicated training branch).
    pub fn forward_pag(
        &self,
        samples: &[SampleTokens<'_, B::Tensor>],
        pag_layers: Option<&[u32]>,
    ) -> Result<B::Tensor, B::Error> {
        self.forward_guided(samples, pag_layers, None)
    }

    /// [`Self::forward_pag`] with optional Normalized Attention Guidance. Each sample's negative
    /// caption runs through the early text blocks as its own prompt (unguided, one bound per
    /// prompt) and joins that sample's single-stream rows last, `[image, image_cond, text,
    /// negative text]`; the shared NAG op then guides only the image rows. NAG refuses active PAG.
    pub fn forward_guided(
        &self,
        samples: &[SampleTokens<'_, B::Tensor>],
        pag_layers: Option<&[u32]>,
        nag: Option<Flux3Nag<'_, B::Tensor>>,
    ) -> Result<B::Tensor, B::Error> {
        if samples.is_empty() {
            return Err(CoreError::Msg("flux3: forward over no samples".into()).into());
        }
        if let Some(nag) = &nag {
            if pag_layers.is_some_and(|layers| !layers.is_empty()) {
                return Err(CoreError::Unsupported(
                    "flux3: NAG cannot be combined with active PAG".into(),
                )
                .into());
            }
            if nag.negatives.len() != samples.len() {
                return Err(CoreError::Msg(format!(
                    "flux3: NAG needs one negative caption per sample ({} for {} samples)",
                    nag.negatives.len(),
                    samples.len()
                ))
                .into());
            }
        }
        let b = &self.backend;
        let heads = self.cfg.heads;
        let compute = self.compute;
        let expected_txt_in = b.expected_text_in_channels(&self.state, &self.cfg);

        // --- per-mode packs (0 image, 1 image_cond, 2 text) -----------------------------------
        let mut data: [Vec<&B::Tensor>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut ids: [Vec<[f32; 4]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut bounds: [Vec<(usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut early: Vec<[[B::Tensor; 3]; 3]> = Vec::with_capacity(samples.len());
        let mut single: Vec<[[B::Tensor; 3]; 3]> = Vec::with_capacity(samples.len());
        let mut vecs: Vec<[B::Tensor; 3]> = Vec::with_capacity(samples.len());

        for s in samples {
            let img_dims = b.dims(s.image)?;
            let txt_dims = b.dims(s.text)?;
            if img_dims.len() != 2 || txt_dims.len() != 2 {
                return Err(CoreError::Msg(format!(
                    "flux3: expected 2-D image/text tokens, got {img_dims:?} / {txt_dims:?}"
                ))
                .into());
            }
            let (n_img, c_img) = (img_dims[0], img_dims[1]);
            let (n_txt, c_txt) = (txt_dims[0], txt_dims[1]);
            if s.image_ids.len() != n_img || s.text_ids.len() != n_txt {
                return Err(CoreError::Msg(format!(
                    "flux3: ids ({} image, {} text) do not match the tokens ({n_img}, {n_txt})",
                    s.image_ids.len(),
                    s.text_ids.len()
                ))
                .into());
            }
            if c_img != self.cfg.image_in_channels || c_txt != expected_txt_in {
                return Err(CoreError::Msg(format!(
                    "flux3: token widths {img_dims:?} / {txt_dims:?} do not match the DiT ({} / {})",
                    self.cfg.image_in_channels, self.cfg.text_in_channels
                ))
                .into());
            }
            push_mode(
                b,
                0,
                &mut data,
                &mut ids,
                &mut bounds,
                Some((s.image, s.image_ids)),
            )?;
            push_mode(b, 1, &mut data, &mut ids, &mut bounds, s.image_cond)?;
            push_mode(
                b,
                2,
                &mut data,
                &mut ids,
                &mut bounds,
                Some((s.text, s.text_ids)),
            )?;

            let v_img = self.mode_vec(s.timestep, s.target_timestep)?;
            let v_zero = self.mode_vec(0.0, s.target_timestep)?;
            let v = [v_img, v_zero.clone(), v_zero];
            let mut e: Vec<[B::Tensor; 3]> = Vec::with_capacity(3);
            let mut g: Vec<[B::Tensor; 3]> = Vec::with_capacity(3);
            for (mode, vec) in v.iter().enumerate() {
                e.push(self.early_mod[mode].forward(b, vec)?);
                g.push(self.single_mod[mode].forward(b, vec)?);
            }
            early.push([e.remove(0), e.remove(0), e.remove(0)]);
            single.push([g.remove(0), g.remove(0), g.remove(0)]);
            vecs.push(v);
        }
        // Active NAG: each sample's negative caption is one more text prompt (text bounds
        // `samples.len()..`), sharing its sample's text modulation.
        if let Some(nag) = &nag {
            for negative in nag.negatives {
                let dims = b.dims(negative.tokens)?;
                if dims.len() != 2 || dims[1] != expected_txt_in {
                    return Err(CoreError::Msg(format!(
                        "flux3: NAG negative caption tokens {dims:?} do not match the DiT text width \
                         {expected_txt_in}"
                    ))
                    .into());
                }
                push_mode(
                    b,
                    2,
                    &mut data,
                    &mut ids,
                    &mut bounds,
                    Some((negative.tokens, negative.ids)),
                )?;
            }
        }

        // --- per-mode streams ------------------------------------------------------------------
        let mut streams: [Option<B::Tensor>; 3] = [None, None, None];
        for mode in 0..3 {
            if data[mode].is_empty() {
                continue;
            }
            let x = promote_cat(b, &data[mode], 0)?;
            let x = match mode {
                0 => b.apply_flux3_linear(&self.emb_in_image, &x)?,
                1 => b.apply_flux3_linear(&self.emb_in_image_cond, &x)?,
                _ => b.project_text_tokens(&self.state, &self.txt_in, &x, &self.device)?,
            };
            let rope = self.rope(&ids[mode])?;
            let m = self.broadcast_modulation(&early, mode, &bounds[mode])?;
            let blocks = match mode {
                0 => &self.image_blocks,
                1 => &self.image_cond_blocks,
                _ => &self.txt_blocks,
            };
            let mut x = x;
            if blocks.is_empty() && self.cfg.depth > 0 {
                let Some(streamed_x) =
                    b.run_streamed_early_blocks(&self.state, mode, x, |idx, parts, cur| {
                        let pag_placements = (mode == 0)
                            .then(|| {
                                pag_layers.and_then(|layers| {
                                    layers
                                        .binary_search(&(idx as u32))
                                        .ok()
                                        .map(|_| bounds[0].as_slice())
                                })
                            })
                            .flatten();
                        forward_block_with_linears(
                            b,
                            [
                                &parts.q_proj,
                                &parts.k_proj,
                                &parts.v_proj,
                                &parts.mlp_in,
                                &parts.attn_out,
                                &parts.mlp_out,
                            ],
                            None,
                            &parts.query_norm,
                            &parts.key_norm,
                            &cur,
                            &rope,
                            &bounds[mode],
                            Modulation {
                                shift: &m[0],
                                scale: &m[1],
                                gate: &m[2],
                            },
                            heads,
                            compute,
                            pag_placements.map(BlockGuidance::Pag),
                        )
                    })?
                else {
                    return Err(CoreError::Msg(format!(
                        "flux3: early blocks (mode {mode}) are not resident (depth={}) and backend returned no streamed execution",
                        self.cfg.depth
                    ))
                    .into());
                };
                x = streamed_x;
            } else {
                for (idx, block) in blocks.iter().enumerate() {
                    let pag_placements = (mode == 0)
                        .then(|| {
                            pag_layers.and_then(|layers| {
                                layers
                                    .binary_search(&(idx as u32))
                                    .ok()
                                    .map(|_| bounds[0].as_slice())
                            })
                        })
                        .flatten();
                    x = block.forward(
                        b,
                        &x,
                        &rope,
                        &bounds[mode],
                        Modulation {
                            shift: &m[0],
                            scale: &m[1],
                            gate: &m[2],
                        },
                        heads,
                        compute,
                        pag_placements.map(BlockGuidance::Pag),
                    )?;
                }
            }
            streams[mode] = Some(x);
        }

        // --- single stream: per sample, [image, image_cond, text] -------------------------------
        let hidden = self.cfg.hidden;
        let mut chunks: Vec<B::Tensor> = Vec::new();
        let mut id_chunks: Vec<[f32; 4]> = Vec::new();
        let mut mods: [Vec<B::Tensor>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut run_lengths: Vec<usize> = Vec::new();
        let mut sample_bounds: Vec<(usize, usize)> = Vec::with_capacity(samples.len());
        let mut placement: Vec<(usize, usize)> = Vec::with_capacity(samples.len());
        let mut nag_layouts: Vec<NagLayout> = Vec::new();
        let mut offset = 0usize;
        for (s, single_rows) in single.iter().enumerate() {
            let start = offset;
            // `[image, image_cond, text]`, then the NAG negative caption (text mode, bound
            // `samples.len() + s`).
            let negative = nag.as_ref().map(|_| (2, samples.len() + s));
            let mut rows = [0usize; 4];
            for (slot, (mode, bound)) in [(0, s), (1, s), (2, s)]
                .into_iter()
                .chain(negative)
                .enumerate()
            {
                let (span_a, span_b) = bounds[mode][bound];
                if span_b > span_a {
                    let stream = streams[mode].as_ref().expect("a non-empty mode ran");
                    chunks.push(b.narrow(stream, 0, span_a, span_b - span_a)?);
                    id_chunks.extend_from_slice(&ids[mode][span_a..span_b]);
                    for (i, m) in mods.iter_mut().enumerate() {
                        m.push(single_rows[mode][i].clone());
                    }
                    let len = span_b - span_a;
                    run_lengths.push(len);
                    if mode == 0 {
                        placement.push((offset, offset + len));
                    }
                    rows[slot] = len;
                    offset += len;
                }
            }
            sample_bounds.push((start, offset));
            if nag.is_some() {
                let [image, image_cond, text, negative] = rows;
                nag_layouts.push(single_stream_nag_layout(image, image_cond, text, negative)?);
            }
        }
        let nag_guidance = nag
            .as_ref()
            .map(|nag| BlockGuidance::Nag(&nag_layouts, nag.config));
        let chunk_refs: Vec<&B::Tensor> = chunks.iter().collect();
        let mut h = promote_cat(b, &chunk_refs, 0)?;
        let rope = self.rope(&id_chunks)?;
        let expand = |rows: &[B::Tensor]| -> Result<B::Tensor, B::Error> {
            let mut parts = Vec::with_capacity(rows.len());
            for (row, &len) in rows.iter().zip(&run_lengths) {
                parts.push(b.expand_modulation_row(row, len, hidden)?);
            }
            let refs: Vec<&B::Tensor> = parts.iter().collect();
            promote_cat(b, &refs, 0)
        };
        let m = [expand(&mods[0])?, expand(&mods[1])?, expand(&mods[2])?];
        let depth = self.cfg.depth;
        if self.single_blocks.is_empty() && self.cfg.depth_single > 0 {
            let Some(streamed_h) =
                b.run_streamed_single_blocks(&self.state, h, |idx, parts, cur| {
                    let pag_placements = pag_layers.and_then(|layers| {
                        layers
                            .binary_search(&((depth + idx) as u32))
                            .ok()
                            .map(|_| placement.as_slice())
                    });
                    forward_block_with_linears(
                        b,
                        [
                            &parts.q_proj,
                            &parts.k_proj,
                            &parts.v_proj,
                            &parts.mlp_in,
                            &parts.attn_out,
                            &parts.mlp_out,
                        ],
                        None,
                        &parts.query_norm,
                        &parts.key_norm,
                        &cur,
                        &rope,
                        &sample_bounds,
                        Modulation {
                            shift: &m[0],
                            scale: &m[1],
                            gate: &m[2],
                        },
                        heads,
                        compute,
                        pag_placements.map(BlockGuidance::Pag).or(nag_guidance),
                    )
                })?
            else {
                return Err(CoreError::Msg(format!(
                    "flux3: single blocks are not resident (depth_single={}) and backend returned no streamed execution",
                    self.cfg.depth_single
                ))
                .into());
            };
            h = streamed_h;
        } else {
            for (idx, block) in self.single_blocks.iter().enumerate() {
                let pag_placements = pag_layers.and_then(|layers| {
                    layers
                        .binary_search(&((depth + idx) as u32))
                        .ok()
                        .map(|_| placement.as_slice())
                });
                h = block.forward(
                    b,
                    &h,
                    &rope,
                    &sample_bounds,
                    Modulation {
                        shift: &m[0],
                        scale: &m[1],
                        gate: &m[2],
                    },
                    heads,
                    compute,
                    pag_placements.map(BlockGuidance::Pag).or(nag_guidance),
                )?;
            }
        }

        // --- leading image tokens through LastLayer --------------------------------------------
        let mut outs = Vec::with_capacity(samples.len());
        for (s, &(start, end)) in placement.iter().enumerate() {
            let image = b.narrow(&h, 0, start, end - start)?;
            outs.push(self.final_layer.forward(b, &image, &vecs[s][0])?);
        }
        let refs: Vec<&B::Tensor> = outs.iter().collect();
        promote_cat(b, &refs, 0)
    }

    fn broadcast_modulation(
        &self,
        rows: &[[[B::Tensor; 3]; 3]],
        mode: usize,
        bounds: &[(usize, usize)],
    ) -> Result<[B::Tensor; 3], B::Error> {
        let hidden = self.cfg.hidden;
        let b = &self.backend;
        let one = |i: usize| -> Result<B::Tensor, B::Error> {
            let mut parts = Vec::with_capacity(bounds.len());
            for (s, &(span_a, span_b)) in bounds.iter().enumerate() {
                if span_b > span_a {
                    // NAG negative captions follow every sample's prompt in the text bounds and
                    // share their sample's modulation.
                    parts.push(b.expand_modulation_row(
                        &rows[s % rows.len()][mode][i],
                        span_b - span_a,
                        hidden,
                    )?);
                }
            }
            let refs: Vec<&B::Tensor> = parts.iter().collect();
            promote_cat(b, &refs, 0)
        };
        Ok([one(0)?, one(1)?, one(2)?])
    }
}
