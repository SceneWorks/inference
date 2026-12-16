//! The **`WanVACETransformer3DModel`** DiT + the host-side VACE conditioning construction — the candle
//! (Windows/CUDA) sibling of `mlx-gen-wan`'s `vace.rs`. Ported from the diffusers
//! `transformer_wan_vace.py` + `WanVACEPipeline` (Wan2.1-VACE-14B).
//!
//! **VACE is purely additive on the base Wan DiT.** The base block math (`crate::transformer::Block`
//! — AdaLN self-attn with 3-axis RoPE + qk-RMSNorm, cross-attn to UMT5, gated-GELU FFN) is unchanged;
//! VACE adds (a) a `vace_patch_embedding` (a 96-ch patchify→linear), (b) `len(vace_layers)`
//! `VaceBlock`s that produce per-layer "hints" from the control latent, and (c) hint injection
//! `hidden += proj_out(control)·scale` at each main layer in `vace_layers`. The control latent is the
//! 96-channel `cat([video_latents(32), mask_latents(64)], C)` the host builds from the masked control
//! clip + reference images ([`prepare_video_latents`] / [`prepare_masks`] / [`build_vace_control`]).
//!
//! **Dtypes:** the DiT runs **bf16** (norms / modulation / RoPE upcast to f32 inside `Block`) — the
//! candle Wan regime; the z16 VAE runs f32. This mirrors the validated candle base Wan 14B path
//! (`wan2_2_t2v_14b`), not the mlx f32-residual stream (the candle base keeps the inter-block stream in
//! bf16; VACE follows it).

use candle_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackLayout, CandleBlockStack,
};
use candle_gen::candle_core::{DType, Device, Error as CoreError, Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::conditioning::{
    rebuild_vace_control_grid, BackendRefBundle, BoundaryRebuildSupport, BoundaryTransitionPlan,
    ConditioningModuleKind, ConditioningModuleSpec, GridAlignedEntry, PhaseGeometry,
    VaceControlGridLayout, VaceHintInjector,
};
use candle_gen::gen_core::{CancelFlag, GenerationRequest};
use candle_gen::{CandleError, Result as CResult};

use crate::config::WanVaceConfig;
use crate::model_vace::ProviderVae;
use crate::quant::QLinear;
use crate::scheduler::{Sampler, WanNativeDriver};
use crate::transformer::{timestep_sinusoid, Block, PreparedBlockCrossKv, WanCrossNag};

/// The z16 VAE temporal/spatial strides (Wan2.1; VACE is Wan2.1-based).
const VAE_T: usize = ProviderVae::VAE_TILING.temporal_scale as usize;
const VAE_S: usize = ProviderVae::VAE_TILING.spatial_scale as usize;

/// Squeeze a diffusers Conv3d patch-embedding weight `[dim, in, pt, ph, pw]` → a per-frame conv2d
/// `[dim, in, ph, pw]` (the patch temporal kernel `pt` is 1 for Wan). Mirrors
/// [`crate::transformer::WanTransformer`]'s patch handling.
fn load_patch_conv(
    vb: &VarBuilder,
    name: &str,
    dim: usize,
    in_c: usize,
    patch: (usize, usize, usize),
) -> Result<(Tensor, Tensor)> {
    let (pt, ph, pw) = patch;
    let w = vb
        .get((dim, in_c, pt, ph, pw), &format!("{name}.weight"))?
        .narrow(2, 0, 1)?
        .squeeze(2)?
        .contiguous()?;
    let b = vb
        .get(dim, &format!("{name}.bias"))?
        .reshape((1, dim, 1, 1))?;
    Ok((w, b))
}

/// A VACE block: a [`Block`] over the **control** stream, plus `proj_in` (block 0 only — injects the
/// main noisy-latent tokens into the control stream once) and `proj_out` (every block — emits the
/// per-layer hint). Diffusers `WanVACETransformerBlock`.
struct VaceBlock {
    proj_in: Option<QLinear>,
    core: Block,
    proj_out: QLinear,
}

/// Request-scoped text K/V for both VACE's control-stack blocks and its base Wan blocks.
struct PreparedVaceCrossKv {
    vace_blocks: Vec<PreparedBlockCrossKv>,
    main_blocks: Vec<PreparedBlockCrossKv>,
    deferred_context: Option<Tensor>,
    /// NAG on the base Wan blocks only (SW-7522): the control stack's queries are control tokens,
    /// which stay unguided.
    nag: Option<WanCrossNag>,
}

/// NAG on one VACE denoise range (SW-7522): the negative prompt projected by the running expert's
/// text embedder, the resolved controls, and the number of leading reference-image latent frames,
/// whose tokens stay unguided.
#[derive(Clone, Copy)]
pub struct VaceNag<'a> {
    pub negative: &'a Tensor,
    pub config: &'a candle_gen::gen_core::NagConfig,
    pub reference_frames: usize,
}

impl VaceBlock {
    fn new(cfg: &WanVaceConfig, vb: VarBuilder, has_proj_in: bool) -> Result<Self> {
        let dim = cfg.base.dim;
        let proj_in = if has_proj_in {
            Some(QLinear::linear_detect(dim, dim, &vb, "proj_in", true)?)
        } else {
            None
        };
        Ok(Self {
            proj_in,
            core: Block::new(&cfg.base, vb.clone())?,
            proj_out: QLinear::linear_detect(dim, dim, &vb, "proj_out", true)?,
        })
    }

    /// `control`/`hidden_tokens`: `[B,L,dim]` (bf16). Returns `(hint, new_control)` both bf16: the hint
    /// added to the main stream at the matching vace layer, and the control stream threaded forward.
    /// `proj_in` (block 0 only) injects the main noisy-latent tokens into the control stream once.
    fn prepare_cross_kv(&self, context: &Tensor) -> Result<PreparedBlockCrossKv> {
        self.core.prepare_cross_kv(context)
    }

    fn forward_prepared(
        &self,
        control: &Tensor,
        hidden_tokens: &Tensor,
        temb6: &Tensor,
        cross_kv: &PreparedBlockCrossKv,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let control = match &self.proj_in {
            Some(p) => p.forward(control)?.broadcast_add(hidden_tokens)?,
            None => control.clone(),
        };
        let new_control = self
            .core
            .forward_prepared(&control, temb6, cross_kv, cos, sin)?;
        let hint = self.proj_out.forward(&new_control)?;
        Ok((hint, new_control))
    }
}

struct WanVaceDeferredBlockStream {
    blocks_vb: VarBuilder<'static>,
    window: usize,
    cancel: CancelFlag,
}

/// The Wan-VACE DiT (Wan2.1-VACE-14B): the base Wan transformer plus the VACE control path. Reads
/// diffusers tensor names directly (the VACE checkpoint ships diffusers layout). Runs bf16.
pub struct WanVaceTransformer {
    patch_w: Tensor, // patch_embedding (16→dim), conv2d weight
    patch_b: Tensor,
    vace_patch_w: Tensor, // vace_patch_embedding (96→dim)
    vace_patch_b: Tensor,
    text_l1: QLinear,
    text_l2: QLinear,
    time_l1: QLinear,
    time_l2: QLinear,
    time_proj: QLinear,
    blocks: Vec<Block>,
    block_stream: Option<WanVaceDeferredBlockStream>,
    vace_blocks: Vec<VaceBlock>,
    scale_shift_table: Tensor, // head [1,2,dim] f32
    proj_out: QLinear,         // head proj
    cfg: WanVaceConfig,
    device: Device,
    dtype: DType,
}

impl WanVaceTransformer {
    pub fn new(cfg: &WanVaceConfig, vb: VarBuilder) -> Result<Self> {
        let base = &cfg.base;
        let dim = base.dim;
        let (pt, ph, pw) = base.patch;

        let (patch_w, patch_b) =
            load_patch_conv(&vb, "patch_embedding", dim, base.in_channels, base.patch)?;
        let (vace_patch_w, vace_patch_b) = load_patch_conv(
            &vb,
            "vace_patch_embedding",
            dim,
            cfg.vace_in_channels,
            base.patch,
        )?;

        let ce = vb.pp("condition_embedder");
        let text_l1 =
            QLinear::linear_detect(base.text_dim, dim, &ce, "text_embedder.linear_1", true)?;
        let text_l2 = QLinear::linear_detect(dim, dim, &ce, "text_embedder.linear_2", true)?;
        let time_l1 =
            QLinear::linear_detect(base.freq_dim, dim, &ce, "time_embedder.linear_1", true)?;
        let time_l2 = QLinear::linear_detect(dim, dim, &ce, "time_embedder.linear_2", true)?;
        let time_proj = QLinear::linear_detect(dim, 6 * dim, &ce, "time_proj", true)?;

        let mut blocks = Vec::with_capacity(base.num_layers);
        for i in 0..base.num_layers {
            blocks.push(Block::new(base, vb.pp("blocks").pp(i))?);
        }

        // VACE blocks: `vace_blocks.0` carries `proj_in` (injects the main tokens into the control
        // stream once); every block carries `proj_out` (emits its per-layer hint).
        let mut vace_blocks = Vec::with_capacity(cfg.vace_layers.len());
        for j in 0..cfg.vace_layers.len() {
            vace_blocks.push(VaceBlock::new(cfg, vb.pp("vace_blocks").pp(j), j == 0)?);
        }

        let proj_out =
            QLinear::linear_detect(dim, base.out_channels * pt * ph * pw, &vb, "proj_out", true)?;
        let scale_shift_table = vb
            .get((1, 2, dim), "scale_shift_table")?
            .to_dtype(DType::F32)?;

        Ok(Self {
            patch_w,
            patch_b,
            vace_patch_w,
            vace_patch_b,
            text_l1,
            text_l2,
            time_l1,
            time_l2,
            time_proj,
            blocks,
            block_stream: None,
            vace_blocks,
            scale_shift_table,
            proj_out,
            cfg: cfg.clone(),
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    /// Build the VACE DiT with **deferred main-block materialization** (`SW-7440`): embeds, VACE
    /// hint blocks, and the output head stay resident while `blocks.*` stream `window` blocks at a
    /// time onto `device` via [`candle_gen::block_stack::run_streamed`] with [`VaceHintInjector`].
    pub fn new_deferred(
        cfg: &WanVaceConfig,
        vb: VarBuilder<'static>,
        window: usize,
        cancel: CancelFlag,
    ) -> Result<Self> {
        if window == 0 {
            return Err(CoreError::Msg(
                "wan-vace block-stream window must be >= 1".into(),
            ));
        }
        let base = &cfg.base;
        let dim = base.dim;
        let (pt, ph, pw) = base.patch;

        let (patch_w, patch_b) =
            load_patch_conv(&vb, "patch_embedding", dim, base.in_channels, base.patch)?;
        let (vace_patch_w, vace_patch_b) = load_patch_conv(
            &vb,
            "vace_patch_embedding",
            dim,
            cfg.vace_in_channels,
            base.patch,
        )?;

        let ce = vb.pp("condition_embedder");
        let text_l1 =
            QLinear::linear_detect(base.text_dim, dim, &ce, "text_embedder.linear_1", true)?;
        let text_l2 = QLinear::linear_detect(dim, dim, &ce, "text_embedder.linear_2", true)?;
        let time_l1 =
            QLinear::linear_detect(base.freq_dim, dim, &ce, "time_embedder.linear_1", true)?;
        let time_l2 = QLinear::linear_detect(dim, dim, &ce, "time_embedder.linear_2", true)?;
        let time_proj = QLinear::linear_detect(dim, 6 * dim, &ce, "time_proj", true)?;

        let mut vace_blocks = Vec::with_capacity(cfg.vace_layers.len());
        for j in 0..cfg.vace_layers.len() {
            vace_blocks.push(VaceBlock::new(cfg, vb.pp("vace_blocks").pp(j), j == 0)?);
        }

        let proj_out =
            QLinear::linear_detect(dim, base.out_channels * pt * ph * pw, &vb, "proj_out", true)?;
        let scale_shift_table = vb
            .get((1, 2, dim), "scale_shift_table")?
            .to_dtype(DType::F32)?;

        Ok(Self {
            patch_w,
            patch_b,
            vace_patch_w,
            vace_patch_b,
            text_l1,
            text_l2,
            time_l1,
            time_l2,
            time_proj,
            blocks: Vec::new(),
            block_stream: Some(WanVaceDeferredBlockStream {
                blocks_vb: vb.pp("blocks"),
                window,
                cancel,
            }),
            vace_blocks,
            scale_shift_table,
            proj_out,
            cfg: cfg.clone(),
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    /// Project UMT5 prompt embeds `[B,S,4096]` → cross-attn context `[B,S,dim]` (bf16, constant across
    /// the denoise loop), `gelu_tanh` between the two linears (PixArtAlphaTextProjection).
    pub fn embed_text(&self, prompt_embeds: &Tensor) -> Result<Tensor> {
        let x = prompt_embeds.to_dtype(self.dtype)?;
        self.text_l2.forward(&self.text_l1.forward(&x)?.gelu()?)
    }

    /// Prepare the K/V heads which are invariant for one projected conditioning payload. This cache
    /// belongs to the caller's request scope and covers both VACE control and main Wan block stacks.
    fn prepare_cross_kv(&self, context: &Tensor) -> Result<PreparedVaceCrossKv> {
        if let Some((s_kv, dtype)) = crate::sc20686_observer::campaign_evidence(|| {
            let (_, s_kv, _) = context.dims3()?;
            Ok::<_, candle_gen::candle_core::Error>((s_kv, format!("{:?}", context.dtype())))
        })
        .transpose()?
        {
            crate::sc20686_observer::bind_cross_kv_geometry(
                (self.vace_blocks.len() + self.cfg.base.num_layers) as u32,
                0,
                0,
                0,
                s_kv as u64,
                dtype,
            );
        }
        let vace_blocks = self
            .vace_blocks
            .iter()
            .map(|block| block.prepare_cross_kv(context))
            .collect::<Result<Vec<_>>>()?;
        if self.block_stream.is_some() {
            return Ok(PreparedVaceCrossKv {
                vace_blocks,
                main_blocks: Vec::new(),
                deferred_context: Some(context.clone()),
                nag: None,
            });
        }
        Ok(PreparedVaceCrossKv {
            vace_blocks,
            main_blocks: self
                .blocks
                .iter()
                .map(|block| block.prepare_cross_kv(context))
                .collect::<Result<Vec<_>>>()?,
            deferred_context: None,
            nag: None,
        })
    }

    /// Bind NAG onto the base Wan blocks of a prepared text cache (SW-7522). The VACE control blocks
    /// keep the positive prompt only.
    fn bind_cross_nag(
        &self,
        mut cross_kv: PreparedVaceCrossKv,
        nag: &WanCrossNag,
    ) -> Result<PreparedVaceCrossKv> {
        for (block, kv) in self.blocks.iter().zip(cross_kv.main_blocks.iter_mut()) {
            block.bind_cross_nag(kv, nag)?;
        }
        cross_kv.nag = Some(nag.clone());
        Ok(cross_kv)
    }

    /// Per-frame strided conv2d patchify of a `[B,C,F,Hl,Wl]` latent → tokens `[B, L, dim]` (bf16).
    fn patchify(&self, latent: &Tensor, w: &Tensor, b: &Tensor, in_c: usize) -> Result<Tensor> {
        let (bb, _c, f, hl, wl) = latent.dims5()?;
        let (_pt, ph, pw) = self.cfg.base.patch;
        // Square spatial patch assumed: the conv2d stride below and the `wl / ph` width-token count use
        // `ph` for both axes. Correct for every shipped Wan config (ph == pw); asserts guard variant ports.
        debug_assert_eq!(
            ph, pw,
            "wan-vace patchify assumes a square spatial patch (ph == pw)"
        );
        let dim = self.cfg.base.dim;
        let merged = latent
            .permute((0, 2, 1, 3, 4))?
            .reshape((bb * f, in_c, hl, wl))?
            .contiguous()?
            .to_dtype(self.dtype)?;
        let y = merged.conv2d(w, 0, ph, 1, 1)?.broadcast_add(b)?; // [B*F,dim,pph,ppw]
        let pph = hl / ph;
        let ppw = wl / ph; // square patch: width divides by `ph` too (see debug_assert above)
        y.reshape((bb, f, dim, pph, ppw))?
            .permute((0, 1, 3, 4, 2))? // [B,F,pph,ppw,dim]
            .reshape((bb, f * pph * ppw, dim))?
            .contiguous()
    }

    /// Embed the 96-ch control latent `[1,96,F,Hl,Wl]` via `vace_patch_embedding`, zero-padded to the
    /// main token length `l`. Computed once per generate (constant across denoise steps).
    pub fn embed_control(&self, control: &Tensor, l: usize) -> Result<Tensor> {
        let emb = self.patchify(
            control,
            &self.vace_patch_w,
            &self.vace_patch_b,
            self.cfg.vace_in_channels,
        )?;
        let lc = emb.dim(1)?;
        let dim = self.cfg.base.dim;
        match lc.cmp(&l) {
            std::cmp::Ordering::Less => {
                let pad = Tensor::zeros((emb.dim(0)?, l - lc, dim), self.dtype, &self.device)?;
                Tensor::cat(&[&emb, &pad], 1)
            }
            std::cmp::Ordering::Greater => Err(CoreError::Msg(format!(
                "wan-vace: control token count {lc} exceeds latent token count {l}; the control clip \
                 resolution must match the generation resolution"
            ))),
            std::cmp::Ordering::Equal => Ok(emb),
        }
    }

    /// Time embedding: `temb [B,dim]` (head modulation) + `temb6 [B,6,dim]` (per-block modulation, f32).
    fn time_embed(&self, t: f64, b: usize) -> Result<(Tensor, Tensor)> {
        let dim = self.cfg.base.dim;
        let sinus =
            timestep_sinusoid(t, self.cfg.base.freq_dim, b, &self.device)?.to_dtype(self.dtype)?;
        let temb = self
            .time_l2
            .forward(&self.time_l1.forward(&sinus)?.silu()?)?; // [B,dim]
        let temb6 = self
            .time_proj
            .forward(&temb.silu()?)?
            .reshape((b, 6, dim))?
            .to_dtype(DType::F32)?;
        Ok((temb, temb6))
    }

    /// Output head: modulated non-affine norm + the `proj_out` projection, then unpatchify → velocity
    /// `[B, out_c, F, Hl, Wl]` (f32).
    fn head(&self, hidden: &Tensor, temb: &Tensor, grid: (usize, usize, usize)) -> Result<Tensor> {
        let (b, _l, _dim) = hidden.dims3()?;
        let (ppf, pph, ppw) = grid;
        let (pt, ph, pw) = self.cfg.base.patch;
        let oc = self.cfg.base.out_channels;
        let head_mod = self
            .scale_shift_table
            .broadcast_add(&temb.unsqueeze(1)?.to_dtype(DType::F32)?)?; // [B,2,dim]
        let shift = head_mod.narrow(1, 0, 1)?;
        let scale = head_mod.narrow(1, 1, 1)?;
        let hf = hidden.to_dtype(DType::F32)?;
        let normed =
            crate::transformer::wan_adaln(&hf, self.cfg.base.eps, &scale, &shift, self.dtype)?;
        let out = self.proj_out.forward(&normed)?; // [B,L,out_c*patch]
        out.reshape(&[b, ppf, pph, ppw, pt, ph, pw, oc][..])?
            .permute(&[0usize, 7, 1, 4, 2, 5, 3, 6][..])?
            .reshape((b, oc, ppf * pt, pph * ph, ppw * pw))?
            .to_dtype(DType::F32)
    }

    /// VACE forward with a pre-embedded control latent (`embed_control`, computed once). `latents`:
    /// `[1,16,F,Hl,Wl]` (f32). `control_emb`: `[1,L,dim]` (bf16). `context`: `[1,S,dim]` (bf16,
    /// projected). `scales`: one `control_hidden_states_scale` per `vace_layers` entry. Returns the
    /// predicted velocity `[1,16,F,Hl,Wl]` (f32).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cached(
        &self,
        latents: &Tensor,
        t: f64,
        control_emb: &Tensor,
        context: &Tensor,
        scales: &[f32],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let cross_kv = self.prepare_cross_kv(context)?;
        self.forward_cached_prepared(latents, t, control_emb, &cross_kv, scales, cos, sin)
    }

    /// VACE forward against request-scoped prepared text K/V.
    #[allow(clippy::too_many_arguments)]
    fn forward_cached_prepared(
        &self,
        latents: &Tensor,
        t: f64,
        control_emb: &Tensor,
        cross_kv: &PreparedVaceCrossKv,
        scales: &[f32],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        if scales.len() != self.cfg.vace_layers.len() {
            return Err(CoreError::Msg(format!(
                "wan-vace: control scales len {} != vace_layers len {}",
                scales.len(),
                self.cfg.vace_layers.len()
            )));
        }
        if cross_kv.vace_blocks.len() != self.vace_blocks.len()
            || (self.block_stream.is_none() && cross_kv.main_blocks.len() != self.blocks.len())
        {
            return Err(CoreError::Msg(
                "wan-vace: prepared cross K/V does not match transformer".into(),
            ));
        }
        let (b, _c, f, hl, wl) = latents.dims5()?;
        let (pt, ph, pw) = self.cfg.base.patch;
        debug_assert_eq!(
            ph, pw,
            "wan-vace grid assumes a square spatial patch (ph == pw)"
        );
        let grid = (f / pt, hl / ph, wl / ph); // width uses `ph` too (square patch)

        // Patch-embed the noisy latent → [B,L,dim] (bf16).
        let x_tokens = self.patchify(
            latents,
            &self.patch_w,
            &self.patch_b,
            self.cfg.base.in_channels,
        )?;
        let (temb, temb6) = self.time_embed(t, b)?;

        // VACE hint prep: thread the control stream through every vace block, collect hints.
        let mut control_hs = control_emb.clone();
        let mut hints: Vec<Tensor> = Vec::with_capacity(self.vace_blocks.len());
        for (vb, kv) in self.vace_blocks.iter().zip(&cross_kv.vace_blocks) {
            let (hint, new_control) =
                vb.forward_prepared(&control_hs, &x_tokens, &temb6, kv, cos, sin)?;
            hints.push(hint);
            control_hs = new_control;
        }

        // Main blocks driven by shared CandleBlockStack + VaceHintInjector (`SW-7007` / `SW-7008` / `SW-7440`).
        let vace_hook = VaceHintInjector::new(self.cfg.vace_layers.clone(), hints, scales.to_vec())
            .map_err(|e| CoreError::Msg(e.to_string()))?;
        let mut step_cache_hook = candle_gen::step_cache::StepCacheSingleBlockHooks::new(vace_hook);
        let stack = CandleBlockStack::new(self.block_stack_layout())
            .map_err(|e| CoreError::Msg(e.to_string()))?;
        let (x, _) = if let Some(stream) = &self.block_stream {
            let context = cross_kv.deferred_context.as_ref().ok_or_else(|| {
                CoreError::Msg(
                    "wan-vace: streamed transformer requires deferred cross-attention context"
                        .into(),
                )
            })?;
            candle_gen::block_stack::run_streamed(
                &stack,
                &self.device,
                0,
                &BlockStackConfig::windowed(stream.window),
                &stream.cancel,
                x_tokens,
                &mut step_cache_hook,
                || Ok(stream.blocks_vb.clone()),
                |vb, idx| Ok(Block::new(&self.cfg.base, vb.pp(idx))?),
                |blk, state, _kv, _ctx| {
                    let kv = blk.prepare_cross_kv_nag(context, cross_kv.nag.as_ref())?;
                    Ok(blk.forward_prepared(&state, &temb6, &kv, cos, sin)?)
                },
            )
            .map_err(|err| match err {
                CandleError::Candle(ce) => ce,
                CandleError::Canceled => CoreError::wrap(CandleError::Canceled),
                other => CoreError::Msg(other.to_string()),
            })?
        } else {
            let cancel = CancelFlag::default();
            stack
                .run_resident(
                    0,
                    &self.blocks,
                    &BlockStackConfig::resident_default(),
                    &cancel,
                    x_tokens,
                    &mut step_cache_hook,
                    |blk, state, _kv, ctx| {
                        let kv = &cross_kv.main_blocks[ctx.local_index];
                        Ok(blk.forward_prepared(&state, &temb6, kv, cos, sin)?)
                    },
                )
                .map_err(|err| match err {
                    CandleError::Candle(ce) => ce,
                    CandleError::Canceled => CoreError::wrap(CandleError::Canceled),
                    other => CoreError::Msg(other.to_string()),
                })?
        };
        self.head(&x, &temb, grid)
    }

    /// Declarative [`BlockStackLayout`] for this Wan-VACE transformer (`SW-7007` / `SW-7008` / `SW-7440`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        BlockStackLayout::single_group(
            "wan_vace",
            BlockGroupLayout::new(
                "blocks",
                "blocks.",
                BlockGroupKind::CrossAttention,
                self.cfg.base.num_layers,
            )
            .with_streamable(true),
        )
    }

    #[cfg(test)]
    #[allow(clippy::unnecessary_map_or)] // `Option::is_none_or` is newer than the repository MSRV.
    fn all_projections_packed(&self) -> bool {
        self.text_l1.is_packed()
            && self.text_l2.is_packed()
            && self.time_l1.is_packed()
            && self.time_l2.is_packed()
            && self.time_proj.is_packed()
            && self.proj_out.is_packed()
            && self
                .blocks
                .iter()
                .all(crate::transformer::Block::all_projections_packed)
            && self.vace_blocks.iter().all(|block| {
                block.proj_in.as_ref().map_or(true, QLinear::is_packed)
                    && block.proj_out.is_packed()
                    && block.core.all_projections_packed()
            })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

// ============================================================================================
// VACE conditioning construction (the host / VAE side) — builds the 96-ch control latent.
//
// `control = cat([video_latents(32), mask_latents(64)], C)`. Mirrors diffusers `WanVACEPipeline`'s
// `prepare_video_latents` + `prepare_masks` + the `__call__` concat (single batch). The VAE-encode +
// normalize is the validated [`WanVae16::encode`]; the new pieces are the mask 8×8-unfold + nearest-
// exact temporal resample, the inactive/reactive split, and the reference-frame prepend.
// ============================================================================================

/// Binarize a soft control mask: `where(mask > 0.5, 1.0, 0.0)` (diffusers `prepare_video_latents`).
pub fn binarize_mask(mask: &Tensor) -> Result<Tensor> {
    mask.gt(0.5f64)?.to_dtype(DType::F32)
}

/// Nearest-exact temporal resample along the frame axis (`axis`) → `out_t` frames. torch
/// `mode="nearest-exact"`: `src = floor((i + 0.5)·F / out_t)`, clamped to `[0, F−1]`.
fn nearest_exact_temporal(x: &Tensor, axis: usize, out_t: usize) -> Result<Tensor> {
    let f = x.dim(axis)?;
    let idx: Vec<u32> = (0..out_t)
        .map(|i| {
            let s = (((i as f64) + 0.5) * (f as f64) / (out_t as f64)).floor() as i64;
            s.clamp(0, f as i64 - 1) as u32
        })
        .collect();
    let idx = Tensor::from_vec(idx, out_t, x.device())?;
    x.index_select(&idx, axis)
}

/// `prepare_masks`: a soft control mask `[1,3,F,H,W]` (channel 0 used) → the 64-ch mask latent
/// `[1, 64, new_t (+ num_ref), H/8, W/8]`, where `64 = vae_s²`, `new_t = ⌈F / vae_t⌉`. The mask is
/// unfolded `view(F, new_h, vae_s, new_w, vae_s).permute(2,4,0,1,3).flatten(0,1)`, nearest-exact
/// resampled in time, then `num_ref` zero frames prepended. Pure host op (diffusers
/// `WanVACEPipeline.prepare_masks`, single batch).
pub fn prepare_masks(mask: &Tensor, patch: usize, num_ref: usize) -> Result<Tensor> {
    let (_b, _c, f, h, w) = mask.dims5()?;
    let new_t = f.div_ceil(VAE_T);
    let new_h = h / (VAE_S * patch) * patch;
    let new_w = w / (VAE_S * patch) * patch;
    let dev = mask.device();

    // Channel 0 → [F,H,W].
    let ch0 = mask.narrow(1, 0, 1)?.reshape((f, h, w))?;
    // [F, new_h, vae_s, new_w, vae_s] → permute → [vae_s, vae_s, F, new_h, new_w] → flatten → [vae_s²,...].
    let m = ch0
        .reshape((f, new_h, VAE_S, new_w, VAE_S))?
        .permute((2, 4, 0, 1, 3))?
        .reshape((VAE_S * VAE_S, f, new_h, new_w))?
        .contiguous()?;
    let m = nearest_exact_temporal(&m, 1, new_t)?; // [64, new_t, new_h, new_w]
    let m = if num_ref > 0 {
        let pad = Tensor::zeros((VAE_S * VAE_S, num_ref, new_h, new_w), DType::F32, dev)?;
        Tensor::cat(&[&pad, &m], 1)?
    } else {
        m
    };
    m.unsqueeze(0) // [1, 64, new_t(+num_ref), new_h, new_w]
}

/// `prepare_video_latents`: the control video `[1,3,F,H,W]` (+ binarized mask + reference images) → the
/// 32-ch video-latent `[1, 32, T_lat (+ num_ref), H/8, W/8]`. `inactive = video·(1−mask)`,
/// `reactive = video·mask`, each z16-VAE-encoded + normalized, concatenated along channels. Each
/// reference `[1,3,1,H,W]` is encoded to one latent frame, `cat([ref, zeros])` to 32 ch, and prepended
/// along the frame axis. Mirrors diffusers `WanVACEPipeline.prepare_video_latents` (single batch).
pub fn prepare_video_latents(
    vae: &ProviderVae,
    video: &Tensor,
    mask: &Tensor,
    references: &[Tensor],
) -> Result<Tensor> {
    let m = binarize_mask(mask)?; // [1,3,F,H,W]
    let one_minus_m = m.affine(-1.0, 1.0)?; // 1 − mask
    let inactive = vae.encode(&video.broadcast_mul(&one_minus_m)?)?; // [1,16,T_lat,h,w]
    let reactive = vae.encode(&video.broadcast_mul(&m)?)?;
    let mut latents = Tensor::cat(&[&inactive, &reactive], 1)?; // [1,32,T_lat,h,w]

    for reference in references {
        let ref_lat = vae.encode(reference)?; // [1,16,1,h,w]
        let zeros = Tensor::zeros(ref_lat.shape(), ref_lat.dtype(), ref_lat.device())?;
        let ref_lat = Tensor::cat(&[&ref_lat, &zeros], 1)?; // [1,32,1,h,w]
        latents = Tensor::cat(&[&ref_lat, &latents], 2)?; // prepend along frames
    }
    Ok(latents)
}

/// Shared conditioning module specification for Wan-VACE (`COMP-5` / `SW-7008`).
/// Keeps `proof_qualified: false` (fail-closed `DEC-13`); Wan-VACE is a video route without
/// runtime `low_res_start` qualification.
pub fn wan_vace_module_spec() -> ConditioningModuleSpec {
    ConditioningModuleSpec::vace("wan_vace", BoundaryRebuildSupport::Supported)
}

/// Grid-aligned 96-ch Wan-VACE control latent paired with its channel and reference-frame layout.
#[derive(Clone, Debug)]
pub struct VaceControlPayload {
    pub control: Tensor,
    pub layout: VaceControlGridLayout,
}

/// Package a grid-aligned 96-ch VACE control latent into a shared [`BackendRefBundle`] at
/// `geometry`, enabling layout-aware spatio-temporal boundary rebuilds (`SW-7008`).
pub fn build_vace_ref_bundle(
    control: Tensor,
    geometry: PhaseGeometry,
    num_ref: usize,
) -> CResult<BackendRefBundle<VaceControlPayload, ()>> {
    geometry
        .validate()
        .map_err(|e| CandleError::from(candle_gen::gen_core::Error::from(e)))?;
    let layout = VaceControlGridLayout::wan_96ch(num_ref);
    let (_b, c, src_f, _h, _w) = control.dims5().map_err(|e| {
        CandleError::Msg(format!(
            "build_vace_ref_bundle: expected 5-D [B, 96, F, H, W], got {:?}: {e}",
            control.dims()
        ))
    })?;
    layout.validate_tensor(c, src_f)?;
    let mut bundle = BackendRefBundle::new();
    bundle.inner_mut().push_grid_aligned(GridAlignedEntry::new(
        "wan_vace_control",
        ConditioningModuleKind::Vace,
        geometry,
        BoundaryRebuildSupport::Supported,
        VaceControlPayload { control, layout },
    ));
    Ok(bundle)
}

/// Transition a Wan-VACE [`BackendRefBundle`] across a phase geometry boundary, rebuilding the
/// 96-ch control latent with reference-frame preservation and pixel-unshuffled binary mask resize.
pub fn transition_vace_ref_bundle(
    bundle: BackendRefBundle<VaceControlPayload, ()>,
    from: PhaseGeometry,
    to: PhaseGeometry,
) -> CResult<(
    BackendRefBundle<VaceControlPayload, ()>,
    BoundaryTransitionPlan,
)> {
    bundle.execute_boundary_transition(from, to, |entry, target| {
        let control = rebuild_vace_control_grid(
            &entry.data.control,
            target.latent_frames() as usize,
            target.latent_height() as usize,
            target.latent_width() as usize,
            entry.data.layout,
        )?;
        Ok(VaceControlPayload {
            control,
            layout: entry.data.layout,
        })
    })
}

/// Assemble the 96-ch `control = cat([video_latents(32), mask_latents(64)], C)` (diffusers `__call__`'s
/// `conditioning_latents = cat([conditioning_latents, mask], dim=1)`).
pub fn build_vace_control(video_latents: &Tensor, mask_latents: &Tensor) -> Result<Tensor> {
    Tensor::cat(&[video_latents, mask_latents], 1)
}

/// The per-vace-layer `control_hidden_states_scale` a request resolves to, with
/// `ControlClip.masking_strength` folded in (sc-20261).
///
/// VACE exposes exactly ONE conditioning scale for the whole hint stack (diffusers
/// `conditioning_scale`), so the requested masking strength weights the mask/video control by
/// multiplying that scale rather than thresholding a soft mask away inside
/// [`prepare_video_latents`]. `masking_strength = 1.0` (the contract default) leaves the scale
/// byte-identical to `req.control_scale`, so a default request renders exactly as before.
///
/// Shared by BOTH candle VACE routes — `wan_vace` (`model_vace.rs`) and `wan2_2_vace_fun_14b`
/// (`model_vace_fun.rs`) — so the single- and dual-expert lanes cannot drift on the same knob. It
/// lived in `model_vace_fun.rs` until sc-20261 lifted it here to honor the field on the
/// single-expert route too.
pub(crate) fn weighted_control_scale(control_scale: Option<f32>, masking_strength: f32) -> f32 {
    control_scale.unwrap_or(1.0) * masking_strength
}

/// The full per-vace-layer scale vector a request resolves to — the value both candle VACE routes
/// hand the VACE transformer as `scales` (sc-20261).
///
/// This is the whole resolution, request in / vector out, so the honor wiring is testable without
/// weights: [`weighted_control_scale`] alone is arithmetic that a call site can bypass, while this
/// is the exact expression `model_vace.rs` / `model_vace_fun.rs` bind `scales` to. A missing
/// `ControlClip` resolves to the contract default strength `1.0` (the identity), so a non-clip
/// route is unchanged.
pub(crate) fn vace_control_scales(req: &GenerationRequest, vace_layers: usize) -> Vec<f32> {
    let masking_strength = req.control_clip().map_or(1.0, |c| c.masking_strength);
    vec![weighted_control_scale(req.control_scale, masking_strength); vace_layers]
}

/// VACE CFG denoise loop — routes through [`WanNativeDriver`] +
/// [`candle_gen::gen_core::guidance::cfg`] (`PIPE-7`, `PIPE-8`, `SW-6968`), running
/// `WanVaceTransformer::forward_cached_prepared` with the constant 96-ch control + per-vace-layer
/// `scales`, classifier-free-guided against the (optional) unconditional context. The control latent
/// is embedded once (`embed_control`) and reused across every step + both CFG branches.
///
/// `init_noise`: `[1, 16, T, h, w]` (f32). `ctx_pos` / `ctx_neg`: projected contexts (`embed_text`).
#[allow(clippy::too_many_arguments)]
pub fn denoise_vace(
    transformer: &WanVaceTransformer,
    control: &Tensor,
    scales: &[f32],
    sampler: Sampler,
    steps: usize,
    shift: f64,
    guidance: f64,
    ctx_pos: &Tensor,
    ctx_neg: Option<&Tensor>,
    nag: Option<VaceNag<'_>>,
    init_noise: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> CResult<Tensor> {
    let mut latents = init_noise.clone();
    let mut driver_state = candle_gen::driver::DriverRunState::new();
    denoise_vace_slice(
        transformer,
        control,
        scales,
        sampler,
        steps,
        shift,
        guidance,
        ctx_pos,
        ctx_neg,
        nag,
        &mut latents,
        0..steps,
        0,
        cos,
        sin,
        &mut driver_state,
        cancel,
        on_step,
    )?;
    Ok(latents)
}

/// First denoise step below the Wan2.2 expert boundary. Pure CPU structural seam shared by resident
/// selection tests and the staged VACE-Fun expert swap.
pub fn crossing_index(timesteps: &[f64], boundary_timestep: f64) -> usize {
    timesteps
        .iter()
        .position(|&timestep| timestep < boundary_timestep)
        .unwrap_or(timesteps.len())
}

/// Run a contiguous denoise range on one VACE expert through [`WanNativeDriver`] while carrying
/// multistep solver history in the request-owned [`candle_gen::driver::DriverRunState`] across the
/// high→low boundary (`PIPE-3`, `PIPE-7`, `PIPE-8`, `SW-6968`).
#[allow(clippy::too_many_arguments)]
pub fn denoise_vace_slice(
    transformer: &WanVaceTransformer,
    control: &Tensor,
    scales: &[f32],
    sampler: Sampler,
    total_steps: usize,
    shift: f64,
    guidance: f64,
    ctx_pos: &Tensor,
    ctx_neg: Option<&Tensor>,
    nag: Option<VaceNag<'_>>,
    latents: &mut Tensor,
    range: std::ops::Range<usize>,
    phase: usize,
    cos: &Tensor,
    sin: &Tensor,
    driver_state: &mut candle_gen::driver::DriverRunState,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> CResult<()> {
    if range.is_empty() {
        return Ok(());
    }
    candle_gen::execution::policy(
        "wan_vace_denoise",
        serde_json::json!({"guidance_bits": guidance.to_bits(), "scale_bits": scales.iter().map(|s| s.to_bits()).collect::<Vec<_>>()}),
    );
    let (_b, _c, f, hl, wl) = latents.dims5()?;
    let (pt, ph, pw) = transformer.cfg.base.patch;
    debug_assert_eq!(
        ph, pw,
        "wan-vace token length assumes a square spatial patch (ph == pw)"
    );
    let l = (f / pt) * (hl / ph) * (wl / pw);
    crate::sc20686_observer::bind_cross_kv_geometry(0, 0, 0, l as u64, 0, "");
    let control_emb = transformer.embed_control(control, l)?;
    let pos_kv = transformer.prepare_cross_kv(ctx_pos)?;
    let neg_kv = ctx_neg
        .map(|context| transformer.prepare_cross_kv(context))
        .transpose()?;
    // NAG (SW-7522): the generated video tokens of the base stack are guided; the leading
    // reference-image frames and the control stream are not.
    let pos_kv = match nag {
        Some(nag) => {
            let reference_frames: Vec<usize> = (0..nag.reference_frames).collect();
            let queries =
                crate::video_nag_queries((f / pt, hl / ph, wl / pw), pt, &reference_frames);
            let binding = WanCrossNag::new(
                ctx_pos.dim(1)?,
                nag.negative.clone(),
                &queries,
                nag.config.clone(),
            )?;
            transformer.bind_cross_nag(pos_kv, &binding)?
        }
        None => pos_kv,
    };

    candle_gen::step_cache::reset_cache();
    let driver = WanNativeDriver::new(
        "wan_candle_vace",
        sampler,
        total_steps,
        shift,
        |latents: &Tensor, step: usize, timestep: f64| -> CResult<Tensor> {
            candle_gen::step_cache::begin_step(step, total_steps);
            let cond = transformer
                .forward_cached_prepared(latents, timestep, &control_emb, &pos_kv, scales, cos, sin)
                .map_err(|err| crate::map_forward_err(err, cancel))?;
            match &neg_kv {
                Some(neg_kv) => {
                    let uncond = transformer
                        .forward_cached_prepared(
                            latents,
                            timestep,
                            &control_emb,
                            neg_kv,
                            scales,
                            cos,
                            sin,
                        )
                        .map_err(|err| crate::map_forward_err(err, cancel))?;
                    Ok(candle_gen::gen_core::guidance::cfg(
                        &candle_gen::CandleLatentOps,
                        &cond,
                        &uncond,
                        guidance as f32,
                    )?)
                }
                None => Ok(cond),
            }
        },
    );
    let (transition, history) = if range.start == 0 {
        (
            candle_gen::driver::SliceTransition::Start,
            candle_gen::driver::DriverHistoryPolicy::Reset,
        )
    } else {
        (
            candle_gen::driver::SliceTransition::Continue,
            candle_gen::driver::DriverHistoryPolicy::Carry,
        )
    };
    let mut on_progress = |progress: candle_gen::gen_core::Progress| {
        if let candle_gen::gen_core::Progress::Step { current, .. } = progress {
            on_step(current as usize);
        }
    };
    let mut hooks = candle_gen::driver::StepHooks::new(&mut on_progress);
    let out = candle_gen::driver::run_candle_driver_slices(
        &driver,
        [candle_gen::driver::SliceSpec {
            pass: 0,
            phase,
            span: range,
            transition,
            history,
            geometry: None,
            request_boundary_estimate: false,
        }],
        candle_gen::gen_core::BoundaryState::XSigma(latents.clone()),
        total_steps,
        0,
        cancel,
        None,
        driver_state,
        &mut hooks,
        |_, out, _| Ok(out),
    )
    .inspect_err(|err| {
        if matches!(err, CandleError::Canceled) {
            crate::sc20686_observer::observe_cancelled();
        }
    })?;
    *latents = match out {
        candle_gen::gen_core::BoundaryState::XSigma(t)
        | candle_gen::gen_core::BoundaryState::CleanEstimate { latent: t, .. }
        | candle_gen::gen_core::BoundaryState::RouteSpecific { state: t, .. } => t,
    };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SW-7522 Wan-VACE NAG, weight-free: NAG binds on the base Wan blocks only (the VACE control
    /// stack keeps the positive prompt), the leading reference-image latent frame is a shared,
    /// unguided query frame (on one main-block cross-attention its rows keep the positive result
    /// while the generated rows follow the two-branch oracle, and the production denoise range
    /// differs from one that guides the reference frame too), the resident and streamed stacks
    /// agree under NAG, a neutral negative prompt reproduces the unguided forward, and an unbound
    /// cache is the ordinary forward.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn vace_nag_guides_the_base_stack_and_leaves_control_and_references_unguided() {
        use crate::transformer::tests::{tiny_cfg, tiny_vace_tensors};
        use candle_gen::candle_nn::VarBuilder;
        let dev = Device::Cpu;
        let (vace_cfg, tensors) = tiny_vace_tensors(&tiny_cfg(), &dev);
        let resident = WanVaceTransformer::new(
            &vace_cfg,
            VarBuilder::from_tensors(tensors.clone(), DType::F32, &dev),
        )
        .unwrap();
        let streamed = WanVaceTransformer::new_deferred(
            &vace_cfg,
            VarBuilder::from_tensors(tensors, DType::F32, &dev),
            1,
            CancelFlag::new(),
        )
        .unwrap();
        let config = candle_gen::gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            phi: 0.5,
            tau: 20.0,
            alpha: 1.0,
        };
        let config_for_render = config.clone();
        let dim = vace_cfg.base.dim;
        // Frame 0 is the prepended reference image, frame 1 the generated frame.
        let latents = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let control = Tensor::randn(0f32, 1f32, (1, 96, 2, 4, 4), &dev).unwrap();
        let control_emb = resident.embed_control(&control, 8).unwrap();
        let positive = Tensor::randn(0f32, 1f32, (1, 3, dim), &dev).unwrap();
        let negative = Tensor::randn(0f32, 1f32, (1, 5, dim), &dev).unwrap();
        let (cos, sin) = WanRope::new(&vace_cfg.base).cos_sin(2, 2, 2, &dev).unwrap();
        let scales = [1.0, 1.0];
        let queries = crate::video_nag_queries((2, 2, 2), vace_cfg.base.patch.0, &[0]);
        assert_eq!(
            queries,
            vec![
                candle_gen::gen_core::nag::NagSpan::shared(4),
                candle_gen::gen_core::nag::NagSpan::target(4)
            ],
            "the reference frame stays unguided"
        );
        let nag = WanCrossNag::new(3, negative.clone(), &queries, config.clone()).unwrap();
        let timestep = 600.0;

        // One main-block text cross-attention: the reference-image rows keep the positive result,
        // the generated rows follow the two-branch oracle `(1 + phi) * positive - phi * negative`
        // (alpha 1, a tau that never clips).
        let block = &resident.blocks[0];
        let hidden = Tensor::randn(0f32, 1f32, (1, 8, dim), &dev).unwrap();
        let positive_only = __model_proof_output!(
            block.text_cross_attention(&hidden, &block.prepare_cross_kv(&positive).unwrap())
        )
        .unwrap();
        let negative_only = block
            .text_cross_attention(&hidden, &block.prepare_cross_kv(&negative).unwrap())
            .unwrap();
        let mut bound = block.prepare_cross_kv(&positive).unwrap();
        block.bind_cross_nag(&mut bound, &nag).unwrap();
        let block_guided = block.text_cross_attention(&hidden, &bound).unwrap();
        let oracle = ((&positive_only * 1.5).unwrap() - (&negative_only * 0.5).unwrap()).unwrap();
        let rows = |t: &Tensor, start: usize| t.narrow(1, start, 4).unwrap();
        let diff = candle_gen::testkit::tensor_max_abs_diff;
        assert!(
            diff(&rows(&positive_only, 4), &rows(&negative_only, 4)) > 1e-3,
            "the two captions differ"
        );
        assert!(
            diff(&rows(&block_guided, 4), &rows(&oracle, 4)) < 1e-4,
            "generated rows follow the two-branch oracle"
        );
        assert!(
            diff(&rows(&block_guided, 4), &rows(&positive_only, 4)) > 1e-3,
            "NAG moves the generated rows"
        );
        assert!(
            diff(&rows(&block_guided, 0), &rows(&positive_only, 0)) < 1e-5,
            "the reference-image rows keep the positive result"
        );

        let unguided_kv = resident.prepare_cross_kv(&positive).unwrap();
        let unguided = resident
            .forward_cached_prepared(
                &latents,
                timestep,
                &control_emb,
                &unguided_kv,
                &scales,
                &cos,
                &sin,
            )
            .unwrap();
        let reference = resident
            .forward_cached(
                &latents,
                timestep,
                &control_emb,
                &positive,
                &scales,
                &cos,
                &sin,
            )
            .unwrap();
        assert_eq!(
            candle_gen::testkit::tensor_max_abs_diff(&unguided, &reference),
            0.0,
            "an unbound cache is the ordinary forward"
        );
        let guided_kv = resident
            .bind_cross_nag(resident.prepare_cross_kv(&positive).unwrap(), &nag)
            .unwrap();
        assert!(guided_kv.main_blocks.iter().all(|kv| kv.is_nag_bound()));
        assert!(
            guided_kv.vace_blocks.iter().all(|kv| !kv.is_nag_bound()),
            "the control stack keeps the positive prompt"
        );
        let guided = __model_proof_output!(resident.forward_cached_prepared(
            &latents,
            timestep,
            &control_emb,
            &guided_kv,
            &scales,
            &cos,
            &sin,
        ))
        .unwrap();
        assert!(
            candle_gen::testkit::tensor_max_abs_diff(&guided, &unguided) > 1e-4,
            "NAG moves the base stack"
        );
        let streamed_kv = streamed
            .bind_cross_nag(streamed.prepare_cross_kv(&positive).unwrap(), &nag)
            .unwrap();
        let streamed_out = crate::transformer::with_dit_attn_scores_budget(Some(16), || {
            streamed.forward_cached_prepared(
                &latents,
                timestep,
                &control_emb,
                &streamed_kv,
                &scales,
                &cos,
                &sin,
            )
        })
        .unwrap();
        assert!(
            candle_gen::testkit::tensor_max_abs_diff(&guided, &streamed_out) < 1e-4,
            "the streamed base stack binds NAG on every block it loads"
        );
        let neutral = WanCrossNag::new(3, positive.clone(), &queries, config).unwrap();
        let neutral_kv = resident
            .bind_cross_nag(resident.prepare_cross_kv(&positive).unwrap(), &neutral)
            .unwrap();
        let neutral_out = resident
            .forward_cached_prepared(
                &latents,
                timestep,
                &control_emb,
                &neutral_kv,
                &scales,
                &cos,
                &sin,
            )
            .unwrap();
        assert!(
            candle_gen::testkit::tensor_max_abs_diff(&neutral_out, &unguided) < 1e-4,
            "only the base text cross-attention reads the negative prompt"
        );

        // The production denoise range: its reference span keeps the reference frame unguided.
        // Through the second block's self-attention the reference rows' cross-attention output
        // reaches the generated frame, so a render that guides the reference frame too (no
        // reference span) must differ from it.
        let render = |reference_frames: usize| {
            let mut latents = latents.clone();
            denoise_vace_slice(
                &resident,
                &control,
                &scales,
                Sampler::parse(Some("euler")),
                2,
                5.0,
                1.0,
                &positive,
                None,
                Some(VaceNag {
                    negative: &negative,
                    config: &config_for_render,
                    reference_frames,
                }),
                &mut latents,
                0..2,
                0,
                &cos,
                &sin,
                &mut candle_gen::driver::DriverRunState::new(),
                &CancelFlag::new(),
                &mut |_| {},
            )
            .unwrap();
            latents
        };
        let with_reference = render(1);
        let all_target = render(0);
        let generated = |t: &Tensor| t.narrow(2, 1, 1).unwrap();
        assert!(
            diff(&generated(&with_reference), &generated(&all_target)) > 1e-5,
            "the production denoise leaves the reference-image rows unguided"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vace::tests::vace_nag_guides_the_base_stack_and_leaves_control_and_references_unguided");
    }
    use crate::config::TransformerConfig;
    use crate::rope::WanRope;
    use candle_gen::candle_core::safetensors::MmapedSafetensors;
    use std::collections::HashMap;

    fn dev() -> Device {
        Device::Cpu
    }

    /// A one-main-block / one-VACE-block configuration whose every linear width is a real MLX
    /// group-64 multiple. It lets this test exercise the actual VACE transformer dispatch without
    /// staging a 14B checkpoint.
    fn tiny_packed_cfg() -> WanVaceConfig {
        WanVaceConfig {
            base: TransformerConfig {
                in_channels: 16,
                out_channels: 16,
                num_layers: 1,
                num_heads: 1,
                head_dim: 64,
                dim: 64,
                ffn_dim: 64,
                freq_dim: 64,
                text_dim: 64,
                patch: (1, 2, 2),
                eps: 1e-6,
                rope_theta: 10_000.0,
                rope_max_seq_len: 16,
            },
            vace_layers: vec![0],
            vace_in_channels: 96,
        }
    }

    fn put_dense(map: &mut HashMap<String, Tensor>, name: &str, shape: &[usize], dev: &Device) {
        map.insert(
            name.to_owned(),
            Tensor::zeros(shape, DType::F32, dev).unwrap(),
        );
    }

    fn put_packed(
        map: &mut HashMap<String, Tensor>,
        name: &str,
        out: usize,
        input: usize,
        bits: i32,
        dev: &Device,
    ) {
        assert_eq!(input % crate::quant::GROUP_SIZE, 0);
        let packed_cols = match bits {
            4 => input / 8,
            8 => input / 4,
            _ => panic!("test supports q4/q8 only"),
        };
        map.insert(
            format!("{name}.weight"),
            Tensor::zeros((out, packed_cols), DType::U32, dev).unwrap(),
        );
        map.insert(
            format!("{name}.scales"),
            Tensor::ones((out, input / crate::quant::GROUP_SIZE), DType::F32, dev).unwrap(),
        );
        map.insert(
            format!("{name}.biases"),
            Tensor::zeros((out, input / crate::quant::GROUP_SIZE), DType::F32, dev).unwrap(),
        );
        put_dense(map, &format!("{name}.bias"), &[out], dev);
    }

    fn put_block(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        cfg: &TransformerConfig,
        bits: i32,
        dev: &Device,
    ) {
        let d = cfg.dim;
        put_dense(map, &format!("{prefix}.scale_shift_table"), &[1, 6, d], dev);
        for attn in ["attn1", "attn2"] {
            for projection in ["to_q", "to_k", "to_v", "to_out.0"] {
                put_packed(
                    map,
                    &format!("{prefix}.{attn}.{projection}"),
                    d,
                    d,
                    bits,
                    dev,
                );
            }
            put_dense(map, &format!("{prefix}.{attn}.norm_q.weight"), &[d], dev);
            put_dense(map, &format!("{prefix}.{attn}.norm_k.weight"), &[d], dev);
        }
        put_dense(map, &format!("{prefix}.norm2.weight"), &[d], dev);
        put_dense(map, &format!("{prefix}.norm2.bias"), &[d], dev);
        put_packed(
            map,
            &format!("{prefix}.ffn.net.0.proj"),
            cfg.ffn_dim,
            d,
            bits,
            dev,
        );
        put_packed(
            map,
            &format!("{prefix}.ffn.net.2"),
            d,
            cfg.ffn_dim,
            bits,
            dev,
        );
    }

    fn tiny_packed_transformer(bits: i32) -> (WanVaceTransformer, WanVaceConfig) {
        let dev = Device::Cpu;
        let cfg = tiny_packed_cfg();
        let base = &cfg.base;
        let mut map = HashMap::new();
        put_dense(
            &mut map,
            "patch_embedding.weight",
            &[base.dim, base.in_channels, 1, 2, 2],
            &dev,
        );
        put_dense(&mut map, "patch_embedding.bias", &[base.dim], &dev);
        put_dense(
            &mut map,
            "vace_patch_embedding.weight",
            &[base.dim, cfg.vace_in_channels, 1, 2, 2],
            &dev,
        );
        put_dense(&mut map, "vace_patch_embedding.bias", &[base.dim], &dev);
        put_packed(
            &mut map,
            "condition_embedder.text_embedder.linear_1",
            base.dim,
            base.text_dim,
            bits,
            &dev,
        );
        put_packed(
            &mut map,
            "condition_embedder.text_embedder.linear_2",
            base.dim,
            base.dim,
            bits,
            &dev,
        );
        put_packed(
            &mut map,
            "condition_embedder.time_embedder.linear_1",
            base.dim,
            base.freq_dim,
            bits,
            &dev,
        );
        put_packed(
            &mut map,
            "condition_embedder.time_embedder.linear_2",
            base.dim,
            base.dim,
            bits,
            &dev,
        );
        put_packed(
            &mut map,
            "condition_embedder.time_proj",
            6 * base.dim,
            base.dim,
            bits,
            &dev,
        );
        put_block(&mut map, "blocks.0", base, bits, &dev);
        put_block(&mut map, "vace_blocks.0", base, bits, &dev);
        put_packed(
            &mut map,
            "vace_blocks.0.proj_in",
            base.dim,
            base.dim,
            bits,
            &dev,
        );
        put_packed(
            &mut map,
            "vace_blocks.0.proj_out",
            base.dim,
            base.dim,
            bits,
            &dev,
        );
        put_packed(
            &mut map,
            "proj_out",
            base.out_channels * 4,
            base.dim,
            bits,
            &dev,
        );
        put_dense(&mut map, "scale_shift_table", &[1, 2, base.dim], &dev);

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join(format!("vace-q{bits}.safetensors"));
        candle_gen::candle_core::safetensors::save(&map, &path).unwrap();
        // Use the same mmap-backed safetensors route as a hosted expert, not a dense `VarMap` fixture.
        let mapped = unsafe { MmapedSafetensors::new(&path) }.unwrap();
        let vb = VarBuilder::from_backend(Box::new(mapped), DType::F32, dev);
        (WanVaceTransformer::new(&cfg, vb).unwrap(), cfg)
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn q4_and_q8_tiers_dispatch_every_vace_projection_through_packed_qlinear() {
        for bits in [4, 8] {
            let (transformer, cfg) = tiny_packed_transformer(bits);
            assert!(transformer.all_projections_packed(), "q{bits}");
            let dev = Device::Cpu;
            let latents = Tensor::zeros((1, 16, 1, 2, 2), DType::F32, &dev).unwrap();
            let control = Tensor::zeros((1, 96, 1, 2, 2), DType::F32, &dev).unwrap();
            let control_emb = transformer.embed_control(&control, 1).unwrap();
            let context = Tensor::zeros((1, 1, cfg.base.dim), DType::F32, &dev).unwrap();
            let (cos, sin) = WanRope::new(&cfg.base).cos_sin(1, 1, 1, &dev).unwrap();
            let out = transformer
                .forward_cached(&latents, 500.0, &control_emb, &context, &[1.0], &cos, &sin)
                .unwrap();
            assert_eq!(out.dims(), &[1, 16, 1, 2, 2]);
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vace::tests::q4_and_q8_tiers_dispatch_every_vace_projection_through_packed_qlinear");
    }

    /// VACE has two cross-attention stacks (control and main). This CPU probe proves each CFG payload
    /// projects K/V once for both stacks, then survives repeated denoise forwards without reprojecting.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prepared_cross_kv_reuses_vace_and_main_stacks_with_pinned_output() {
        use crate::transformer::{
            cross_kv_preparation_pairs, lock_cross_kv_probe, reset_cross_kv_preparation_pairs,
        };

        let _probe_lock = lock_cross_kv_probe();
        let (transformer, cfg) = tiny_packed_transformer(4);
        let dev = Device::Cpu;
        let latents = Tensor::randn(0f32, 1f32, (1, 16, 1, 2, 2), &dev).unwrap();
        let control = Tensor::randn(0f32, 1f32, (1, 96, 1, 2, 2), &dev).unwrap();
        let control_emb = transformer.embed_control(&control, 1).unwrap();
        let pos = Tensor::randn(0f32, 1f32, (1, 1, cfg.base.dim), &dev).unwrap();
        let neg = Tensor::randn(0f32, 1f32, (1, 1, cfg.base.dim), &dev).unwrap();
        let (cos, sin) = WanRope::new(&cfg.base).cos_sin(1, 1, 1, &dev).unwrap();
        let prior = transformer
            .forward_cached(&latents, 500.0, &control_emb, &pos, &[1.0], &cos, &sin)
            .unwrap();

        reset_cross_kv_preparation_pairs();
        let pos_kv = transformer.prepare_cross_kv(&pos).unwrap();
        let neg_kv = transformer.prepare_cross_kv(&neg).unwrap();
        assert_eq!(
            cross_kv_preparation_pairs(),
            4,
            "two stacks times one K/V pair times two conditioning payloads"
        );
        let prepared = transformer
            .forward_cached_prepared(&latents, 500.0, &control_emb, &pos_kv, &[1.0], &cos, &sin)
            .unwrap();
        let max_abs = (&prior - &prepared)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(
            max_abs, 0.0,
            "prepared VACE output must match the prior fixture"
        );
        for timestep in [400.0, 250.0] {
            transformer
                .forward_cached_prepared(
                    &latents,
                    timestep,
                    &control_emb,
                    &pos_kv,
                    &[1.0],
                    &cos,
                    &sin,
                )
                .unwrap();
            transformer
                .forward_cached_prepared(
                    &latents,
                    timestep,
                    &control_emb,
                    &neg_kv,
                    &[1.0],
                    &cos,
                    &sin,
                )
                .unwrap();
        }
        assert_eq!(
            cross_kv_preparation_pairs(),
            4,
            "VACE denoise repetition must not reproject text K/V"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vace::tests::prepared_cross_kv_reuses_vace_and_main_stacks_with_pinned_output");
    }

    #[test]
    fn binarize_thresholds_at_half() {
        let m = Tensor::from_vec(vec![0.0f32, 0.4, 0.6, 1.0], (1, 1, 1, 2, 2), &dev()).unwrap();
        let b = binarize_mask(&m)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(b, vec![0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn nearest_exact_matches_torch_indices() {
        // F=5 → out_t=2: src = floor((i+0.5)*5/2) = floor(1.25)=1, floor(3.75)=3.
        let f = 5usize;
        let x = Tensor::arange(0u32, f as u32, &dev())
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((1, f, 1, 1))
            .unwrap();
        let y = nearest_exact_temporal(&x, 1, 2).unwrap();
        let got = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(got, vec![1.0, 3.0]);
    }

    #[test]
    fn prepare_masks_unfold_shape() {
        // F=5 (1+4·1) → new_t=2; H=W=32, vae_s=8, patch=2 → new_h=new_w=4; num_ref=1.
        let mask = Tensor::ones((1, 3, 5, 32, 32), DType::F32, &dev()).unwrap();
        let out = prepare_masks(&mask, 2, 1).unwrap();
        // [1, 64, new_t(2)+num_ref(1)=3, 4, 4].
        assert_eq!(out.dims(), &[1, 64, 3, 4, 4]);
        // The prepended reference frame is zero; the rest are the unfolded (all-ones) mask.
        let frame0 = out
            .narrow(2, 0, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(frame0.iter().all(|&v| v == 0.0));
        let frame1 = out
            .narrow(2, 1, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(frame1.iter().all(|&v| v == 1.0));
    }

    #[test]
    fn vace_fun_boundary_selects_one_high_prefix() {
        let timesteps = [999.0, 910.0, 874.0, 500.0, 0.0];
        let crossing = crossing_index(&timesteps, 875.0);
        assert_eq!(crossing, 2);
        let selected = timesteps
            .iter()
            .map(|&t| if t >= 875.0 { "high" } else { "low" })
            .collect::<Vec<_>>();
        assert_eq!(selected, vec!["high", "high", "low", "low", "low"]);
    }

    #[test]
    fn build_control_concats_channels() {
        let v = Tensor::zeros((1, 32, 2, 4, 4), DType::F32, &dev()).unwrap();
        let m = Tensor::ones((1, 64, 2, 4, 4), DType::F32, &dev()).unwrap();
        let c = build_vace_control(&v, &m).unwrap();
        assert_eq!(c.dims(), &[1, 96, 2, 4, 4]);
    }

    #[test]
    fn wan_vace_conditioning_ref_bundle_rebuilds_grid_aligned_control_at_boundary() {
        let spec = wan_vace_module_spec();
        assert_eq!(
            spec.geometry_class(),
            candle_gen::conditioning::ConditioningGeometryClass::GridAligned
        );
        let low = PhaseGeometry::video(64, 64, 5, 8, 4, 2);
        let full = PhaseGeometry::video(128, 128, 9, 8, 4, 2);
        let num_ref = 1usize;

        // Build a sharp step-edge pixel mask (left half 0, right half 1) through real `prepare_masks`.
        let mut raw_mask = vec![0.0f32; 3 * 5 * 64 * 64];
        for c in 0..3 {
            for f in 0..5 {
                for y in 0..64 {
                    for x in 32..64 {
                        raw_mask[((c * 5 + f) * 64 + y) * 64 + x] = 1.0;
                    }
                }
            }
        }
        let mask_in = Tensor::from_vec(raw_mask, (1, 3, 5, 64, 64), &dev()).unwrap();
        let mask_lat = prepare_masks(&mask_in, 2, num_ref).unwrap(); // [1, 64, 1+2=3, 8, 8]
        assert_eq!(mask_lat.dims(), &[1, 64, 3, 8, 8]);

        // Distinct video channels: ref frame = 50.0, video frames = 1.0.
        let mut video_data = vec![1.0f32; 32 * 3 * 8 * 8];
        for c in 0..32 {
            for y in 0..8 {
                for x in 0..8 {
                    video_data[((c * 3) * 8 + y) * 8 + x] = 50.0;
                }
            }
        }
        let video_lat = Tensor::from_vec(video_data, (1, 32, 3, 8, 8), &dev()).unwrap();
        let ctrl = build_vace_control(&video_lat, &mask_lat).unwrap();
        assert_eq!(ctrl.dims(), &[1, 96, 3, 8, 8]);

        let bundle = build_vace_ref_bundle(ctrl, low, num_ref).unwrap();
        let (rebuilt, plan) = transition_vace_ref_bundle(bundle, low, full).unwrap();
        assert_eq!(plan.rebuilds_required(), 1);
        let out = &rebuilt.inner().grid_aligned()[0].data.control;
        // Output total frames = num_ref(1) + full.latent_frames()(3) = 4.
        assert_eq!(out.dims(), &[1, 96, 4, 16, 16]);

        let ref_v = out
            .narrow(1, 0, 32)
            .unwrap()
            .narrow(2, 0, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let vid_v = out
            .narrow(1, 0, 32)
            .unwrap()
            .narrow(2, 1, 3)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(ref_v.iter().all(|&v| (v - 50.0).abs() < 1e-4));
        assert!(vid_v.iter().all(|&v| (v - 1.0).abs() < 1e-4));

        let mask_out = out.narrow(1, 32, 64).unwrap().contiguous().unwrap();
        let mask_flat = mask_out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(mask_flat.iter().all(|&v| v == 0.0 || v == 1.0));
        let pix = mask_out
            .reshape((1, 8, 8, 4, 16, 16))
            .unwrap()
            .permute((0, 3, 4, 1, 5, 2))
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape((4, 128, 128))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for f in 0..4 {
            for y in 0..128 {
                for x in 0..128 {
                    let expected = if f == 0 || x < 64 { 0.0 } else { 1.0 };
                    assert_eq!(pix[(f * 128 + y) * 128 + x], expected);
                }
            }
        }
    }
}
