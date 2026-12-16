//! Token-axis packed conditioning + the 7-mode guided-velocity dispatch — the candle sibling of
//! `mlx-gen-bernini/src/forward.rs`'s `PackedForward` / `guided_velocity` / `Mode` dispatch (sc-11004).
//!
//! Each conditioning source and the noisy target are patch-embedded separately (each with its own
//! source-id RoPE, [`candle_gen_wan::rope::apply_source_id`]) and concatenated on the token axis with
//! the **target last**; at batch 1 the reference's varlen attention is one `cu_seqlens` segment, i.e.
//! plain full self-attention, so the whole packed sequence runs through
//! [`WanTransformer::forward_packed`] and the target tokens are sliced back out and unpatchified to a
//! `[1, 16, T, H/8, W/8]` velocity.
//!
//! [`guided_velocity`] runs the per-mode forward passes over the right conditioning combos and combines
//! them — either a plain weighted velocity sum (`t2v`, `v2v`, `v2v_chain`, `rv2v`) or APG in x-space
//! (`t2v_apg`, `v2v_apg`, `r2v_apg`; see [`crate::guidance`]).
//!
//! **Candle vs mlx seam.** The mlx `forward_packed` consumes a prepared cross-attention K/V cache; the
//! candle [`WanTransformer`] re-projects the (already `embed_text`-projected) `context [1, S, dim]`
//! inside each block's cross-attention, so [`PackedForward::velocity`] carries the projected context
//! tensor instead of a `(K, V)` list. The math is identical; only the cross-KV caching differs.

use std::collections::HashMap;
use std::sync::Mutex;

use candle_gen::candle_core::{Tensor, TensorId};
use candle_gen::gen_core::NagConfig;
use candle_gen::Result as CResult;

use candle_gen_wan::config::TransformerConfig;
use candle_gen_wan::rope::{apply_source_id, assign_source_ids, WanRope};
use candle_gen_wan::transformer::{WanCrossNag, WanTransformer};

use crate::config::Mode;
use crate::guidance::{normalized_guidance, normalized_guidance_chain, MomentumBuffer};
use crate::vit_guidance::{rv2v_chain, vae_txt_vit};

/// Cache key for the step-invariant RoPE `(cos, sin)` table: the token grid `(f, h, w)` plus the
/// source-id phase (its raw f64 bits — the id is either an integer or a `linspace` sample, both exact).
type RopeKey = (usize, usize, usize, u64);
/// Cache key for a conditioning source's patch-embedded tokens: `(expert identity, latent identity)`.
/// The patch-embed depends only on the DiT weights + the source latent (NOT the source-id), so the same
/// latent re-embedded under different source-ids (the renderer combos) hits the same entry.
type PatchKey = (usize, TensorId);
/// Cached patch-embed value: the source tokens `[1, L, dim]` + their `(f, h, w)` token grid.
type PatchEntry = (Tensor, (usize, usize, usize));

/// The packed-forward engine: holds the transformer geometry (RoPE builder + patch grid) so it can
/// patch-embed the target and each conditioning source with their source-id RoPE and run one packed
/// forward. Cheap to build; build once per render.
///
/// F-098: `velocity` is called 2–4× per denoise step (the guidance chain) over ~40 steps, and each call
/// rebuilt the target's + every source's RoPE `(cos, sin)` host trig tables and re-patch-embedded every
/// (step-invariant) conditioning source. Those are geometry-only, so they are memoized here behind
/// interior-mutability caches keyed by geometry alone — the memoized tensors are bit-identical to a
/// fresh build, so the guided velocity is unchanged. The `PackedForward` is built per render (never
/// shared across renders), so the caches live exactly as long as one render.
pub struct PackedForward {
    cfg: TransformerConfig,
    max_trained_src_id: f64,
    interpolate_src_id: bool,
    /// Memoized `(cos, sin)` per `(grid, source_id)` — reused by the target (id 0) across all steps and
    /// by every conditioning source across the guidance chain.
    rope_cache: Mutex<HashMap<RopeKey, (Tensor, Tensor)>>,
    /// Memoized patch-embedded source tokens per `(expert, latent)` — the conditioning sources are
    /// step-invariant, so their patch-embed is computed once per expert instead of per `velocity` call.
    patch_cache: Mutex<HashMap<PatchKey, PatchEntry>>,
}

/// The request's Normalized Attention Guidance for one expert's packed forward (SW-7522): the NAG
/// negative context projected by that expert ([`WanTransformer::embed_text`]) and the resolved
/// controls. The positive context is the forward's own `context`.
#[derive(Clone, Copy)]
pub struct PackedNag<'a> {
    pub negative: &'a Tensor,
    pub config: &'a NagConfig,
}

/// The four conditioning combos (each a list of `(latent, source_id)`); the target is added per forward
/// with source_id 0.
pub struct Combos {
    /// Target only (no conditioning source).
    pub none: Vec<(Tensor, f64)>,
    /// Every conditioning **video** (source-ids mirror the video portion of [`Combos::vi`]).
    pub v: Vec<(Tensor, f64)>,
    /// Every conditioning **image**.
    pub i: Vec<(Tensor, f64)>,
    /// Videos then images (the full conditioning set).
    pub vi: Vec<(Tensor, f64)>,
}

impl PackedForward {
    pub fn new(cfg: TransformerConfig, max_trained_src_id: f64, interpolate_src_id: bool) -> Self {
        Self {
            cfg,
            max_trained_src_id,
            interpolate_src_id,
            rope_cache: Mutex::new(HashMap::new()),
            patch_cache: Mutex::new(HashMap::new()),
        }
    }

    /// The step-invariant source-id RoPE `(cos, sin)` `[L, head_dim/2]` (f32) for a token grid, memoized
    /// per `(grid, source_id)` (F-098). The build is deterministic host trig (`WanRope::cos_sin` +
    /// `apply_source_id`), so a cache hit is bit-identical to a fresh build.
    fn rope_for(
        &self,
        grid: (usize, usize, usize),
        source_id: f64,
        latent: &Tensor,
    ) -> CResult<(Tensor, Tensor)> {
        let key: RopeKey = (grid.0, grid.1, grid.2, source_id.to_bits());
        if let Some((cos, sin)) = candle_gen::lock_recover(&self.rope_cache).get(&key) {
            return Ok((cos.clone(), sin.clone()));
        }
        let (cos, sin) =
            WanRope::new(&self.cfg).cos_sin(grid.0, grid.1, grid.2, latent.device())?;
        let (cos, sin) = apply_source_id(&cos, &sin, source_id, self.cfg.head_dim)?;
        candle_gen::lock_recover(&self.rope_cache).insert(key, (cos.clone(), sin.clone()));
        Ok((cos, sin))
    }

    /// Patch-embed a **conditioning source** latent `[1, 16, T, H8, W8]` to `(tokens [1,L,dim], cos,
    /// sin, grid)` with the source-id RoPE folded in — the source's tokens (per expert) and its RoPE are
    /// both step-invariant, so both are memoized (F-098). The noisy **target** is embedded separately in
    /// [`Self::velocity`] (its tokens change every step; only its RoPE is cached).
    #[allow(clippy::type_complexity)]
    fn embed_segment(
        &self,
        dit: &WanTransformer,
        latent: &Tensor,
        source_id: f64,
    ) -> CResult<(Tensor, Tensor, Tensor, (usize, usize, usize))> {
        let key: PatchKey = (dit as *const WanTransformer as usize, latent.id());
        // Scope the read guard so it is dropped before `patch_embed_tokens` + the re-lock on a miss —
        // `std::sync::Mutex` is not reentrant, so holding the guard across the insert would deadlock.
        let hit = candle_gen::lock_recover(&self.patch_cache)
            .get(&key)
            .map(|(tokens, grid)| (tokens.clone(), *grid));
        let (tokens, grid) = match hit {
            Some(entry) => entry,
            None => {
                let (tokens, grid) = dit.patch_embed_tokens(latent)?;
                candle_gen::lock_recover(&self.patch_cache).insert(key, (tokens.clone(), grid));
                (tokens, grid)
            }
        };
        let (cos, sin) = self.rope_for(grid, source_id, latent)?;
        Ok((tokens, cos, sin, grid))
    }

    /// One packed forward: conditioning `sources` (each `(latent, source_id)`) + the noisy `target`
    /// (source_id 0), returning the **target** velocity `[1, 16, T, H8, W8]` (the reference's
    /// `pred[:, target_mask, :]` then unpatchify). The target is concatenated last. `context` is this
    /// expert's projected UMT5 context `[1, S, dim]` (cond or uncond).
    pub fn velocity(
        &self,
        dit: &WanTransformer,
        target: &Tensor,
        sources: &[(Tensor, f64)],
        t: f64,
        context: &Tensor,
    ) -> CResult<Tensor> {
        self.velocity_nag(dit, target, sources, t, context, None)
    }

    /// [`Self::velocity`] with the request's NAG on the DiT text cross-attention (SW-7522): the
    /// packed source rows stay unguided and only the trailing target rows are guided
    /// ([`gen_core_family::wan_nag::bernini_packed_query_spans`]). `nag: None` is exactly
    /// [`Self::velocity`].
    pub fn velocity_nag(
        &self,
        dit: &WanTransformer,
        target: &Tensor,
        sources: &[(Tensor, f64)],
        t: f64,
        context: &Tensor,
        nag: Option<PackedNag<'_>>,
    ) -> CResult<Tensor> {
        let mut toks = Vec::with_capacity(sources.len() + 1);
        let mut coss = Vec::with_capacity(sources.len() + 1);
        let mut sins = Vec::with_capacity(sources.len() + 1);
        for (lat, sid) in sources {
            let (tk, c, s, _) = self.embed_segment(dit, lat, *sid)?;
            toks.push(tk);
            coss.push(c);
            sins.push(s);
        }
        // The target is patch-embedded fresh every call (the noisy latent changes each step); only its
        // step-invariant source-id-0 RoPE is memoized (F-098).
        let (tk_t, grid_t) = dit.patch_embed_tokens(target)?;
        let (c_t, s_t) = self.rope_for(grid_t, 0.0, target)?;
        let l_t = grid_t.0 * grid_t.1 * grid_t.2;
        toks.push(tk_t);
        coss.push(c_t);
        sins.push(s_t);

        let tok_refs: Vec<&Tensor> = toks.iter().collect();
        let cos_refs: Vec<&Tensor> = coss.iter().collect();
        let sin_refs: Vec<&Tensor> = sins.iter().collect();
        let tokens = Tensor::cat(&tok_refs, 1)?;
        let cos = Tensor::cat(&cos_refs, 0)?;
        let sin = Tensor::cat(&sin_refs, 0)?;

        let cross_nag = nag
            .map(|nag| {
                let queries =
                    gen_core_family::wan_nag::bernini_packed_query_spans(tokens.dim(1)? - l_t, l_t);
                WanCrossNag::new(
                    context.dim(1)?,
                    nag.negative.clone(),
                    &queries,
                    nag.config.clone(),
                )
            })
            .transpose()?;
        // [1, total, oc·∏patch]
        let out = dit.forward_packed_nag(&tokens, t, context, cross_nag.as_ref(), &cos, &sin)?;
        let total = out.dim(1)?;
        // Slice the target tokens (last l_t) and unpatchify to [1, 16, T, H8, W8].
        let target_tokens = out.narrow(1, total - l_t, l_t)?;
        Ok(dit.unpatchify_tokens(&target_tokens, grid_t)?)
    }

    /// Assemble the four conditioning combos from the VAE-encoded `videos` / `images` source latents
    /// (each `[1, 16, T, H8, W8]`). The video-only combo carries **every** conditioning video (not just
    /// `videos[0]`), and a video keeps the same source-id it gets in the `vi` combo (F-021, ported from
    /// mlx). Videos are assigned source-ids before images (videos-first ordering).
    pub fn build_combos(&self, videos: &[Tensor], images: &[Tensor]) -> Combos {
        let (nv, ni) = (videos.len(), images.len());
        let vi_sids = assign_source_ids(nv + ni, self.max_trained_src_id, self.interpolate_src_id);
        let i_sids = assign_source_ids(ni, self.max_trained_src_id, self.interpolate_src_id);
        let v = videos
            .iter()
            .enumerate()
            .map(|(k, vid)| (vid.clone(), vi_sids[k]))
            .collect();
        let i = images
            .iter()
            .enumerate()
            .map(|(j, im)| (im.clone(), i_sids[j]))
            .collect();
        let mut vi = Vec::with_capacity(nv + ni);
        for (k, v) in videos.iter().enumerate() {
            vi.push((v.clone(), vi_sids[k]));
        }
        for (j, im) in images.iter().enumerate() {
            vi.push((im.clone(), vi_sids[nv + j]));
        }
        Combos {
            none: vec![],
            v,
            i,
            vi,
        }
    }
}

/// All the per-step guidance knobs (the omegas are already `omega_scale`-rescaled when the low-noise
/// expert is active — done by the caller).
#[derive(Clone)]
pub struct GuidanceParams {
    pub omega_vid: f32,
    pub omega_img: f32,
    pub omega_txt: f32,
    pub eta: f32,
    /// Per-term norm thresholds (`r2v_apg` uses two; the single-cond modes use index 0).
    pub norm_threshold: [f32; 2],
}

/// `x = noisy − σ·v` (velocity → x-space). APG operates in x-space.
fn to_x(noisy: &Tensor, sigma: f32, v: &Tensor) -> CResult<Tensor> {
    Ok((noisy - v.affine(sigma as f64, 0.0)?)?)
}
/// `v = (noisy − x)/σ` (x-space → velocity).
fn from_x(noisy: &Tensor, sigma: f32, x: &Tensor) -> CResult<Tensor> {
    Ok((noisy - x)?.affine(1.0 / sigma as f64, 0.0)?)
}

/// Number of APG momentum buffers a mode needs (0 for the plain modes, 1 for the single-cond `*_apg`
/// modes, 2 for the chained `r2v_apg`).
pub fn num_momentum_buffers(mode: Mode) -> usize {
    match mode {
        Mode::T2vApg | Mode::V2vApg => 1,
        Mode::R2vApg => 2,
        _ => 0,
    }
}

/// Compute the guided velocity `[1, 16, T, H8, W8]` for one denoise step (the renderer's per-mode body).
/// `ctx_cond`/`ctx_uncond` are this expert's projected UMT5 context (cond / empty-neg); `videos`/`images`
/// are the VAE-encoded source latents; `mbufs` are the APG momentum buffers (persisting across steps —
/// one for the single-cond `*_apg` modes, two for `r2v_apg`). `sigma` is this step's flow sigma (for the
/// x-space conversion).
#[allow(clippy::too_many_arguments)]
pub fn guided_velocity(
    pf: &PackedForward,
    mode: Mode,
    dit: &WanTransformer,
    noisy: &Tensor,
    videos: &[Tensor],
    images: &[Tensor],
    t: f64,
    sigma: f32,
    ctx_cond: &Tensor,
    ctx_uncond: &Tensor,
    g: &GuidanceParams,
    mbufs: &mut [MomentumBuffer],
) -> CResult<Tensor> {
    let c = pf.build_combos(videos, images);
    let v = |sources: &[(Tensor, f64)], cond: bool| -> CResult<Tensor> {
        let ctx = if cond { ctx_cond } else { ctx_uncond };
        pf.velocity(dit, noisy, sources, t, ctx)
    };
    // Weighted velocity sum for a list of (vel, weight) deltas: base + Σ w·(cur − prev).
    let chain = |terms: &[(&Tensor, f32)]| -> CResult<Tensor> {
        // terms[0] is the base (weight ignored); each subsequent is (cur, weight) diffing the prev.
        let mut acc = terms[0].0.clone();
        for w in 1..terms.len() {
            let delta = (terms[w].0 - terms[w - 1].0)?;
            acc = (acc + (delta * terms[w].1 as f64)?)?;
        }
        Ok(acc)
    };

    match mode {
        Mode::T2v => {
            let e0 = v(&c.none, false)?;
            let et = v(&c.none, true)?;
            chain(&[(&e0, 0.0), (&et, g.omega_txt)])
        }
        Mode::V2v => {
            let e_vi = v(&c.vi, false)?;
            let e_vti = v(&c.vi, true)?;
            chain(&[(&e_vi, 0.0), (&e_vti, g.omega_txt)])
        }
        Mode::V2vChain => {
            let e0 = v(&c.none, false)?;
            let ev = v(&c.v, false)?;
            let e_vti = v(&c.vi, true)?;
            chain(&[(&e0, 0.0), (&ev, g.omega_vid), (&e_vti, g.omega_txt)])
        }
        Mode::Rv2v => {
            let e0 = v(&c.none, false)?;
            let ev = v(&c.v, false)?;
            let e_vi = v(&c.vi, false)?;
            let e_vti = v(&c.vi, true)?;
            chain(&[
                (&e0, 0.0),
                (&ev, g.omega_vid),
                (&e_vi, g.omega_img),
                (&e_vti, g.omega_txt),
            ])
        }
        Mode::T2vApg => {
            let e0 = v(&c.none, false)?;
            let et = v(&c.none, true)?;
            let x0 = to_x(noisy, sigma, &e0)?;
            let xt = to_x(noisy, sigma, &et)?;
            let xg = normalized_guidance(
                &xt,
                &x0,
                g.omega_txt,
                Some(&mut mbufs[0]),
                g.eta,
                g.norm_threshold[0],
            )?;
            from_x(noisy, sigma, &xg)
        }
        Mode::V2vApg => {
            let e0 = v(&c.vi, false)?;
            let e_vti = v(&c.vi, true)?;
            let x0 = to_x(noisy, sigma, &e0)?;
            let xvti = to_x(noisy, sigma, &e_vti)?;
            let xg = normalized_guidance(
                &xvti,
                &x0,
                g.omega_txt,
                Some(&mut mbufs[0]),
                g.eta,
                g.norm_threshold[0],
            )?;
            from_x(noisy, sigma, &xg)
        }
        Mode::R2vApg => {
            let e0 = v(&c.none, false)?;
            let ei = v(&c.i, false)?;
            let eti = v(&c.i, true)?;
            let x0 = to_x(noisy, sigma, &e0)?;
            let xi = to_x(noisy, sigma, &ei)?;
            let xti = to_x(noisy, sigma, &eti)?;
            let xg = normalized_guidance_chain(
                &x0,
                &[xi, xti],
                &[g.omega_img, g.omega_txt],
                mbufs,
                g.eta,
                &g.norm_threshold,
            )?;
            from_x(noisy, sigma, &xg)
        }
    }
}

/// The conditioning combo of a renderer mode's fully conditioned pass (the text-conditioned term
/// every mode's guidance chain ends on): target only for `t2v`/`t2v_apg`, the images for `r2v_apg`,
/// every video and image for the video modes.
fn conditional_sources(mode: Mode, combos: &Combos) -> &[(Tensor, f64)] {
    match mode {
        Mode::T2v | Mode::T2vApg => &combos.none,
        Mode::R2vApg => &combos.i,
        Mode::V2v | Mode::V2vChain | Mode::V2vApg | Mode::Rv2v => &combos.vi,
    }
}

/// The renderer velocity while NAG is active (SW-7522): every guidance mode collapses to its one fully
/// conditioned pass ([`guided_velocity`]'s `cond` forward over the mode's full combo), with NAG
/// guiding the packed target rows against `nag`'s negative context. No unconditional pass, no
/// guidance chain and no APG momentum run.
#[allow(clippy::too_many_arguments)]
pub fn nag_conditional_velocity(
    pf: &PackedForward,
    mode: Mode,
    dit: &WanTransformer,
    noisy: &Tensor,
    videos: &[Tensor],
    images: &[Tensor],
    t: f64,
    ctx_cond: &Tensor,
    nag: PackedNag<'_>,
) -> CResult<Tensor> {
    let combos = pf.build_combos(videos, images);
    pf.velocity_nag(
        dit,
        noisy,
        conditional_sources(mode, &combos),
        t,
        ctx_cond,
        Some(nag),
    )
}

// ---------------------------------------------------------------------------
// sc-10995: the full-Bernini ViT-conditioned per-step velocity (`sample_one_step`), the candle sibling
// of `mlx-gen-bernini/src/forward.rs`'s `vit_one_step` / `VitMode`. These are the `*_wapg` guidance
// modes noted as pending in sc-11004 — the renderer-side compute that consumes the planner's 4
// prompt-embed streams. Distinct from the renderer-only [`Mode`] dispatch above.
// ---------------------------------------------------------------------------

/// One full-Bernini ViT-conditioned guidance mode (`BerniniPipeline`'s `sample_one_step` modes; the
/// renderer-only [`Mode`] variants are disjoint from these).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VitMode {
    /// `vae_txt_vit` — plain 4-prediction combine.
    VaeTxtVit,
    /// `vae_txt_vit_wapg` — the same combine with `apg_delta` on each delta (the primary t2i/edit).
    VaeTxtVitWapg,
    /// `rv2v_wapg` — the 5-prediction vid/img/txt/ViT chain, plain deltas.
    Rv2vWapg,
    /// `r2v_wapg` — the same chain with `apg_delta` deltas.
    R2vWapg,
    /// `v2v_apg` — x-space [`normalized_guidance`] over (uncond, wtxt_wvit) (the renderer family).
    V2vApg,
}

impl VitMode {
    pub fn from_name(s: &str) -> Option<VitMode> {
        Some(match s {
            "vae_txt_vit" => VitMode::VaeTxtVit,
            "vae_txt_vit_wapg" => VitMode::VaeTxtVitWapg,
            "rv2v_wapg" => VitMode::Rv2vWapg,
            "r2v_wapg" => VitMode::R2vWapg,
            "v2v_apg" => VitMode::V2vApg,
            _ => return None,
        })
    }

    fn apg(self) -> bool {
        matches!(self, VitMode::VaeTxtVitWapg | VitMode::R2vWapg)
    }

    /// Whether this full-Bernini mode **requires** source conditioning (a reference image / video clip):
    /// the reference-video (`rv2v_wapg` / `r2v_wapg`) and video-edit (`v2v_apg`) modes consume packed
    /// source latents, so with no source present they would silently render text-only. The
    /// `vae_txt_vit`/`vae_txt_vit_wapg` modes cover t2i **and** i2i — a source is optional there — so they
    /// do not require conditioning (F-096, the full-pipeline mirror of [`crate::config::Mode`]).
    pub fn needs_conditioning(self) -> bool {
        matches!(self, VitMode::Rv2vWapg | VitMode::R2vWapg | VitMode::V2vApg)
    }
}

/// Number of APG momentum buffers a full-Bernini ViT mode needs across the denoise loop (1 for the
/// x-space `v2v_apg` stream, 0 for the v-space combine modes). The buffer is allocated **once** before
/// the loop and threaded per step so a nonzero momentum default would actually carry across steps rather
/// than resetting each call (F-161).
pub fn num_vit_momentum_buffers(mode: VitMode) -> usize {
    match mode {
        VitMode::V2vApg => 1,
        _ => 0,
    }
}

/// The planner's 4 prepared prompt-embed streams, each already `embed_text`-projected to this expert's
/// context space `[1, S, dim]` (cond/uncond × wvit/wovit). The candle [`WanTransformer`] re-projects the
/// context inside each block's cross-attention, so a stream is carried as its projected context tensor
/// (not an mlx-style prepared `(K, V)` list) — the same seam as [`PackedForward::velocity`]'s `context`.
pub struct VitStreams<'a> {
    pub wtxt_wvit: &'a Tensor,
    pub wtxt_wovit: &'a Tensor,
    pub wotxt_wvit: &'a Tensor,
    pub wotxt_wovit: &'a Tensor,
}

/// Per-step ViT-conditioned guidance knobs (already `omega_scale`-rescaled by the caller when the
/// low-noise expert is active).
#[derive(Clone)]
pub struct VitGuidanceParams {
    pub omega_txt: f32,
    pub omega_img: f32,
    pub omega_vid: f32,
    pub omega_tgt: f32,
    /// x-space APG knobs for `v2v_apg` (eta, norm_threshold); unused by the v-space modes.
    pub eta: f32,
    pub norm_threshold: f32,
}

/// `sample_one_step` (the full-Bernini per-step velocity over the 4 prompt streams × the packed-latent
/// variants). Each prediction is one [`PackedForward::velocity`] (≡ the reference `shared_step`) over a
/// source subset + a chosen prompt stream:
///   - `wvae` = video ⧺ image sources; `wvidvae` = video; `wovae` = target only.
///   - `images`/`videos` are `(latent, source_id)` source lists (the target is added with id 0 inside
///     `velocity`).
///
/// The combine is the slice-A math ([`vae_txt_vit`] / [`rv2v_chain`]) directly on the target-sliced
/// spatial velocities — which are already `[1, 16, T, H8, W8]` (batch-first) on candle, so no extra
/// batch juggling is needed. `v2v_apg` routes through the x-space [`normalized_guidance`], carrying its
/// momentum through the caller-owned `mbufs` (allocated once before the denoise loop via
/// [`num_vit_momentum_buffers`]) so a nonzero momentum default actually persists across steps instead of
/// resetting each call (F-161); an empty `mbufs` degrades to no momentum. Returns `[1, 16, T, H8, W8]`.
fn ordered_wvae_sources<T: Clone>(videos: &[(T, f64)], images: &[(T, f64)]) -> Vec<(T, f64)> {
    videos.iter().chain(images).cloned().collect()
}

#[allow(clippy::too_many_arguments)]
pub fn vit_one_step(
    pf: &PackedForward,
    dit: &WanTransformer,
    mode: VitMode,
    noisy: &Tensor,
    images: &[(Tensor, f64)],
    videos: &[(Tensor, f64)],
    t: f64,
    sigma: f32,
    streams: &VitStreams,
    g: &VitGuidanceParams,
    mbufs: &mut [MomentumBuffer],
) -> CResult<Tensor> {
    // ADS2V receipts bind source/reference clips before the ordered images; retain that exact
    // videos-first sequence in the physical VAE pack.
    let wvae = ordered_wvae_sources(videos, images);
    let v = |sources: &[(Tensor, f64)], ctx: &Tensor| pf.velocity(dit, noisy, sources, t, ctx);

    match mode {
        VitMode::VaeTxtVit | VitMode::VaeTxtVitWapg => {
            let base = v(&[], streams.wotxt_wovit)?; // wovae · wotxt_wovit
            let img = v(&wvae, streams.wotxt_wovit)?; // wvae  · wotxt_wovit
            let txt = v(&wvae, streams.wtxt_wovit)?; // wvae  · wtxt_wovit
            let vit = v(&wvae, streams.wtxt_wvit)?; // wvae  · wtxt_wvit
            vae_txt_vit(
                &base,
                &img,
                &txt,
                &vit,
                g.omega_img,
                g.omega_txt,
                g.omega_tgt,
                mode.apg(),
            )
        }
        VitMode::Rv2vWapg | VitMode::R2vWapg => {
            let base = v(&[], streams.wotxt_wovit)?;
            // `if cur_omega_X > 0` short-circuits (reuse the previous prediction, no extra forward).
            let eps_v = if g.omega_vid > 0.0 {
                v(videos, streams.wotxt_wovit)? // wvidvae · wotxt_wovit
            } else {
                base.clone()
            };
            let eps_vi = if g.omega_img > 0.0 {
                v(&wvae, streams.wotxt_wovit)? // wvae · wotxt_wovit
            } else {
                eps_v.clone()
            };
            let eps_vti = if g.omega_txt > 0.0 {
                v(&wvae, streams.wtxt_wovit)? // wvae · wtxt_wovit
            } else {
                eps_vi.clone()
            };
            let eps_vtic = if g.omega_tgt > 0.0 {
                v(&wvae, streams.wtxt_wvit)? // wvae · wtxt_wvit
            } else {
                eps_vti.clone()
            };
            rv2v_chain(
                &base,
                &eps_v,
                &eps_vi,
                &eps_vti,
                &eps_vtic,
                g.omega_vid,
                g.omega_img,
                g.omega_txt,
                g.omega_tgt,
                mode.apg(),
            )
        }
        VitMode::V2vApg => {
            let eps_uncond = v(&[], streams.wotxt_wovit)?; // wovae · wotxt_wovit
            let eps_t = v(&wvae, streams.wtxt_wvit)?; // wvae · wtxt_wvit
            let x0 = to_x(noisy, sigma, &eps_uncond)?;
            let xt = to_x(noisy, sigma, &eps_t)?;
            // Persistent momentum buffer threaded from the caller (F-161): reuse `mbufs[0]` so the
            // running average carries across denoise steps; degrade to no momentum if none was provided.
            let xg = normalized_guidance(
                &xt,
                &x0,
                g.omega_txt,
                mbufs.first_mut(),
                g.eta,
                g.norm_threshold,
            )?;
            from_x(noisy, sigma, &xg)
        }
    }
}

/// The full-Bernini velocity while NAG is active (SW-7522): every ViT mode collapses to its fully
/// conditioned pass `wvae · wtxt_wvit` (the term each mode's chain ends on), with NAG guiding the
/// packed target rows against `nag`'s negative prompt-embed stream. The `wtxt_wovit`, `wotxt_wvit`
/// and `wotxt_wovit` streams are not evaluated.
#[allow(clippy::too_many_arguments)]
pub fn vit_nag_velocity(
    pf: &PackedForward,
    dit: &WanTransformer,
    noisy: &Tensor,
    images: &[(Tensor, f64)],
    videos: &[(Tensor, f64)],
    t: f64,
    wtxt_wvit: &Tensor,
    nag: PackedNag<'_>,
) -> CResult<Tensor> {
    let wvae = ordered_wvae_sources(videos, images);
    pf.velocity_nag(dit, noisy, &wvae, t, wtxt_wvit, Some(nag))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testfix::{tiny_cfg, tiny_dit};
    use candle_gen::candle_core::{DType, Device, Tensor};
    use candle_gen::testkit::tensor_max_abs_diff;

    fn params() -> GuidanceParams {
        GuidanceParams {
            omega_vid: 1.0,
            omega_img: 1.0,
            omega_txt: 4.0,
            eta: 0.5,
            norm_threshold: [50.0, 50.0],
        }
    }

    /// `t2v` (plain CFG over the target-only combo) computed by [`guided_velocity`] must equal the
    /// hand-written `uncond + ω·(cond − uncond)` over two [`PackedForward::velocity`] forwards — pins the
    /// mode-dispatch plumbing to the packed-forward seam (ported from mlx `t2v_mode_matches_manual_cfg`;
    /// an internal-consistency test, no real weights / no conditioning).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn t2v_mode_matches_manual_cfg() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let pf = PackedForward::new(cfg, 5.0, true);
        let noisy = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let ctx_c = Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap();
        let ctx_u = Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap();
        let (t, omega) = (833.0, 4.0f32);
        let g = params();
        let mut mbufs: Vec<MomentumBuffer> = Vec::new();
        let got = guided_velocity(
            &pf,
            Mode::T2v,
            &dit,
            &noisy,
            &[],
            &[],
            t,
            1.0,
            &ctx_c,
            &ctx_u,
            &g,
            &mut mbufs,
        )
        .unwrap();
        // Manual: uncond + ω·(cond − uncond) over the target-only packed forward.
        let e_u = pf.velocity(&dit, &noisy, &[], t, &ctx_u).unwrap();
        let e_c = pf.velocity(&dit, &noisy, &[], t, &ctx_c).unwrap();
        let want = (&e_u + ((&e_c - &e_u).unwrap() * omega as f64).unwrap()).unwrap();
        assert_eq!(got.dims(), noisy.dims());
        assert_eq!(
            tensor_max_abs_diff(&got, &want),
            0.0,
            "t2v must equal manual CFG"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::t2v_mode_matches_manual_cfg");
    }

    /// The video-only guidance combo (`Combos::v`) must carry EVERY conditioning video, mirroring the
    /// `vi` combo — otherwise clips 2..n are silently dropped from the V2vChain/Rv2v video-only delta
    /// (F-021, ported from mlx). Pure host-side combo assembly: no DiT / weights.
    #[test]
    fn build_combos_includes_every_conditioning_video() {
        let dev = Device::Cpu;
        let pf = PackedForward::new(tiny_cfg(), 5.0, true);
        let v0 = Tensor::zeros((1, 16, 1, 4, 4), DType::F32, &dev).unwrap();
        let v1 = Tensor::ones((1, 16, 1, 4, 4), DType::F32, &dev).unwrap();
        let c = pf.build_combos(&[v0.clone(), v1.clone()], &[]);
        assert_eq!(c.v.len(), 2, "video-only combo must carry both videos");
        assert!(
            tensor_max_abs_diff(&c.v[1].0, &v0) > 0.0,
            "v[1] must be the 2nd clip"
        );
        // source-ids mirror the `vi` combo's video portion (videos-first ordering).
        assert_eq!(c.v[0].1, c.vi[0].1);
        assert_eq!(c.v[1].1, c.vi[1].1);
        // nv == 1 stays equivalent to a single-video build; nv == 0 → empty.
        let one = pf.build_combos(std::slice::from_ref(&v0), &[]);
        assert_eq!(one.v.len(), 1);
        assert_eq!(one.v[0].1, one.vi[0].1);
        assert!(pf.build_combos(&[], &[]).v.is_empty());
    }

    /// F-098: memoizing the step-invariant RoPE tables + source patch-embeds must not change the
    /// velocity. A cached `PackedForward` (whose caches are warm after the first call, and which packs
    /// the same source under two different source-ids across combos) must produce bit-identical
    /// velocities to a fresh, cache-cold `PackedForward` on every call.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cached_velocity_matches_uncached() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let noisy = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let ctx = Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap();
        let img = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();

        let pf = PackedForward::new(cfg, 5.0, true);
        // Warm the caches (target RoPE for this grid, source tokens + RoPE at id 1.0).
        let warm = pf
            .velocity(&dit, &noisy, &[(img.clone(), 1.0)], 833.0, &ctx)
            .unwrap();
        // Second call on the warm caches must be bit-identical.
        let hot = pf
            .velocity(&dit, &noisy, &[(img.clone(), 1.0)], 833.0, &ctx)
            .unwrap();
        assert_eq!(
            tensor_max_abs_diff(&warm, &hot),
            0.0,
            "warm-cache velocity must be stable"
        );
        // A fresh, cache-cold engine must match the cached one.
        let cold = PackedForward::new(cfg, 5.0, true);
        let fresh = cold
            .velocity(&dit, &noisy, &[(img.clone(), 1.0)], 833.0, &ctx)
            .unwrap();
        assert_eq!(
            tensor_max_abs_diff(&warm, &fresh),
            0.0,
            "cache must equal a fresh build"
        );
        // The SAME source latent re-embedded under a different source-id must give a different RoPE
        // (so the patch-embed cache — keyed on latent, not source-id — never leaks a stale table).
        let id2 = pf
            .velocity(&dit, &noisy, &[(img.clone(), 2.0)], 833.0, &ctx)
            .unwrap();
        let id2_cold = cold
            .velocity(&dit, &noisy, &[(img, 2.0)], 833.0, &ctx)
            .unwrap();
        assert_eq!(
            tensor_max_abs_diff(&id2, &id2_cold),
            0.0,
            "id-2 cached == fresh"
        );
        assert!(
            tensor_max_abs_diff(&warm, &id2) > 0.0,
            "distinct source-ids must differ"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::cached_velocity_matches_uncached"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn poisoned_patch_cache_recovers_on_next_embed() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let pf = PackedForward::new(cfg, 5.0, true);
        let source = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        let before = pf.embed_segment(&dit, &source, 1.0).unwrap();

        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = pf
                .patch_cache
                .lock()
                .expect("test must acquire the healthy cache before poisoning it");
            panic!("poison patch cache");
        }));
        assert!(poisoned.is_err());

        let after = pf.embed_segment(&dit, &source, 1.0).unwrap();
        assert_eq!(before.3, after.3);
        assert_eq!(tensor_max_abs_diff(&before.0, &after.0), 0.0);
        assert_eq!(tensor_max_abs_diff(&before.1, &after.1), 0.0);
        assert_eq!(tensor_max_abs_diff(&before.2, &after.2), 0.0);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::poisoned_patch_cache_recovers_on_next_embed");
    }

    /// A conditioning image extends the packed sequence but the sliced target velocity keeps the target's
    /// shape (ported from mlx `conditioning_source_preserves_target_shape`).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn conditioning_source_preserves_target_shape() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let pf = PackedForward::new(cfg, 5.0, true);
        let noisy = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let ctx = Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap();
        let img = Tensor::zeros((1, 16, 1, 4, 4), DType::F32, &dev).unwrap();
        let vel = pf
            .velocity(&dit, &noisy, &[(img, 1.0)], 833.0, &ctx)
            .unwrap();
        assert_eq!(
            vel.dims(),
            noisy.dims(),
            "target velocity keeps target shape"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::conditioning_source_preserves_target_shape");
    }

    /// Every advertised mode actually runs end-to-end over the packed forward with the conditioning it
    /// consumes (no stubbed mode) and yields a finite, target-shaped velocity — the "a mode you advertise
    /// MUST run" bar. Exercises all 7 renderer modes.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn all_seven_modes_run_and_keep_shape() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let pf = PackedForward::new(cfg, 5.0, true);
        let noisy = Tensor::randn(0f32, 1f32, (1, 16, 5, 4, 4), &dev).unwrap();
        let ctx_c = Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap();
        let ctx_u = Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap();
        let g = params();
        // One video clip (5 frames → t_lat 2) + one reference image.
        let vid = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let im = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        for mode in [
            Mode::T2v,
            Mode::T2vApg,
            Mode::V2v,
            Mode::V2vChain,
            Mode::V2vApg,
            Mode::R2vApg,
            Mode::Rv2v,
        ] {
            let mut mbufs: Vec<MomentumBuffer> = (0..num_momentum_buffers(mode))
                .map(|_| MomentumBuffer::new(0.0))
                .collect();
            let (videos, images): (Vec<Tensor>, Vec<Tensor>) = match mode {
                Mode::T2v | Mode::T2vApg => (vec![], vec![]),
                Mode::R2vApg => (vec![], vec![im.clone()]),
                Mode::V2v => (vec![], vec![im.clone()]),
                _ => (vec![vid.clone()], vec![im.clone()]),
            };
            let out = guided_velocity(
                &pf, mode, &dit, &noisy, &videos, &images, 700.0, 0.9, &ctx_c, &ctx_u, &g,
                &mut mbufs,
            )
            .unwrap_or_else(|e| panic!("mode {mode:?} failed: {e}"));
            assert_eq!(out.dims(), noisy.dims(), "{mode:?} keeps target shape");
            let finite = out
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|x| x.is_finite());
            assert!(finite, "{mode:?} produced non-finite velocity");
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::all_seven_modes_run_and_keep_shape"
        );
    }

    /// Every full-Bernini ViT-conditioned mode runs end-to-end over the packed forward with the
    /// planner's 4 prompt streams + its conditioning, and yields a finite, target-shaped velocity — the
    /// "a mode you advertise MUST run" bar for the `*_wapg` / `v2v_apg` planner path (sc-10995).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn all_five_vit_modes_run_and_keep_shape() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let pf = PackedForward::new(cfg, 5.0, true);
        let noisy = Tensor::randn(0f32, 1f32, (1, 16, 5, 4, 4), &dev).unwrap();
        // 4 distinct prompt streams (each already `embed_text`-projected to the expert's context space).
        let mk = |s: f32| {
            let r = Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap();
            dit.embed_text(&r.affine(s as f64, 0.0).unwrap()).unwrap()
        };
        let (s0, s1, s2, s3) = (mk(1.0), mk(0.7), mk(0.4), mk(0.2));
        let streams = VitStreams {
            wtxt_wvit: &s0,
            wtxt_wovit: &s1,
            wotxt_wvit: &s2,
            wotxt_wovit: &s3,
        };
        let vid = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let im = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        let g = VitGuidanceParams {
            omega_txt: 4.0,
            omega_img: 4.5,
            omega_vid: 1.25,
            omega_tgt: 0.5,
            eta: 1.0,
            norm_threshold: 50.0,
        };
        for mode in [
            VitMode::VaeTxtVit,
            VitMode::VaeTxtVitWapg,
            VitMode::Rv2vWapg,
            VitMode::R2vWapg,
            VitMode::V2vApg,
        ] {
            #[allow(clippy::type_complexity)]
            let (images, videos): (Vec<(Tensor, f64)>, Vec<(Tensor, f64)>) = match mode {
                VitMode::VaeTxtVit | VitMode::VaeTxtVitWapg => (vec![(im.clone(), 1.0)], vec![]),
                _ => (vec![(im.clone(), 1.0)], vec![(vid.clone(), 2.0)]),
            };
            let mut mbufs: Vec<MomentumBuffer> = (0..num_vit_momentum_buffers(mode))
                .map(|_| MomentumBuffer::new(0.0))
                .collect();
            let out = vit_one_step(
                &pf, &dit, mode, &noisy, &images, &videos, 700.0, 0.9, &streams, &g, &mut mbufs,
            )
            .unwrap_or_else(|e| panic!("vit mode {mode:?} failed: {e}"));
            assert_eq!(out.dims(), noisy.dims(), "{mode:?} keeps target shape");
            let finite = out
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|x| x.is_finite());
            assert!(finite, "{mode:?} produced non-finite velocity");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::all_five_vit_modes_run_and_keep_shape");
    }

    /// F-096/F-161: the ViT-mode conditioning requirement + momentum-buffer count mappings.
    #[test]
    fn vit_mode_conditioning_and_momentum_maps() {
        // t2i/i2i modes accept an optional source → no requirement.
        assert!(!VitMode::VaeTxtVit.needs_conditioning());
        assert!(!VitMode::VaeTxtVitWapg.needs_conditioning());
        // reference-video / video-edit modes require a source.
        assert!(VitMode::Rv2vWapg.needs_conditioning());
        assert!(VitMode::R2vWapg.needs_conditioning());
        assert!(VitMode::V2vApg.needs_conditioning());
        // Only the x-space v2v_apg stream carries a momentum buffer.
        assert_eq!(num_vit_momentum_buffers(VitMode::V2vApg), 1);
        for m in [
            VitMode::VaeTxtVit,
            VitMode::VaeTxtVitWapg,
            VitMode::Rv2vWapg,
            VitMode::R2vWapg,
        ] {
            assert_eq!(num_vit_momentum_buffers(m), 0);
        }
    }

    /// F-161: the `v2v_apg` momentum buffer is threaded from the caller, so a persistent (nonzero-
    /// momentum) buffer carries its running average across steps — a fresh buffer each step would not.
    /// The second step sharing a buffer with the first must differ from that same step run against a
    /// fresh buffer.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn v2v_apg_momentum_persists_across_steps() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let pf = PackedForward::new(cfg, 5.0, true);
        let noisy = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let mk = |s: f32| {
            let r = Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap();
            dit.embed_text(&r.affine(s as f64, 0.0).unwrap()).unwrap()
        };
        let (s0, s1, s2, s3) = (mk(1.0), mk(0.7), mk(0.4), mk(0.2));
        let streams = VitStreams {
            wtxt_wvit: &s0,
            wtxt_wovit: &s1,
            wotxt_wvit: &s2,
            wotxt_wovit: &s3,
        };
        let vid = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let videos = [(vid, 2.0)];
        let g = VitGuidanceParams {
            omega_txt: 4.0,
            omega_img: 4.5,
            omega_vid: 1.25,
            omega_tgt: 0.5,
            eta: 1.0,
            norm_threshold: 50.0,
        };
        let run = |mbufs: &mut [MomentumBuffer], t: f64| {
            vit_one_step(
                &pf,
                &dit,
                VitMode::V2vApg,
                &noisy,
                &[],
                &videos,
                t,
                0.9,
                &streams,
                &g,
                mbufs,
            )
            .unwrap()
        };
        // Shared buffer across two steps (momentum 0.5): step 2 sees step 1's running average.
        let mut shared: Vec<MomentumBuffer> = vec![MomentumBuffer::new(0.5)];
        let _ = run(&mut shared, 800.0);
        let carried = run(&mut shared, 700.0);
        // Same second step but with a fresh buffer (no carried history — the old per-call behavior).
        let mut fresh: Vec<MomentumBuffer> = vec![MomentumBuffer::new(0.5)];
        let fresh_second = run(&mut fresh, 700.0);
        assert!(
            tensor_max_abs_diff(&carried, &fresh_second) > 0.0,
            "persistent momentum must change the second step"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::v2v_apg_momentum_persists_across_steps");
    }

    /// `vae_txt_vit` dispatch: [`vit_one_step`] must equal the manual 4-forward combine via
    /// [`crate::vit_guidance::vae_txt_vit`] over the right (source-subset × prompt-stream) pairs — pins
    /// the `sample_one_step` stream/source routing to the packed-forward seam. Distinct streams make a
    /// wrong routing show up.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn vae_txt_vit_dispatch_matches_manual() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let pf = PackedForward::new(cfg, 5.0, true);
        let noisy = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let mk = |s: f32| {
            let r = Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap();
            dit.embed_text(&r.affine(s as f64, 0.0).unwrap()).unwrap()
        };
        let (s0, s1, s2, s3) = (mk(1.0), mk(0.7), mk(0.4), mk(0.2));
        let streams = VitStreams {
            wtxt_wvit: &s0,
            wtxt_wovit: &s1,
            wotxt_wvit: &s2,
            wotxt_wovit: &s3,
        };
        let im = Tensor::zeros((1, 16, 1, 4, 4), DType::F32, &dev).unwrap();
        let images = [(im, 1.0)];
        let g = VitGuidanceParams {
            omega_txt: 4.0,
            omega_img: 4.5,
            omega_vid: 1.25,
            omega_tgt: 3.0,
            eta: 1.0,
            norm_threshold: 50.0,
        };
        let mut mbufs: Vec<MomentumBuffer> = Vec::new();
        let got = vit_one_step(
            &pf,
            &dit,
            VitMode::VaeTxtVit,
            &noisy,
            &images,
            &[],
            833.0,
            1.0,
            &streams,
            &g,
            &mut mbufs,
        )
        .unwrap();
        // Manual: the four shared_step forwards, combined by the (separately validated) combine math.
        let base = pf.velocity(&dit, &noisy, &[], 833.0, &s3).unwrap();
        let img = pf.velocity(&dit, &noisy, &images, 833.0, &s3).unwrap();
        let tx = pf.velocity(&dit, &noisy, &images, 833.0, &s1).unwrap();
        let vi = pf.velocity(&dit, &noisy, &images, 833.0, &s0).unwrap();
        let want = vae_txt_vit(
            &base,
            &img,
            &tx,
            &vi,
            g.omega_img,
            g.omega_txt,
            g.omega_tgt,
            false,
        )
        .unwrap();
        assert_eq!(got.dims(), noisy.dims());
        assert_eq!(
            tensor_max_abs_diff(&got, &want),
            0.0,
            "vae_txt_vit dispatch must equal manual combine"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::vae_txt_vit_dispatch_matches_manual"
        );
    }

    fn nag_config() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            phi: 0.5,
            tau: 20.0,
            alpha: 1.0,
        }
    }

    /// The target slice of a packed forward bound with an explicit query layout (`spans`): the
    /// reference the Bernini NAG proofs compare [`PackedForward::velocity_nag`] against.
    #[allow(clippy::too_many_arguments)]
    fn packed_target_with_spans(
        pf: &PackedForward,
        dit: &WanTransformer,
        target: &Tensor,
        sources: &[(Tensor, f64)],
        t: f64,
        context: &Tensor,
        negative: &Tensor,
        spans: &[candle_gen::gen_core::nag::NagSpan],
    ) -> Tensor {
        let mut toks = Vec::new();
        let mut coss = Vec::new();
        let mut sins = Vec::new();
        for (lat, sid) in sources {
            let (tk, c, s, _) = pf.embed_segment(dit, lat, *sid).unwrap();
            toks.push(tk);
            coss.push(c);
            sins.push(s);
        }
        let (tk, c, s, grid) = pf.embed_segment(dit, target, 0.0).unwrap();
        let l_t = tk.dim(1).unwrap();
        toks.push(tk);
        coss.push(c);
        sins.push(s);
        let tokens = Tensor::cat(&toks, 1).unwrap();
        let cos = Tensor::cat(&coss, 0).unwrap();
        let sin = Tensor::cat(&sins, 0).unwrap();
        let nag = WanCrossNag::new(
            context.dim(1).unwrap(),
            negative.clone(),
            spans,
            nag_config(),
        )
        .unwrap();
        let out = dit
            .forward_packed_nag(&tokens, t, context, Some(&nag), &cos, &sin)
            .unwrap();
        let total = out.dim(1).unwrap();
        let sliced = out.narrow(1, total - l_t, l_t).unwrap();
        dit.unpatchify_tokens(&sliced, grid).unwrap()
    }

    /// SW-7522 / SW-7521: Bernini Image (`frames == 1`, a one-frame target with a one-frame reference
    /// image packed ahead of it). NAG through [`PackedForward::velocity_nag`] is exactly the packed
    /// forward with the reference rows shared and only the target rows guided; guiding the reference
    /// rows too would change the target (the two-block DiT's self-attention carries them into it), so
    /// the reference rows demonstrably stay unguided. NAG moves the target velocity, a negative equal
    /// to the positive context reproduces the unguided velocity, and `nag: None` is the plain
    /// `velocity` bit for bit.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_the_target_rows_of_a_bernini_image_packed_forward() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let pf = PackedForward::new(cfg, 5.0, true);
        let target = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        let reference = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        let sources = [(reference, 1.0)];
        let ctx = dit
            .embed_text(&Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap())
            .unwrap();
        let neg = dit
            .embed_text(&Tensor::randn(0f32, 1f32, (1, 5, 16), &dev).unwrap())
            .unwrap();
        let config = nag_config();
        let nag = PackedNag {
            negative: &neg,
            config: &config,
        };
        let t = 833.0;

        let plain = pf.velocity(&dit, &target, &sources, t, &ctx).unwrap();
        let unbound = pf
            .velocity_nag(&dit, &target, &sources, t, &ctx, None)
            .unwrap();
        assert_eq!(tensor_max_abs_diff(&unbound, &plain), 0.0, "nag None");

        let guided = pf
            .velocity_nag(&dit, &target, &sources, t, &ctx, Some(nag))
            .unwrap();
        assert_eq!(guided.dims(), target.dims());
        assert!(
            tensor_max_abs_diff(&guided, &plain) > 1e-4,
            "NAG moves the target velocity"
        );
        // Four reference rows (one 2x2-patched frame), then four target rows.
        let shared_reference = packed_target_with_spans(
            &pf,
            &dit,
            &target,
            &sources,
            t,
            &ctx,
            &neg,
            &[
                candle_gen::gen_core::nag::NagSpan::shared(4),
                candle_gen::gen_core::nag::NagSpan::target(4),
            ],
        );
        assert_eq!(
            tensor_max_abs_diff(&guided, &shared_reference),
            0.0,
            "the reference rows are shared, the target rows guided"
        );
        let all_guided = packed_target_with_spans(
            &pf,
            &dit,
            &target,
            &sources,
            t,
            &ctx,
            &neg,
            &[candle_gen::gen_core::nag::NagSpan::target(8)],
        );
        assert!(
            tensor_max_abs_diff(&guided, &all_guided) > 1e-5,
            "guiding the reference rows would change the target"
        );
        let neutral = pf
            .velocity_nag(
                &dit,
                &target,
                &sources,
                t,
                &ctx,
                Some(PackedNag {
                    negative: &ctx,
                    config: &config,
                }),
            )
            .unwrap();
        assert!(
            tensor_max_abs_diff(&neutral, &plain) < 1e-4,
            "only the text cross-attention reads the negative context"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::nag_guides_only_the_target_rows_of_a_bernini_image_packed_forward");
    }

    /// SW-7522: while NAG is active every renderer mode and every full-Bernini ViT mode collapses to
    /// its fully conditioned pass with NAG: one packed forward over the mode's full conditioning (the
    /// renderer: target only, the images, or every video and image; the full route: `wvae`, videos
    /// before images, over `wtxt_wvit`), never an unconditional or partial pass. Covers a one-frame
    /// (Bernini Image) and a video target.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_collapses_every_bernini_mode_to_the_guided_conditional_pass() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let pf = PackedForward::new(cfg, 5.0, true);
        let ctx = dit
            .embed_text(&Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap())
            .unwrap();
        let neg = dit
            .embed_text(&Tensor::randn(0f32, 1f32, (1, 4, 16), &dev).unwrap())
            .unwrap();
        let config = nag_config();
        let nag = PackedNag {
            negative: &neg,
            config: &config,
        };
        let vid = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let im = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        // Every mode gets a source video and a reference image, so the four combos (target only,
        // the video, the image, video then image) are four distinct packings: a mode mapped to the
        // wrong combo, or one that drops a source, moves the velocity.
        let (videos, images) = (vec![vid.clone()], vec![im.clone()]);
        let combos = pf.build_combos(&videos, &images);
        let named = [
            ("none", &combos.none),
            ("v", &combos.v),
            ("i", &combos.i),
            ("vi", &combos.vi),
        ];
        for frames in [1usize, 2] {
            let noisy = Tensor::randn(0f32, 1f32, (1, 16, frames, 4, 4), &dev).unwrap();
            let by_combo: Vec<(&str, Tensor)> = named
                .iter()
                .map(|(name, sources)| {
                    let v = pf
                        .velocity_nag(&dit, &noisy, sources, 700.0, &ctx, Some(nag))
                        .unwrap();
                    (*name, v)
                })
                .collect();
            // The fully conditioned term of each mode's guidance chain (`guided_velocity`).
            for (mode, want) in [
                (Mode::T2v, "none"),
                (Mode::T2vApg, "none"),
                (Mode::V2v, "vi"),
                (Mode::V2vChain, "vi"),
                (Mode::V2vApg, "vi"),
                (Mode::R2vApg, "i"),
                (Mode::Rv2v, "vi"),
            ] {
                let got = nag_conditional_velocity(
                    &pf, mode, &dit, &noisy, &videos, &images, 700.0, &ctx, nag,
                )
                .unwrap();
                for (name, velocity) in &by_combo {
                    let diff = tensor_max_abs_diff(&got, velocity);
                    if *name == want {
                        assert_eq!(diff, 0.0, "{mode:?}/{frames}: the {want} NAG pass");
                    } else {
                        assert!(
                            diff > 1e-5,
                            "{mode:?}/{frames}: not the {name} pass ({diff:e})"
                        );
                    }
                }
            }
            #[allow(clippy::type_complexity)]
            let cases: [(Vec<(Tensor, f64)>, Vec<(Tensor, f64)>); 3] = [
                (vec![(im.clone(), 1.0)], vec![]),
                (vec![(im.clone(), 2.0)], vec![(vid.clone(), 1.0)]),
                (vec![], vec![(vid.clone(), 1.0)]),
            ];
            for (images, videos) in cases {
                let got = vit_nag_velocity(&pf, &dit, &noisy, &images, &videos, 700.0, &ctx, nag)
                    .unwrap();
                let wvae: Vec<(Tensor, f64)> = videos.iter().chain(&images).cloned().collect();
                let want = pf
                    .velocity_nag(&dit, &noisy, &wvae, 700.0, &ctx, Some(nag))
                    .unwrap();
                assert_eq!(
                    tensor_max_abs_diff(&got, &want),
                    0.0,
                    "full route {frames}: wvae over wtxt_wvit with NAG"
                );
                if !videos.is_empty() && !images.is_empty() {
                    let images_only = pf
                        .velocity_nag(&dit, &noisy, &images, 700.0, &ctx, Some(nag))
                        .unwrap();
                    assert!(
                        tensor_max_abs_diff(&got, &images_only) > 1e-5,
                        "full route {frames}: the source video stays packed"
                    );
                }
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::nag_collapses_every_bernini_mode_to_the_guided_conditional_pass");
    }

    /// SW-7522: the block-streamed DiT (`WanTransformer::new_streamed`, the low-VRAM residency) binds
    /// NAG on every block it loads, so a Bernini Image NAG velocity matches the resident DiT.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_streamed_blocks_match_the_resident_dit() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let tensors = crate::testfix::tiny_dit_tensors(&cfg, &dev);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bernini_nag_tiny.safetensors");
        candle_gen::candle_core::safetensors::save(&tensors, &path).unwrap();
        let resident = WanTransformer::new(
            &cfg,
            candle_gen::candle_nn::VarBuilder::from_tensors(tensors, DType::F32, &dev),
        )
        .unwrap();
        let streamed = WanTransformer::new_streamed(&cfg, vec![path], DType::F32, &dev, 1).unwrap();
        let pf = PackedForward::new(cfg, 5.0, true);
        let target = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        let sources = [(
            Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap(),
            1.0,
        )];
        let raw_ctx = Tensor::randn(0f32, 1f32, (1, 3, 16), &dev).unwrap();
        let raw_neg = Tensor::randn(0f32, 1f32, (1, 5, 16), &dev).unwrap();
        let config = nag_config();
        let velocity = |dit: &WanTransformer, nag: bool| {
            let ctx = dit.embed_text(&raw_ctx).unwrap();
            let neg = dit.embed_text(&raw_neg).unwrap();
            let nag = nag.then_some(PackedNag {
                negative: &neg,
                config: &config,
            });
            pf.velocity_nag(dit, &target, &sources, 833.0, &ctx, nag)
                .unwrap()
        };
        let want = velocity(&resident, true);
        let got = velocity(&streamed, true);
        assert!(
            tensor_max_abs_diff(&want, &got) < 1e-5,
            "streamed blocks bind NAG like the resident DiT"
        );
        assert!(
            tensor_max_abs_diff(&got, &velocity(&streamed, false)) > 1e-4,
            "NAG moves the streamed target velocity"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::nag_streamed_blocks_match_the_resident_dit");
    }

    /// SW-7522: the production stage-2 step of both routes (the renderer's
    /// `pipeline::RendererStage2Forward` and the full route's `bernini::VitNagStage2Forward`, what
    /// the dual-expert driver calls every step) runs the expert the driver picked against that
    /// expert's own NAG negative context: exactly the fully conditioned NAG pass with it, and
    /// measurably not the pass that reads the positive context as the negative (NAG a no-op), the
    /// other expert's negative or the other expert's DiT. Without NAG the renderer step is still the
    /// mode's guidance chain over the expert's own contexts.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_stage2_steps_read_each_experts_own_negative() {
        use crate::bernini::{BVitNagExpert, VitNagStage2Forward};
        use crate::pipeline::{
            BerniniExpert, BerniniStage2Forward, BerniniStage2Omegas, RendererStage2Forward,
        };

        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let (high, low) = (tiny_dit(&cfg, &dev), tiny_dit(&cfg, &dev));
        let pf = PackedForward::new(cfg, 5.0, true);
        let raw = |rows: usize| Tensor::randn(0f32, 1f32, (1, rows, 16), &dev).unwrap();
        let (raw_high_pos, raw_high_neg, raw_low_pos, raw_low_neg) =
            (raw(3), raw(4), raw(3), raw(5));
        let high_pos = high.embed_text(&raw_high_pos).unwrap();
        let high_neg = high.embed_text(&raw_high_neg).unwrap();
        let low_pos = low.embed_text(&raw_low_pos).unwrap();
        let low_neg = low.embed_text(&raw_low_neg).unwrap();
        let config = nag_config();
        let noisy = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let vid = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let im = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        let (videos, images) = (vec![vid.clone()], vec![im.clone()]);
        let base = params();
        let omegas = BerniniStage2Omegas {
            omega_vid: base.omega_vid,
            omega_img: base.omega_img,
            omega_txt: base.omega_txt,
            omega_tgt: None,
        };
        let (t, sigma) = (700.0, 0.7f32);
        let differs = |a: &Tensor, b: &Tensor, what: &str| {
            let diff = tensor_max_abs_diff(a, b);
            assert!(diff > 1e-5, "{what} ({diff:e})");
        };

        // The renderer: one fully conditioned pass of the mode, guided against the expert's own
        // projected NAG negative caption.
        let mode = Mode::V2v;
        let renderer_nag = RendererStage2Forward {
            pf: &pf,
            mode,
            high: &high,
            low: &low,
            high_pos: &high_pos,
            high_neg: &high_neg,
            low_pos: &low_pos,
            low_neg: &low_neg,
            videos: &videos,
            images: &images,
            base_guidance: &base,
            nag: Some(&config),
        };
        let renderer_off = RendererStage2Forward {
            nag: None,
            ..renderer_nag
        };
        let pass = |dit: &WanTransformer, pos: &Tensor, neg: &Tensor| {
            nag_conditional_velocity(
                &pf,
                mode,
                dit,
                &noisy,
                &videos,
                &images,
                t,
                pos,
                PackedNag {
                    negative: neg,
                    config: &config,
                },
            )
            .unwrap()
        };
        for (expert, dit, other, pos, neg, other_neg) in [
            (
                BerniniExpert::High,
                &high,
                &low,
                &high_pos,
                &high_neg,
                &low_neg,
            ),
            (
                BerniniExpert::Low,
                &low,
                &high,
                &low_pos,
                &low_neg,
                &high_neg,
            ),
        ] {
            let got = renderer_nag
                .predict_step_velocity(expert, &noisy, 0, t, sigma, omegas, false, &mut [])
                .unwrap();
            assert_eq!(
                tensor_max_abs_diff(&got, &pass(dit, pos, neg)),
                0.0,
                "renderer {expert:?}: its own NAG negative"
            );
            differs(
                &got,
                &pass(dit, pos, pos),
                "renderer: not the positive as negative",
            );
            differs(
                &got,
                &pass(dit, pos, other_neg),
                "renderer: not the other negative",
            );
            differs(
                &got,
                &pass(other, pos, neg),
                "renderer: not the other expert",
            );
            let off = renderer_off
                .predict_step_velocity(expert, &noisy, 0, t, sigma, omegas, false, &mut [])
                .unwrap();
            let chain = guided_velocity(
                &pf,
                mode,
                dit,
                &noisy,
                &videos,
                &images,
                t,
                sigma,
                pos,
                neg,
                &omegas.to_guidance(&base),
                &mut [],
            )
            .unwrap();
            assert_eq!(
                tensor_max_abs_diff(&off, &chain),
                0.0,
                "renderer {expert:?}: NAG off is the guidance chain"
            );
        }

        // The full route: `wvae · wtxt_wvit`, guided against the expert's own projected NAG negative
        // prompt-embed stream.
        let image_srcs = vec![(im, 2.0)];
        let video_srcs = vec![(vid, 1.0)];
        let high_expert = BVitNagExpert::build(&high, &raw_high_pos, &raw_high_neg).unwrap();
        let low_expert = BVitNagExpert::build(&low, &raw_low_pos, &raw_low_neg).unwrap();
        let full = VitNagStage2Forward {
            pf: &pf,
            low: &low_expert,
            high: &high_expert,
            images: &image_srcs,
            videos: &video_srcs,
            nag: &config,
        };
        let vit_pass = |dit: &WanTransformer, pos: &Tensor, neg: &Tensor| {
            vit_nag_velocity(
                &pf,
                dit,
                &noisy,
                &image_srcs,
                &video_srcs,
                t,
                pos,
                PackedNag {
                    negative: neg,
                    config: &config,
                },
            )
            .unwrap()
        };
        for (expert, dit, other, pos, neg, other_neg) in [
            (
                BerniniExpert::High,
                &high,
                &low,
                &high_pos,
                &high_neg,
                &low_neg,
            ),
            (
                BerniniExpert::Low,
                &low,
                &high,
                &low_pos,
                &low_neg,
                &high_neg,
            ),
        ] {
            let got = full
                .predict_step_velocity(expert, &noisy, 0, t, sigma, omegas, false, &mut [])
                .unwrap();
            assert_eq!(
                tensor_max_abs_diff(&got, &vit_pass(dit, pos, neg)),
                0.0,
                "full route {expert:?}: its own NAG negative"
            );
            differs(
                &got,
                &vit_pass(dit, pos, pos),
                "full route: not the positive as negative",
            );
            differs(
                &got,
                &vit_pass(dit, pos, other_neg),
                "full route: not the other negative",
            );
            differs(
                &got,
                &vit_pass(other, pos, neg),
                "full route: not the other expert",
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED forward::tests::nag_stage2_steps_read_each_experts_own_negative");
    }

    #[test]
    fn ads2v_wvae_packs_videos_before_images_for_three_and_four_sources() {
        let videos = [(10_u8, 0.0), (20_u8, 1.0)];
        let three_sources = ordered_wvae_sources(&videos, &[(30_u8, 2.0)]);
        let four_sources = ordered_wvae_sources(&videos, &[(30_u8, 2.0), (40_u8, 3.0)]);

        assert_eq!(three_sources, vec![(10, 0.0), (20, 1.0), (30, 2.0)]);
        assert_eq!(
            four_sources,
            vec![(10, 0.0), (20, 1.0), (30, 2.0), (40, 3.0)]
        );
    }
}
