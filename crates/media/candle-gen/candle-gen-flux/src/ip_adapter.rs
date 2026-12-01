//! The XLabs FLUX **IP-Adapter** weights (sc-5872, epic 5480) — the candle (Windows/CUDA) sibling of
//! `mlx-gen-flux`'s `ip_adapter`. Unlike the SDXL/Kolors IP-Adapter-**Plus** families (a perceiver
//! `Resampler` over penultimate CLIP features), the XLabs FLUX adapter is the **classic** IP-Adapter
//! shape:
//!
//! - an `FluxImageProjModel` — a single `Linear(768 → 4·4096)` + `LayerNorm` projecting the **pooled**
//!   CLIP image embedding `[B, 768]` into **4** image-prompt tokens of width 4096 ([`crate::ip_image_encoder`]
//!   produces the pooled embed);
//! - **19** per-double-block decoupled K/V projectors (`Linear(4096 → 3072)`) — one pair per FLUX
//!   double block, applied as a decoupled cross-attention whose residual is injected into the image
//!   stream (`crate::transformer`).
//!
//! [`FluxIpInjector`] precomputes the 4 image tokens once (constant across the denoise) and exposes
//! [`double_block_residual`](FluxIpInjector::double_block_residual) — the per-block residual the forked
//! DiT adds. With `scale == 0.0` every residual is `None`, so the forked DiT renders byte-identically to
//! the plain (stock) FLUX path — that is the no-IP arm of the validation ablation.

use std::cell::RefCell;

use candle_core::{Result, Tensor};
use candle_nn::{LayerNorm, Linear, Module};

use candle_gen::conditioning::{
    attend_decoupled_bhsd, BackendRefBundle, ConditioningModuleKind, ConditioningModuleSpec,
    DecoupledExtraKvInjector, ExtraKvSchedule, GeometryFreeEntry,
};
use candle_gen::weights::Weights;
use candle_gen::CandleError;
use candle_gen::Result as GenResult;

/// Image-prompt token count (the XLabs `ImageProjModel` emits 4 tokens).
const NUM_TOKENS: usize = 4;
/// Image-prompt token width = the FLUX context width the K/V projectors consume (4096).
const CROSS_ATTN_DIM: usize = 4096;
/// FLUX has 19 double-stream blocks; the XLabs adapter carries exactly one K/V pair per block.
const NUM_DOUBLE_BLOCKS: usize = 19;
/// The `ImageProjModel` LayerNorm epsilon (diffusers default).
const PROJ_LN_EPS: f64 = 1e-5;

/// Projects the pooled CLIP image embedding `[B, 768]` into `[B, 4, 4096]` image-prompt tokens — a
/// `Linear(768 → 4·4096)` + a per-token `LayerNorm(4096)`. The XLabs `ip_adapter_proj_model`.
struct FluxImageProjModel {
    /// `Linear(clip_embed_dim → num_tokens·cross_attn_dim)` (+ bias).
    proj: Linear,
    /// `LayerNorm(cross_attn_dim)` applied per token.
    norm: LayerNorm,
    num_tokens: usize,
    cross_attn_dim: usize,
}

impl FluxImageProjModel {
    fn from_weights(w: &Weights, prefix: &str) -> GenResult<Self> {
        let proj = w.linear(&format!("{prefix}.proj"), true)?;
        let norm = LayerNorm::new(
            w.require(&format!("{prefix}.norm.weight"))?,
            w.require(&format!("{prefix}.norm.bias"))?,
            PROJ_LN_EPS,
        );
        Ok(Self {
            proj,
            norm,
            num_tokens: NUM_TOKENS,
            cross_attn_dim: CROSS_ATTN_DIM,
        })
    }

    /// `[B, clip_embed_dim]` pooled CLIP image embeds → `[B, num_tokens, cross_attn_dim]` tokens.
    fn forward(&self, image_embeds: &Tensor) -> Result<Tensor> {
        let b = image_embeds.dim(0)?;
        let x = __model_proof_output!(self.proj.forward(image_embeds))?; // [B, num_tokens·cross_attn_dim]
        let x = x.reshape((b, self.num_tokens, self.cross_attn_dim))?;
        __model_proof_output!(self.norm.forward(&x))
    }
}

/// The XLabs FLUX IP-Adapter weights: the `FluxImageProjModel` + the 19 per-double-block decoupled
/// K/V projectors (`Linear(cross_attn_dim → hidden_size)` each). Loaded from the
/// `XLabs-AI/flux-ip-adapter` `ip_adapter.safetensors`.
pub struct FluxIpAdapter {
    proj_model: FluxImageProjModel,
    /// `(k_proj, v_proj)` per double block, in block order — `double_blocks.{i}.processor.\
    /// ip_adapter_double_stream_{k,v}_proj`. Each `Linear(4096 → 3072)` (+ bias).
    blocks: Vec<(Linear, Linear)>,
}

impl FluxIpAdapter {
    /// Load from the XLabs `ip_adapter.safetensors` (`Weights` key→Tensor map). Validates that the
    /// checkpoint carries exactly the 19 double-block adapters FLUX has (rejecting a longer one loudly,
    /// rather than silently ignoring extra pairs).
    pub fn from_weights(w: &Weights) -> GenResult<Self> {
        let proj_model = FluxImageProjModel::from_weights(w, "ip_adapter_proj_model")?;
        let mut blocks = Vec::with_capacity(NUM_DOUBLE_BLOCKS);
        for i in 0..NUM_DOUBLE_BLOCKS {
            let p = format!("double_blocks.{i}.processor.ip_adapter_double_stream");
            let k = w.linear(&format!("{p}_k_proj"), true)?;
            let v = w.linear(&format!("{p}_v_proj"), true)?;
            blocks.push((k, v));
        }
        let extra = format!(
            "double_blocks.{NUM_DOUBLE_BLOCKS}.processor.ip_adapter_double_stream_k_proj.weight"
        );
        if w.contains(&extra) {
            return Err(CandleError::Msg(format!(
                "flux ip-adapter: checkpoint carries more than {NUM_DOUBLE_BLOCKS} double-block \
                 adapters"
            )));
        }
        Ok(Self { proj_model, blocks })
    }

    /// Project the pooled CLIP image embedding `[B, 768]` into the `[B, 4, 4096]` image-prompt tokens.
    pub fn tokens(&self, image_embeds: &Tensor) -> Result<Tensor> {
        self.proj_model.forward(image_embeds)
    }

    /// The number of adapted double blocks (= 19 for a valid XLabs checkpoint).
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[cfg(test)]
    pub(crate) fn synthetic_for_hidden(
        num_blocks: usize,
        cross_attn_dim: usize,
        hidden: usize,
        device: &candle_core::Device,
    ) -> Result<Self> {
        // The projection model is intentionally tiny because packed-DiT tests bind already-projected
        // tokens directly; only the per-block K/V linears participate in that test.
        let proj_model = FluxImageProjModel {
            proj: Linear::new(Tensor::ones((1, 1), candle_core::DType::F32, device)?, None),
            norm: LayerNorm::new(
                Tensor::ones(1, candle_core::DType::F32, device)?,
                Tensor::zeros(1, candle_core::DType::F32, device)?,
                PROJ_LN_EPS,
            ),
            num_tokens: 1,
            cross_attn_dim: 1,
        };
        let make_linear = |phase: f32| -> Result<Linear> {
            let weight = (0..hidden * cross_attn_dim)
                .map(|index| ((index as f32 * 0.013 + phase).sin()) * 0.01)
                .collect::<Vec<_>>();
            let bias = (0..hidden)
                .map(|index| ((index as f32 * 0.17 + phase).cos()) * 0.02)
                .collect::<Vec<_>>();
            Ok(Linear::new(
                Tensor::from_vec(weight, (hidden, cross_attn_dim), device)?,
                Some(Tensor::from_vec(bias, hidden, device)?),
            ))
        };
        let blocks = (0..num_blocks)
            .map(|index| {
                Ok((
                    make_linear(index as f32 + 0.25)?,
                    make_linear(index as f32 + 0.75)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { proj_model, blocks })
    }
}

/// Shared conditioning module specification for the XLabs FLUX IP-Adapter (`COMP-5` / `SW-7008`).
/// Keeps `proof_qualified: false` (fail-closed `DEC-13`) until the Candle IP-Adapter denoise path
/// executes two-phase `low_res_start`.
pub fn flux_ip_adapter_module_spec() -> ConditioningModuleSpec {
    ConditioningModuleSpec::ip_adapter("xlabs_ip_adapter")
}

/// A bound IP injector for one render: the adapter + the precomputed image tokens `[B, 4, 4096]` + the
/// `ip_adapter_scale`. The forked DiT calls [`double_block_residual`](Self::double_block_residual) per
/// double block. The tokens are computed once (they do not change across the denoise), so the per-block
/// cost is just the K/V projection + a tiny (4-key) cross-attention.
pub struct FluxIpInjector<'a> {
    adapter: &'a FluxIpAdapter,
    /// `[B, num_tokens, cross_attn_dim]` image-prompt tokens (precomputed once).
    tokens: Tensor,
    /// The `ip_adapter_scale` weight applied to the decoupled-cross-attention residual. `0.0` ⇒ every
    /// block residual is `None` (the no-IP ablation arm).
    scale: f64,
    /// Per-block cache of the head-shaped image-token K/V (`[B, heads, num_tokens, head_dim]` each),
    /// computed lazily on the first `double_block_residual` call for a block and reused across every
    /// denoise step (sc-9038 / F-054). The image `tokens` and each block's `to_k_ip`/`to_v_ip`
    /// projections are step-invariant, and the head geometry (`heads`/`head_dim`) is fixed per render,
    /// so the cached K/V is bit-identical to recomputing it every step. Keyed by block index (each block
    /// has its OWN K/V projection weights). `RefCell` gives interior mutability behind the `&self`
    /// forward; the injector is used single-threaded within one render's denoise loop.
    block_kv: RefCell<Vec<Option<(Tensor, Tensor)>>>,
}

impl<'a> FluxIpInjector<'a> {
    /// Bind `adapter` to the precomputed image `tokens` (`[B, num_tokens, cross_attn_dim]`) at `scale`.
    pub fn new(adapter: &'a FluxIpAdapter, tokens: Tensor, scale: f64) -> Self {
        candle_gen::execution::f64_policy("flux/ip_adapter_scale", scale);
        candle_gen::execution::policy("flux/ip_adapter_blocks", adapter.blocks.len().into());
        let block_kv = RefCell::new(vec![None; adapter.blocks.len()]);
        Self {
            adapter,
            tokens,
            scale,
            block_kv,
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_block_count(&self) -> usize {
        self.block_kv
            .borrow()
            .iter()
            .filter(|slot| slot.is_some())
            .count()
    }

    /// The decoupled-cross-attention residual for double block `block_idx`, given that block's
    /// **post-QkNorm, pre-RoPE** image query `img_q` `[B, heads, img_seq, head_dim]`. Returns the
    /// residual `[B, img_seq, heads·head_dim]` scaled by `ip_adapter_scale`, or `None` when the scale is
    /// 0 or the block has no adapter. The image tokens carry no RoPE (position-less keys), so the query
    /// attends them un-rotated (diffusers' `FluxIPAdapterAttnProcessor`).
    pub fn double_block_residual(
        &self,
        block_idx: usize,
        img_q: &Tensor,
    ) -> Result<Option<Tensor>> {
        if self.scale == 0.0 || block_idx >= self.adapter.blocks.len() {
            return Ok(None);
        }
        let (_b, heads, _img_seq, head_dim) = img_q.dims4()?;
        // The image tokens' K/V for this block are step-invariant (sc-9038 / F-054): the tokens and the
        // block's projection weights never change across the denoise, and the head geometry is fixed per
        // render. Project + head-shape ONCE per block, then reuse the cached `[B, heads, num_tokens,
        // head_dim]` K/V on every subsequent step — bit-identical to recomputing it each step.
        let (k, v) = self.block_kv(block_idx, heads, head_dim)?;
        // Decoupled cross-attention (no RoPE, no mask): scale = 1/√head_dim, matching the FLUX heads.
        let scale = 1.0 / (head_dim as f64).sqrt();
        let o = attend_decoupled_bhsd(
            img_q,
            &k,
            &v,
            scale,
            self.scale,
            candle_gen::ATTN_SCORES_BUDGET,
        )?;
        Ok(Some(o))
    }

    /// Build a shared [`DecoupledExtraKvInjector`] over up to `num_double_blocks` adapted double
    /// blocks, reusing this injector's per-block K/V cache across denoise steps (`SW-7008` /
    /// `COMP-5`). Returns an inert injector when `scale == 0.0` or no adapted blocks apply.
    pub fn to_extra_kv_injector(
        &self,
        heads: usize,
        head_dim: usize,
        num_double_blocks: usize,
    ) -> Result<DecoupledExtraKvInjector> {
        let count = num_double_blocks.min(self.adapter.blocks.len());
        if self.scale == 0.0 || count == 0 {
            return Ok(DecoupledExtraKvInjector::new(
                Vec::new(),
                ExtraKvSchedule::AllBlocks { count: 0 },
                0.0,
            ));
        }
        let mut kv_slots = Vec::with_capacity(count);
        for block_idx in 0..count {
            kv_slots.push(self.block_kv(block_idx, heads, head_dim)?);
        }
        Ok(DecoupledExtraKvInjector::new(
            kv_slots,
            ExtraKvSchedule::AllBlocks { count },
            self.scale as f32,
        ))
    }

    /// Wrap this injector's pre-computed image-prompt tokens as a geometry-free entry inside a
    /// shared [`BackendRefBundle`] (`COMP-5`), carrying forward untouched across phase boundaries.
    pub fn as_ref_bundle(&self) -> BackendRefBundle<(), Tensor> {
        let mut bundle = BackendRefBundle::new();
        bundle
            .inner_mut()
            .push_geometry_free(GeometryFreeEntry::new(
                "xlabs_ip_adapter",
                ConditioningModuleKind::IpAdapter,
                self.tokens.clone(),
            ));
        bundle
    }

    /// The head-shaped image-token K/V for `block_idx` — `[B, heads, num_tokens, head_dim]` each —
    /// projected via that block's `to_k_ip`/`to_v_ip` and cached on first use, then returned (cheaply
    /// cloned; candle tensors are refcounted `Arc` handles) on every subsequent step (sc-9038 / F-054).
    /// The `heads`/`head_dim` geometry is fixed per render, so the cache is populated once per block and
    /// the returned K/V is bit-identical to recomputing the projection each step.
    fn block_kv(
        &self,
        block_idx: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<(Tensor, Tensor)> {
        if let Some(kv) = &self.block_kv.borrow()[block_idx] {
            return Ok((kv.0.clone(), kv.1.clone()));
        }
        let (k_proj, v_proj) = &self.adapter.blocks[block_idx];
        let (b, num_tokens, _) = self.tokens.dims3()?;
        // K/V projection of the image tokens → per-head `[B, heads, num_tokens, head_dim]`.
        let to_heads = |t: Tensor| -> Result<Tensor> {
            t.reshape((b, num_tokens, heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let k = to_heads(__model_proof_output!(k_proj.forward(&self.tokens))?)?;
        let v = to_heads(__model_proof_output!(v_proj.forward(&self.tokens))?)?;
        self.block_kv.borrow_mut()[block_idx] = Some((k.clone(), v.clone()));
        Ok((k, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn randn(shape: &[usize], dev: &Device) -> Tensor {
        Tensor::randn(0f32, 1f32, shape, dev).unwrap()
    }

    /// `FluxImageProjModel::forward` projects `[B, embed]` → `[B, num_tokens, cross_attn_dim]` and
    /// LayerNorms each token (tiny dims; the real 768→4·4096 shape is the GPU validation).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn image_proj_model_shapes() {
        let dev = Device::Cpu;
        let (embed, num_tokens, cross) = (6usize, 2usize, 5usize);
        let proj = Linear::new(
            randn(&[num_tokens * cross, embed], &dev),
            Some(randn(&[num_tokens * cross], &dev)),
        );
        let norm = LayerNorm::new(randn(&[cross], &dev), randn(&[cross], &dev), PROJ_LN_EPS);
        let m = FluxImageProjModel {
            proj,
            norm,
            num_tokens,
            cross_attn_dim: cross,
        };
        let tokens = m.forward(&randn(&[3, embed], &dev)).unwrap();
        assert_eq!(tokens.dims(), &[3, num_tokens, cross]);
        assert!(tokens
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED ip_adapter::tests::image_proj_model_shapes");
    }

    /// `double_block_residual` produces `[B, img_seq, heads·head_dim]` from a per-head image query and
    /// the image tokens; `scale = 0` short-circuits to `None` (the no-IP ablation), as does an
    /// out-of-range block index. Tiny, shape-derived dims (no real 4096/3072 allocation).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn double_block_residual_shapes_and_gates() {
        let dev = Device::Cpu;
        let (b, num_tokens, cross) = (1usize, 4usize, 8usize);
        let (heads, head_dim, img_seq) = (2usize, 3usize, 5usize);
        let hidden = heads * head_dim; // 6
                                       // One-block adapter: k/v project cross → hidden.
        let mk = || Linear::new(randn(&[hidden, cross], &dev), Some(randn(&[hidden], &dev)));
        let proj = Linear::new(
            randn(&[num_tokens * cross, cross], &dev),
            Some(randn(&[num_tokens * cross], &dev)),
        );
        let proj_model = FluxImageProjModel {
            proj,
            norm: LayerNorm::new(randn(&[cross], &dev), randn(&[cross], &dev), PROJ_LN_EPS),
            num_tokens,
            cross_attn_dim: cross,
        };
        let adapter = FluxIpAdapter {
            proj_model,
            blocks: vec![(mk(), mk())],
        };
        let tokens = randn(&[b, num_tokens, cross], &dev);
        let img_q = randn(&[b, heads, img_seq, head_dim], &dev);

        // scale > 0, valid block → a finite residual of the right shape.
        let inj = FluxIpInjector::new(&adapter, tokens.clone(), 0.7);
        let r = inj
            .double_block_residual(0, &img_q)
            .unwrap()
            .expect("residual");
        assert_eq!(r.dims(), &[b, img_seq, hidden]);
        assert!(r
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()));

        // Out-of-range block index → None.
        assert!(inj.double_block_residual(1, &img_q).unwrap().is_none());

        // scale == 0 → None for every block (the no-IP arm).
        let off = FluxIpInjector::new(&adapter, tokens, 0.0);
        assert!(off.double_block_residual(0, &img_q).unwrap().is_none());
        assert_eq!(adapter.num_blocks(), 1);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED ip_adapter::tests::double_block_residual_shapes_and_gates");
    }

    /// sc-9038 / F-054: the per-block K/V cache must be populated once and reused, producing a
    /// residual **bit-identical** to a freshly recomputed one across every "step". We simulate a
    /// multi-step, multi-block render: the same injector is called repeatedly (as the denoise loop
    /// does), and every residual must match the value from a fresh injector that has never cached
    /// anything for that (block, img_q) — proving the reuse is lossless, not merely close.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cached_kv_is_bit_identical_across_steps() {
        let dev = Device::Cpu;
        let (b, num_tokens, cross) = (1usize, 4usize, 8usize);
        let (heads, head_dim, img_seq) = (2usize, 3usize, 5usize);
        let hidden = heads * head_dim;
        let mk = || Linear::new(randn(&[hidden, cross], &dev), Some(randn(&[hidden], &dev)));
        let proj = Linear::new(
            randn(&[num_tokens * cross, cross], &dev),
            Some(randn(&[num_tokens * cross], &dev)),
        );
        let proj_model = FluxImageProjModel {
            proj,
            norm: LayerNorm::new(randn(&[cross], &dev), randn(&[cross], &dev), PROJ_LN_EPS),
            num_tokens,
            cross_attn_dim: cross,
        };
        // Two blocks so we exercise per-block keying (each has its OWN k/v weights).
        let adapter = FluxIpAdapter {
            proj_model,
            blocks: vec![(mk(), mk()), (mk(), mk())],
        };
        let tokens = randn(&[b, num_tokens, cross], &dev);

        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();

        // The long-lived injector shared across steps (its cache fills in on the first touch of a block).
        let cached = FluxIpInjector::new(&adapter, tokens.clone(), 0.7);

        // Distinct per-step queries (the query DOES change across steps; the image K/V does not).
        for _step in 0..3 {
            for block in 0..adapter.num_blocks() {
                let img_q = randn(&[b, heads, img_seq, head_dim], &dev);
                // Reference: a brand-new injector with an empty cache computes the residual from scratch.
                let fresh = FluxIpInjector::new(&adapter, tokens.clone(), 0.7);
                let want = fresh
                    .double_block_residual(block, &img_q)
                    .unwrap()
                    .expect("residual");
                let got = cached
                    .double_block_residual(block, &img_q)
                    .unwrap()
                    .expect("residual");
                assert_eq!(
                    flat(&got),
                    flat(&want),
                    "cached K/V residual must be bit-identical to a fresh recompute (block {block})"
                );
            }
        }

        // After the render, every block's K/V is cached exactly once (populated, not re-created).
        let cache = cached.block_kv.borrow();
        assert_eq!(cache.len(), adapter.num_blocks());
        assert!(
            cache.iter().all(|slot| slot.is_some()),
            "every touched block must have a populated K/V cache slot"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED ip_adapter::tests::cached_kv_is_bit_identical_across_steps");
    }
}
