//! The YuE2-3B Mixture-of-Transformers backbone, native on Candle (sc-22991).
//!
//! Ported from the pinned upstream `src/yue2/modeling_yue2.py` (Apache-2.0, commit
//! [`YUE2_SOURCE_COMMIT`](crate::inventory::YUE2_SOURCE_COMMIT)). Every decoder layer of the
//! released checkpoint carries **two** complete transformer paths over one residual stream:
//!
//! * the **AR** path — `input_layernorm`, `self_attn` (Q/K/V/O with per-head `q_norm`/`k_norm`),
//!   `post_attention_layernorm`, `mlp` (SwiGLU) — which the autoregressive score (ABC) and
//!   semantic-token stages run alone, over a causal KV cache; and
//! * the **NAR** path — the `nar_`-prefixed twins of the same four modules — which the acoustic
//!   flow-matching stage runs for its latent positions while attending the AR path's cached
//!   keys/values of the song prefix.
//!
//! Upstream's generation forward (`DecoderLayer.forward` with `ar_mask=None`) is the AR path only,
//! which is what [`Yue2Lm::prefill`] / [`Yue2Lm::decode`] run. [`MotPaths::ArAndNar`] also loads
//! the NAR twins (same [`Attention`] / [`Mlp`] types) for the acoustic stage to drive; with
//! [`MotPaths::Ar`] they are never read from the checkpoint.
//!
//! # Numerics
//!
//! The model runs in the dtype it was loaded in. The checkpoint is BF16; the upstream release runs
//! BF16 on an accelerator. Candle's CPU backend has no BF16 matmul, so a CPU load upcasts the BF16
//! weights to F32 (exactly representable) and computes in F32 — the same thing the F32 torch
//! reference does. Two leaves are written here rather than reused because their rounding sequence
//! is part of the released arithmetic in BF16:
//!
//! * [`rms_norm`] is upstream's `x * rsqrt(mean(x.float()²) + eps).to(x.dtype) * weight`: the
//!   reciprocal is rounded to the model dtype and then multiplied in the model dtype (two roundings),
//!   where `candle_llm::primitives::rms_norm` scales in F32 and rounds once.
//! * RoPE uses upstream's F32 angle table cast to the model dtype, which is exactly what
//!   `candle_llm::primitives::Rope::cos_sin` + `apply_rope` (reused) compute.
//!
//! Attention (`candle_llm::primitives::sdpa_gqa`, grouped-query, un-expanded K/V, bottom-right
//! causal) and the preallocated KV cache (`candle_llm::primitives::StaticKvCache`, fails before
//! writing past its capacity — upstream's `StaticKVCache`) are reused unchanged.
//!
//! # Positions and context
//!
//! RoPE positions are the physical cache slots `0, 1, 2, …` of the one sequence a cache holds —
//! upstream's `position_ids = cache_position` for an unpadded single request. There is no
//! windowing, shortening or re-prefill: a sequence either fits the cache it was given (at most
//! [`CONTEXT`](crate::protocol::CONTEXT) positions) or the step fails before writing (see
//! [`crate::generate`] for the request-level budget check).

use std::collections::BTreeMap;
use std::sync::Arc;

use candle_audio::candle_core::{DType, Device, Tensor, D};
use candle_audio::gen_core;
use candle_llm::primitives::{
    apply_rope, embed, sdpa_gqa, swiglu, AttnMask, KvCache, Rope, StaticKvCache,
};
#[cfg(test)]
use candle_nn::VarBuilder;
use serde_json::Value;

use crate::inventory::ComponentId;
use crate::precision::{Residency, Storage, Tier};
use crate::snapshot::{self, SnapshotDirs};
use crate::weights::{Loader, Proj};

/// Query positions per prefill forward. Bounds a long prefix's per-forward work so cancellation is
/// observed between chunks (see [`crate::generate`]); attention itself is additionally tiled by
/// `sdpa_gqa`. Chunking changes neither the visible key set nor any position (bottom-right causal
/// over the cache), so a chunked prefill computes the same function as one forward.
pub const PREFILL_CHUNK: usize = 512;

pub(crate) fn backend<E: std::error::Error + Send + Sync + 'static>(
    what: &'static str,
) -> impl Fn(E) -> gen_core::Error {
    move |e| gen_core::Error::Msg(format!("candle-audio-yue2 {what}: {e}"))
}

#[cfg(test)]
thread_local! {
    static AR_PROJ_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[inline]
fn note_ar_proj_call() {
    AR_PROJ_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(not(test))]
#[inline]
fn note_ar_proj_call() {}

/// Number of linear projection forward calls executed on the current thread (test-only counter
/// used to prove batched CFG decode reads each AR weight matrix once per step instead of twice).
#[cfg(test)]
pub(crate) fn ar_proj_call_count() -> usize {
    AR_PROJ_CALLS.with(std::cell::Cell::get)
}

/// Build `[2, 1, head_dim]` RoPE `(cos, sin)` tables for one batched CFG decode step where row `0`
/// sits at `pos_offset` and row `1` sits at `neg_offset`.
fn cfg_rope_tables_from(
    rope: &Rope,
    pos_offset: usize,
    neg_offset: usize,
    head_dim: usize,
    dtype: DType,
    device: &Device,
) -> gen_core::Result<(Tensor, Tensor)> {
    let (cos, sin) = rope
        .cos_sin_at(&[pos_offset as i32, neg_offset as i32], dtype, device)
        .map_err(backend("rope"))?;
    let shape = (2, 1, head_dim);
    let err = backend("rope");
    Ok((
        cos.reshape(shape).map_err(&err)?,
        sin.reshape(shape).map_err(&err)?,
    ))
}

/// The YuE2 model configuration — upstream `YuE2Config`'s inference fields.
#[derive(Clone, Debug, PartialEq)]
pub struct Yue2Config {
    /// Residual width (2048).
    pub hidden_size: usize,
    /// Decoder layers (28).
    pub num_hidden_layers: usize,
    /// Query heads (16).
    pub num_attention_heads: usize,
    /// Key/value heads (8, grouped-query).
    pub num_key_value_heads: usize,
    /// Per-head width (128).
    pub head_dim: usize,
    /// SwiGLU inner width (6144).
    pub intermediate_size: usize,
    /// Vocabulary (184 704: text, ABC, protocol specials, 32 768 codec ids, latent markers).
    pub vocab_size: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f64,
    /// RoPE base.
    pub rope_theta: f64,
    /// Positions the model was trained for (24 576).
    pub max_position_embeddings: usize,
}

impl Yue2Config {
    /// Parse a YuE2 `config.json`. Every inference field is required; a checkpoint that is not the
    /// released YuE2 architecture (tied embeddings, a non-`vae` latent type, a head layout that
    /// does not group) is [`gen_core::Error::Unsupported`].
    pub fn from_json(text: &str) -> gen_core::Result<Self> {
        let v: Value = serde_json::from_str(text)
            .map_err(|e| gen_core::Error::Msg(format!("YuE2 config.json: {e}")))?;
        let uint = |key: &str| -> gen_core::Result<usize> {
            v.get(key)
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .ok_or_else(|| gen_core::Error::Msg(format!("YuE2 config.json: missing `{key}`")))
        };
        let float = |key: &str| -> gen_core::Result<f64> {
            v.get(key)
                .and_then(Value::as_f64)
                .ok_or_else(|| gen_core::Error::Msg(format!("YuE2 config.json: missing `{key}`")))
        };
        if v.get("model_type").and_then(Value::as_str) != Some("yue2") {
            return Err(gen_core::Error::Unsupported(
                "config.json is not a YuE2 (`model_type: yue2`) checkpoint".into(),
            ));
        }
        if v.get("tie_word_embeddings").and_then(Value::as_bool) != Some(false) {
            return Err(gen_core::Error::Unsupported(
                "YuE2 inference requires an untied `lm_head` (`tie_word_embeddings: false`)".into(),
            ));
        }
        if v.get("latent_type").and_then(Value::as_str) != Some("vae") {
            return Err(gen_core::Error::Unsupported(
                "YuE2 inference supports only `latent_type: vae`".into(),
            ));
        }
        let config = Self {
            hidden_size: uint("hidden_size")?,
            num_hidden_layers: uint("num_hidden_layers")?,
            num_attention_heads: uint("num_attention_heads")?,
            num_key_value_heads: uint("num_key_value_heads")?,
            head_dim: uint("head_dim")?,
            intermediate_size: uint("intermediate_size")?,
            vocab_size: uint("vocab_size")?,
            rms_norm_eps: float("rms_norm_eps")?,
            rope_theta: float("rope_theta")?,
            max_position_embeddings: uint("max_position_embeddings")?,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> gen_core::Result<()> {
        let dims = [
            self.hidden_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.intermediate_size,
            self.vocab_size,
            self.max_position_embeddings,
        ];
        if dims.contains(&0) || !self.head_dim.is_multiple_of(2) {
            return Err(gen_core::Error::Unsupported(format!(
                "YuE2 config has an empty dimension or an odd head width: {self:?}"
            )));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "YuE2 config: {} query heads do not group over {} key/value heads",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.vocab_size <= crate::sampling::VOCAB_MAX_PROTOCOL_ID as usize {
            return Err(gen_core::Error::Unsupported(format!(
                "YuE2 config: vocabulary of {} does not reach the protocol's token ids",
                self.vocab_size
            )));
        }
        Ok(())
    }
}

/// Refuse a compute dtype/device pair YuE2 cannot run **before** any verification or weight I/O:
/// the model computes in F32 or BF16 only, and Candle's CPU backend has no BF16 matmul (a CPU
/// load computes in F32 — the BF16 checkpoint upcasts exactly).
fn check_compute(dtype: DType, device: &Device) -> gen_core::Result<()> {
    match dtype {
        DType::F32 => Ok(()),
        DType::BF16 if !device.is_cpu() => Ok(()),
        DType::BF16 => Err(gen_core::Error::Unsupported(
            "YuE2 on the CPU computes in F32: Candle's CPU backend has no BF16 matmul".into(),
        )),
        other => Err(gen_core::Error::Unsupported(format!(
            "YuE2 computes in F32 or BF16 (the released precision), not {other:?}"
        ))),
    }
}

/// The verified YuE2-3B snapshot, opened for loading (see [`open_verified`]).
pub(crate) struct VerifiedLmFiles {
    /// The verified `config.json`, read.
    pub(crate) config_json: String,
    /// A loader over exactly the verified weights file, converting dense tensors to the compute
    /// dtype and reading the tier's GGML block tensors as stored.
    pub(crate) loader: Loader,
    /// SHA-256 of that weights file (checked against its pin or its tier manifest).
    pub(crate) weights_sha256: String,
    /// The tier the weights file holds.
    pub(crate) tier: Tier,
}

/// Refuse an unsupported dtype/device pair, then resolve and verify the YuE2-3B snapshot
/// **immediately before loading** (the crate's load-boundary rule) and open exactly the verified
/// `config.json` and weights file. Every loader of the MoT goes through here.
///
/// The `m-a-p/YuE2-3B` directory is either the pinned original (the `bf16` tier, verified against
/// its pins) or a derived tier snapshot ([`crate::tier`], verified with
/// [`crate::tier::verify_tier`]). `expect`, when set, is the tier the caller asserts; any other
/// staged tier is refused rather than loaded.
pub(crate) fn open_verified(
    dirs: &SnapshotDirs,
    dtype: DType,
    device: &Device,
    expect: Option<Tier>,
) -> gen_core::Result<VerifiedLmFiles> {
    check_compute(dtype, device)?;
    let dir = dirs.snapshot_dir(&ComponentId::Lm.component().repo)?;
    if crate::tier::is_tier_snapshot(&dir) {
        let verified = crate::tier::verify_tier(&dir)?;
        check_tier(expect, verified.tier(), &dir)?;
        return open_tier(&verified, dtype, device);
    }
    check_tier(expect, Tier::Bf16, &dir)?;
    let verified = snapshot::resolve_component(ComponentId::Lm, dirs)?;
    let config_path = verified.path("config.json").ok_or_else(|| {
        gen_core::Error::Msg("verified YuE2-3B snapshot has no config.json".into())
    })?;
    let weights = verified.weights_path().ok_or_else(|| {
        gen_core::Error::Msg("verified YuE2-3B snapshot has no weights file".into())
    })?;
    let config_json = candle_audio::gen_core::__model_input_reader!(
        std::fs::read_to_string(config_path),
        "crates/audio/candle-audio-yue2/src/model.rs::open_verified::std::fs::read_to_string@11282",
        ArtifactInput,
        config_path,
        |__model_input_path| std::fs::read_to_string(__model_input_path)
    )?;
    // The snapshot's verified weights file; routed through the shared WeightPlan 10-stage
    // lifecycle driver (`SW-7018`). The mapping lives only for the duration of the caller's load
    // (every tensor is copied out in `dtype`).
    let (vb, _receipt) = crate::weight_plan::execute_yue2_safetensors_lifecycle(
        "mot_backbone",
        weights.to_path_buf(),
        None,
        || {
            candle_audio::weights::mmap_var_builder(&[weights], dtype, device)
                .map_err(candle_audio::AudioError::from)
        },
    )
    .map_err(|e| gen_core::Error::Msg(format!("open weights: {e}")))?;
    Ok(VerifiedLmFiles {
        config_json,
        loader: Loader::new(vb, None),
        weights_sha256: verified.manifest().native.sha256.clone(),
        tier: Tier::Bf16,
    })
}

/// An asserted tier must be the staged one: a request for `q8` over the BF16 original (or any
/// other mismatch) is refused, never served at another precision.
pub(crate) fn check_tier(
    expect: Option<Tier>,
    staged: Tier,
    dir: &std::path::Path,
) -> gen_core::Result<()> {
    match expect {
        Some(want) if want != staged => Err(gen_core::Error::Unsupported(format!(
            "yue2: the {want} tier was requested but {} holds the {staged} tier{}",
            dir.display(),
            if staged == Tier::Bf16 {
                " (the released checkpoint); derive the tier snapshot locally first \
                 (candle_audio_yue2::tier::convert, or the audio-lane snapshot preparer)"
            } else {
                ""
            }
        ))),
        _ => Ok(()),
    }
}

/// Open a verified tier snapshot for loading.
pub(crate) fn open_tier(
    verified: &crate::tier::VerifiedTier,
    dtype: DType,
    device: &Device,
) -> gen_core::Result<VerifiedLmFiles> {
    check_compute(dtype, device)?;
    let config_json = candle_audio::gen_core::__model_input_reader!(
        std::fs::read_to_string(verified.config_path()),
        "crates/audio/candle-audio-yue2/src/model.rs::open_tier::std::fs::read_to_string@12893",
        ArtifactInput,
        verified.config_path(),
        |__model_input_path| std::fs::read_to_string(__model_input_path)
    )?;
    // The verified tier weights file; every tensor is copied out through the shared WeightPlan
    // 10-stage lifecycle driver (`SW-7018`).
    let selected_tier = match verified.tier() {
        Tier::Bf16 => None,
        Tier::Q8 => Some(candle_audio::gen_core::Quant::Q8),
        Tier::Q4 => Some(candle_audio::gen_core::Quant::Q4),
    };
    let (vb, _receipt) = crate::weight_plan::execute_yue2_safetensors_lifecycle(
        "mot_backbone",
        verified.weights_path().to_path_buf(),
        selected_tier,
        || {
            candle_audio::weights::mmap_var_builder(&[verified.weights_path()], dtype, device)
                .map_err(candle_audio::AudioError::from)
        },
    )
    .map_err(candle_audio::gen_core::Error::from)?;
    let storage: BTreeMap<String, Storage> = verified.storage_map();
    Ok(VerifiedLmFiles {
        config_json,
        loader: Loader::new(vb, Some(Arc::new(storage))),
        weights_sha256: verified.weights_sha256().to_string(),
        tier: verified.tier(),
    })
}

/// Which Mixture-of-Transformers paths to load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotPaths {
    /// The AR path only — everything the ABC and semantic stages run.
    Ar,
    /// Both paths — the acoustic (NAR) stage also needs the `nar_` twins.
    ArAndNar,
}

/// Upstream `RMSNorm.forward`: `x * rsqrt(mean(x.float()²) + eps).to(x.dtype) * weight`.
///
/// In F32 this is the textbook RMSNorm; in BF16 the reciprocal is rounded to BF16 before it scales
/// `x`, and the product is rounded again before the weight — the released arithmetic.
pub fn rms_norm(
    x: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> candle_audio::candle_core::Result<Tensor> {
    let dtype = x.dtype();
    let mean = x.to_dtype(DType::F32)?.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (mean + eps)?.sqrt()?.recip()?.to_dtype(dtype)?;
    x.broadcast_mul(&inv)?.broadcast_mul(weight)
}

/// One attention block (`self_attn` or `nar_self_attn`): bias-free Q/K/V/O projections and the
/// per-head `q_norm` / `k_norm` applied before RoPE.
#[derive(Debug)]
pub struct Attention {
    q_proj: Proj,
    k_proj: Proj,
    v_proj: Proj,
    o_proj: Proj,
    q_norm: Tensor,
    k_norm: Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f64,
}

impl Attention {
    fn load(w: &Loader, prefix: &str, cfg: &Yue2Config) -> candle_audio::candle_core::Result<Self> {
        let (h, hd, nq, nkv) = (
            cfg.hidden_size,
            cfg.head_dim,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
        );
        let name = |leaf: &str| format!("{prefix}.{leaf}");
        Ok(Self {
            q_proj: w.matrix(&name("q_proj.weight"), (nq * hd, h))?,
            k_proj: w.matrix(&name("k_proj.weight"), (nkv * hd, h))?,
            v_proj: w.matrix(&name("v_proj.weight"), (nkv * hd, h))?,
            o_proj: w.matrix(&name("o_proj.weight"), (h, nq * hd))?,
            q_norm: w.tensor(&name("q_norm.weight"), hd)?,
            k_norm: w.tensor(&name("k_norm.weight"), hd)?,
            num_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            eps: cfg.rms_norm_eps,
        })
    }

    /// Upstream `Attention.project_qkv`: project, per-head normalize and rotate. `x` is
    /// `[batch, seq, hidden]` (already layer-normed); `cos`/`sin` are
    /// `[1 | batch, seq, head_dim]`. Returns Q `[batch, heads, seq, head_dim]` and K/V
    /// `[batch, kv_heads, seq, head_dim]`, contiguous and head-major (the KV cache's layout; K is
    /// RoPE'd, V raw).
    pub fn project_qkv(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> gen_core::Result<(Tensor, Tensor, Tensor)> {
        let err = backend("attention");
        let (b, t, _) = x.dims3().map_err(&err)?;
        note_ar_proj_call();
        let q = self.q_proj.forward(x, None).map_err(backend("q_proj"))?;
        note_ar_proj_call();
        let k = self.k_proj.forward(x, None).map_err(backend("k_proj"))?;
        note_ar_proj_call();
        let v = self.v_proj.forward(x, None).map_err(backend("v_proj"))?;
        let q = q
            .reshape((b, t, self.num_heads, self.head_dim))
            .map_err(&err)?;
        let k = k
            .reshape((b, t, self.num_kv_heads, self.head_dim))
            .map_err(&err)?;
        let v = v
            .reshape((b, t, self.num_kv_heads, self.head_dim))
            .map_err(&err)?;
        let q = rms_norm(&q, &self.q_norm, self.eps).map_err(&err)?;
        let k = rms_norm(&k, &self.k_norm, self.eps).map_err(&err)?;
        let q = apply_rope(&q, cos, sin, false).map_err(backend("rope"))?;
        let k = apply_rope(&k, cos, sin, false).map_err(backend("rope"))?;
        let head_major = |x: Tensor| x.transpose(1, 2).and_then(|x| x.contiguous());
        Ok((
            head_major(q).map_err(&err)?,
            head_major(k).map_err(&err)?,
            head_major(v).map_err(&err)?,
        ))
    }

    /// The output projection of an attention result `[batch, heads, seq, head_dim]`.
    pub fn project_out(&self, attn: &Tensor) -> gen_core::Result<Tensor> {
        let err = backend("attention");
        let (b, _, t, _) = attn.dims4().map_err(&err)?;
        let merged = attn
            .transpose(1, 2)
            .and_then(|x| x.reshape((b, t, self.num_heads * self.head_dim)))
            .map_err(&err)?;
        note_ar_proj_call();
        self.o_proj
            .forward(&merged, None)
            .map_err(backend("o_proj"))
    }

    pub(crate) fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    fn to_device(&self, device: &Device) -> candle_audio::candle_core::Result<Self> {
        Ok(Self {
            q_proj: self.q_proj.to_device(device)?,
            k_proj: self.k_proj.to_device(device)?,
            v_proj: self.v_proj.to_device(device)?,
            o_proj: self.o_proj.to_device(device)?,
            q_norm: self.q_norm.to_device(device)?,
            k_norm: self.k_norm.to_device(device)?,
            ..*self
        })
    }

    /// The four projections, in `q, k, v, o` order.
    pub(crate) fn projections(&self) -> [&Proj; 4] {
        [&self.q_proj, &self.k_proj, &self.v_proj, &self.o_proj]
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn projections_mut(&mut self) -> [&mut Proj; 4] {
        [
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.o_proj,
        ]
    }

    fn norms(&self) -> [&Tensor; 2] {
        [&self.q_norm, &self.k_norm]
    }
}

/// One SwiGLU MLP (`mlp` or `nar_mlp`): `down(silu(gate(x)) * up(x))`.
#[derive(Debug)]
pub struct Mlp {
    gate_proj: Proj,
    up_proj: Proj,
    down_proj: Proj,
}

impl Mlp {
    fn load(w: &Loader, prefix: &str, cfg: &Yue2Config) -> candle_audio::candle_core::Result<Self> {
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        Ok(Self {
            gate_proj: w.matrix(&format!("{prefix}.gate_proj.weight"), (i, h))?,
            up_proj: w.matrix(&format!("{prefix}.up_proj.weight"), (i, h))?,
            down_proj: w.matrix(&format!("{prefix}.down_proj.weight"), (h, i))?,
        })
    }

    /// `down(silu(gate(x)) * up(x))`.
    pub fn forward(&self, x: &Tensor) -> gen_core::Result<Tensor> {
        note_ar_proj_call();
        let gate = self
            .gate_proj
            .forward(x, None)
            .map_err(backend("gate_proj"))?;
        note_ar_proj_call();
        let up = self.up_proj.forward(x, None).map_err(backend("up_proj"))?;
        let act = swiglu(&gate, &up).map_err(backend("swiglu"))?;
        note_ar_proj_call();
        self.down_proj
            .forward(&act, None)
            .map_err(backend("down_proj"))
    }

    /// The three projections, in `gate, up, down` order.
    pub(crate) fn projections(&self) -> [&Proj; 3] {
        [&self.gate_proj, &self.up_proj, &self.down_proj]
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn projections_mut(&mut self) -> [&mut Proj; 3] {
        [&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj]
    }

    fn to_device(&self, device: &Device) -> candle_audio::candle_core::Result<Self> {
        Ok(Self {
            gate_proj: self.gate_proj.to_device(device)?,
            up_proj: self.up_proj.to_device(device)?,
            down_proj: self.down_proj.to_device(device)?,
        })
    }
}

/// One transformer path of a layer: pre-attention norm, attention, pre-MLP norm, MLP.
#[derive(Debug)]
pub struct MotPath {
    /// `input_layernorm` / `nar_input_layernorm`.
    pub attn_norm: Tensor,
    /// `self_attn` / `nar_self_attn`.
    pub attn: Attention,
    /// `post_attention_layernorm` / `nar_pre_mlp_layernorm`.
    pub mlp_norm: Tensor,
    /// `mlp` / `nar_mlp`.
    pub mlp: Mlp,
}

impl MotPath {
    fn to_device(&self, device: &Device) -> candle_audio::candle_core::Result<Self> {
        Ok(Self {
            attn_norm: self.attn_norm.to_device(device)?,
            attn: self.attn.to_device(device)?,
            mlp_norm: self.mlp_norm.to_device(device)?,
            mlp: self.mlp.to_device(device)?,
        })
    }

    /// The device of every tensor of this path (the first one's; a path is moved as a whole).
    fn device(&self) -> Device {
        self.attn_norm.device().clone()
    }

    /// Every matmul weight of the path: the attention's `q, k, v, o`, then the MLP's
    /// `gate, up, down` — upstream's AR-linear order.
    pub(crate) fn projections(&self) -> Vec<&Proj> {
        let mut out: Vec<&Proj> = self.attn.projections().to_vec();
        out.extend(self.mlp.projections());
        out
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn projections_mut(&mut self) -> Vec<&mut Proj> {
        let mut out: Vec<&mut Proj> = self.attn.projections_mut().into_iter().collect();
        out.extend(self.mlp.projections_mut());
        out
    }

    /// Every vector (norm) weight of the path.
    fn norms(&self) -> Vec<&Tensor> {
        let mut out = vec![&self.attn_norm, &self.mlp_norm];
        out.extend(self.attn.norms());
        out
    }

    fn bytes(&self) -> usize {
        let dense: usize = self
            .norms()
            .iter()
            .map(|t| t.elem_count() * t.dtype().size_in_bytes())
            .sum();
        dense
            + self
                .projections()
                .iter()
                .map(|p| p.resident_bytes() as usize)
                .sum::<usize>()
    }
}

/// One decoder layer: the AR path and, when loaded, the NAR path.
#[derive(Debug)]
pub struct MotLayer {
    /// The AR path (generation).
    pub ar: MotPath,
    /// The NAR path (acoustic flow matching); `None` under [`MotPaths::Ar`].
    pub nar: Option<MotPath>,
}

/// The YuE2 MoT language model: token embedding, the decoder layers, the final norm and the
/// untied `lm_head` (the NAR auxiliary heads — `llm2vae`, `vae2llm`, the time and latent-position
/// embeddings — belong to the acoustic stage, [`crate::nar`], and are not loaded here).
///
/// The model holds one precision tier ([`Tier`], [`crate::precision`]) fixed at load: every matmul
/// weight is dense (`bf16`) or GGML block-quantized (`q8` / `q4`); the embedding and the norms stay
/// dense. The experimental FP8 AR mode ([`crate::fp8`]) temporarily swaps the AR projections.
///
/// # AR offload
///
/// Upstream's `nar._offload_ar` moves the modules the acoustic ODE never reads — the token
/// embedding, `lm_head` and every layer's AR path — to host memory while one chunk is solved, and
/// moves them back afterwards. [`Yue2Lm::offload_ar`] / [`Yue2Lm::restore_ar`] are that
/// transition. While offloaded, every AR entry point ([`Yue2Lm::prefill`], [`Yue2Lm::decode`])
/// refuses with an error instead of computing on host copies; the NAR twins and the final norm
/// never move. A GGML weight moves as its exact blocks.
#[derive(Debug)]
pub struct Yue2Lm {
    config: Yue2Config,
    embed_tokens: Tensor,
    layers: Vec<MotLayer>,
    norm: Tensor,
    lm_head: Proj,
    rope: Rope,
    dtype: DType,
    device: Device,
    tier: Tier,
    ar_offloaded: bool,
    pub(crate) fp8: Option<crate::fp8::Fp8State>,
}

impl Yue2Lm {
    /// Resolve and verify the YuE2-3B snapshot from `dirs` **immediately before loading** (see the
    /// crate's load-boundary rule), then load exactly the verified `config.json` and weights file:
    /// the pinned original (`bf16`) or a derived tier snapshot ([`crate::tier`]). `dtype` is the
    /// compute dtype (the BF16 checkpoint is converted on load; use `DType::F32` on a CPU device,
    /// which has no BF16 matmul).
    pub fn load(
        dirs: &SnapshotDirs,
        paths: MotPaths,
        dtype: DType,
        device: &Device,
    ) -> gen_core::Result<Self> {
        let opened = open_verified(dirs, dtype, device, None)?;
        Self::from_loader(
            Yue2Config::from_json(&opened.config_json)?,
            &opened.loader,
            paths,
            opened.tier,
        )
    }

    /// Build the released-precision model from an arbitrary [`VarBuilder`]. Crate-private:
    /// production loads go through [`Yue2Lm::load`], which verifies the bytes first.
    #[cfg(test)]
    pub(crate) fn from_var_builder(
        config: Yue2Config,
        vb: VarBuilder<'static>,
        paths: MotPaths,
    ) -> gen_core::Result<Self> {
        Self::from_loader(config, &Loader::new(vb, None), paths, Tier::Bf16)
    }

    /// Build from a tier-aware [`Loader`].
    pub(crate) fn from_loader(
        config: Yue2Config,
        w: &Loader,
        paths: MotPaths,
        tier: Tier,
    ) -> gen_core::Result<Self> {
        check_compute(w.dtype(), w.device())?;
        config.validate()?;
        let err = backend("load");
        let (h, v) = (config.hidden_size, config.vocab_size);
        let embed_tokens = w
            .tensor("model.embed_tokens.weight", (v, h))
            .map_err(&err)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let ar = MotPath {
                attn_norm: w
                    .tensor(&format!("{p}.input_layernorm.weight"), h)
                    .map_err(&err)?,
                attn: Attention::load(w, &format!("{p}.self_attn"), &config).map_err(&err)?,
                mlp_norm: w
                    .tensor(&format!("{p}.post_attention_layernorm.weight"), h)
                    .map_err(&err)?,
                mlp: Mlp::load(w, &format!("{p}.mlp"), &config).map_err(&err)?,
            };
            let nar = match paths {
                MotPaths::Ar => None,
                MotPaths::ArAndNar => Some(MotPath {
                    attn_norm: w
                        .tensor(&format!("{p}.nar_input_layernorm.weight"), h)
                        .map_err(&err)?,
                    attn: Attention::load(w, &format!("{p}.nar_self_attn"), &config)
                        .map_err(&err)?,
                    mlp_norm: w
                        .tensor(&format!("{p}.nar_pre_mlp_layernorm.weight"), h)
                        .map_err(&err)?,
                    mlp: Mlp::load(w, &format!("{p}.nar_mlp"), &config).map_err(&err)?,
                }),
            };
            layers.push(MotLayer { ar, nar });
        }
        let norm = w.tensor("model.norm.weight", h).map_err(&err)?;
        let lm_head = w.matrix("lm_head.weight", (v, h)).map_err(&err)?;
        let rope = Rope::standard(config.head_dim as i32, config.rope_theta as f32);
        Ok(Self {
            dtype: embed_tokens.dtype(),
            device: embed_tokens.device().clone(),
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope,
            tier,
            ar_offloaded: false,
            fp8: None,
        })
    }

    /// The parsed configuration.
    pub fn config(&self) -> &Yue2Config {
        &self.config
    }

    /// The compute dtype.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The device the weights live on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The precision tier the weights were loaded at.
    pub fn tier(&self) -> Tier {
        self.tier
    }

    /// Whether the AR-only weights are offloaded (see the [type docs](Yue2Lm#ar-offload)).
    pub fn ar_offloaded(&self) -> bool {
        self.ar_offloaded
    }

    /// `lm_head`.
    #[cfg(test)]
    pub(crate) fn lm_head(&self) -> &Proj {
        &self.lm_head
    }

    /// The layers, mutably (the FP8 AR mode swaps AR projections in place).
    #[cfg(feature = "cuda")]
    pub(crate) fn layers_mut(&mut self) -> &mut [MotLayer] {
        &mut self.layers
    }

    /// Measured resident weight bytes of this model (both paths, embedding, norms, `lm_head`; the
    /// NAR heads are counted by [`crate::nar::Yue2Nar::weight_residency`]). While the FP8 AR mode
    /// is active its CPU-held BF16 originals are [`Residency::host_bytes`].
    pub fn weight_residency(&self) -> Residency {
        let dense = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
        let mut device = dense(&self.embed_tokens) + dense(&self.norm);
        device += self.lm_head.resident_bytes();
        for layer in &self.layers {
            for path in std::iter::once(&layer.ar).chain(layer.nar.as_ref()) {
                device += path.norms().into_iter().map(dense).sum::<u64>();
                device += path
                    .projections()
                    .iter()
                    .map(|p| p.resident_bytes())
                    .sum::<u64>();
            }
        }
        Residency {
            device_bytes: device,
            host_bytes: self.fp8.as_ref().map_or(0, |f| f.original_bytes()),
        }
    }

    /// Move the AR-only weights — `embed_tokens`, `lm_head` and every layer's AR path — to host
    /// memory, upstream's `_offload_ar(model, True)` entry. Returns the bytes that left the device:
    /// `0` for a model that already lives in host memory (upstream moves only modules whose device
    /// is not the CPU), in which case this only marks the AR path unavailable. An error part-way
    /// leaves the model marked offloaded; [`Yue2Lm::restore_ar`] brings every tensor back. Refused
    /// while the FP8 AR mode is active (restore the BF16 AR path first — the acoustic stage always
    /// does).
    pub fn offload_ar(&mut self) -> gen_core::Result<usize> {
        if self.fp8.is_some() {
            return Err(gen_core::Error::Msg(
                "YuE2: the AR path is in the FP8 mode; restore its BF16 originals before offloading"
                    .into(),
            ));
        }
        self.ar_offloaded = true;
        if self.device.is_cpu() {
            return Ok(0);
        }
        let host = Device::Cpu;
        let err = backend("offload AR path");
        let mut moved = 0;
        if !self.embed_tokens.device().is_cpu() {
            moved += self.embed_tokens.elem_count() * self.embed_tokens.dtype().size_in_bytes();
            self.embed_tokens = self.embed_tokens.to_device(&host).map_err(&err)?;
        }
        if !self.lm_head.device().is_cpu() {
            moved += self.lm_head.resident_bytes() as usize;
            self.lm_head = self.lm_head.to_device(&host).map_err(&err)?;
        }
        for layer in &mut self.layers {
            if !layer.ar.device().is_cpu() {
                moved += layer.ar.bytes();
                layer.ar = layer.ar.to_device(&host).map_err(&err)?;
            }
        }
        Ok(moved)
    }

    /// Move every AR-only weight back to the model device and make the AR path available again —
    /// upstream's `_offload_ar` exit. Idempotent: tensors already on the device are not copied, so
    /// it also recovers from an [`Yue2Lm::offload_ar`] or an earlier restore that failed part-way.
    pub fn restore_ar(&mut self) -> gen_core::Result<()> {
        if !self.device.is_cpu() {
            let device = self.device.clone();
            let err = backend("restore AR path");
            if !self.embed_tokens.device().same_device(&device) {
                self.embed_tokens = self.embed_tokens.to_device(&device).map_err(&err)?;
            }
            if !self.lm_head.device().same_device(&device) {
                self.lm_head = self.lm_head.to_device(&device).map_err(&err)?;
            }
            for layer in &mut self.layers {
                if !layer.ar.device().same_device(&device) {
                    layer.ar = layer.ar.to_device(&device).map_err(&err)?;
                }
            }
        }
        self.ar_offloaded = false;
        Ok(())
    }

    /// The decoder layers (both MoT paths when loaded with [`MotPaths::ArAndNar`]).
    pub fn layers(&self) -> &[MotLayer] {
        &self.layers
    }

    /// The final RMSNorm weight (`model.norm`), shared by both paths' outputs.
    pub fn final_norm(&self) -> &Tensor {
        &self.norm
    }

    /// RoPE `(cos, sin)` tables `[1, len, head_dim]` for positions `start..start + len`, in the
    /// model dtype (upstream builds them in F32 and casts at use).
    pub fn rope_tables(&self, start: usize, len: usize) -> gen_core::Result<(Tensor, Tensor)> {
        self.rope
            .cos_sin(len as i32, start as i32, self.dtype, &self.device)
            .map_err(backend("rope"))
    }

    /// RoPE `(cos, sin)` tables `[2, 1, head_dim]` for one batched CFG decode step where row `0`
    /// sits at `pos_offset` and row `1` sits at `neg_offset`.
    pub(crate) fn cfg_rope_tables(
        &self,
        pos_offset: usize,
        neg_offset: usize,
    ) -> gen_core::Result<(Tensor, Tensor)> {
        cfg_rope_tables_from(
            &self.rope,
            pos_offset,
            neg_offset,
            self.config.head_dim,
            self.dtype,
            &self.device,
        )
    }

    /// Check that a single-sequence `StaticKvCache` matches this model's geometry and has room for
    /// `step` additional positions before any layer writes to it.
    fn check_cache_step(
        &self,
        branch: &str,
        cache: &StaticKvCache,
        step: usize,
    ) -> gen_core::Result<()> {
        let layers = self.layers.len();
        if cache.num_layers() != layers {
            return Err(gen_core::Error::Msg(format!(
                "YuE2 forward: {branch} KV cache has {} layers, expected {layers}",
                cache.num_layers()
            )));
        }
        let (k0, v0) = cache.views(0).map_err(backend("kv cache"))?;
        let (b, kv_heads, _, k_dim) = k0.dims4().map_err(backend("kv cache"))?;
        let v_dim = v0.dim(3).map_err(backend("kv cache"))?;
        if b != 1
            || kv_heads != self.config.num_key_value_heads
            || k_dim != self.config.head_dim
            || v_dim != self.config.head_dim
        {
            return Err(gen_core::Error::Msg(format!(
                "YuE2 forward: {branch} KV cache shape [{b}, {kv_heads}, _, {k_dim}/{v_dim}] \
                 does not match single-sequence geometry [1, {}, _, {}]",
                self.config.num_key_value_heads, self.config.head_dim
            )));
        }
        if k0.dtype() != self.dtype || v0.dtype() != self.dtype {
            return Err(gen_core::Error::Msg(format!(
                "YuE2 forward: {branch} KV cache dtype {:?}/{:?} does not match model dtype {:?}",
                k0.dtype(),
                v0.dtype(),
                self.dtype
            )));
        }
        if !k0.device().same_device(&self.device) || !v0.device().same_device(&self.device) {
            return Err(gen_core::Error::Msg(format!(
                "YuE2 forward: {branch} KV cache device does not match model device {:?}",
                self.device
            )));
        }
        let cap = cache.capacity();
        let expected_offset = cache.layer_offset(0);
        for i in 0..layers {
            let offset = cache.layer_offset(i);
            if offset != expected_offset {
                return Err(gen_core::Error::Msg(format!(
                    "YuE2 forward: {branch} KV cache layer {i} offset {offset} does not match \
                     layer 0 offset {expected_offset}"
                )));
            }
            let end = offset + step;
            if end > cap {
                return Err(gen_core::Error::Msg(format!(
                    "candle-audio-yue2 kv cache: {branch} layer {i} needs {end} positions, \
                     capacity is {cap}"
                )));
            }
        }
        Ok(())
    }

    /// A fresh single-sequence KV cache for `capacity` positions in the model dtype — upstream's
    /// `StaticKVCache(batch_size=1, max_seq_len=capacity)`.
    pub fn new_cache(&self, capacity: usize) -> gen_core::Result<StaticKvCache> {
        StaticKvCache::new(
            self.config.num_hidden_layers,
            1,
            self.config.num_key_value_heads,
            self.config.head_dim,
            capacity,
            self.dtype,
            &self.device,
        )
        .map_err(backend("kv cache"))
    }

    /// Run the AR path over `ids` (appended to `cache` at its current offset) and return the
    /// **last** position's logits `[vocab]` in the model dtype — upstream's
    /// `model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)`. Positions continue
    /// from the cache offset; queries attend every cached key plus the causal part of `ids`.
    fn forward_last(&self, ids: &[u32], cache: &mut StaticKvCache) -> gen_core::Result<Tensor> {
        let err = backend("forward");
        if self.ar_offloaded {
            return Err(gen_core::Error::Msg(
                "YuE2 forward: the AR path is offloaded (restore it with `Yue2Lm::restore_ar`)"
                    .into(),
            ));
        }
        if ids.is_empty() {
            return Err(gen_core::Error::Msg(
                "YuE2 forward: input must contain at least one token".into(),
            ));
        }
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= self.config.vocab_size) {
            return Err(gen_core::Error::Msg(format!(
                "YuE2 forward: token id {bad} is outside the {}-token vocabulary",
                self.config.vocab_size
            )));
        }
        let start = cache.offset() as usize;
        let t = ids.len();
        let input = Tensor::from_slice(ids, (1, t), &self.device).map_err(&err)?;
        let mut x = embed(&self.embed_tokens, &input).map_err(backend("embed"))?;
        let (cos, sin) = self.rope_tables(start, t)?;
        for (i, layer) in self.layers.iter().enumerate() {
            let p = &layer.ar;
            let normed = rms_norm(&x, &p.attn_norm, self.config.rms_norm_eps).map_err(&err)?;
            let (q, k, v) = p.attn.project_qkv(&normed, &cos, &sin)?;
            let (keys, values) = cache.update(i, &k, &v).map_err(backend("kv cache"))?;
            let attn = sdpa_gqa(&q, &keys, &values, p.attn.scale(), AttnMask::Causal)
                .map_err(backend("attention"))?;
            x = (x + p.attn.project_out(&attn)?).map_err(&err)?;
            let normed = rms_norm(&x, &p.mlp_norm, self.config.rms_norm_eps).map_err(&err)?;
            x = (&x + p.mlp.forward(&normed)?).map_err(&err)?;
        }
        let last = x.narrow(1, t - 1, 1).map_err(&err)?;
        let last = rms_norm(&last, &self.norm, self.config.rms_norm_eps).map_err(&err)?;
        note_ar_proj_call();
        let logits = self
            .lm_head
            .forward(&last, None)
            .map_err(backend("lm_head"))?;
        logits.flatten_all().map_err(err)
    }

    /// Prefill `ids` into `cache` in [`PREFILL_CHUNK`]-position forwards, calling `between_chunks`
    /// before each forward (the cancellation seam: an `Err` aborts before any further work), and
    /// return the last position's logits `[vocab]`.
    pub fn prefill(
        &self,
        ids: &[u32],
        cache: &mut StaticKvCache,
        mut between_chunks: impl FnMut() -> gen_core::Result<()>,
    ) -> gen_core::Result<Tensor> {
        if ids.is_empty() {
            return Err(gen_core::Error::Msg(
                "YuE2 prefill: the prefix must contain at least one token".into(),
            ));
        }
        let mut last = None;
        for chunk in ids.chunks(PREFILL_CHUNK) {
            between_chunks()?;
            last = Some(self.forward_last(chunk, cache)?);
        }
        Ok(last.expect("a non-empty prefix has at least one chunk"))
    }

    /// Append one token to `cache` and return the next position's logits `[vocab]`.
    pub fn decode(&self, token: u32, cache: &mut StaticKvCache) -> gen_core::Result<Tensor> {
        self.forward_last(&[token], cache)
    }

    /// Whether batched `[2, 1, hidden]` CFG decode is scale-independent for the current AR weight
    /// mode. Active CUDA FP8 AR weights quantize activations with a single dynamic per-tensor
    /// `amax`, which would couple the positive and negative CFG branches across dim 0; all other
    /// AR weight modes (dense BF16/F32, GGML Q8/Q4, checkpoint) are independent across batch rows.
    fn cfg_decode_is_batched(fp8_active: bool) -> bool {
        !fp8_active
    }

    /// Whether [`Yue2Lm::decode_cfg`] uses the batched `[2, 1, hidden]` path for this model's
    /// current AR weight mode.
    pub(crate) fn uses_batched_cfg_decode(&self) -> bool {
        Self::cfg_decode_is_batched(self.fp8.is_some())
    }

    /// Run `body` against `(positive, negative)` and roll both caches back to their pre-call
    /// offsets if `body` fails mid-forward, preventing partially advanced or desynchronized layers.
    fn with_cfg_cache_rollback<T>(
        positive: &mut StaticKvCache,
        negative: &mut StaticKvCache,
        body: impl FnOnce(&mut StaticKvCache, &mut StaticKvCache, usize, usize) -> gen_core::Result<T>,
    ) -> gen_core::Result<T> {
        let pos_start = positive.offset() as usize;
        let neg_start = negative.offset() as usize;
        let result = body(positive, negative, pos_start, neg_start);
        if result.is_err() {
            let _ = positive.truncate(pos_start as i32);
            let _ = negative.truncate(neg_start as i32);
        }
        result
    }

    /// Append one token to both `positive` and `negative` CFG caches in a single batched
    /// `[2, 1, hidden]` AR forward and return both branches' next-position logits `[2, vocab]`
    /// (row `0` = positive/conditional, row `1` = negative/unconditional) in the model dtype.
    ///
    /// Reuses the two existing single-sequence [`StaticKvCache`]s in place (zero additional KV
    /// allocation and zero KV padding even when `positive.offset() != negative.offset()`), while
    /// batching `[2, 1, hidden]` across the AR Q/K/V, O, MLP and `lm_head` projections so every AR
    /// weight matrix is read once per decode step instead of twice.
    ///
    /// While the experimental CUDA FP8 AR mode is active (`self.fp8.is_some()`), falls back to two
    /// independent `B=1` forwards stacked along dim 0 so per-tensor dynamic E4M3 activation scaling
    /// never couples the positive and negative branches. On any mid-forward error, both caches are
    /// rolled back to their pre-call offsets.
    pub fn decode_cfg(
        &self,
        token: u32,
        positive: &mut StaticKvCache,
        negative: &mut StaticKvCache,
    ) -> gen_core::Result<Tensor> {
        if self.ar_offloaded {
            return Err(gen_core::Error::Msg(
                "YuE2 forward: the AR path is offloaded (restore it with `Yue2Lm::restore_ar`)"
                    .into(),
            ));
        }
        if token as usize >= self.config.vocab_size {
            return Err(gen_core::Error::Msg(format!(
                "YuE2 forward: token id {token} is outside the {}-token vocabulary",
                self.config.vocab_size
            )));
        }
        self.check_cache_step("positive", positive, 1)?;
        self.check_cache_step("negative", negative, 1)?;

        Self::with_cfg_cache_rollback(
            positive,
            negative,
            |positive, negative, pos_start, neg_start| {
                if self.uses_batched_cfg_decode() {
                    self.decode_cfg_batched(token, positive, negative, pos_start, neg_start)
                } else {
                    self.decode_cfg_sequential(token, positive, negative)
                }
            },
        )
    }

    fn decode_cfg_sequential(
        &self,
        token: u32,
        positive: &mut StaticKvCache,
        negative: &mut StaticKvCache,
    ) -> gen_core::Result<Tensor> {
        let pos_logits = self.forward_last(&[token], positive)?;
        let neg_logits = self.forward_last(&[token], negative)?;
        Tensor::stack(&[&pos_logits, &neg_logits], 0).map_err(backend("forward"))
    }

    fn decode_cfg_batched(
        &self,
        token: u32,
        positive: &mut StaticKvCache,
        negative: &mut StaticKvCache,
        pos_start: usize,
        neg_start: usize,
    ) -> gen_core::Result<Tensor> {
        let err = backend("forward");
        let input = Tensor::from_slice(&[token, token], (2, 1), &self.device).map_err(&err)?;
        let mut x = embed(&self.embed_tokens, &input).map_err(backend("embed"))?;
        let (cos, sin) = self.cfg_rope_tables(pos_start, neg_start)?;
        for (i, layer) in self.layers.iter().enumerate() {
            let p = &layer.ar;
            let normed = rms_norm(&x, &p.attn_norm, self.config.rms_norm_eps).map_err(&err)?;
            let (q, k, v) = p.attn.project_qkv(&normed, &cos, &sin)?;

            let q_pos = q.narrow(0, 0, 1).map_err(&err)?;
            let k_pos = k.narrow(0, 0, 1).map_err(&err)?;
            let v_pos = v.narrow(0, 0, 1).map_err(&err)?;
            let (pos_keys, pos_values) = positive
                .update(i, &k_pos, &v_pos)
                .map_err(backend("kv cache"))?;
            let attn_pos = sdpa_gqa(
                &q_pos,
                &pos_keys,
                &pos_values,
                p.attn.scale(),
                AttnMask::Causal,
            )
            .map_err(backend("attention"))?;

            let q_neg = q.narrow(0, 1, 1).map_err(&err)?;
            let k_neg = k.narrow(0, 1, 1).map_err(&err)?;
            let v_neg = v.narrow(0, 1, 1).map_err(&err)?;
            let (neg_keys, neg_values) = negative
                .update(i, &k_neg, &v_neg)
                .map_err(backend("kv cache"))?;
            let attn_neg = sdpa_gqa(
                &q_neg,
                &neg_keys,
                &neg_values,
                p.attn.scale(),
                AttnMask::Causal,
            )
            .map_err(backend("attention"))?;

            let attn = Tensor::cat(&[&attn_pos, &attn_neg], 0).map_err(&err)?;
            x = (x + p.attn.project_out(&attn)?).map_err(&err)?;
            let normed = rms_norm(&x, &p.mlp_norm, self.config.rms_norm_eps).map_err(&err)?;
            x = (&x + p.mlp.forward(&normed)?).map_err(&err)?;
        }
        let last = rms_norm(&x, &self.norm, self.config.rms_norm_eps).map_err(&err)?;
        note_ar_proj_call();
        let logits = self
            .lm_head
            .forward(&last, None)
            .map_err(backend("lm_head"))?;
        logits.squeeze(1).map_err(err)
    }
}

#[cfg(all(test, any(feature = "cuda", feature = "metal")))]
impl Yue2Lm {
    /// Where every weight lives, for the offload tests: `(AR-only tensors, tensors that never
    /// move)` — the latter being every NAR twin and the final norm.
    pub(crate) fn placement(&self) -> (Vec<Device>, Vec<Device>) {
        let path = |p: &MotPath| {
            let mut t: Vec<Device> = p.norms().iter().map(|t| t.device().clone()).collect();
            t.extend(p.projections().iter().map(|p| p.device()));
            t
        };
        let mut ar = vec![self.embed_tokens.device().clone(), self.lm_head.device()];
        let mut fixed = vec![self.norm.device().clone()];
        for layer in &self.layers {
            ar.extend(path(&layer.ar));
            if let Some(nar) = &layer.nar {
                fixed.extend(path(nar));
            }
        }
        (ar, fixed)
    }
}

#[cfg(test)]
pub(crate) mod synthetic {
    //! A deterministic, tiny-width YuE2 with the real architecture: GQA (2 query heads per KV
    //! head), per-head Q/K norm, a non-square Q projection, RoPE θ = 10⁶, and the **full** protocol
    //! vocabulary (so every token-range mask and stop id is real). Weights are an integer hash of
    //! (tensor name, element index), bit-identical to `scripts/reference/yue2/ar_fixtures.py`'s
    //! `synthetic_state_dict`, so the committed reference logits of that script's upstream
    //! `YuE2ForCausalLM` apply to this model with nothing but the fixture committed.
    use std::collections::HashMap;

    use super::*;

    pub(crate) const HIDDEN: usize = 32;
    pub(crate) const LAYERS: usize = 2;

    pub(crate) fn config() -> Yue2Config {
        Yue2Config {
            hidden_size: HIDDEN,
            num_hidden_layers: LAYERS,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            intermediate_size: 64,
            vocab_size: crate::protocol::VOCAB_SIZE as usize,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            max_position_embeddings: crate::protocol::CONTEXT,
        }
    }

    fn fnv1a(name: &str) -> u32 {
        name.bytes().fold(0x811C_9DC5u32, |h, b| {
            (h ^ b as u32).wrapping_mul(0x0100_0193)
        })
    }

    fn fmix(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x85EB_CA6B);
        x ^= x >> 13;
        x = x.wrapping_mul(0xC2B2_AE35);
        x ^ (x >> 16)
    }

    /// Element `i` of tensor `name`: an integer in `[-1000, 1000]`, scaled.
    pub(crate) fn values(name: &str, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        let seed = fnv1a(name);
        let step = scale / 1000.0;
        (0..n)
            .map(|i| {
                let x = fmix(seed ^ (i as u32).wrapping_mul(0x9E37_79B1));
                offset + ((x % 2001) as f32 - 1000.0) * step
            })
            .collect()
    }

    /// A fixed logits row for sampler parity: `((h % 2000001) - 1000000) · scale / 10⁶` — two
    /// million levels, so ties are rare (`row_values` in the fixture generator).
    pub(crate) fn row_values(name: &str, n: usize, scale: f32) -> Vec<f32> {
        let seed = fnv1a(name);
        let step = scale / 1_000_000.0;
        (0..n)
            .map(|i| {
                let x = fmix(seed ^ (i as u32).wrapping_mul(0x9E37_79B1));
                ((x % 2_000_001) as f32 - 1_000_000.0) * step
            })
            .collect()
    }

    /// Every tensor the synthetic checkpoint holds (both MoT paths), by upstream name.
    pub(crate) fn state_dict(cfg: &Yue2Config) -> Vec<(String, Vec<usize>, f32, f32)> {
        let (h, hd, nq, nkv, i, v) = (
            cfg.hidden_size,
            cfg.head_dim,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.intermediate_size,
            cfg.vocab_size,
        );
        let proj = |fan_in: usize| 1.7 / (fan_in as f32).sqrt();
        let mut out = vec![
            (
                "model.embed_tokens.weight".to_string(),
                vec![v, h],
                1.0,
                0.0,
            ),
            ("model.norm.weight".to_string(), vec![h], 0.25, 1.0),
            ("lm_head.weight".to_string(), vec![v, h], proj(h), 0.0),
        ];
        for l in 0..cfg.num_hidden_layers {
            for (attn, norm_a, norm_m, mlp) in [
                (
                    "self_attn",
                    "input_layernorm",
                    "post_attention_layernorm",
                    "mlp",
                ),
                (
                    "nar_self_attn",
                    "nar_input_layernorm",
                    "nar_pre_mlp_layernorm",
                    "nar_mlp",
                ),
            ] {
                let p = format!("model.layers.{l}");
                out.push((format!("{p}.{norm_a}.weight"), vec![h], 0.25, 1.0));
                out.push((format!("{p}.{norm_m}.weight"), vec![h], 0.25, 1.0));
                out.push((
                    format!("{p}.{attn}.q_proj.weight"),
                    vec![nq * hd, h],
                    proj(h),
                    0.0,
                ));
                out.push((
                    format!("{p}.{attn}.k_proj.weight"),
                    vec![nkv * hd, h],
                    proj(h),
                    0.0,
                ));
                out.push((
                    format!("{p}.{attn}.v_proj.weight"),
                    vec![nkv * hd, h],
                    proj(h),
                    0.0,
                ));
                out.push((
                    format!("{p}.{attn}.o_proj.weight"),
                    vec![h, nq * hd],
                    proj(nq * hd),
                    0.0,
                ));
                out.push((format!("{p}.{attn}.q_norm.weight"), vec![hd], 0.25, 1.0));
                out.push((format!("{p}.{attn}.k_norm.weight"), vec![hd], 0.25, 1.0));
                out.push((
                    format!("{p}.{mlp}.gate_proj.weight"),
                    vec![i, h],
                    proj(h),
                    0.0,
                ));
                out.push((
                    format!("{p}.{mlp}.up_proj.weight"),
                    vec![i, h],
                    proj(h),
                    0.0,
                ));
                out.push((
                    format!("{p}.{mlp}.down_proj.weight"),
                    vec![h, i],
                    proj(i),
                    0.0,
                ));
            }
        }
        out
    }

    pub(crate) fn tensors(cfg: &Yue2Config) -> HashMap<String, Tensor> {
        state_dict(cfg)
            .into_iter()
            .map(|(name, shape, scale, offset)| {
                let n = shape.iter().product();
                let data = values(&name, n, scale, offset);
                let t = Tensor::from_vec(data, shape, &Device::Cpu).expect("synthetic tensor");
                (name, t)
            })
            .collect()
    }

    /// The synthetic model on the CPU in F32.
    pub(crate) fn model(paths: MotPaths) -> Yue2Lm {
        model_on(paths, &Device::Cpu, DType::F32)
    }

    /// The synthetic model on `device` computing in `dtype` (the F32 values converted on load, as
    /// a released BF16 checkpoint is).
    pub(crate) fn model_on(paths: MotPaths, device: &Device, dtype: DType) -> Yue2Lm {
        let cfg = config();
        let vb = VarBuilder::from_tensors(tensors(&cfg), dtype, device);
        Yue2Lm::from_var_builder(cfg, vb, paths).expect("synthetic YuE2 loads")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_vec(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32).unwrap().to_vec1().unwrap()
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn released_config_parses_and_refuses_other_architectures() {
        let released = r#"{"model_type":"yue2","tie_word_embeddings":false,"latent_type":"vae",
            "hidden_size":2048,"num_hidden_layers":28,"num_attention_heads":16,
            "num_key_value_heads":8,"head_dim":128,"intermediate_size":6144,"vocab_size":184704,
            "rms_norm_eps":1e-06,"rope_theta":1000000,"max_position_embeddings":24576}"#;
        let cfg = Yue2Config::from_json(released).unwrap();
        assert_eq!(cfg.num_hidden_layers, 28);
        assert_eq!(cfg.rope_theta, 1e6);
        for (from, to) in [
            (
                r#""tie_word_embeddings":false"#,
                r#""tie_word_embeddings":true"#,
            ),
            (r#""latent_type":"vae""#, r#""latent_type":"codec""#),
            (r#""model_type":"yue2""#, r#""model_type":"qwen3""#),
            (r#""num_key_value_heads":8"#, r#""num_key_value_heads":6"#),
            (r#""vocab_size":184704"#, r#""vocab_size":151936"#),
        ] {
            let bad = released.replace(from, to);
            assert!(Yue2Config::from_json(&bad).is_err(), "accepted {to}");
        }
        let missing = released.replace(r#""head_dim":128,"#, "");
        assert!(Yue2Config::from_json(&missing).is_err());
    }

    /// An unsupported compute dtype (F16), or BF16 on the CPU (no BF16 matmul), is refused before
    /// any weight is read; F32 on the CPU loads.
    #[test]
    fn unsupported_compute_dtypes_are_refused_before_loading() {
        let cfg = synthetic::config();
        for dtype in [DType::F16, DType::BF16, DType::F64] {
            // An empty builder: reaching any tensor lookup would be a "missing tensor" error.
            let vb = VarBuilder::from_tensors(Default::default(), dtype, &Device::Cpu);
            let err = Yue2Lm::from_var_builder(cfg.clone(), vb, MotPaths::Ar).unwrap_err();
            assert!(
                matches!(err, gen_core::Error::Unsupported(_)),
                "{dtype:?}: {err}"
            );
        }
        let dirs = SnapshotDirs::new();
        let err = Yue2Lm::load(&dirs, MotPaths::Ar, DType::F16, &Device::Cpu).unwrap_err();
        assert!(matches!(err, gen_core::Error::Unsupported(_)), "{err}");
        // F32 passes the check and only then reaches verification (a cold cache here).
        let err = Yue2Lm::load(&dirs, MotPaths::Ar, DType::F32, &Device::Cpu).unwrap_err();
        assert!(!matches!(err, gen_core::Error::Unsupported(_)), "{err}");
    }

    #[test]
    fn ar_only_load_never_reads_the_nar_twins() {
        let cfg = synthetic::config();
        let mut t = synthetic::tensors(&cfg);
        t.retain(|name, _| !name.contains(".nar_"));
        let vb = VarBuilder::from_tensors(t.clone(), DType::F32, &Device::Cpu);
        let lm = Yue2Lm::from_var_builder(cfg.clone(), vb, MotPaths::Ar).unwrap();
        assert!(lm.layers().iter().all(|l| l.nar.is_none()));
        let vb = VarBuilder::from_tensors(t, DType::F32, &Device::Cpu);
        let err = Yue2Lm::from_var_builder(cfg, vb, MotPaths::ArAndNar).unwrap_err();
        assert!(err.to_string().contains("nar_"), "{err}");
        let both = synthetic::model(MotPaths::ArAndNar);
        assert!(both.layers().iter().all(|l| l.nar.is_some()));
    }

    #[test]
    fn rms_norm_is_upstreams_two_rounding_formula() {
        let x = Tensor::new(&[[1.5f32, -2.25, 0.125, 3.0]], &Device::Cpu).unwrap();
        let w = Tensor::new(&[1.0f32, 0.5, 2.0, -1.0], &Device::Cpu).unwrap();
        let got = to_vec(&rms_norm(&x, &w, 1e-6).unwrap().flatten_all().unwrap());
        let ms = (1.5f32 * 1.5 + 2.25 * 2.25 + 0.125 * 0.125 + 9.0) / 4.0;
        let r = 1.0 / (ms + 1e-6).sqrt();
        let want = [1.5 * r, -2.25 * r * 0.5, 0.125 * r * 2.0, -3.0 * r];
        assert!(max_abs(&got, &want) < 1e-6, "{got:?} vs {want:?}");
    }

    /// Prefill-then-decode equals a full recompute of the same sequence: the cache holds the right
    /// keys at the right positions, and a decode step's RoPE position is its cache slot.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cached_decode_equals_full_recompute() {
        let lm = synthetic::model(MotPaths::Ar);
        let seq: Vec<u32> = vec![151643, 40, 1234, 99, 151847, 5, 777, 151848, 151851, 160000];
        let split = 6;
        let mut cache = lm.new_cache(seq.len()).unwrap();
        let mut logits = lm.prefill(&seq[..split], &mut cache, || Ok(())).unwrap();
        for &tok in &seq[split..] {
            logits = lm.decode(tok, &mut cache).unwrap();
        }
        let mut fresh = lm.new_cache(seq.len()).unwrap();
        let full = lm.prefill(&seq, &mut fresh, || Ok(())).unwrap();
        let (a, b) = (to_vec(&logits), to_vec(&full));
        // Same function, different matmul shapes: F32 reduction-order noise only.
        let d = max_abs(&a, &b);
        assert!(d < 1e-4, "cached vs recompute max |Δ| = {d}");

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED model::tests::cached_decode_equals_full_recompute"
        );
    }

    /// A prefix longer than one prefill chunk is prefilled in bounded chunks and equals the same
    /// prefix prefilled as one forward (bottom-right causal over the cache: same keys, same
    /// positions).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn chunked_prefill_equals_single_forward() {
        let lm = synthetic::model(MotPaths::Ar);
        let seq: Vec<u32> = (0..PREFILL_CHUNK as u32 + 37)
            .map(|i| (i * 7919) % 151_643)
            .collect();
        let mut calls = 0;
        let mut cache = lm.new_cache(seq.len()).unwrap();
        let chunked = lm
            .prefill(&seq, &mut cache, || {
                calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(calls, 2, "one cancellation check per chunk");
        assert_eq!(cache.offset() as usize, seq.len());
        let mut one = lm.new_cache(seq.len()).unwrap();
        let single = lm.forward_last(&seq, &mut one).unwrap();
        let d = max_abs(&to_vec(&chunked), &to_vec(&single));
        assert!(d < 1e-4, "chunked vs single prefill max |Δ| = {d}");

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED model::tests::chunked_prefill_equals_single_forward"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cache_capacity_is_a_hard_bound() {
        let lm = synthetic::model(MotPaths::Ar);
        let mut cache = lm.new_cache(3).unwrap();
        lm.prefill(&[1, 2, 3], &mut cache, || Ok(())).unwrap();
        assert!(lm.decode(4, &mut cache).is_err());
        let mut cache = lm.new_cache(4).unwrap();
        assert!(lm.prefill(&[1, 2, 3], &mut cache, || Ok(())).is_ok());
        assert!(lm.decode(u32::MAX, &mut cache).is_err(), "out-of-vocab id");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::cache_capacity_is_a_hard_bound");
    }

    #[test]
    fn cfg_rope_tables_match_independent_positions() {
        let head_dim = 16;
        let rope = Rope::standard(head_dim as i32, 1_000_000.0);
        for dtype in [DType::F32, DType::BF16] {
            for (pos, neg) in [(17usize, 5usize), (0, 29), (12, 12)] {
                let (cos_b, sin_b) =
                    cfg_rope_tables_from(&rope, pos, neg, head_dim, dtype, &Device::Cpu).unwrap();
                assert_eq!(cos_b.dims(), &[2, 1, head_dim]);
                assert_eq!(sin_b.dims(), &[2, 1, head_dim]);
                let (cos_p, sin_p) = rope.cos_sin(1, pos as i32, dtype, &Device::Cpu).unwrap();
                let (cos_n, sin_n) = rope.cos_sin(1, neg as i32, dtype, &Device::Cpu).unwrap();
                let flat = |t: &Tensor| to_vec(&t.flatten_all().unwrap());
                assert_eq!(
                    flat(&cos_b.narrow(0, 0, 1).unwrap()),
                    flat(&cos_p),
                    "{dtype:?} pos={pos} cos"
                );
                assert_eq!(
                    flat(&sin_b.narrow(0, 0, 1).unwrap()),
                    flat(&sin_p),
                    "{dtype:?} pos={pos} sin"
                );
                assert_eq!(
                    flat(&cos_b.narrow(0, 1, 1).unwrap()),
                    flat(&cos_n),
                    "{dtype:?} neg={neg} cos"
                );
                assert_eq!(
                    flat(&sin_b.narrow(0, 1, 1).unwrap()),
                    flat(&sin_n),
                    "{dtype:?} neg={neg} sin"
                );
            }
        }
    }

    #[test]
    fn cfg_kv_cache_layout_has_zero_extra_allocation_or_padding() {
        let cfg = synthetic::config();
        let dtype = DType::F32;
        let pos_prefix = 120usize;
        let neg_prefix = 37usize;
        let budget = 16usize;
        let pos_cap = pos_prefix + budget;
        let neg_cap = neg_prefix + budget;
        let pos = StaticKvCache::new(
            cfg.num_hidden_layers,
            1,
            cfg.num_key_value_heads,
            cfg.head_dim,
            pos_cap,
            dtype,
            &Device::Cpu,
        )
        .unwrap();
        let neg = StaticKvCache::new(
            cfg.num_hidden_layers,
            1,
            cfg.num_key_value_heads,
            cfg.head_dim,
            neg_cap,
            dtype,
            &Device::Cpu,
        )
        .unwrap();
        let want_pos = StaticKvCache::buffer_bytes(
            cfg.num_hidden_layers,
            1,
            cfg.num_key_value_heads,
            cfg.head_dim,
            pos_cap,
            dtype,
        );
        let want_neg = StaticKvCache::buffer_bytes(
            cfg.num_hidden_layers,
            1,
            cfg.num_key_value_heads,
            cfg.head_dim,
            neg_cap,
            dtype,
        );
        assert_eq!(pos.bytes(), want_pos);
        assert_eq!(neg.bytes(), want_neg);
        // Keeping the two existing B=1 caches allocates zero additional bytes vs sequential
        // 2xB=1 and avoids padding the shorter negative branch up to `pos_cap`.
        let padded_b2 = StaticKvCache::buffer_bytes(
            cfg.num_hidden_layers,
            2,
            cfg.num_key_value_heads,
            cfg.head_dim,
            pos_cap,
            dtype,
        );
        let saved_padding = StaticKvCache::buffer_bytes(
            cfg.num_hidden_layers,
            1,
            cfg.num_key_value_heads,
            cfg.head_dim,
            pos_prefix - neg_prefix,
            dtype,
        );
        assert_eq!(pos.bytes() + neg.bytes(), want_pos + want_neg);
        assert_eq!(padded_b2 - (pos.bytes() + neg.bytes()), saved_padding);
    }

    #[test]
    fn decode_cfg_refuses_invalid_inputs_and_caches_without_mutation() {
        let mut lm = synthetic::model(MotPaths::Ar);
        let mut pos = lm.new_cache(4).unwrap();
        let mut neg = lm.new_cache(2).unwrap();
        pos.advance(1).unwrap();
        neg.advance(2).unwrap();

        // Negative cache at capacity fails before touching positive.
        assert!(lm.decode_cfg(42, &mut pos, &mut neg).is_err());
        assert_eq!(pos.offset(), 1, "positive cache was not mutated");
        assert_eq!(neg.offset(), 2, "negative cache was not mutated");

        // Out-of-vocab token fails before touching either cache.
        let mut neg_ok = lm.new_cache(4).unwrap();
        neg_ok.advance(1).unwrap();
        assert!(lm.decode_cfg(u32::MAX, &mut pos, &mut neg_ok).is_err());
        assert_eq!(pos.offset(), 1);
        assert_eq!(neg_ok.offset(), 1);

        // Wrong batch size (B=2 cache instead of B=1) fails before touching either cache.
        let mut bad_batch = StaticKvCache::new(
            lm.config().num_hidden_layers,
            2,
            lm.config().num_key_value_heads,
            lm.config().head_dim,
            4,
            lm.dtype(),
            lm.device(),
        )
        .unwrap();
        assert!(lm.decode_cfg(42, &mut pos, &mut bad_batch).is_err());
        assert_eq!(pos.offset(), 1);
        assert_eq!(bad_batch.offset(), 0);

        // Wrong layer count fails before touching either cache.
        let mut bad_layers = StaticKvCache::new(
            lm.config().num_hidden_layers + 1,
            1,
            lm.config().num_key_value_heads,
            lm.config().head_dim,
            4,
            lm.dtype(),
            lm.device(),
        )
        .unwrap();
        assert!(lm.decode_cfg(42, &mut pos, &mut bad_layers).is_err());
        assert_eq!(pos.offset(), 1);

        // Desynchronized per-layer offsets fail before touching either cache.
        let mut skewed = lm.new_cache(4).unwrap();
        let kv = Tensor::zeros(
            (1, lm.config().num_key_value_heads, 1, lm.config().head_dim),
            lm.dtype(),
            lm.device(),
        )
        .unwrap();
        skewed.update(0, &kv, &kv).unwrap();
        assert_eq!(skewed.layer_offset(0), 1);
        assert_eq!(skewed.layer_offset(1), 0);
        let err = lm.decode_cfg(42, &mut pos, &mut skewed).unwrap_err();
        assert!(
            err.to_string().contains("offset"),
            "unexpected error for skewed negative cache: {err}"
        );
        assert_eq!(pos.offset(), 1);
        assert_eq!(skewed.layer_offset(0), 1);
        assert_eq!(skewed.layer_offset(1), 0);
        let err = lm.decode_cfg(42, &mut skewed, &mut neg_ok).unwrap_err();
        assert!(
            err.to_string().contains("offset"),
            "unexpected error for skewed positive cache: {err}"
        );
        assert_eq!(neg_ok.offset(), 1);
        assert_eq!(skewed.layer_offset(0), 1);
        assert_eq!(skewed.layer_offset(1), 0);

        // Offloaded AR path fails before touching either cache.
        lm.offload_ar().unwrap();
        assert!(lm.decode_cfg(42, &mut pos, &mut neg_ok).is_err());
        assert_eq!(pos.offset(), 1);
        assert_eq!(neg_ok.offset(), 1);
    }

    #[test]
    fn cfg_decode_fp8_guard_selects_independent_b1_only_when_fp8_active() {
        assert!(Yue2Lm::cfg_decode_is_batched(false));
        assert!(!Yue2Lm::cfg_decode_is_batched(true));
        let lm = synthetic::model(MotPaths::Ar);
        assert!(lm.uses_batched_cfg_decode());
    }

    #[test]
    fn cfg_cache_rollback_restores_uniform_offsets_on_mid_forward_error() {
        let cfg = synthetic::config();
        let mut pos = StaticKvCache::new(
            cfg.num_hidden_layers,
            1,
            cfg.num_key_value_heads,
            cfg.head_dim,
            6,
            DType::F32,
            &Device::Cpu,
        )
        .unwrap();
        let mut neg = StaticKvCache::new(
            cfg.num_hidden_layers,
            1,
            cfg.num_key_value_heads,
            cfg.head_dim,
            6,
            DType::F32,
            &Device::Cpu,
        )
        .unwrap();
        pos.advance(2).unwrap();
        neg.advance(1).unwrap();
        let pos_addrs: Vec<_> = (0..cfg.num_hidden_layers)
            .map(|i| pos.storage_addresses(i).unwrap())
            .collect();
        let neg_addrs: Vec<_> = (0..cfg.num_hidden_layers)
            .map(|i| neg.storage_addresses(i).unwrap())
            .collect();
        let kv = Tensor::zeros(
            (1, cfg.num_key_value_heads, 1, cfg.head_dim),
            DType::F32,
            &Device::Cpu,
        )
        .unwrap();

        // Mid-layer batched failure: layer 0 advanced on both caches, layer 1 did not.
        let res: gen_core::Result<()> = Yue2Lm::with_cfg_cache_rollback(
            &mut pos,
            &mut neg,
            |pos, neg, pos_start, neg_start| {
                assert_eq!((pos_start, neg_start), (2, 1));
                pos.update(0, &kv, &kv).unwrap();
                neg.update(0, &kv, &kv).unwrap();
                Err(gen_core::Error::Msg("simulated mid-layer failure".into()))
            },
        );
        assert!(res.is_err());
        for i in 0..cfg.num_hidden_layers {
            assert_eq!(pos.layer_offset(i), 2);
            assert_eq!(neg.layer_offset(i), 1);
            assert_eq!(pos.storage_addresses(i).unwrap(), pos_addrs[i]);
            assert_eq!(neg.storage_addresses(i).unwrap(), neg_addrs[i]);
        }

        // Sequential-fallback failure: positive completed all layers, negative failed after layer 0.
        let res: gen_core::Result<()> =
            Yue2Lm::with_cfg_cache_rollback(&mut pos, &mut neg, |pos, neg, _, _| {
                pos.advance(1).unwrap();
                neg.update(0, &kv, &kv).unwrap();
                Err(gen_core::Error::Msg(
                    "simulated second-branch failure".into(),
                ))
            });
        assert!(res.is_err());
        for i in 0..cfg.num_hidden_layers {
            assert_eq!(pos.layer_offset(i), 2);
            assert_eq!(neg.layer_offset(i), 1);
        }

        // Successful step preserves both caches' advances.
        Yue2Lm::with_cfg_cache_rollback(&mut pos, &mut neg, |pos, neg, _, _| {
            pos.advance(1).unwrap();
            neg.advance(1).unwrap();
            Ok(())
        })
        .unwrap();
        for i in 0..cfg.num_hidden_layers {
            assert_eq!(pos.layer_offset(i), 3);
            assert_eq!(neg.layer_offset(i), 2);
        }
    }

    /// Batched `[2, 1, H]` CFG decode reusing the two existing `positive` / `negative`
    /// `StaticKvCache`s matches sequential `2×B=1` decode on every step (both unequal and equal
    /// prefix lengths), keeps exact cache storage addresses and byte footprint with zero KV
    /// materializations, and reads every AR projection weight once per step instead of twice.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn batched_cfg_decode_matches_sequential_with_zero_extra_kv() {
        let lm = synthetic::model(MotPaths::Ar);
        let projs_per_forward = 7 * lm.config().num_hidden_layers + 1;
        let steps = [160_001u32, 160_123, 160_555, 161_024];

        for (pos_prefix, neg_prefix) in [
            (
                &[151_643u32, 40, 1234, 99, 151_847, 151_848, 151_851][..],
                &[151_643u32, 77, 78, 151_851][..],
            ),
            (
                &[151_643u32, 40, 1234, 151_851][..],
                &[151_643u32, 77, 78, 151_851][..],
            ),
        ] {
            let pos_cap = pos_prefix.len() + steps.len();
            let neg_cap = neg_prefix.len() + steps.len();

            let mut pos_batched = lm.new_cache(pos_cap).unwrap();
            let mut neg_batched = lm.new_cache(neg_cap).unwrap();
            let mut pos_seq = lm.new_cache(pos_cap).unwrap();
            let mut neg_seq = lm.new_cache(neg_cap).unwrap();

            lm.prefill(pos_prefix, &mut pos_batched, || Ok(())).unwrap();
            lm.prefill(neg_prefix, &mut neg_batched, || Ok(())).unwrap();
            lm.prefill(pos_prefix, &mut pos_seq, || Ok(())).unwrap();
            lm.prefill(neg_prefix, &mut neg_seq, || Ok(())).unwrap();

            let pos_bytes_before = pos_batched.bytes();
            let neg_bytes_before = neg_batched.bytes();
            assert_eq!(pos_bytes_before, pos_seq.bytes());
            assert_eq!(neg_bytes_before, neg_seq.bytes());
            let pos_addrs_before: Vec<_> = (0..lm.config().num_hidden_layers)
                .map(|i| pos_batched.storage_addresses(i).unwrap())
                .collect();
            let neg_addrs_before: Vec<_> = (0..lm.config().num_hidden_layers)
                .map(|i| neg_batched.storage_addresses(i).unwrap())
                .collect();

            for &tok in &steps {
                let mat_before = candle_llm::primitives::kv_cache::kv_materialize_count();
                let proj_before = ar_proj_call_count();
                let batched = lm
                    .decode_cfg(tok, &mut pos_batched, &mut neg_batched)
                    .unwrap();
                let batched_projs = ar_proj_call_count() - proj_before;
                let mat_delta =
                    candle_llm::primitives::kv_cache::kv_materialize_count() - mat_before;
                assert_eq!(
                    batched_projs, projs_per_forward,
                    "batched CFG step must read each AR projection weight once"
                );
                assert_eq!(
                    mat_delta, 0,
                    "no KV materialization or copy during decode_cfg"
                );
                assert_eq!(batched.dims(), &[2, lm.config().vocab_size]);

                let seq_before = ar_proj_call_count();
                let seq_pos = lm.decode(tok, &mut pos_seq).unwrap();
                let seq_neg = lm.decode(tok, &mut neg_seq).unwrap();
                let seq_projs = ar_proj_call_count() - seq_before;
                assert_eq!(seq_projs, 2 * projs_per_forward);

                let got_pos = to_vec(&batched.narrow(0, 0, 1).unwrap().flatten_all().unwrap());
                let got_neg = to_vec(&batched.narrow(0, 1, 1).unwrap().flatten_all().unwrap());
                let want_pos = to_vec(&seq_pos);
                let want_neg = to_vec(&seq_neg);
                let d_pos = max_abs(&got_pos, &want_pos);
                let d_neg = max_abs(&got_neg, &want_neg);
                assert!(
                    d_pos < 1e-4 && d_neg < 1e-4,
                    "batched vs sequential CFG logits diverged: pos={d_pos}, neg={d_neg}"
                );
                assert_eq!(pos_batched.offset(), pos_seq.offset());
                assert_eq!(neg_batched.offset(), neg_seq.offset());
            }

            assert_eq!(pos_batched.bytes(), pos_bytes_before);
            assert_eq!(neg_batched.bytes(), neg_bytes_before);
            for i in 0..lm.config().num_hidden_layers {
                assert_eq!(
                    pos_batched.storage_addresses(i).unwrap(),
                    pos_addrs_before[i]
                );
                assert_eq!(
                    neg_batched.storage_addresses(i).unwrap(),
                    neg_addrs_before[i]
                );
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED model::tests::batched_cfg_decode_matches_sequential_with_zero_extra_kv"
        );
    }
}
