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
use candle_audio::cuda_graph::{
    plan_cuda_graph_decode, CudaGraphGeometry, CudaGraphPlan, CudaGraphPlanRequest, CudaGraphPolicy,
};
use candle_audio::gen_core;
use candle_llm::primitives::{
    apply_rope, embed, sdpa_gqa, swiglu, AttnMask, DevicePositions, DeviceRope, KvCache, Rope,
    StaticKvCache,
};
#[cfg(test)]
use candle_nn::VarBuilder;
use candle_quant_kernels::DecodeAttnSpec;
use serde_json::Value;

use crate::inventory::ComponentId;
use crate::precision::{Backend, Residency, Storage, Tier};
use crate::snapshot::{self, SnapshotDirs};
use crate::weights::{backend_of, Loader, Proj};

/// Decoder layer weight residency policy for the YuE2-3B MoT (`OPT-20`).
///
/// - [`LayerResidency::Resident`]: all MoT decoder layers (both AR and NAR paths) stay resident on
///   the compute device.
/// - [`LayerResidency::HostStreamed`]: all MoT decoder layers stay host-resident on `Device::Cpu`
///   (preserving packed GGML Q8/Q4 blocks without dequantization), while the trunk
///   (`embed_tokens`, `norm`, `lm_head`, and NAR heads) stays on the compute device. Each forward
///   — B=1 AR prefill/decode, batched B=2 CFG [`Yue2Lm::decode_cfg`], and NAR velocity — streams
///   `window` layers of the active path onto the compute device, drops them before the next
///   window, and synchronizes the device on teardown. Peak device weight residency drops to
///   `trunk + window × active_path`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayerResidency {
    /// Every MoT layer stays resident on the compute device.
    #[default]
    Resident,
    /// Every MoT layer stays host-resident (`Device::Cpu`) and streams `window` layers at a time
    /// onto the compute device.
    HostStreamed {
        /// Number of layers simultaneously materialized on the compute device (`>= 1`).
        window: usize,
    },
}

impl LayerResidency {
    /// Default bounded-window streaming: one active layer path staged on device at a time.
    pub const SINGLE_LAYER: Self = Self::HostStreamed { window: 1 };

    /// Construct a host-streamed residency policy, refusing `window == 0`.
    pub fn host_streamed(window: usize) -> gen_core::Result<Self> {
        if window == 0 {
            return Err(gen_core::Error::Unsupported(
                "yue2: host-streamed layer window must be >= 1".into(),
            ));
        }
        Ok(Self::HostStreamed { window })
    }

    /// Active host-stream window (`None` when resident).
    pub const fn window(self) -> Option<usize> {
        match self {
            Self::Resident => None,
            Self::HostStreamed { window } => Some(window),
        }
    }

    /// `true` when layers stream from host memory instead of staying device-resident.
    pub const fn is_host_streamed(self) -> bool {
        matches!(self, Self::HostStreamed { .. })
    }

    /// Structured JSON representation recorded in `effective_config` (stripped from identities).
    pub(crate) fn to_json(self) -> Value {
        match self {
            Self::Resident => serde_json::json!("resident"),
            Self::HostStreamed { window } => {
                serde_json::json!({"mode": "host_streamed", "window": window})
            }
        }
    }
}

/// Detailed weight residency breakdown for [`Yue2Lm`] and [`crate::nar::Yue2Nar`] (`OPT-20`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Yue2WeightResidency {
    /// Trunk weights resident on the compute device (`embed_tokens` + `norm` + `lm_head`, plus
    /// `NarHeads` when reported by [`crate::nar::Yue2Nar::detailed_weight_residency`]).
    pub trunk_device_bytes: u64,
    /// Total host/storage bytes across all loaded MoT layers (AR + NAR paths).
    pub all_layers_bytes: u64,
    /// Peak decoder-layer bytes simultaneously materialized on the compute device
    /// (`all_layers_bytes` when resident; `max_chunk(min(window, num_layers) × active_path)` when
    /// host-streamed, since AR and NAR paths never execute concurrently).
    pub peak_window_layer_bytes: u64,
    /// Peak compute-device weight residency (`trunk_device_bytes + peak_window_layer_bytes`).
    pub peak_device_bytes: u64,
    /// Total host weight residency (`all_layers_bytes` + FP8 originals when host-streamed; FP8
    /// originals only when resident).
    pub host_bytes: u64,
    /// Active streaming window (`None` when resident).
    pub stream_window: Option<usize>,
    /// Number of decoder layers accounted for.
    pub num_layers: usize,
}

/// RAII device-synchronization guard for host-streamed layer forwards: synchronizes the device on
/// normal completion via [`Self::finish`] and on early error/panic drop so streamed window buffers
/// are reclaimed promptly.
struct StreamTeardown<'a> {
    device: &'a Device,
    finished: bool,
}

impl<'a> StreamTeardown<'a> {
    fn new(device: &'a Device) -> Self {
        Self {
            device,
            finished: false,
        }
    }

    fn finish(mut self) -> gen_core::Result<()> {
        self.finished = true;
        self.device
            .synchronize()
            .map_err(backend("layer stream teardown"))
    }
}

impl Drop for StreamTeardown<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.device.synchronize();
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LayerStreamTelemetry {
    pub(crate) windows_staged: usize,
    pub(crate) layers_staged: usize,
    pub(crate) max_simultaneous_layers: usize,
    pub(crate) max_simultaneous_bytes: u64,
}

#[cfg(test)]
thread_local! {
    static LAYER_STREAM_TELEMETRY: std::cell::RefCell<LayerStreamTelemetry> =
        std::cell::RefCell::new(LayerStreamTelemetry::default());
}

#[cfg(test)]
fn note_staged_window(staged: &[MotPath]) {
    let bytes: u64 = staged.iter().map(|p| p.bytes() as u64).sum();
    LAYER_STREAM_TELEMETRY.with(|t| {
        let mut s = t.borrow_mut();
        s.windows_staged += 1;
        s.layers_staged += staged.len();
        s.max_simultaneous_layers = s.max_simultaneous_layers.max(staged.len());
        s.max_simultaneous_bytes = s.max_simultaneous_bytes.max(bytes);
    });
}

#[cfg(test)]
pub(crate) fn take_layer_stream_telemetry() -> LayerStreamTelemetry {
    LAYER_STREAM_TELEMETRY.with(|t| std::mem::take(&mut *t.borrow_mut()))
}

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

    fn bytes_on(&self, backend: Backend, compute: DType) -> u64 {
        let dense: u64 = self
            .norms()
            .iter()
            .map(|t| (t.elem_count() * compute.size_in_bytes()) as u64)
            .sum();
        dense
            + self
                .projections()
                .iter()
                .map(|p| p.resident_bytes_on(backend, compute))
                .sum::<u64>()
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum LayerPathSlot {
    Ar,
    Nar,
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
    layer_residency: LayerResidency,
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
        Self::load_with_residency(dirs, paths, dtype, device, LayerResidency::Resident)
    }

    /// [`Yue2Lm::load`] under an explicit [`LayerResidency`] policy (`OPT-20`).
    ///
    /// Under [`LayerResidency::HostStreamed`], all MoT decoder layers are loaded straight onto
    /// `Device::Cpu` without allocating GPU layer storage, while `embed_tokens`, `norm`, and
    /// `lm_head` reside on `device`.
    pub fn load_with_residency(
        dirs: &SnapshotDirs,
        paths: MotPaths,
        dtype: DType,
        device: &Device,
        residency: LayerResidency,
    ) -> gen_core::Result<Self> {
        if let LayerResidency::HostStreamed { window: 0 } = residency {
            return Err(gen_core::Error::Unsupported(
                "yue2: host-streamed layer window must be >= 1".into(),
            ));
        }
        let opened = open_verified(dirs, dtype, device, None)?;
        Self::from_loader_with_residency(
            Yue2Config::from_json(&opened.config_json)?,
            &opened.loader,
            paths,
            opened.tier,
            residency,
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
        Self::from_var_builder_with_residency(config, vb, paths, LayerResidency::Resident)
    }

    #[cfg(test)]
    pub(crate) fn from_var_builder_with_residency(
        config: Yue2Config,
        vb: VarBuilder<'static>,
        paths: MotPaths,
        residency: LayerResidency,
    ) -> gen_core::Result<Self> {
        Self::from_loader_with_residency(
            config,
            &Loader::new(vb, None),
            paths,
            Tier::Bf16,
            residency,
        )
    }

    /// Build from a tier-aware [`Loader`] under an explicit [`LayerResidency`] policy (`OPT-20`).
    pub(crate) fn from_loader_with_residency(
        config: Yue2Config,
        w: &Loader,
        paths: MotPaths,
        tier: Tier,
        layer_residency: LayerResidency,
    ) -> gen_core::Result<Self> {
        if let LayerResidency::HostStreamed { window: 0 } = layer_residency {
            return Err(gen_core::Error::Unsupported(
                "yue2: host-streamed layer window must be >= 1".into(),
            ));
        }
        check_compute(w.dtype(), w.device())?;
        config.validate()?;
        let err = backend("load");
        let (h, v) = (config.hidden_size, config.vocab_size);
        let embed_tokens = w
            .tensor("model.embed_tokens.weight", (v, h))
            .map_err(&err)?;
        let layer_loader = if layer_residency.is_host_streamed() {
            w.on_device(&Device::Cpu)
        } else {
            w.clone()
        };
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let ar = MotPath {
                attn_norm: layer_loader
                    .tensor(&format!("{p}.input_layernorm.weight"), h)
                    .map_err(&err)?,
                attn: Attention::load(&layer_loader, &format!("{p}.self_attn"), &config)
                    .map_err(&err)?,
                mlp_norm: layer_loader
                    .tensor(&format!("{p}.post_attention_layernorm.weight"), h)
                    .map_err(&err)?,
                mlp: Mlp::load(&layer_loader, &format!("{p}.mlp"), &config).map_err(&err)?,
            };
            let nar = match paths {
                MotPaths::Ar => None,
                MotPaths::ArAndNar => Some(MotPath {
                    attn_norm: layer_loader
                        .tensor(&format!("{p}.nar_input_layernorm.weight"), h)
                        .map_err(&err)?,
                    attn: Attention::load(&layer_loader, &format!("{p}.nar_self_attn"), &config)
                        .map_err(&err)?,
                    mlp_norm: layer_loader
                        .tensor(&format!("{p}.nar_pre_mlp_layernorm.weight"), h)
                        .map_err(&err)?,
                    mlp: Mlp::load(&layer_loader, &format!("{p}.nar_mlp"), &config)
                        .map_err(&err)?,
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
            layer_residency,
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

    /// Active layer residency policy (`OPT-20`).
    pub fn layer_residency(&self) -> LayerResidency {
        self.layer_residency
    }

    /// Transition layer residency between [`LayerResidency::Resident`] and
    /// [`LayerResidency::HostStreamed`] (`OPT-20`).
    ///
    /// Refused while the experimental FP8 AR mode is active or when `window == 0`. If moving a
    /// layer mid-loop fails (e.g. device OOM), every already-moved path is rolled back to its
    /// prior device and `self.layer_residency` stays unchanged so no layers leak on device.
    pub fn set_layer_residency(&mut self, residency: LayerResidency) -> gen_core::Result<()> {
        if self.device.is_cpu() {
            return self.set_layer_residency_with(
                residency,
                false,
                |_, _, _| true,
                |_, _, path, _| path.to_device(&Device::Cpu),
            );
        }
        let device = self.device.clone();
        self.set_layer_residency_with(
            residency,
            true,
            |_, _, path| path.device().is_cpu(),
            |_, _, path, to_host| {
                let target = if to_host { &Device::Cpu } else { &device };
                path.to_device(target)
            },
        )
    }

    fn set_layer_residency_with<P, F>(
        &mut self,
        residency: LayerResidency,
        migrate_layers: bool,
        mut is_on_host: P,
        mut move_path: F,
    ) -> gen_core::Result<()>
    where
        P: FnMut(usize, LayerPathSlot, &MotPath) -> bool,
        F: FnMut(
            usize,
            LayerPathSlot,
            &MotPath,
            bool,
        ) -> candle_audio::candle_core::Result<MotPath>,
    {
        if let LayerResidency::HostStreamed { window: 0 } = residency {
            return Err(gen_core::Error::Unsupported(
                "yue2: host-streamed layer window must be >= 1".into(),
            ));
        }
        if residency.is_host_streamed() && self.fp8.is_some() {
            return Err(gen_core::Error::Unsupported(
                "yue2: host-streamed layer residency cannot be combined with experimental FP8 AR \
                 mode; restore BF16 AR weights first"
                    .into(),
            ));
        }
        if self.layer_residency == residency {
            return Ok(());
        }
        if migrate_layers {
            let err = backend("layer residency transition");
            let to_host = residency.is_host_streamed();
            let mut moved: Vec<(usize, LayerPathSlot)> = Vec::new();
            let migrate = (|| -> candle_audio::candle_core::Result<()> {
                for (idx, layer) in self.layers.iter_mut().enumerate() {
                    let ar_needs_move = if to_host {
                        !is_on_host(idx, LayerPathSlot::Ar, &layer.ar)
                    } else {
                        !self.ar_offloaded && is_on_host(idx, LayerPathSlot::Ar, &layer.ar)
                    };
                    if ar_needs_move {
                        layer.ar = move_path(idx, LayerPathSlot::Ar, &layer.ar, to_host)?;
                        moved.push((idx, LayerPathSlot::Ar));
                    }
                    if let Some(nar) = &mut layer.nar {
                        let nar_needs_move = if to_host {
                            !is_on_host(idx, LayerPathSlot::Nar, nar)
                        } else {
                            is_on_host(idx, LayerPathSlot::Nar, nar)
                        };
                        if nar_needs_move {
                            *nar = move_path(idx, LayerPathSlot::Nar, nar, to_host)?;
                            moved.push((idx, LayerPathSlot::Nar));
                        }
                    }
                }
                Ok(())
            })();
            if let Err(failure) = migrate {
                // Roll back already-moved paths in reverse order to their prior device (host when
                // restoring to `Resident` failed; compute device when offloading to `HostStreamed`
                // failed) so no layers remain leaked on device while `self.layer_residency` stays
                // at its previous value.
                for &(idx, slot) in moved.iter().rev() {
                    match slot {
                        LayerPathSlot::Ar => {
                            if let Ok(restored) =
                                move_path(idx, LayerPathSlot::Ar, &self.layers[idx].ar, !to_host)
                            {
                                self.layers[idx].ar = restored;
                            }
                        }
                        LayerPathSlot::Nar => {
                            if let Some(nar) = &mut self.layers[idx].nar {
                                if let Ok(restored) =
                                    move_path(idx, LayerPathSlot::Nar, nar, !to_host)
                                {
                                    *nar = restored;
                                }
                            }
                        }
                    }
                }
                let _ = self.device.synchronize();
                return Err(err(failure));
            }
        }
        self.layer_residency = residency;
        Ok(())
    }

    /// Builder form of [`Self::set_layer_residency`].
    pub fn with_layer_residency(mut self, residency: LayerResidency) -> gen_core::Result<Self> {
        self.set_layer_residency(residency)?;
        Ok(self)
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

    /// Detailed weight residency breakdown for this MoT (`OPT-20`).
    ///
    /// Under [`LayerResidency::HostStreamed`], `peak_device_bytes` accounts for the trunk on
    /// `self.device` plus the largest `window`-layer chunk of one active path (AR or NAR, which
    /// never execute concurrently), while `host_bytes` holds all decoder layers (plus any FP8
    /// originals).
    pub fn detailed_weight_residency(&self) -> Yue2WeightResidency {
        let dense = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
        let trunk_device_bytes =
            dense(&self.embed_tokens) + dense(&self.norm) + self.lm_head.resident_bytes();
        let all_layers_bytes: u64 = self
            .layers
            .iter()
            .map(|layer| {
                layer.ar.bytes() as u64 + layer.nar.as_ref().map_or(0, |n| n.bytes() as u64)
            })
            .sum();
        let fp8_host = self.fp8.as_ref().map_or(0, |f| f.original_bytes());
        match self.layer_residency {
            LayerResidency::Resident => Yue2WeightResidency {
                trunk_device_bytes,
                all_layers_bytes,
                peak_window_layer_bytes: all_layers_bytes,
                peak_device_bytes: trunk_device_bytes + all_layers_bytes,
                host_bytes: fp8_host,
                stream_window: None,
                num_layers: self.layers.len(),
            },
            LayerResidency::HostStreamed { window } => {
                let window = window.max(1);
                let target_backend = backend_of(&self.device);
                let mut peak_window_layer_bytes = 0u64;
                for chunk in self.layers.chunks(window) {
                    let ar_sum: u64 = chunk
                        .iter()
                        .map(|l| l.ar.bytes_on(target_backend, self.dtype))
                        .sum();
                    let nar_sum: u64 = chunk
                        .iter()
                        .map(|l| {
                            l.nar
                                .as_ref()
                                .map_or(0, |n| n.bytes_on(target_backend, self.dtype))
                        })
                        .sum();
                    peak_window_layer_bytes = peak_window_layer_bytes.max(ar_sum.max(nar_sum));
                }
                Yue2WeightResidency {
                    trunk_device_bytes,
                    all_layers_bytes,
                    peak_window_layer_bytes,
                    peak_device_bytes: trunk_device_bytes + peak_window_layer_bytes,
                    host_bytes: all_layers_bytes + fp8_host,
                    stream_window: Some(window),
                    num_layers: self.layers.len(),
                }
            }
        }
    }

    /// Measured resident weight bytes of this model (both paths, embedding, norms, `lm_head`; the
    /// NAR heads are counted by [`crate::nar::Yue2Nar::weight_residency`]). Under
    /// [`LayerResidency::HostStreamed`], `device_bytes` is the peak device weight residency
    /// (`trunk + window × active_path`) and `host_bytes` holds the host-resident layers (plus any
    /// CPU-held BF16 originals while the FP8 AR mode is active).
    pub fn weight_residency(&self) -> Residency {
        let d = self.detailed_weight_residency();
        Residency {
            device_bytes: d.peak_device_bytes,
            host_bytes: d.host_bytes,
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
            // In host-streamed mode, decoder layers remain permanently host-resident on CPU.
            if !self.layer_residency.is_host_streamed() {
                for layer in &mut self.layers {
                    if !layer.ar.device().same_device(&device) {
                        layer.ar = layer.ar.to_device(&device).map_err(&err)?;
                    }
                }
            }
        }
        self.ar_offloaded = false;
        Ok(())
    }

    /// Iterate over every layer's AR [`MotPath`], staging `window` layers onto `self.device` at a
    /// time under [`LayerResidency::HostStreamed`] and dropping each window before the next.
    pub(crate) fn for_each_ar_path(
        &self,
        mut f: impl FnMut(usize, &MotPath) -> gen_core::Result<()>,
    ) -> gen_core::Result<()> {
        match self.layer_residency {
            LayerResidency::Resident => {
                for (i, layer) in self.layers.iter().enumerate() {
                    f(i, &layer.ar)?;
                }
                Ok(())
            }
            LayerResidency::HostStreamed { window } => {
                let window = window.max(1);
                let teardown = StreamTeardown::new(&self.device);
                let err = backend("stage AR layer");
                for (chunk_idx, chunk) in self.layers.chunks(window).enumerate() {
                    let base = chunk_idx * window;
                    let mut staged = Vec::with_capacity(chunk.len());
                    for layer in chunk {
                        staged.push(layer.ar.to_device(&self.device).map_err(&err)?);
                    }
                    #[cfg(test)]
                    note_staged_window(&staged);
                    for (offset, path) in staged.iter().enumerate() {
                        f(base + offset, path)?;
                    }
                    drop(staged);
                }
                teardown.finish()
            }
        }
    }

    /// Iterate over every layer's NAR [`MotPath`], staging `window` layers onto `self.device` at a
    /// time under [`LayerResidency::HostStreamed`] and dropping each window before the next.
    pub(crate) fn for_each_nar_path(
        &self,
        mut f: impl FnMut(usize, &MotPath) -> gen_core::Result<()>,
    ) -> gen_core::Result<()> {
        let missing = || {
            gen_core::Error::Msg("YuE2 acoustic: the model was loaded without the NAR path".into())
        };
        match self.layer_residency {
            LayerResidency::Resident => {
                for (i, layer) in self.layers.iter().enumerate() {
                    let p = layer.nar.as_ref().ok_or_else(missing)?;
                    f(i, p)?;
                }
                Ok(())
            }
            LayerResidency::HostStreamed { window } => {
                let window = window.max(1);
                let teardown = StreamTeardown::new(&self.device);
                let err = backend("stage NAR layer");
                for (chunk_idx, chunk) in self.layers.chunks(window).enumerate() {
                    let base = chunk_idx * window;
                    let mut staged = Vec::with_capacity(chunk.len());
                    for layer in chunk {
                        let nar = layer.nar.as_ref().ok_or_else(missing)?;
                        staged.push(nar.to_device(&self.device).map_err(&err)?);
                    }
                    #[cfg(test)]
                    note_staged_window(&staged);
                    for (offset, path) in staged.iter().enumerate() {
                        f(base + offset, path)?;
                    }
                    drop(staged);
                }
                teardown.finish()
            }
        }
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
        self.for_each_ar_path(|i, p| {
            let normed = rms_norm(&x, &p.attn_norm, self.config.rms_norm_eps).map_err(&err)?;
            let (q, k, v) = p.attn.project_qkv(&normed, &cos, &sin)?;
            let (keys, values) = cache.update(i, &k, &v).map_err(backend("kv cache"))?;
            let attn = sdpa_gqa(&q, &keys, &values, p.attn.scale(), AttnMask::Causal)
                .map_err(backend("attention"))?;
            x = (&x + p.attn.project_out(&attn)?).map_err(&err)?;
            let normed = rms_norm(&x, &p.mlp_norm, self.config.rms_norm_eps).map_err(&err)?;
            x = (&x + p.mlp.forward(&normed)?).map_err(&err)?;
            Ok(())
        })?;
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
        self.for_each_ar_path(|i, p| {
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
            x = (&x + p.attn.project_out(&attn)?).map_err(&err)?;
            let normed = rms_norm(&x, &p.mlp_norm, self.config.rms_norm_eps).map_err(&err)?;
            x = (&x + p.mlp.forward(&normed)?).map_err(&err)?;
            Ok(())
        })?;
        let last = rms_norm(&x, &self.norm, self.config.rms_norm_eps).map_err(&err)?;
        note_ar_proj_call();
        let logits = self
            .lm_head
            .forward(&last, None)
            .map_err(backend("lm_head"))?;
        logits.squeeze(1).map_err(err)
    }

    /// Geometry of one YuE2 AR decode session for E11 droppable-rung CUDA-graph workspace pricing
    /// (`OPT-19`, `SW-7446`).
    pub fn cuda_graph_geometry(&self, capacity: usize, cfg_branches: usize) -> CudaGraphGeometry {
        CudaGraphGeometry {
            num_layers: self.config.num_hidden_layers,
            hidden_size: self.config.hidden_size as u64,
            intermediate_size: self.config.intermediate_size as u64,
            query_heads: self.config.num_attention_heads as u64,
            head_dim: self.config.head_dim as u64,
            vocab_size: self.config.vocab_size as u64,
            staged_vocab_size: self.config.vocab_size as u64,
            element_bytes: self.dtype.size_in_bytes() as u64,
            capacity: capacity as u64,
            batch_rows_per_shape: cfg_branches.max(1) as u64,
            captured_shapes: 1,
        }
    }

    /// Model-specific capture blocker, or `None` when this [`Yue2Lm`] instance can record a
    /// capture-safe AR decode step (`OPT-19`).
    pub fn cuda_graph_blocker(&self) -> Option<&'static str> {
        if self.ar_offloaded {
            return Some("ar_offloaded");
        }
        if self.layer_residency.is_host_streamed() {
            return Some("host_streamed");
        }
        if self.fp8.is_some() {
            return Some("fp8_ar_host_quant");
        }
        if !candle_quant_kernels::decode_attention::served_dtype(self.dtype) {
            return Some("decode_attention_dtype");
        }
        if self.config.head_dim > candle_quant_kernels::DECODE_ATTN_MAX_HEAD_DIM {
            return Some("decode_attention_head_dim");
        }
        if candle_quant_kernels::decode_attention::available(&self.device).is_err() {
            return Some("decode_attention_unavailable");
        }
        None
    }

    /// Plan whether to engage CUDA-graph AR decode as an E11 `equiv-speed-droppable` rung for a
    /// session with KV `capacity` and `cfg_branches` (`1` or `2`).
    ///
    /// Skips cleanly with zero workspace bytes under [`LayerResidency::HostStreamed`], off-CUDA
    /// (CPU/Metal), when `policy == CudaGraphPolicy::Disabled`, when the process switch disables
    /// CUDA graphs, when experimental FP8 AR is active, or when available VRAM headroom is below
    /// the priced graph workspace.
    pub fn plan_cuda_graph_decode(
        &self,
        capacity: usize,
        cfg_branches: usize,
        policy: CudaGraphPolicy,
        available_budget_bytes: Option<u64>,
    ) -> CudaGraphPlan {
        let on_cuda = cfg!(feature = "cuda") && self.device.is_cuda();
        let process_switch_enabled = candle_llm::decode::cuda_graphs_default_for(on_cuda);
        let budget = effective_cuda_graph_budget(&self.device, available_budget_bytes);
        self.plan_cuda_graph_decode_for_target(
            capacity,
            cfg_branches,
            policy,
            budget,
            on_cuda,
            process_switch_enabled,
        )
    }

    /// Target-parameterized planner seam used by [`Self::plan_cuda_graph_decode`] and portable
    /// CPU tests verifying CUDA-target budget and eligibility gates without GPU hardware.
    pub(crate) fn plan_cuda_graph_decode_for_target(
        &self,
        capacity: usize,
        cfg_branches: usize,
        policy: CudaGraphPolicy,
        available_budget_bytes: Option<u64>,
        on_cuda: bool,
        process_switch_enabled: bool,
    ) -> CudaGraphPlan {
        let model_blocker = if on_cuda {
            if self.ar_offloaded {
                Some("ar_offloaded")
            } else if self.fp8.is_some() {
                Some("fp8_ar_host_quant")
            } else if !candle_quant_kernels::decode_attention::served_dtype(self.dtype) {
                Some("decode_attention_dtype")
            } else if self.config.head_dim > candle_quant_kernels::DECODE_ATTN_MAX_HEAD_DIM {
                Some("decode_attention_head_dim")
            } else if self.device.is_cuda()
                && candle_quant_kernels::decode_attention::available(&self.device).is_err()
            {
                Some("decode_attention_unavailable")
            } else {
                None
            }
        } else {
            self.cuda_graph_blocker()
        };
        plan_cuda_graph_decode(&CudaGraphPlanRequest {
            policy,
            on_cuda,
            optimized_composition: self.layer_residency.is_host_streamed(),
            process_switch_enabled,
            model_blocker,
            available_budget_bytes,
            geometry: self.cuda_graph_geometry(capacity, cfg_branches),
        })
    }

    /// Lift this model's RoPE inverse frequencies onto `&self.device` for device-position AR
    /// decode steps. Only constructed when CUDA-graph decode is engaged (zero bytes when skipped).
    pub(crate) fn device_rope(&self) -> candle_llm::error::Result<DeviceRope> {
        DeviceRope::new(&self.rope, &self.device)
    }

    /// Capture-safe `B=1` single-token AR decode step reading all positions from device-staged
    /// buffers (`DevicePositions` + `DeviceRope` + `StaticKvCache::update_at` +
    /// `candle_quant_kernels::decode_attention`). Returns `[1, vocab]` logits in `self.dtype`.
    pub(crate) fn decode_device_step(
        &self,
        ids: &Tensor,
        cache: &mut StaticKvCache,
        positions: &DevicePositions,
        device_rope: &DeviceRope,
    ) -> candle_llm::error::Result<Tensor> {
        if self.ar_offloaded {
            return Err(candle_llm::error::Error::Msg(
                "YuE2 forward: the AR path is offloaded".into(),
            ));
        }
        if self.layer_residency.is_host_streamed() {
            return Err(candle_llm::error::Error::Unsupported(
                "YuE2 device-positions step requires resident layers".into(),
            ));
        }
        if self.fp8.is_some() {
            return Err(candle_llm::error::Error::Unsupported(
                "YuE2 device-positions step is disabled under experimental FP8 AR".into(),
            ));
        }
        let mut x = embed(&self.embed_tokens, ids)?;
        let pos = positions.rope_positions(1)?;
        let (cos, sin) = device_rope.cos_sin(&pos, self.dtype)?;
        let start = positions.start()?;
        for (i, layer) in self.layers.iter().enumerate() {
            let p = &layer.ar;
            let normed = rms_norm(&x, &p.attn_norm, self.config.rms_norm_eps)?;
            let (q, k, v) = p
                .attn
                .project_qkv(&normed, &cos, &sin)
                .map_err(gen_err_to_llm)?;
            let (k_buf, v_buf) = cache.update_at(i, &k, &v, &start)?;
            let attn = candle_quant_kernels::decode_attention(
                &q,
                &k_buf,
                &v_buf,
                &start,
                DecodeAttnSpec {
                    scale: p.attn.scale(),
                    softcap: None,
                    window: None,
                },
            )?;
            let out = p.attn.project_out(&attn).map_err(gen_err_to_llm)?;
            x = (&x + out)?;
            let normed = rms_norm(&x, &p.mlp_norm, self.config.rms_norm_eps)?;
            let mlp_out = p.mlp.forward(&normed).map_err(gen_err_to_llm)?;
            x = (&x + mlp_out)?;
        }
        let last = rms_norm(&x, &self.norm, self.config.rms_norm_eps)?;
        note_ar_proj_call();
        let logits = self.lm_head.forward(&last, None)?;
        Ok(logits.squeeze(1)?)
    }

    /// Capture-safe batched `B=2` CFG single-token AR decode step reusing the two existing `B=1`
    /// `StaticKvCache`s (`SW-7445` composition) with zero extra KV allocation or padding.
    ///
    /// `ids` is `[1, 1]` `u32` (replicated on-device to `[2, 1]`), `cfg_rope_pos` is `[2]` `f32`
    /// (`[pos_offset, neg_offset]`) staged outside capture. Returns `[2, vocab]` logits in
    /// `self.dtype` (row 0 = conditional, row 1 = unconditional).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_cfg_device_step(
        &self,
        ids: &Tensor,
        positive: &mut StaticKvCache,
        negative: &mut StaticKvCache,
        pos_positions: &DevicePositions,
        neg_positions: &DevicePositions,
        cfg_rope_pos: &Tensor,
        device_rope: &DeviceRope,
    ) -> candle_llm::error::Result<Tensor> {
        if self.ar_offloaded {
            return Err(candle_llm::error::Error::Msg(
                "YuE2 forward: the AR path is offloaded".into(),
            ));
        }
        if self.layer_residency.is_host_streamed() {
            return Err(candle_llm::error::Error::Unsupported(
                "YuE2 CFG device-positions step requires resident layers".into(),
            ));
        }
        if self.fp8.is_some() {
            return Err(candle_llm::error::Error::Unsupported(
                "YuE2 CFG device-positions step is disabled under experimental FP8 AR".into(),
            ));
        }
        let input = ids.repeat((2, 1))?;
        let mut x = embed(&self.embed_tokens, &input)?;
        let (cos, sin) = device_rope.cos_sin(cfg_rope_pos, self.dtype)?;
        let shape = (2, 1, self.config.head_dim);
        let (cos, sin) = (cos.reshape(shape)?, sin.reshape(shape)?);
        let pos_start = pos_positions.start()?;
        let neg_start = neg_positions.start()?;
        for (i, layer) in self.layers.iter().enumerate() {
            let p = &layer.ar;
            let normed = rms_norm(&x, &p.attn_norm, self.config.rms_norm_eps)?;
            let (q, k, v) = p
                .attn
                .project_qkv(&normed, &cos, &sin)
                .map_err(gen_err_to_llm)?;
            let spec = DecodeAttnSpec {
                scale: p.attn.scale(),
                softcap: None,
                window: None,
            };

            let q_pos = q.narrow(0, 0, 1)?.contiguous()?;
            let k_pos = k.narrow(0, 0, 1)?;
            let v_pos = v.narrow(0, 0, 1)?;
            let (pos_k, pos_v) = positive.update_at(i, &k_pos, &v_pos, &pos_start)?;
            let attn_pos =
                candle_quant_kernels::decode_attention(&q_pos, &pos_k, &pos_v, &pos_start, spec)?;

            let q_neg = q.narrow(0, 1, 1)?.contiguous()?;
            let k_neg = k.narrow(0, 1, 1)?;
            let v_neg = v.narrow(0, 1, 1)?;
            let (neg_k, neg_v) = negative.update_at(i, &k_neg, &v_neg, &neg_start)?;
            let attn_neg =
                candle_quant_kernels::decode_attention(&q_neg, &neg_k, &neg_v, &neg_start, spec)?;

            let attn = Tensor::cat(&[&attn_pos, &attn_neg], 0)?;
            let out = p.attn.project_out(&attn).map_err(gen_err_to_llm)?;
            x = (&x + out)?;
            let normed = rms_norm(&x, &p.mlp_norm, self.config.rms_norm_eps)?;
            let mlp_out = p.mlp.forward(&normed).map_err(gen_err_to_llm)?;
            x = (&x + mlp_out)?;
        }
        let last = rms_norm(&x, &self.norm, self.config.rms_norm_eps)?;
        note_ar_proj_call();
        let logits = self.lm_head.forward(&last, None)?;
        Ok(logits.squeeze(1)?)
    }
}

fn gen_err_to_llm(e: gen_core::Error) -> candle_llm::error::Error {
    match e {
        gen_core::Error::Unsupported(m) => candle_llm::error::Error::Unsupported(m),
        gen_core::Error::Canceled => candle_llm::error::Error::Canceled,
        other => candle_llm::error::Error::Msg(other.to_string()),
    }
}

/// Resolve effective available VRAM headroom for the droppable CUDA-graph rung: an explicit
/// caller budget wins, else the tighter of `SCENEWORKS_LLM_AVAILABLE_MEMORY_BYTES` and live CUDA
/// free memory (`None` when neither constrains the run).
fn effective_cuda_graph_budget(device: &Device, explicit: Option<u64>) -> Option<u64> {
    if explicit.is_some() {
        return explicit;
    }
    let override_bytes = candle_llm::core_llm::operational_memory_override()
        .ok()
        .flatten();
    #[cfg(feature = "cuda")]
    let live_free = if device.is_cuda() {
        device.as_cuda_device().ok().and_then(|d| {
            let stream = d.cuda_stream();
            let context = stream.context();
            context.bind_to_thread().ok()?;
            let (free, _total) = context.mem_get_info().ok()?;
            Some((free as u64).saturating_sub(256 * 1024 * 1024))
        })
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let live_free: Option<u64> = {
        let _ = device;
        None
    };
    match (override_bytes, live_free) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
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
        model_on_with_residency(paths, device, dtype, LayerResidency::Resident)
    }

    pub(crate) fn model_on_with_residency(
        paths: MotPaths,
        device: &Device,
        dtype: DType,
        residency: LayerResidency,
    ) -> Yue2Lm {
        let cfg = config();
        let vb = VarBuilder::from_tensors(tensors(&cfg), dtype, device);
        Yue2Lm::from_var_builder_with_residency(cfg, vb, paths, residency)
            .expect("synthetic YuE2 loads")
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

    /// OPT-20 (SW-7447): non-inference validation & weight-residency accounting for YuE2 MoT
    /// layer streaming. Zero forward/decode compute runs here.
    #[test]
    fn layer_residency_validates_window_and_tracks_one_layer_peak_without_inference() {
        assert_eq!(LayerResidency::default(), LayerResidency::Resident);
        assert_eq!(LayerResidency::Resident.window(), None);
        assert!(!LayerResidency::Resident.is_host_streamed());
        assert_eq!(LayerResidency::SINGLE_LAYER.window(), Some(1));
        assert!(LayerResidency::SINGLE_LAYER.is_host_streamed());
        assert!(matches!(
            LayerResidency::host_streamed(0),
            Err(gen_core::Error::Unsupported(_))
        ));

        let resident = synthetic::model(MotPaths::ArAndNar);
        let mut streamed = synthetic::model_on_with_residency(
            MotPaths::ArAndNar,
            &Device::Cpu,
            DType::F32,
            LayerResidency::SINGLE_LAYER,
        );
        let res_d = resident.detailed_weight_residency();
        let str_d = streamed.detailed_weight_residency();
        let single_path_bytes = resident.layers()[0].ar.bytes() as u64;

        assert_eq!(res_d.stream_window, None);
        assert_eq!(res_d.host_bytes, 0);
        assert_eq!(
            res_d.peak_device_bytes,
            res_d.trunk_device_bytes + res_d.all_layers_bytes
        );

        assert_eq!(str_d.stream_window, Some(1));
        assert_eq!(str_d.trunk_device_bytes, res_d.trunk_device_bytes);
        assert_eq!(str_d.all_layers_bytes, res_d.all_layers_bytes);
        assert_eq!(str_d.host_bytes, res_d.all_layers_bytes);
        assert_eq!(str_d.peak_window_layer_bytes, single_path_bytes);
        assert_eq!(
            str_d.peak_device_bytes,
            str_d.trunk_device_bytes + single_path_bytes
        );
        assert!(str_d.peak_device_bytes < res_d.peak_device_bytes);
        assert_eq!(
            streamed.weight_residency(),
            Residency {
                device_bytes: str_d.peak_device_bytes,
                host_bytes: str_d.host_bytes,
            }
        );

        // Transitioning window size & toggling AR offload keeps host-streamed residency intact.
        assert!(matches!(
            streamed.set_layer_residency(LayerResidency::HostStreamed { window: 0 }),
            Err(gen_core::Error::Unsupported(_))
        ));
        streamed
            .set_layer_residency(LayerResidency::HostStreamed { window: 2 })
            .unwrap();
        assert_eq!(
            streamed.detailed_weight_residency().peak_window_layer_bytes,
            single_path_bytes * 2
        );
        streamed.offload_ar().unwrap();
        assert!(streamed.ar_offloaded());
        streamed.restore_ar().unwrap();
        assert!(!streamed.ar_offloaded());
        assert_eq!(
            streamed.layer_residency(),
            LayerResidency::HostStreamed { window: 2 }
        );
    }

    /// OPT-20 (SW-7447) AC1: host-streamed YuE2 MoT decode (both B=1 prefill/decode and SW-7445
    /// batched B=2 CFG `decode_cfg`) matches resident logits across 1-layer and 2-layer windows,
    /// stages each AR layer once per CFG step, never stages more than `window` layers at once,
    /// and drops peak device weight residency to 1 active layer path plus trunk.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn streamed_mot_decode_and_batched_cfg_match_resident_with_one_layer_peak() {
        let resident = synthetic::model(MotPaths::ArAndNar);
        let res_wr = resident.detailed_weight_residency();
        let layers = resident.config().num_hidden_layers;
        let single_ar_bytes = resident.layers()[0].ar.bytes() as u64;
        let projs_per_forward = layers * 7 + 1;
        let steps = [151_852u32, 151_855, 151_860];

        for window in [1usize, 2] {
            let streamed = synthetic::model_on_with_residency(
                MotPaths::ArAndNar,
                &Device::Cpu,
                DType::F32,
                LayerResidency::HostStreamed { window },
            );
            let wr = streamed.detailed_weight_residency();
            assert_eq!(wr.stream_window, Some(window));
            assert_eq!(
                wr.peak_window_layer_bytes,
                single_ar_bytes * (window.min(layers) as u64)
            );
            assert_eq!(
                wr.peak_device_bytes,
                wr.trunk_device_bytes + wr.peak_window_layer_bytes
            );
            assert!(
                wr.peak_device_bytes < res_wr.peak_device_bytes,
                "window={window}: streamed peak {} must be below resident {}",
                wr.peak_device_bytes,
                res_wr.peak_device_bytes
            );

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

                let mut res_pos = resident.new_cache(pos_cap).unwrap();
                let mut res_neg = resident.new_cache(neg_cap).unwrap();
                let mut str_pos = streamed.new_cache(pos_cap).unwrap();
                let mut str_neg = streamed.new_cache(neg_cap).unwrap();

                let _ = take_layer_stream_telemetry();
                let res_p0 = resident
                    .prefill(pos_prefix, &mut res_pos, || Ok(()))
                    .unwrap();
                let res_n0 = resident
                    .prefill(neg_prefix, &mut res_neg, || Ok(()))
                    .unwrap();
                assert_eq!(
                    take_layer_stream_telemetry().windows_staged,
                    0,
                    "resident forwards must not stage windows"
                );

                let str_p0 = streamed
                    .prefill(pos_prefix, &mut str_pos, || Ok(()))
                    .unwrap();
                let prefill_t = take_layer_stream_telemetry();
                assert_eq!(prefill_t.windows_staged, layers.div_ceil(window));
                assert_eq!(prefill_t.layers_staged, layers);
                assert!(prefill_t.max_simultaneous_layers <= window);
                assert_eq!(prefill_t.max_simultaneous_bytes, wr.peak_window_layer_bytes);

                let str_n0 = streamed
                    .prefill(neg_prefix, &mut str_neg, || Ok(()))
                    .unwrap();
                let _ = take_layer_stream_telemetry();

                assert!(
                    max_abs(&to_vec(&str_p0), &to_vec(&res_p0)) < 1e-4,
                    "window={window}: streamed pos prefill diverged"
                );
                assert!(
                    max_abs(&to_vec(&str_n0), &to_vec(&res_n0)) < 1e-4,
                    "window={window}: streamed neg prefill diverged"
                );

                // Batched B=2 CFG decode under host-streamed layers!
                for &tok in &steps {
                    let res_cfg = resident
                        .decode_cfg(tok, &mut res_pos, &mut res_neg)
                        .unwrap();

                    let _ = take_layer_stream_telemetry();
                    let proj_before = ar_proj_call_count();
                    let str_cfg = streamed
                        .decode_cfg(tok, &mut str_pos, &mut str_neg)
                        .unwrap();
                    let proj_delta = ar_proj_call_count() - proj_before;
                    let step_t = take_layer_stream_telemetry();

                    assert_eq!(
                        proj_delta, projs_per_forward,
                        "window={window}: batched CFG decode must read each AR projection once"
                    );
                    assert_eq!(
                        step_t.layers_staged, layers,
                        "window={window}: batched CFG decode must stage each AR layer once for both branches"
                    );
                    assert_eq!(step_t.windows_staged, layers.div_ceil(window));
                    assert!(step_t.max_simultaneous_layers <= window);
                    assert_eq!(step_t.max_simultaneous_bytes, wr.peak_window_layer_bytes);

                    let d = max_abs(
                        &to_vec(&str_cfg.flatten_all().unwrap()),
                        &to_vec(&res_cfg.flatten_all().unwrap()),
                    );
                    assert!(
                        d < 1e-4,
                        "window={window}: streamed batched CFG logits diverged (max |Δ|={d})"
                    );
                }

                // Also verify plain B=1 decode step parity after prefill.
                let mut res_b1 = resident.new_cache(pos_cap).unwrap();
                let mut str_b1 = streamed.new_cache(pos_cap).unwrap();
                resident
                    .prefill(pos_prefix, &mut res_b1, || Ok(()))
                    .unwrap();
                streamed
                    .prefill(pos_prefix, &mut str_b1, || Ok(()))
                    .unwrap();
                let _ = take_layer_stream_telemetry();
                let r1 = resident.decode(steps[0], &mut res_b1).unwrap();
                let s1 = streamed.decode(steps[0], &mut str_b1).unwrap();
                let b1_t = take_layer_stream_telemetry();
                assert_eq!(b1_t.layers_staged, layers);
                assert!(b1_t.max_simultaneous_layers <= window);
                assert!(max_abs(&to_vec(&s1), &to_vec(&r1)) < 1e-4);
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED model::tests::streamed_mot_decode_and_batched_cfg_match_resident_with_one_layer_peak"
        );
    }

    #[test]
    fn set_layer_residency_rolls_back_moved_layers_on_mid_loop_failure() {
        use std::cell::RefCell;
        use std::collections::HashMap;

        // 1. HostStreamed -> Resident failing mid-loop (simulated device OOM on layer 1 NAR):
        //    layers 0 AR, 0 NAR, 1 AR must all be rolled back in reverse order to host while
        //    `layer_residency()` stays `HostStreamed`.
        let mut lm = synthetic::model_on_with_residency(
            MotPaths::ArAndNar,
            &Device::Cpu,
            DType::F32,
            LayerResidency::SINGLE_LAYER,
        );
        let layers = lm.layers().len();
        assert_eq!(layers, 2);
        let on_host = RefCell::new(HashMap::from([
            ((0usize, LayerPathSlot::Ar), true),
            ((0usize, LayerPathSlot::Nar), true),
            ((1usize, LayerPathSlot::Ar), true),
            ((1usize, LayerPathSlot::Nar), true),
        ]));
        let events = RefCell::new(Vec::<(usize, LayerPathSlot, bool)>::new());

        let err = lm
            .set_layer_residency_with(
                LayerResidency::Resident,
                true,
                |idx, slot, _| on_host.borrow()[&(idx, slot)],
                |idx, slot, path, to_host| {
                    if !to_host && (idx, slot) == (1, LayerPathSlot::Nar) {
                        return Err(candle_audio::candle_core::Error::Msg(
                            "simulated device OOM".into(),
                        ));
                    }
                    on_host.borrow_mut().insert((idx, slot), to_host);
                    events.borrow_mut().push((idx, slot, to_host));
                    path.to_device(&Device::Cpu)
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("simulated device OOM"), "{err}");
        assert_eq!(lm.layer_residency(), LayerResidency::SINGLE_LAYER);
        assert!(
            on_host.borrow().values().all(|&host| host),
            "every already-moved path must be rolled back to host: {:?}",
            on_host.borrow()
        );
        assert_eq!(
            *events.borrow(),
            vec![
                (0, LayerPathSlot::Ar, false),
                (0, LayerPathSlot::Nar, false),
                (1, LayerPathSlot::Ar, false),
                // Reverse-order rollback back to host:
                (1, LayerPathSlot::Ar, true),
                (0, LayerPathSlot::Nar, true),
                (0, LayerPathSlot::Ar, true),
            ]
        );

        // 2. HostStreamed -> Resident with `ar_offloaded = true` failing on layer 1 NAR:
        //    AR paths are skipped; layer 0 NAR rolls back to host.
        lm.ar_offloaded = true;
        events.borrow_mut().clear();
        let err = lm
            .set_layer_residency_with(
                LayerResidency::Resident,
                true,
                |idx, slot, _| on_host.borrow()[&(idx, slot)],
                |idx, slot, path, to_host| {
                    if !to_host && (idx, slot) == (1, LayerPathSlot::Nar) {
                        return Err(candle_audio::candle_core::Error::Msg(
                            "simulated device OOM".into(),
                        ));
                    }
                    on_host.borrow_mut().insert((idx, slot), to_host);
                    events.borrow_mut().push((idx, slot, to_host));
                    path.to_device(&Device::Cpu)
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("simulated device OOM"), "{err}");
        assert_eq!(lm.layer_residency(), LayerResidency::SINGLE_LAYER);
        assert!(on_host.borrow().values().all(|&host| host));
        assert_eq!(
            *events.borrow(),
            vec![
                (0, LayerPathSlot::Nar, false),
                (0, LayerPathSlot::Nar, true)
            ]
        );

        // 3. Resident -> HostStreamed failing mid-loop on layer 1 AR:
        //    layer 0 AR and 0 NAR roll back to compute device while residency stays `Resident`.
        let mut resident = synthetic::model_on_with_residency(
            MotPaths::ArAndNar,
            &Device::Cpu,
            DType::F32,
            LayerResidency::Resident,
        );
        let res_on_host = RefCell::new(HashMap::from([
            ((0usize, LayerPathSlot::Ar), false),
            ((0usize, LayerPathSlot::Nar), false),
            ((1usize, LayerPathSlot::Ar), false),
            ((1usize, LayerPathSlot::Nar), false),
        ]));
        let res_events = RefCell::new(Vec::<(usize, LayerPathSlot, bool)>::new());
        let err = resident
            .set_layer_residency_with(
                LayerResidency::SINGLE_LAYER,
                true,
                |idx, slot, _| res_on_host.borrow()[&(idx, slot)],
                |idx, slot, path, to_host| {
                    if to_host && (idx, slot) == (1, LayerPathSlot::Ar) {
                        return Err(candle_audio::candle_core::Error::Msg(
                            "simulated host copy failure".into(),
                        ));
                    }
                    res_on_host.borrow_mut().insert((idx, slot), to_host);
                    res_events.borrow_mut().push((idx, slot, to_host));
                    path.to_device(&Device::Cpu)
                },
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("simulated host copy failure"),
            "{err}"
        );
        assert_eq!(resident.layer_residency(), LayerResidency::Resident);
        assert!(
            res_on_host.borrow().values().all(|&host| !host),
            "every offloaded path must be rolled back to compute device: {:?}",
            res_on_host.borrow()
        );
        assert_eq!(
            *res_events.borrow(),
            vec![
                (0, LayerPathSlot::Ar, true),
                (0, LayerPathSlot::Nar, true),
                (0, LayerPathSlot::Nar, false),
                (0, LayerPathSlot::Ar, false),
            ]
        );
    }

    /// OPT-19 (SW-7446) AC2: E11 droppable-rung CUDA-graph planning engages in the CUDA resident
    /// anchor when VRAM headroom covers the priced workspace, and skips cleanly with zero
    /// workspace bytes under `HostStreamed`, tight budget, explicit opt-out, process switch off,
    /// off-CUDA, or AR offload. Weights-free (zero forward compute).
    #[test]
    fn cuda_graph_plan_engages_resident_cuda_and_skips_streamed_budget_and_off_cuda() {
        use candle_audio::cuda_graph::{CudaGraphPolicy, CudaGraphSkipReason};

        let mut resident = synthetic::model(MotPaths::Ar);
        // Live CPU device always skips with zero workspace bytes.
        let live_cpu = resident.plan_cuda_graph_decode(64, 2, CudaGraphPolicy::Auto, None);
        assert!(!live_cpu.engaged());
        assert_eq!(live_cpu.workspace_bytes(), 0);
        assert_eq!(live_cpu.skip_reason(), Some(CudaGraphSkipReason::OffCuda));

        for cfg_branches in [1usize, 2] {
            let engaged = resident.plan_cuda_graph_decode_for_target(
                64,
                cfg_branches,
                CudaGraphPolicy::Auto,
                Some(256 * 1024 * 1024),
                true,
                true,
            );
            assert!(engaged.engaged(), "branches={cfg_branches}");
            let required = engaged.workspace_bytes();
            assert!(required > 0);
            assert_eq!(engaged.skip_reason(), None);

            // Exact budget engages; 1 byte short skips with zero workspace bytes.
            let exact = resident.plan_cuda_graph_decode_for_target(
                64,
                cfg_branches,
                CudaGraphPolicy::Auto,
                Some(required),
                true,
                true,
            );
            assert!(exact.engaged());
            let tight = resident.plan_cuda_graph_decode_for_target(
                64,
                cfg_branches,
                CudaGraphPolicy::Auto,
                Some(required - 1),
                true,
                true,
            );
            assert!(!tight.engaged());
            assert_eq!(tight.workspace_bytes(), 0);
            assert_eq!(
                tight.skip_reason(),
                Some(CudaGraphSkipReason::InsufficientBudget {
                    required_bytes: required,
                    available_bytes: required - 1,
                })
            );

            // Explicit opt-out skips with zero workspace bytes.
            let disabled = resident.plan_cuda_graph_decode_for_target(
                64,
                cfg_branches,
                CudaGraphPolicy::Disabled,
                Some(256 * 1024 * 1024),
                true,
                true,
            );
            assert!(!disabled.engaged());
            assert_eq!(disabled.workspace_bytes(), 0);
            assert_eq!(
                disabled.skip_reason(),
                Some(CudaGraphSkipReason::ExplicitlyDisabled)
            );

            // Process switch off skips with zero workspace bytes.
            let switch_off = resident.plan_cuda_graph_decode_for_target(
                64,
                cfg_branches,
                CudaGraphPolicy::Auto,
                Some(256 * 1024 * 1024),
                true,
                false,
            );
            assert!(!switch_off.engaged());
            assert_eq!(switch_off.workspace_bytes(), 0);
            assert_eq!(
                switch_off.skip_reason(),
                Some(CudaGraphSkipReason::ProcessSwitchDisabled)
            );
        }

        // AR offloaded to host blocks capture with zero workspace bytes.
        resident.ar_offloaded = true;
        let offloaded = resident.plan_cuda_graph_decode_for_target(
            64,
            1,
            CudaGraphPolicy::Auto,
            Some(256 * 1024 * 1024),
            true,
            true,
        );
        assert!(!offloaded.engaged());
        assert_eq!(offloaded.workspace_bytes(), 0);
        assert_eq!(
            offloaded.skip_reason(),
            Some(CudaGraphSkipReason::ModelUnsupported("ar_offloaded"))
        );

        // Host-streamed optimized composition ALWAYS skips with zero workspace bytes.
        let streamed = synthetic::model_on_with_residency(
            MotPaths::Ar,
            &Device::Cpu,
            DType::F32,
            LayerResidency::SINGLE_LAYER,
        );
        let streamed_plan = streamed.plan_cuda_graph_decode_for_target(
            64,
            2,
            CudaGraphPolicy::Auto,
            Some(1024 * 1024 * 1024),
            true,
            true,
        );
        assert!(!streamed_plan.engaged());
        assert_eq!(streamed_plan.workspace_bytes(), 0);
        assert_eq!(
            streamed_plan.skip_reason(),
            Some(CudaGraphSkipReason::OptimizedComposition)
        );
    }
}
