//! Tensor parallelism (TP=2) primitives, geometry validation, and cross-platform collectives
//! (`SW-7362` / `E4`).
//!
//! ## Transport selection
//! 1. **NCCL** (`#[cfg(all(target_os = "linux", feature = "nccl"))]`) — Linux multi-GPU fast path
//!    via `cudarc::nccl`. CUDA-graph capturable.
//! 2. **CUDA P2P** (`#[cfg(feature = "cuda")]`, Windows & Linux) — probes bidirectional
//!    `cuDeviceCanAccessPeer` and enables `cuCtxEnablePeerAccess` on both contexts. Uses fixed
//!    preallocated peer receive buffers with a push-based `cuEventRecord` / `cuStreamWaitEvent` +
//!    `cuMemcpyPeerAsync` protocol. Because every transfer is `CU_MEMORYTYPE_DEVICE` and
//!    cross-stream events fork/join into one multi-GPU `CUgraph`, it captures cleanly into a
//!    single CUDA graph and passes [`GraphCensus`](crate::decode::graph::GraphCensus) with zero
//!    host memcpy nodes.
//! 3. **Pinned host staging** (`#[cfg(feature = "cuda")]` fallback when P2P is unavailable, e.g.
//!    Windows WDDM without peer DMA) — prefers a **zero-copy device-mapped pinned-host collective
//!    kernel** (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP` +
//!    `cuMemHostGetDevicePointer_v2` + NVRTC single-CTA `tp2_collective.cu` using
//!    `ld.acquire.sys` / `st.release.sys` and vectorized 128-bit `uint4` PCIe transfers). That
//!    eliminates all per-collective cross-adapter `CUevent` fences (leaving only the single
//!    `fork_from_rank0` / `join_to_rank0` pair per step) while capturing cleanly into a single
//!    multi-GPU CUDA graph. If device-mapped host memory or kernel compilation is unavailable,
//!    falls back to permanent portable `cuMemHostAlloc` staging with cross-stream events + async
//!    DMA + GPU add. Oversized prefills fall back to dynamically grown overflow buffers outside
//!    graph capture.
//! 4. **CPU loopback** — deterministic single-host simulation for geometry and sharding unit tests.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::models::Qwen35Config;
use crate::primitives::projection::ProjectionFormat;

/// Optional diagnostic override for TP=2 collective transport: `auto` (default), `p2p`, `pinned`,
/// or `nccl`.
pub const TP_TRANSPORT_ENV: &str = "CANDLE_LLM_TP_TRANSPORT";

/// Legacy graph-capture refusal reason retained for public API compatibility (pinned-host TP=2
/// staging is now async and CUDA-graph capturable).
pub const REASON_TP_PINNED_HOST_NO_P2P: &str = "tp_pinned_host_no_p2p";

/// Maximum tokens covered by the preallocated fixed-address peer staging buffers (covers decode
/// `1`, linear verify `1..=16`, bucketed tree verify `9`/`17`, and short prefills).
pub const MAX_GRAPH_STAGING_TOKENS: usize = 64;

/// Active collective transport used by a [`TpGroup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpTransport {
    /// Linux NCCL communicator (`cudarc::nccl`). Graph-capturable.
    Nccl,
    /// Cross-platform CUDA peer-to-peer DMA (`cuMemcpyPeerAsync` + cross-stream events).
    /// Graph-capturable on Windows and Linux.
    CudaP2p,
    /// Portable pinned-host async staging (`cuMemHostAlloc` + `CU_MEMHOSTALLOC_PORTABLE` +
    /// cross-stream events + GPU add). Graph-capturable on Windows WDDM and Linux.
    PinnedHost,
    /// In-process CPU loopback for deterministic math/sharding verification.
    CpuLoopback,
}

impl TpTransport {
    /// Stable lowercase identifier for logs and evidence artifacts.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Nccl => "nccl",
            Self::CudaP2p => "cuda_p2p",
            Self::PinnedHost => "pinned_host",
            Self::CpuLoopback => "cpu_loopback",
        }
    }

    /// Whether this transport can participate in a single multi-GPU CUDA graph capture.
    pub const fn supports_cuda_graph(self) -> bool {
        matches!(self, Self::Nccl | Self::CudaP2p | Self::PinnedHost)
    }
}

/// Requested transport policy parsed from [`TP_TRANSPORT_ENV`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpTransportPolicy {
    Auto,
    Nccl,
    CudaP2p,
    PinnedHost,
}

impl TpTransportPolicy {
    /// Parse an explicit [`TP_TRANSPORT_ENV`] value (`None` / empty / `auto` → [`Self::Auto`]).
    pub fn parse(value: Option<&str>) -> Result<Self> {
        match value.map(|s| s.trim().to_ascii_lowercase()) {
            None => Ok(Self::Auto),
            Some(s) if s.is_empty() || s == "auto" => Ok(Self::Auto),
            Some(s) if s == "nccl" => Ok(Self::Nccl),
            Some(s) if s == "p2p" || s == "cuda_p2p" => Ok(Self::CudaP2p),
            Some(s) if s == "pinned" || s == "pinned_host" => Ok(Self::PinnedHost),
            Some(other) => Err(Error::Config(format!(
                "unsupported {TP_TRANSPORT_ENV}={other:?}; expected `auto`, `p2p`, `pinned`, or `nccl`"
            ))),
        }
    }

    /// Read [`TP_TRANSPORT_ENV`] from the process environment.
    pub fn from_env() -> Result<Self> {
        let raw = std::env::var(TP_TRANSPORT_ENV).ok();
        Self::parse(raw.as_deref())
    }
}

/// Validated per-rank sharded dimensions for a TP=2 [`Qwen35Model`](crate::models::Qwen35Model).
///
/// Computed once at load time before any tensor allocation so incompatible geometries fail closed
/// immediately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35Tp2Plan {
    pub world_size: usize,
    pub num_heads_per_rank: usize,
    pub num_kv_heads_per_rank: usize,
    pub head_dim: usize,
    pub linear_num_key_heads_per_rank: usize,
    pub linear_num_value_heads_per_rank: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_key_dim_per_rank: usize,
    pub linear_value_dim_per_rank: usize,
    pub linear_conv_dim_per_rank: usize,
    pub intermediate_size_per_rank: usize,
    pub moe_intermediate_size_per_rank: Option<usize>,
    pub shared_expert_intermediate_size_per_rank: Option<usize>,
}

/// Validate that `cfg` (and optional load-time quantization `format`) satisfies every TP=2
/// divisibility and alignment invariant for `Qwen35Model` (covering both dense Qwen3.5/3.8 and
/// sparse-MoE Qwen3.5/Qwen4).
pub fn validate_qwen35_tp2(
    cfg: &Qwen35Config,
    format: Option<&ProjectionFormat>,
) -> Result<Qwen35Tp2Plan> {
    if cfg.sensenova_loop.is_some() {
        return Err(Error::Unsupported(
            "tensor_parallel=2 is not supported for SenseNova-Loop models".into(),
        ));
    }
    let require_positive_even = |name: &str, v: i32| -> Result<usize> {
        if v <= 0 || v % 2 != 0 {
            return Err(Error::Unsupported(format!(
                "tensor_parallel=2 requires even positive `{name}`, got {v}"
            )));
        }
        Ok(v as usize)
    };
    let nh = require_positive_even("num_attention_heads", cfg.num_heads)?;
    let nkv = require_positive_even("num_key_value_heads", cfg.num_kv_heads)?;
    if nh % nkv != 0 {
        return Err(Error::Config(format!(
            "num_attention_heads ({nh}) must be a multiple of num_key_value_heads ({nkv})"
        )));
    }
    if cfg.head_dim <= 0 {
        return Err(Error::Config(format!(
            "head_dim must be positive, got {}",
            cfg.head_dim
        )));
    }
    let head_dim = cfg.head_dim as usize;

    let has_linear = (0..cfg.num_layers).any(|i| cfg.is_linear(i));
    let (hk_per_rank, hv_per_rank, dk, dv) = if has_linear {
        let hk = require_positive_even("linear_num_key_heads", cfg.linear_num_key_heads)?;
        let hv = require_positive_even("linear_num_value_heads", cfg.linear_num_value_heads)?;
        if hv % hk != 0 {
            return Err(Error::Config(format!(
                "linear_num_value_heads ({hv}) must be a multiple of linear_num_key_heads ({hk})"
            )));
        }
        if cfg.linear_key_head_dim <= 0 || cfg.linear_value_head_dim <= 0 {
            return Err(Error::Config(format!(
                "linear head dims must be positive, got key={} value={}",
                cfg.linear_key_head_dim, cfg.linear_value_head_dim
            )));
        }
        (
            hk / 2,
            hv / 2,
            cfg.linear_key_head_dim as usize,
            cfg.linear_value_head_dim as usize,
        )
    } else {
        (0, 0, 0, 0)
    };

    let (inter_per_rank, moe_inter_per_rank, shared_inter_per_rank) = match &cfg.moe {
        Some(moe) => {
            let mi = require_positive_even("moe_intermediate_size", moe.moe_intermediate_size)?;
            let si = require_positive_even(
                "shared_expert_intermediate_size",
                moe.shared_expert_intermediate_size,
            )?;
            (0, Some(mi / 2), Some(si / 2))
        }
        None => {
            let inter = require_positive_even("intermediate_size", cfg.intermediate_size)?;
            (inter / 2, None, None)
        }
    };

    let linear_key_dim_per_rank = hk_per_rank * dk;
    let linear_value_dim_per_rank = hv_per_rank * dv;
    let linear_conv_dim_per_rank = 2 * linear_key_dim_per_rank + linear_value_dim_per_rank;

    // Check quantization block alignment on sharded row-parallel input dimensions (`o_proj`,
    // `out_proj`, `down_proj`, routed/shared `down_proj`).
    if let Some(fmt) = format {
        let mut sharded_in_dims: Vec<(&str, usize)> =
            vec![("self_attn.o_proj", (nh / 2) * head_dim)];
        if has_linear {
            sharded_in_dims.push(("linear_attn.out_proj", linear_value_dim_per_rank));
        }
        if let (Some(mi), Some(si)) = (moe_inter_per_rank, shared_inter_per_rank) {
            sharded_in_dims.push(("mlp.experts.down_proj", mi));
            sharded_in_dims.push(("mlp.shared_expert.down_proj", si));
        } else {
            sharded_in_dims.push(("mlp.down_proj", inter_per_rank));
        }
        match fmt {
            ProjectionFormat::Ggml(_) => {
                // Both Q8_0 and Q4_0/Q4_K require input dim divisible by 32 (QuantSpec::q4 falls
                // back to Q4_0 when 32-aligned and not 256-aligned).
                for (name, dim) in sharded_in_dims {
                    if dim % 32 != 0 {
                        return Err(Error::Unsupported(format!(
                            "tensor_parallel=2 quantized `{name}` sharded input dim {dim} is not \
                             a multiple of 32"
                        )));
                    }
                }
            }
            ProjectionFormat::Nvfp4(_) => {
                for (name, dim) in sharded_in_dims {
                    if dim % 16 != 0 {
                        return Err(Error::Unsupported(format!(
                            "tensor_parallel=2 NVFP4 `{name}` sharded input dim {dim} is not \
                             a multiple of 16"
                        )));
                    }
                }
            }
        }
    }

    Ok(Qwen35Tp2Plan {
        world_size: 2,
        num_heads_per_rank: nh / 2,
        num_kv_heads_per_rank: nkv / 2,
        head_dim,
        linear_num_key_heads_per_rank: hk_per_rank,
        linear_num_value_heads_per_rank: hv_per_rank,
        linear_key_head_dim: dk,
        linear_value_head_dim: dv,
        linear_key_dim_per_rank,
        linear_value_dim_per_rank,
        linear_conv_dim_per_rank,
        intermediate_size_per_rank: inter_per_rank,
        moe_intermediate_size_per_rank: moe_inter_per_rank,
        shared_expert_intermediate_size_per_rank: shared_inter_per_rank,
    })
}

/// Slice a contiguous `[full_conv_dim, ..]` Gated DeltaNet tensor (`in_proj_qkv` or `conv1d`) for
/// `rank` (`0` or `1`), preserving the contiguous `[Q_r || K_r || V_r]` layout.
pub fn shard_deltanet_qkv_rows(
    tensor: &Tensor,
    full_key_dim: usize,
    full_value_dim: usize,
    rank: usize,
) -> Result<Tensor> {
    if rank >= 2 {
        return Err(Error::Config(format!("invalid TP=2 rank {rank}")));
    }
    let expected = 2 * full_key_dim + full_value_dim;
    let actual = tensor.dim(0)?;
    if actual != expected {
        return Err(Error::Config(format!(
            "DeltaNet QKV tensor dim0={actual}, expected {expected} (2*{full_key_dim} + {full_value_dim})"
        )));
    }
    let half_k = full_key_dim / 2;
    let half_v = full_value_dim / 2;
    let q = tensor.narrow(0, rank * half_k, half_k)?;
    let k = tensor.narrow(0, full_key_dim + rank * half_k, half_k)?;
    let v = tensor.narrow(0, 2 * full_key_dim + rank * half_v, half_v)?;
    Ok(Tensor::cat(&[&q, &k, &v], 0)?.contiguous()?)
}

/// Slice a 2D weight tensor along `dim` (`0` for column-parallel output-row sharding, `1` for
/// row-parallel input-column sharding) for `rank` (`0` or `1`).
pub fn shard_tensor_half(tensor: &Tensor, dim: usize, rank: usize) -> Result<Tensor> {
    if rank >= 2 {
        return Err(Error::Config(format!("invalid TP=2 rank {rank}")));
    }
    let len = tensor.dim(dim)?;
    if len == 0 || len % 2 != 0 {
        return Err(Error::Unsupported(format!(
            "tensor_parallel=2 cannot halve dim {dim} of length {len}"
        )));
    }
    let half = len / 2;
    Ok(tensor.narrow(dim, rank * half, half)?.contiguous()?)
}

/// Two-rank tensor-parallel collective group.
///
/// Owns rank devices, preallocated peer/host staging buffers, and synchronization events. All
/// native CUDA handles are freed deterministically on [`Drop`].
pub struct TpGroup {
    devices: [Device; 2],
    transport: TpTransport,
    staging_elems: usize,
    staging_dtype: DType,
    backend: TpBackend,
}

impl std::fmt::Debug for TpGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TpGroup")
            .field("devices", &self.devices)
            .field("transport", &self.transport)
            .field("staging_elems", &self.staging_elems)
            .field("staging_dtype", &self.staging_dtype)
            .finish()
    }
}

enum TpBackend {
    CpuLoopback,
    #[cfg(feature = "cuda")]
    CudaP2p(cuda::P2pBackend),
    #[cfg(feature = "cuda")]
    PinnedHost(cuda::PinnedHostBackend),
    #[cfg(all(target_os = "linux", feature = "nccl"))]
    Nccl(cuda::NcclBackend),
}

impl TpGroup {
    /// Create a CPU loopback TP=2 group for deterministic sharding & collective unit tests.
    pub fn new_cpu_loopback(hidden_size: usize, dtype: DType) -> Self {
        Self {
            devices: [Device::Cpu, Device::Cpu],
            transport: TpTransport::CpuLoopback,
            staging_elems: MAX_GRAPH_STAGING_TOKENS.saturating_mul(hidden_size),
            staging_dtype: dtype,
            backend: TpBackend::CpuLoopback,
        }
    }

    /// Create a CUDA TP=2 group across `[dev0, dev1]` with automatic transport selection
    /// (NCCL on Linux with `nccl` feature → CUDA P2P DMA → pinned-host staging fallback),
    /// respecting [`TP_TRANSPORT_ENV`].
    #[cfg(feature = "cuda")]
    pub fn new_cuda(devices: [Device; 2], hidden_size: usize, dtype: DType) -> Result<Self> {
        let policy = TpTransportPolicy::from_env()?;
        Self::new_cuda_with_policy(devices, hidden_size, dtype, policy)
    }

    /// Non-CUDA stub: fails closed with [`Error::Unsupported`].
    #[cfg(not(feature = "cuda"))]
    pub fn new_cuda(_devices: [Device; 2], _hidden_size: usize, _dtype: DType) -> Result<Self> {
        Err(Error::Unsupported(
            "tensor_parallel=2 requires a `cuda` build of candle-llm".into(),
        ))
    }

    /// Create a CUDA TP=2 group with an explicit [`TpTransportPolicy`].
    #[cfg(feature = "cuda")]
    pub fn new_cuda_with_policy(
        devices: [Device; 2],
        hidden_size: usize,
        dtype: DType,
        policy: TpTransportPolicy,
    ) -> Result<Self> {
        let (Device::Cuda(c0), Device::Cuda(c1)) = (&devices[0], &devices[1]) else {
            return Err(Error::Unsupported(
                "tensor_parallel=2 requires two CUDA devices".into(),
            ));
        };
        if c0.cuda_stream().context().ordinal() == c1.cuda_stream().context().ordinal() {
            return Err(Error::Config(
                "tensor_parallel=2 requires two distinct CUDA device ordinals".into(),
            ));
        }
        let staging_elems = MAX_GRAPH_STAGING_TOKENS
            .checked_mul(hidden_size)
            .ok_or_else(|| Error::Config("TP=2 staging size overflow".into()))?
            .max(1);

        #[cfg(all(target_os = "linux", feature = "nccl"))]
        if matches!(policy, TpTransportPolicy::Auto | TpTransportPolicy::Nccl) {
            match cuda::NcclBackend::new(c0, c1, &devices, staging_elems, dtype) {
                Ok(nccl) => {
                    tracing::info!(
                        transport = "nccl",
                        hidden_size,
                        staging_elems,
                        "Initialized CUDA TP=2 collective via NCCL"
                    );
                    return Ok(Self {
                        devices,
                        transport: TpTransport::Nccl,
                        staging_elems,
                        staging_dtype: dtype,
                        backend: TpBackend::Nccl(nccl),
                    });
                }
                Err(err) if policy == TpTransportPolicy::Nccl => return Err(err),
                Err(err) => {
                    tracing::warn!(%err, "NCCL TP=2 initialization failed; falling back to CUDA P2P");
                }
            }
        }
        #[cfg(not(all(target_os = "linux", feature = "nccl")))]
        if policy == TpTransportPolicy::Nccl {
            return Err(Error::Unsupported(
                "CANDLE_LLM_TP_TRANSPORT=nccl requires Linux with the `nccl` feature enabled"
                    .into(),
            ));
        }

        if matches!(policy, TpTransportPolicy::Auto | TpTransportPolicy::CudaP2p) {
            match cuda::P2pBackend::try_new(c0, c1, &devices, staging_elems, dtype)? {
                Some(p2p) => {
                    tracing::info!(
                        transport = "cuda_p2p",
                        hidden_size,
                        staging_elems,
                        "Initialized CUDA TP=2 collective via bidirectional P2P DMA"
                    );
                    return Ok(Self {
                        devices,
                        transport: TpTransport::CudaP2p,
                        staging_elems,
                        staging_dtype: dtype,
                        backend: TpBackend::CudaP2p(p2p),
                    });
                }
                None if policy == TpTransportPolicy::CudaP2p => {
                    return Err(Error::Unsupported(
                        "CANDLE_LLM_TP_TRANSPORT=p2p requested, but bidirectional CUDA peer \
                         access (cuDeviceCanAccessPeer) is unavailable between GPU 0 and GPU 1"
                            .into(),
                    ));
                }
                None => {
                    tracing::warn!(
                        "Bidirectional CUDA P2P unavailable between GPU 0 and GPU 1; \
                         falling back to graph-capturable async portable pinned-host staging"
                    );
                }
            }
        }

        let pinned = cuda::PinnedHostBackend::new(c0, c1, &devices, staging_elems, dtype)?;
        tracing::info!(
            transport = "pinned_host",
            zero_copy_mapped = pinned.uses_mapped_collective(),
            hidden_size,
            staging_elems,
            "Initialized CUDA TP=2 collective via graph-capturable portable pinned-host staging"
        );
        Ok(Self {
            devices,
            transport: TpTransport::PinnedHost,
            staging_elems,
            staging_dtype: dtype,
            backend: TpBackend::PinnedHost(pinned),
        })
    }

    /// World size (always `2`).
    pub const fn world_size(&self) -> usize {
        2
    }

    /// Both rank devices `[rank0, rank1]`.
    pub fn devices(&self) -> &[Device; 2] {
        &self.devices
    }

    /// Additional non-primary rank devices (`&self.devices[1..]`), for
    /// [`StepModel::extra_graph_devices`](crate::decode::StepModel::extra_graph_devices).
    pub fn extra_devices(&self) -> &[Device] {
        &self.devices[1..]
    }

    /// Active collective transport.
    pub const fn transport(&self) -> TpTransport {
        self.transport
    }

    /// Preallocated peer staging bytes per rank.
    pub fn staging_bytes_per_rank(&self) -> usize {
        self.staging_elems
            .saturating_mul(self.staging_dtype.size_in_bytes())
    }

    /// Whether this collective supports CUDA-graph capture (`Ok(())` for `Nccl`, `CudaP2p`, and
    /// `PinnedHost`; `Err(reason)` otherwise).
    pub fn graph_support(&self) -> std::result::Result<(), &'static str> {
        match self.transport {
            TpTransport::Nccl | TpTransport::CudaP2p | TpTransport::PinnedHost => Ok(()),
            TpTransport::CpuLoopback => Err("not_cuda"),
        }
    }

    /// Permanent portable pinned-host address ranges `[start, end)` owned by this collective that
    /// [`GraphCensus`](crate::decode::graph::GraphCensus) permits inside captured CUDA graphs.
    pub fn graph_allowed_host_ranges(&self) -> Vec<(usize, usize)> {
        match &self.backend {
            #[cfg(feature = "cuda")]
            TpBackend::PinnedHost(pinned) => pinned.allowed_host_ranges(),
            _ => Vec::new(),
        }
    }

    /// Whether CUDA-graph capture should record each rank stream independently (`exec0` on GPU 0,
    /// `exec1` on GPU 1) rather than joining both streams through cross-adapter `CUevent` nodes.
    ///
    /// True for [`TpTransport::PinnedHost`] when the zero-copy device-mapped slab collective is
    /// active, eliminating all per-token cross-adapter WDDM KMD event fences and preventing WDDM
    /// multi-adapter graph batch serialization deadlocks.
    pub fn uses_independent_rank_graphs(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "cuda")]
            TpBackend::PinnedHost(pinned) => pinned.uses_mapped_collective(),
            _ => false,
        }
    }

    /// Fork stream execution (and CUDA graph capture, when active on rank 0's stream) from rank 0
    /// onto rank 1 before rank 1 launches any work for the current step.
    pub fn fork_from_rank0(&self) -> Result<()> {
        match &self.backend {
            TpBackend::CpuLoopback => Ok(()),
            #[cfg(feature = "cuda")]
            TpBackend::CudaP2p(p2p) => p2p.fork_from_rank0(),
            #[cfg(feature = "cuda")]
            TpBackend::PinnedHost(pinned) => pinned.fork_from_rank0(),
            #[cfg(all(target_os = "linux", feature = "nccl"))]
            TpBackend::Nccl(nccl) => nccl.fork_from_rank0(),
        }
    }

    /// Join rank 1's stream back into rank 0's stream after the last layer completes so any active
    /// multi-GPU CUDA graph capture terminates as a single joined DAG on rank 0's stream.
    pub fn join_to_rank0(&self) -> Result<()> {
        match &self.backend {
            TpBackend::CpuLoopback => Ok(()),
            #[cfg(feature = "cuda")]
            TpBackend::CudaP2p(p2p) => p2p.join_to_rank0(),
            #[cfg(feature = "cuda")]
            TpBackend::PinnedHost(pinned) => pinned.join_to_rank0(),
            #[cfg(all(target_os = "linux", feature = "nccl"))]
            TpBackend::Nccl(nccl) => nccl.join_to_rank0(),
        }
    }

    /// Non-blocking (~10 ns volatile host read) check of the zero-copy mapped collective's
    /// watchdog error flag.
    ///
    /// Fails closed immediately if either GPU tripped the `tp2_collective.cu` spin watchdog
    /// (`err_flag != 0`) so uninitialized collective output buffers can never silently propagate.
    pub fn check_collective_error(&self) -> Result<()> {
        match &self.backend {
            #[cfg(feature = "cuda")]
            TpBackend::PinnedHost(pinned) => pinned.check_collective_error(),
            _ => Ok(()),
        }
    }

    /// Broadcast `t0` (resident on rank 0) to rank 1, returning an independent tensor on rank 1
    /// with identical shape, dtype, and values.
    pub fn broadcast_from_rank0(&self, t0: &Tensor) -> Result<Tensor> {
        match &self.backend {
            TpBackend::CpuLoopback => Ok(t0.contiguous()?.copy()?),
            #[cfg(feature = "cuda")]
            TpBackend::CudaP2p(p2p) => p2p.broadcast_from_rank0(t0, &self.devices[1]),
            #[cfg(feature = "cuda")]
            TpBackend::PinnedHost(pinned) => pinned.broadcast_from_rank0(t0, &self.devices[1]),
            #[cfg(all(target_os = "linux", feature = "nccl"))]
            TpBackend::Nccl(nccl) => nccl.broadcast_from_rank0(t0, &self.devices[1]),
        }
    }

    /// Deterministic all-reduce sum across ranks 0 and 1: returns `(t0 + t1, t0 + t1)` evaluated
    /// in identical operand order on both ranks so rank 0 and rank 1 remain bit-identical.
    pub fn all_reduce_sum(&self, t0: &Tensor, t1: &Tensor) -> Result<(Tensor, Tensor)> {
        if t0.dims() != t1.dims() || t0.dtype() != t1.dtype() {
            return Err(Error::Config(format!(
                "TpGroup::all_reduce_sum shape/dtype mismatch: rank0={:?}/{:?}, rank1={:?}/{:?}",
                t0.dims(),
                t0.dtype(),
                t1.dims(),
                t1.dtype()
            )));
        }
        match &self.backend {
            TpBackend::CpuLoopback => {
                let sum = (t0 + t1)?;
                Ok((sum.clone(), sum.copy()?))
            }
            #[cfg(feature = "cuda")]
            TpBackend::CudaP2p(p2p) => p2p.all_reduce_sum(t0, t1, &self.devices),
            #[cfg(feature = "cuda")]
            TpBackend::PinnedHost(pinned) => pinned.all_reduce_sum(t0, t1, &self.devices),
            #[cfg(all(target_os = "linux", feature = "nccl"))]
            TpBackend::Nccl(nccl) => nccl.all_reduce_sum(t0, t1, &self.devices),
        }
    }

    /// Synchronize both rank devices.
    pub fn synchronize_all(&self) -> Result<()> {
        for dev in &self.devices {
            crate::provider::sync_device(dev)?;
        }
        Ok(())
    }
}

/// Synchronize each CUDA device stream in `devices` and trim its default (and current, if
/// distinct) stream-ordered CUDA memory pool back to zero cached bytes so transient load/unload
/// staging slabs are returned to the OS/driver immediately.
///
/// No-op for non-CUDA devices and non-CUDA builds.
pub fn trim_cuda_mem_pools(devices: &[Device]) {
    #[cfg(feature = "cuda")]
    cuda::trim_cuda_mem_pools(devices);
    #[cfg(not(feature = "cuda"))]
    let _ = devices;
}

#[cfg(feature = "cuda")]
#[warn(clippy::undocumented_unsafe_blocks)]
mod cuda {
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex};

    use candle_core::cuda_backend::cudarc::driver::{
        sys, CudaContext, CudaSlice, CudaStream, DevicePtr,
    };
    use candle_core::cuda_backend::{CudaDType, CudaStorage, CudaStorageSlice};
    use candle_core::op::BackpropOp;
    use candle_core::{CudaDevice, DType, Device, Shape, Storage, Tensor};

    use crate::error::{Error, Result};

    fn cu_ok(res: sys::CUresult, what: &str) -> Result<()> {
        if res == sys::CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(Error::Msg(format!("CUDA TP=2 `{what}` failed: {res:?}")))
        }
    }

    fn bind_ctx(ctx: &Arc<CudaContext>, what: &str) -> Result<()> {
        ctx.bind_to_thread()
            .map_err(|e| Error::Msg(format!("CUDA TP=2 bind context ({what}): {e:?}")))
    }

    pub(super) fn trim_cuda_mem_pools(devices: &[Device]) {
        let mut first_ctx: Option<Arc<CudaContext>> = None;
        for dev in devices {
            let Device::Cuda(cuda_dev) = dev else {
                continue;
            };
            let stream = cuda_dev.cuda_stream();
            let ctx = stream.context();
            if first_ctx.is_none() {
                first_ctx = Some(ctx.clone());
            }
            if ctx.bind_to_thread().is_err() {
                continue;
            }
            // SAFETY: `stream` is live and its CUDA context is bound; synchronizing drains
            // pending `cuMemFreeAsync` operations back into the pool before trimming.
            let _ = unsafe { sys::cuStreamSynchronize(stream.cu_stream()) };
            let cu_dev = ctx.cu_device();
            let mut default_pool: sys::CUmemoryPool = std::ptr::null_mut();
            // SAFETY: `cu_dev` is a live `CUdevice` handle and `default_pool` is a valid
            // out-pointer.
            if unsafe { sys::cuDeviceGetDefaultMemPool(&mut default_pool, cu_dev) }
                == sys::CUresult::CUDA_SUCCESS
                && !default_pool.is_null()
            {
                // SAFETY: `default_pool` is a live `CUmemoryPool` handle for `cu_dev`.
                let _ = unsafe { sys::cuMemPoolTrimTo(default_pool, 0) };
            }
            let mut current_pool: sys::CUmemoryPool = std::ptr::null_mut();
            // SAFETY: `cu_dev` is a live `CUdevice` handle and `current_pool` is a valid
            // out-pointer.
            if unsafe { sys::cuDeviceGetMemPool(&mut current_pool, cu_dev) }
                == sys::CUresult::CUDA_SUCCESS
                && !current_pool.is_null()
                && current_pool != default_pool
            {
                // SAFETY: `current_pool` is a live `CUmemoryPool` handle for `cu_dev`.
                let _ = unsafe { sys::cuMemPoolTrimTo(current_pool, 0) };
            }
        }
        if let Some(ctx0) = first_ctx {
            let _ = ctx0.bind_to_thread();
        }
    }

    fn is_stream_capturing(stream: &Arc<CudaStream>) -> bool {
        if stream.context().bind_to_thread().is_err() {
            return false;
        }
        let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        // SAFETY: `stream` is live, its context is bound, and `status` is a valid out-pointer.
        let res = unsafe { sys::cuStreamIsCapturing(stream.cu_stream(), &mut status) };
        res == sys::CUresult::CUDA_SUCCESS
            && status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    }

    fn flush_stream_wddm(stream: &Arc<CudaStream>) {
        if stream.context().bind_to_thread().is_ok() {
            // SAFETY: `stream` is live and its context is bound; `cuStreamQuery` is a non-blocking
            // WDDM command-buffer flush hint (`CUDA_SUCCESS` or `CUDA_ERROR_NOT_READY`).
            let _ = unsafe { sys::cuStreamQuery(stream.cu_stream()) };
        }
    }

    /// Extract the exact byte-offset `CUdeviceptr` of a contiguous CUDA tensor.
    fn tensor_device_ptr(t: &Tensor) -> Result<sys::CUdeviceptr> {
        let (storage, layout) = t.storage_and_layout();
        if !layout.is_contiguous() {
            return Err(Error::Msg("CUDA TP=2 tensor must be contiguous".into()));
        }
        let Storage::Cuda(cuda) = &*storage else {
            return Err(Error::Msg("CUDA TP=2 expected CUDA tensor storage".into()));
        };
        fn ptr_of<T>(s: &CudaSlice<T>) -> sys::CUdeviceptr {
            let (p, _guard) = s.device_ptr(s.stream());
            p
        }
        let base = match &cuda.slice {
            CudaStorageSlice::U8(s) => ptr_of(s),
            CudaStorageSlice::U32(s) => ptr_of(s),
            CudaStorageSlice::I64(s) => ptr_of(s),
            CudaStorageSlice::BF16(s) => ptr_of(s),
            CudaStorageSlice::F16(s) => ptr_of(s),
            CudaStorageSlice::F32(s) => ptr_of(s),
            CudaStorageSlice::F64(s) => ptr_of(s),
            _ => {
                return Err(Error::Unsupported(format!(
                    "CUDA TP=2 unsupported tensor dtype {:?}",
                    t.dtype()
                )))
            }
        };
        let byte_offset = layout
            .start_offset()
            .checked_mul(t.dtype().size_in_bytes())
            .ok_or_else(|| Error::Msg("CUDA TP=2 byte offset overflow".into()))?;
        Ok(base + byte_offset as u64)
    }

    /// Owned CUDA event bound to a specific context; destroyed cleanly on [`Drop`].
    struct OwnedEvent {
        handle: sys::CUevent,
        ctx: Arc<CudaContext>,
    }

    // SAFETY: `CUevent` belongs to `self.ctx` rather than a host thread; every access binds
    // `self.ctx` before touching `handle`, and `OwnedEvent` has exclusive ownership.
    unsafe impl Send for OwnedEvent {}
    // SAFETY: synchronized by stream ordering / caller access; `cuEventRecord` and
    // `cuStreamWaitEvent` are thread-safe driver API calls once the context is bound.
    unsafe impl Sync for OwnedEvent {}

    impl OwnedEvent {
        fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
            bind_ctx(ctx, "cuEventCreate")?;
            let mut handle: sys::CUevent = std::ptr::null_mut();
            cu_ok(
                // SAFETY: `ctx` is bound to the calling thread and `handle` is a valid out-pointer.
                unsafe {
                    sys::cuEventCreate(
                        &mut handle,
                        sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
                    )
                },
                "cuEventCreate",
            )?;
            Ok(Self {
                handle,
                ctx: ctx.clone(),
            })
        }

        fn record(&self, stream: &Arc<CudaStream>) -> Result<()> {
            bind_ctx(&self.ctx, "cuEventRecord")?;
            cu_ok(
                // SAFETY: `self.handle` is a live event created in `self.ctx` and `stream` is live.
                unsafe { sys::cuEventRecord(self.handle, stream.cu_stream()) },
                "cuEventRecord",
            )
        }

        fn wait_on(&self, stream: &Arc<CudaStream>) -> Result<()> {
            bind_ctx(stream.context(), "cuStreamWaitEvent")?;
            cu_ok(
                // SAFETY: `stream` and `self.handle` are live CUDA handles; cross-context waits on
                // events are explicitly supported by the CUDA driver API and CUDA graph capture.
                unsafe { sys::cuStreamWaitEvent(stream.cu_stream(), self.handle, 0) },
                "cuStreamWaitEvent",
            )
        }
    }

    impl Drop for OwnedEvent {
        fn drop(&mut self) {
            if !self.handle.is_null() && self.ctx.bind_to_thread().is_ok() {
                // SAFETY: `self.handle` is owned solely by this wrapper and destroyed exactly once
                // with its creating context bound.
                unsafe { sys::cuEventDestroy_v2(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }

    /// Bidirectional CUDA P2P collective backend (Windows & Linux, zero external deps).
    pub(super) struct P2pBackend {
        streams: [Arc<CudaStream>; 2],
        /// Fixed preallocated peer receive buffers (`[staging_elems]`, `staging_dtype`) on each
        /// rank so capturable steps never alias or dynamically allocate peer targets.
        recv_staging: [Tensor; 2],
        staging_elems: usize,
        staging_dtype: DType,
        ev_fork: OwnedEvent,
        ev_join: OwnedEvent,
        ev0_ready: OwnedEvent,
        ev1_ready: OwnedEvent,
        ev0_done: OwnedEvent,
        ev1_done: OwnedEvent,
    }

    impl P2pBackend {
        pub(super) fn try_new(
            c0: &CudaDevice,
            c1: &CudaDevice,
            devices: &[Device; 2],
            staging_elems: usize,
            dtype: DType,
        ) -> Result<Option<Self>> {
            let s0 = c0.cuda_stream();
            let s1 = c1.cuda_stream();
            let ctx0 = s0.context();
            let ctx1 = s1.context();
            let d0 = ctx0.cu_device();
            let d1 = ctx1.cu_device();

            let mut can_01: i32 = 0;
            let mut can_10: i32 = 0;
            cu_ok(
                // SAFETY: `d0` and `d1` are live `CUdevice` handles and both out-pointers are valid.
                unsafe { sys::cuDeviceCanAccessPeer(&mut can_01, d0, d1) },
                "cuDeviceCanAccessPeer(0->1)",
            )?;
            cu_ok(
                // SAFETY: same as above in reverse direction.
                unsafe { sys::cuDeviceCanAccessPeer(&mut can_10, d1, d0) },
                "cuDeviceCanAccessPeer(1->0)",
            )?;
            if can_01 == 0 || can_10 == 0 {
                return Ok(None);
            }

            let enable_peer =
                |local: &Arc<CudaContext>, peer: &Arc<CudaContext>, label: &str| -> Result<bool> {
                    bind_ctx(local, label)?;
                    // SAFETY: `local` is bound to this thread and `peer.cu_ctx()` is a live peer
                    // CUDA context whose device passed `cuDeviceCanAccessPeer`.
                    let res = unsafe { sys::cuCtxEnablePeerAccess(peer.cu_ctx(), 0) };
                    if res == sys::CUresult::CUDA_SUCCESS
                        || res == sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
                    {
                        Ok(true)
                    } else {
                        tracing::warn!(?res, label, "cuCtxEnablePeerAccess declined; falling back");
                        Ok(false)
                    }
                };
            if !enable_peer(ctx0, ctx1, "cuCtxEnablePeerAccess(0->1)")?
                || !enable_peer(ctx1, ctx0, "cuCtxEnablePeerAccess(1->0)")?
            {
                let _ = ctx0.bind_to_thread();
                return Ok(None);
            }

            // CUDA 12 stream-ordered allocations (`cuMemAllocAsync`, used by cudarc 0.19.8) come
            // from each device's memory pool rather than legacy `cuMemAlloc`; `cuCtxEnablePeerAccess`
            // alone does not grant peer access to pool allocations. Enable bidirectional read/write
            // peer access on both default (and current, if distinct) memory pools.
            let enable_pool_peer =
                |owner_dev: sys::CUdevice, peer_dev: sys::CUdevice, label: &str| -> bool {
                    let mut default_pool: sys::CUmemoryPool = std::ptr::null_mut();
                    let res =
                        // SAFETY: `owner_dev` is a live `CUdevice` handle and `default_pool` is a valid
                        // out-pointer.
                        unsafe { sys::cuDeviceGetDefaultMemPool(&mut default_pool, owner_dev) };
                    if res != sys::CUresult::CUDA_SUCCESS || default_pool.is_null() {
                        tracing::warn!(
                            ?res,
                            label,
                            "cuDeviceGetDefaultMemPool failed; falling back"
                        );
                        return false;
                    }
                    let desc = sys::CUmemAccessDesc {
                        location: sys::CUmemLocation {
                            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                            id: peer_dev,
                        },
                        flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                    };
                    // SAFETY: `default_pool` is a valid device memory pool handle and `&desc`
                    // points to one initialized `CUmemAccessDesc` for `peer_dev`.
                    let res = unsafe { sys::cuMemPoolSetAccess(default_pool, &desc, 1) };
                    if res != sys::CUresult::CUDA_SUCCESS {
                        tracing::warn!(
                            ?res,
                            label,
                            "cuMemPoolSetAccess(default) declined; falling back"
                        );
                        return false;
                    }
                    // Also grant peer access on the device's current pool if a custom pool is
                    // installed (e.g. a capped pool in tests).
                    let mut current_pool: sys::CUmemoryPool = std::ptr::null_mut();
                    // SAFETY: `owner_dev` is a live `CUdevice` handle and `current_pool` is a valid
                    // out-pointer.
                    let cur_res = unsafe { sys::cuDeviceGetMemPool(&mut current_pool, owner_dev) };
                    if cur_res == sys::CUresult::CUDA_SUCCESS
                        && !current_pool.is_null()
                        && current_pool != default_pool
                    {
                        // SAFETY: `current_pool` is a valid device memory pool handle and `&desc`
                        // points to one initialized `CUmemAccessDesc` for `peer_dev`.
                        let res = unsafe { sys::cuMemPoolSetAccess(current_pool, &desc, 1) };
                        if res != sys::CUresult::CUDA_SUCCESS {
                            tracing::warn!(
                                ?res,
                                label,
                                "cuMemPoolSetAccess(current) declined; falling back"
                            );
                            return false;
                        }
                    }
                    true
                };
            if !enable_pool_peer(d0, d1, "cuMemPoolSetAccess(pool0->dev1)")
                || !enable_pool_peer(d1, d0, "cuMemPoolSetAccess(pool1->dev0)")
            {
                let _ = ctx0.bind_to_thread();
                return Ok(None);
            }

            let recv0 = Tensor::zeros(staging_elems, dtype, &devices[0])?;
            let recv1 = Tensor::zeros(staging_elems, dtype, &devices[1])?;
            let ev_fork = OwnedEvent::new(ctx0)?;
            let ev_join = OwnedEvent::new(ctx1)?;
            let ev0_ready = OwnedEvent::new(ctx0)?;
            let ev1_ready = OwnedEvent::new(ctx1)?;
            let ev0_done = OwnedEvent::new(ctx0)?;
            let ev1_done = OwnedEvent::new(ctx1)?;
            bind_ctx(ctx0, "restore rank0 context")?;

            Ok(Some(Self {
                streams: [s0, s1],
                recv_staging: [recv0, recv1],
                staging_elems,
                staging_dtype: dtype,
                ev_fork,
                ev_join,
                ev0_ready,
                ev1_ready,
                ev0_done,
                ev1_done,
            }))
        }

        pub(super) fn fork_from_rank0(&self) -> Result<()> {
            self.ev_fork.record(&self.streams[0])?;
            self.ev_fork.wait_on(&self.streams[1])?;
            bind_ctx(self.streams[0].context(), "fork_from_rank0 restore")
        }

        pub(super) fn join_to_rank0(&self) -> Result<()> {
            self.ev_join.record(&self.streams[1])?;
            self.ev_join.wait_on(&self.streams[0])?;
            bind_ctx(self.streams[0].context(), "join_to_rank0 restore")
        }

        pub(super) fn broadcast_from_rank0(&self, t0: &Tensor, dev1: &Device) -> Result<Tensor> {
            let t0 = t0.contiguous()?;
            let elems = t0.elem_count();
            let bytes = elems * t0.dtype().size_in_bytes();
            let src_ptr = tensor_device_ptr(&t0)?;
            let ctx0 = self.streams[0].context();
            let ctx1 = self.streams[1].context();

            let use_fixed = elems <= self.staging_elems && t0.dtype() == self.staging_dtype;
            let (recv_buf, owned_temp);
            if use_fixed {
                recv_buf = self.recv_staging[1]
                    .narrow(0, 0, elems)?
                    .reshape(t0.shape())?;
                owned_temp = None;
            } else {
                let tmp = Tensor::zeros(t0.shape(), t0.dtype(), dev1)?;
                recv_buf = tmp.clone();
                owned_temp = Some(tmp);
            }
            let dst_ptr = tensor_device_ptr(&recv_buf)?;

            // Ensure rank 1 has finished any prior read of `recv_staging[1]` (when `use_fixed`)
            // or zero-initialization of `owned_temp` before rank 0 overwrites `dst_ptr`.
            self.ev1_ready.record(&self.streams[1])?;
            self.ev1_ready.wait_on(&self.streams[0])?;

            bind_ctx(ctx0, "broadcast cuMemcpyPeerAsync")?;
            cu_ok(
                // SAFETY: `src_ptr` points to `bytes` bytes of valid device memory in `ctx0` owned by
                // `t0`, `dst_ptr` points to `bytes` bytes of valid device memory in `ctx1` owned by
                // `recv_buf`, peer access is enabled between `ctx0` and `ctx1`, and `stream0` waited
                // on `ev1_ready` so `dst_ptr` is idle on `stream1`.
                unsafe {
                    sys::cuMemcpyPeerAsync(
                        dst_ptr,
                        ctx1.cu_ctx(),
                        src_ptr,
                        ctx0.cu_ctx(),
                        bytes,
                        self.streams[0].cu_stream(),
                    )
                },
                "broadcast cuMemcpyPeerAsync(0->1)",
            )?;
            self.ev0_done.record(&self.streams[0])?;
            self.ev0_done.wait_on(&self.streams[1])?;
            // Copy out of fixed `recv_staging[1]` so the returned tensor never aliases it across
            // subsequent layer all-reduces or broadcasts.
            let out1 = if owned_temp.is_some() {
                recv_buf
            } else {
                bind_ctx(ctx1, "broadcast copy rank1")?;
                recv_buf.copy()?
            };
            bind_ctx(ctx0, "broadcast restore")?;
            Ok(out1)
        }

        pub(super) fn all_reduce_sum(
            &self,
            t0: &Tensor,
            t1: &Tensor,
            devices: &[Device; 2],
        ) -> Result<(Tensor, Tensor)> {
            let t0 = t0.contiguous()?;
            let t1 = t1.contiguous()?;
            let elems = t0.elem_count();
            let bytes = elems * t0.dtype().size_in_bytes();
            let ptr0 = tensor_device_ptr(&t0)?;
            let ptr1 = tensor_device_ptr(&t1)?;
            let ctx0 = self.streams[0].context();
            let ctx1 = self.streams[1].context();

            let use_fixed = elems <= self.staging_elems && t0.dtype() == self.staging_dtype;
            let (recv0, recv1) = if use_fixed {
                (
                    self.recv_staging[0]
                        .narrow(0, 0, elems)?
                        .reshape(t0.shape())?,
                    self.recv_staging[1]
                        .narrow(0, 0, elems)?
                        .reshape(t1.shape())?,
                )
            } else {
                (
                    Tensor::zeros(t0.shape(), t0.dtype(), &devices[0])?,
                    Tensor::zeros(t1.shape(), t1.dtype(), &devices[1])?,
                )
            };
            let recv0_ptr = tensor_device_ptr(&recv0)?;
            let recv1_ptr = tensor_device_ptr(&recv1)?;

            // Push protocol:
            // 1. Both streams signal that prior reads of their local `recv_staging` completed.
            self.ev0_ready.record(&self.streams[0])?;
            self.ev1_ready.record(&self.streams[1])?;
            self.ev1_ready.wait_on(&self.streams[0])?;
            self.ev0_ready.wait_on(&self.streams[1])?;

            // 2. Concurrent full-duplex push: each stream reads ONLY its own local tensor (`t0`
            //    on stream0, `t1` on stream1) and writes to the peer's preallocated `recv` buffer.
            bind_ctx(ctx0, "all_reduce push 0->1")?;
            cu_ok(
                // SAFETY: `ptr0` (`ctx0`) and `recv1_ptr` (`ctx1`) hold `bytes` bytes; `stream0`
                // waited on `ev1_ready` so `recv1` is idle.
                unsafe {
                    sys::cuMemcpyPeerAsync(
                        recv1_ptr,
                        ctx1.cu_ctx(),
                        ptr0,
                        ctx0.cu_ctx(),
                        bytes,
                        self.streams[0].cu_stream(),
                    )
                },
                "all_reduce cuMemcpyPeerAsync(0->1)",
            )?;
            self.ev0_done.record(&self.streams[0])?;

            bind_ctx(ctx1, "all_reduce push 1->0")?;
            cu_ok(
                // SAFETY: `ptr1` (`ctx1`) and `recv0_ptr` (`ctx0`) hold `bytes` bytes; `stream1`
                // waited on `ev0_ready` so `recv0` is idle.
                unsafe {
                    sys::cuMemcpyPeerAsync(
                        recv0_ptr,
                        ctx0.cu_ctx(),
                        ptr1,
                        ctx1.cu_ctx(),
                        bytes,
                        self.streams[1].cu_stream(),
                    )
                },
                "all_reduce cuMemcpyPeerAsync(1->0)",
            )?;
            self.ev1_done.record(&self.streams[1])?;

            // 3. Wait for incoming peer data, then add in IDENTICAL operand order `(t0 + t1)` on
            //    both ranks so rank 0 and rank 1 hidden states stay bit-identical.
            self.ev1_done.wait_on(&self.streams[0])?;
            self.ev0_done.wait_on(&self.streams[1])?;

            bind_ctx(ctx0, "all_reduce add rank0")?;
            let out0 = (&t0 + &recv0)?;
            bind_ctx(ctx1, "all_reduce add rank1")?;
            let out1 = (&recv1 + &t1)?;
            bind_ctx(ctx0, "all_reduce restore")?;
            Ok((out0, out1))
        }
    }

    /// Portable pinned host buffer allocated via `cuMemHostAlloc(..., CU_MEMHOSTALLOC_PORTABLE)`.
    struct PinnedBuf {
        ptr: *mut u8,
        cap_bytes: usize,
        ctx: Arc<CudaContext>,
    }

    // SAFETY: `ptr` is exclusively owned by `PinnedBuf` and allocated with
    // `CU_MEMHOSTALLOC_PORTABLE`, so it is valid across host threads and CUDA contexts.
    unsafe impl Send for PinnedBuf {}
    // SAFETY: Fixed `host_staging` buffers in `PinnedHostBackend` are never reallocated and are
    // accessed exclusively by GPU async DMA operations whose ordering is serialized by the
    // `LlamaProvider` decode lock and cross-stream CUDA events (`ev0_ready`/`ev1_ready`/
    // `ev0_done`/`ev1_done`); dynamically grown `overflow_buffers` are guarded by `Mutex`.
    unsafe impl Sync for PinnedBuf {}

    impl PinnedBuf {
        fn new(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self> {
            let cap_bytes = bytes.max(64);
            bind_ctx(ctx, "cuMemHostAlloc")?;
            let mut raw: *mut c_void = std::ptr::null_mut();
            cu_ok(
                // SAFETY: `ctx` is bound, `raw` is a valid out-pointer, and `CU_MEMHOSTALLOC_PORTABLE`
                // makes the pinned pages accessible to every CUDA context in the process.
                unsafe { sys::cuMemHostAlloc(&mut raw, cap_bytes, sys::CU_MEMHOSTALLOC_PORTABLE) },
                "cuMemHostAlloc",
            )?;
            Ok(Self {
                ptr: raw.cast::<u8>(),
                cap_bytes,
                ctx: ctx.clone(),
            })
        }

        fn range(&self) -> (usize, usize) {
            let start = self.ptr as usize;
            (start, start.saturating_add(self.cap_bytes))
        }

        fn ensure_capacity(&mut self, bytes: usize) -> Result<()> {
            if bytes <= self.cap_bytes {
                return Ok(());
            }
            let grown = Self::new(&self.ctx, bytes.next_power_of_two())?;
            *self = grown;
            Ok(())
        }
    }

    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.ctx.bind_to_thread().is_ok() {
                // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` and is freed exactly once.
                unsafe { sys::cuMemFreeHost(self.ptr.cast::<c_void>()) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    fn wrap_cuda_slice<T: CudaDType>(
        slice: CudaSlice<T>,
        dev: &CudaDevice,
        shape: Shape,
    ) -> Tensor {
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, dev.clone())),
            shape,
            BackpropOp::none(),
            false,
        )
    }

    /// Allocate an uninitialized CUDA tensor whose entire buffer will be overwritten by the
    /// immediately following collective kernel, avoiding a redundant `cuMemsetD8Async` per call.
    fn alloc_uninit_cuda_tensor(dev: &Device, shape: &Shape, dtype: DType) -> Result<Tensor> {
        let Device::Cuda(cuda_dev) = dev else {
            return Ok(Tensor::zeros(shape, dtype, dev)?);
        };
        let n = shape.elem_count();
        // SAFETY: callers immediately overwrite all `n` elements on `cuda_dev`'s stream before any
        // subsequent operation reads the returned tensor.
        let tensor = match dtype {
            DType::BF16 => wrap_cuda_slice(
                // SAFETY: caller immediately overwrites all `n` elements on `cuda_dev`'s stream before reading.
                unsafe { cuda_dev.alloc::<half::bf16>(n) }?,
                cuda_dev,
                shape.clone(),
            ),
            DType::F16 => wrap_cuda_slice(
                // SAFETY: caller immediately overwrites all `n` elements on `cuda_dev`'s stream before reading.
                unsafe { cuda_dev.alloc::<half::f16>(n) }?,
                cuda_dev,
                shape.clone(),
            ),
            DType::F32 => wrap_cuda_slice(
                // SAFETY: caller immediately overwrites all `n` elements on `cuda_dev`'s stream before reading.
                unsafe { cuda_dev.alloc::<f32>(n) }?,
                cuda_dev,
                shape.clone(),
            ),
            DType::U8 => wrap_cuda_slice(
                // SAFETY: caller immediately overwrites all `n` elements on `cuda_dev`'s stream before reading.
                unsafe { cuda_dev.alloc::<u8>(n) }?,
                cuda_dev,
                shape.clone(),
            ),
            DType::U32 => wrap_cuda_slice(
                // SAFETY: caller immediately overwrites all `n` elements on `cuda_dev`'s stream before reading.
                unsafe { cuda_dev.alloc::<u32>(n) }?,
                cuda_dev,
                shape.clone(),
            ),
            DType::I64 => wrap_cuda_slice(
                // SAFETY: caller immediately overwrites all `n` elements on `cuda_dev`'s stream before reading.
                unsafe { cuda_dev.alloc::<i64>(n) }?,
                cuda_dev,
                shape.clone(),
            ),
            DType::F64 => wrap_cuda_slice(
                // SAFETY: caller immediately overwrites all `n` elements on `cuda_dev`'s stream before reading.
                unsafe { cuda_dev.alloc::<f64>(n) }?,
                cuda_dev,
                shape.clone(),
            ),
            _ => Tensor::zeros(shape, dtype, dev)?,
        };
        Ok(tensor)
    }

    /// RAII owner for a portable device-mapped pinned host allocation (`cuMemHostAlloc`).
    ///
    /// Guarantees `cuMemFreeHost` runs on every error exit during [`MappedSlab::try_new`] as well
    /// as normal drop.
    struct PinnedHostAlloc {
        ptr: *mut c_void,
        ctx: Arc<CudaContext>,
    }

    // SAFETY: allocated with `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`, valid across
    // host threads and both CUDA contexts, and freed exactly once on `Drop`.
    unsafe impl Send for PinnedHostAlloc {}
    // SAFETY: immutable pointer address for the lifetime of the allocation; GPU accesses are
    // strictly ordered by the mapped slab's acquire/release protocol.
    unsafe impl Sync for PinnedHostAlloc {}

    impl Drop for PinnedHostAlloc {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.ctx.bind_to_thread().is_ok() {
                // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` and is freed once.
                unsafe { sys::cuMemFreeHost(self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// Permanent device-mapped pinned-host slab (`CU_MEMHOSTALLOC_PORTABLE |
    /// CU_MEMHOSTALLOC_DEVICEMAP`), per-rank local VRAM sequence counters, and pre-compiled
    /// single-CTA `tp2_collective` kernels on both GPUs.
    struct MappedSlab {
        host_alloc: PinnedHostAlloc,
        dev_ptrs: [sys::CUdeviceptr; 2],
        _local_counters: [Tensor; 2],
        counter_ptrs: [sys::CUdeviceptr; 2],
        buf_stride: usize,
        ctx0: Arc<CudaContext>,
        ctx1: Arc<CudaContext>,
        kernels: [candle_quant_kernels::tp2_collective::Tp2CollectiveKernels; 2],
    }

    impl MappedSlab {
        #[inline]
        fn host_ptr(&self) -> *mut u8 {
            self.host_alloc.ptr.cast::<u8>()
        }

        fn header_snapshot(&self) -> [u32; 8] {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            let mut out = [0u32; 8];
            let base = self.host_ptr();
            for (i, slot) in out.iter_mut().enumerate() {
                // SAFETY: `base` is a valid 512-byte-aligned pinned host allocation with
                // eight 64-byte-spaced `u32` header slots.
                *slot = unsafe { std::ptr::read_volatile(base.add(i * 64).cast::<u32>()) };
            }
            out
        }

        fn check_error(&self) -> Result<()> {
            super::check_mapped_slab_header_error(&self.header_snapshot())
        }

        fn reset_header(&self) -> Result<()> {
            // SAFETY: caller has synchronized both GPU streams so neither rank accesses the slab.
            unsafe {
                std::ptr::write_bytes(
                    self.host_ptr(),
                    0,
                    candle_quant_kernels::tp2_collective::SLAB_HEADER_BYTES,
                );
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            bind_ctx(&self.ctx0, "mapped reset counter0")?;
            cu_ok(
                // SAFETY: `counter_ptrs[0]` is a valid 4-byte `u32` allocation in `ctx0`, and rank 0's
                // stream is synchronized/idle.
                unsafe { sys::cuMemsetD32_v2(self.counter_ptrs[0], 0, 1) },
                "mapped reset counter0",
            )?;
            bind_ctx(&self.ctx1, "mapped reset counter1")?;
            cu_ok(
                // SAFETY: `counter_ptrs[1]` is a valid 4-byte `u32` allocation in `ctx1`, and rank 1's
                // stream is synchronized/idle.
                unsafe { sys::cuMemsetD32_v2(self.counter_ptrs[1], 0, 1) },
                "mapped reset counter1",
            )?;
            bind_ctx(&self.ctx0, "mapped reset restore")?;
            Ok(())
        }

        fn self_test(&self, streams: &[Arc<CudaStream>; 2], devices: &[Device; 2]) -> Result<f64> {
            const PROBE_ELEMS: usize = 5120;
            let probe_bytes = PROBE_ELEMS * DType::BF16.size_in_bytes();
            if probe_bytes > self.buf_stride {
                return Err(Error::Config(
                    "mapped slab smaller than self-test probe".into(),
                ));
            }
            let ctx0 = streams[0].context();
            let ctx1 = streams[1].context();
            let stride_u64 = self.buf_stride as u64;

            bind_ctx(ctx0, "mapped self_test alloc rank0")?;
            let b0 = Tensor::full(1.5f32, PROBE_ELEMS, &devices[0])?.to_dtype(DType::BF16)?;
            let a0 = Tensor::full(1.5f32, PROBE_ELEMS, &devices[0])?.to_dtype(DType::BF16)?;
            let out0 = Tensor::zeros(PROBE_ELEMS, DType::BF16, &devices[0])?;

            bind_ctx(ctx1, "mapped self_test alloc rank1")?;
            let b1 = Tensor::zeros(PROBE_ELEMS, DType::BF16, &devices[1])?;
            let a1 = Tensor::full(2.25f32, PROBE_ELEMS, &devices[1])?.to_dtype(DType::BF16)?;
            let out1 = Tensor::zeros(PROBE_ELEMS, DType::BF16, &devices[1])?;

            let b0_ptr = tensor_device_ptr(&b0)?;
            let b1_ptr = tensor_device_ptr(&b1)?;
            let a0_ptr = tensor_device_ptr(&a0)?;
            let a1_ptr = tensor_device_ptr(&a1)?;
            let out0_ptr = tensor_device_ptr(&out0)?;
            let out1_ptr = tensor_device_ptr(&out1)?;

            // 1. Live 2-GPU broadcast self-test (with 5s kernel watchdog).
            bind_ctx(ctx0, "mapped self_test bcast0")?;
            // SAFETY: `b0_ptr` and `self.dev_ptrs[0]`/`counter_ptrs[0]` are valid in `ctx0`.
            unsafe {
                self.kernels[0].launch_broadcast_bytes(
                    &streams[0],
                    b0_ptr,
                    0,
                    self.dev_ptrs[0],
                    self.counter_ptrs[0],
                    stride_u64,
                    probe_bytes as u32,
                    0,
                )?;
            }
            bind_ctx(ctx1, "mapped self_test bcast1")?;
            // SAFETY: `b1_ptr` and `self.dev_ptrs[1]`/`counter_ptrs[1]` are valid in `ctx1`.
            unsafe {
                self.kernels[1].launch_broadcast_bytes(
                    &streams[1],
                    0,
                    b1_ptr,
                    self.dev_ptrs[1],
                    self.counter_ptrs[1],
                    stride_u64,
                    probe_bytes as u32,
                    1,
                )?;
            }
            flush_stream_wddm(&streams[0]);
            flush_stream_wddm(&streams[1]);
            bind_ctx(ctx0, "mapped self_test sync0 bcast")?;
            cu_ok(
                // SAFETY: `streams[0]` is live and its context is bound.
                unsafe { sys::cuStreamSynchronize(streams[0].cu_stream()) },
                "mapped self_test sync0 bcast",
            )?;
            bind_ctx(ctx1, "mapped self_test sync1 bcast")?;
            cu_ok(
                // SAFETY: `streams[1]` is live and its context is bound.
                unsafe { sys::cuStreamSynchronize(streams[1].cu_stream()) },
                "mapped self_test sync1 bcast",
            )?;
            let hdr = self.header_snapshot();
            if hdr[6] != 0 {
                return Err(Error::Msg(format!(
                    "broadcast watchdog tripped: err_flag=0x{:08x}, obs={}, header={hdr:?}",
                    hdr[6], hdr[7]
                )));
            }
            let b1_vals: Vec<f32> = b1.to_dtype(DType::F32)?.to_vec1()?;
            if b1_vals.first().copied() != Some(1.5) || b1_vals.last().copied() != Some(1.5) {
                return Err(Error::Msg(format!(
                    "broadcast value mismatch: first={:?}, last={:?}",
                    b1_vals.first(),
                    b1_vals.last()
                )));
            }

            // 2. Live 2-GPU all-reduce self-test + 32-step ping-pong micro-benchmark.
            const BENCH_ITERS: usize = 32;
            let t0 = std::time::Instant::now();
            for _ in 0..BENCH_ITERS {
                bind_ctx(ctx0, "mapped self_test ar0")?;
                // SAFETY: `a0_ptr`, `out0_ptr`, `dev_ptrs[0]`, and `counter_ptrs[0]` are valid in `ctx0`.
                unsafe {
                    self.kernels[0].launch_allreduce(
                        &streams[0],
                        DType::BF16,
                        a0_ptr,
                        out0_ptr,
                        self.dev_ptrs[0],
                        self.counter_ptrs[0],
                        stride_u64,
                        PROBE_ELEMS as u32,
                        0,
                    )?;
                }
                bind_ctx(ctx1, "mapped self_test ar1")?;
                // SAFETY: `a1_ptr`, `out1_ptr`, `dev_ptrs[1]`, and `counter_ptrs[1]` are valid in `ctx1`.
                unsafe {
                    self.kernels[1].launch_allreduce(
                        &streams[1],
                        DType::BF16,
                        a1_ptr,
                        out1_ptr,
                        self.dev_ptrs[1],
                        self.counter_ptrs[1],
                        stride_u64,
                        PROBE_ELEMS as u32,
                        1,
                    )?;
                }
            }
            flush_stream_wddm(&streams[0]);
            flush_stream_wddm(&streams[1]);
            bind_ctx(ctx0, "mapped self_test sync0 ar")?;
            cu_ok(
                // SAFETY: `streams[0]` is live and its context is bound.
                unsafe { sys::cuStreamSynchronize(streams[0].cu_stream()) },
                "mapped self_test sync0 ar",
            )?;
            bind_ctx(ctx1, "mapped self_test sync1 ar")?;
            cu_ok(
                // SAFETY: `streams[1]` is live and its context is bound.
                unsafe { sys::cuStreamSynchronize(streams[1].cu_stream()) },
                "mapped self_test sync1 ar",
            )?;
            let us_per_call = t0.elapsed().as_secs_f64() * 1e6 / (BENCH_ITERS as f64);

            let hdr = self.header_snapshot();
            if hdr[6] != 0 {
                return Err(Error::Msg(format!(
                    "allreduce watchdog tripped: err_flag=0x{:08x}, obs={}, header={hdr:?}",
                    hdr[6], hdr[7]
                )));
            }
            let out0_vals: Vec<f32> = out0.to_dtype(DType::F32)?.to_vec1()?;
            let out1_vals: Vec<f32> = out1.to_dtype(DType::F32)?.to_vec1()?;
            if out0_vals.first().copied() != Some(3.75)
                || out0_vals.last().copied() != Some(3.75)
                || out1_vals.first().copied() != Some(3.75)
                || out1_vals.last().copied() != Some(3.75)
            {
                return Err(Error::Msg(format!(
                    "allreduce value mismatch: out0=({:?},{:?}), out1=({:?},{:?})",
                    out0_vals.first(),
                    out0_vals.last(),
                    out1_vals.first(),
                    out1_vals.last()
                )));
            }
            self.reset_header()?;
            Ok(us_per_call)
        }

        fn try_new(
            c0: &CudaDevice,
            c1: &CudaDevice,
            devices: &[Device; 2],
            staging_bytes: usize,
        ) -> Result<Option<Self>> {
            let s0 = c0.cuda_stream();
            let s1 = c1.cuda_stream();
            let ctx0 = s0.context();
            let ctx1 = s1.context();
            let d0 = ctx0.cu_device();
            let d1 = ctx1.cu_device();

            let mut can_map0: i32 = 0;
            let mut can_map1: i32 = 0;
            // SAFETY: `d0` and `d1` are live `CUdevice` handles and both out-pointers are valid.
            let r0 = unsafe {
                sys::cuDeviceGetAttribute(
                    &mut can_map0,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
                    d0,
                )
            };
            // SAFETY: same as above for GPU 1.
            let r1 = unsafe {
                sys::cuDeviceGetAttribute(
                    &mut can_map1,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
                    d1,
                )
            };
            if r0 != sys::CUresult::CUDA_SUCCESS
                || r1 != sys::CUresult::CUDA_SUCCESS
                || can_map0 == 0
                || can_map1 == 0
            {
                tracing::warn!(
                    ?r0,
                    ?r1,
                    can_map0,
                    can_map1,
                    "CUDA mapped host memory unavailable; using async pinned-host memcpy fallback"
                );
                return Ok(None);
            }

            let Some((buf_stride, slab_bytes)) =
                candle_quant_kernels::tp2_collective::slab_layout(staging_bytes)
            else {
                return Err(Error::Config("TP=2 mapped slab byte size overflow".into()));
            };

            // Pre-compile and resolve all four `tp2_collective` kernels on BOTH contexts before
            // returning so CUDA graph capture never triggers NVRTC or module lookups.
            let k0 = match candle_quant_kernels::tp2_collective::Tp2CollectiveKernels::load(c0) {
                Ok(k) => k,
                Err(err) => {
                    tracing::warn!(
                        %err,
                        "tp2_collective kernel compilation failed on rank 0; using async pinned-host fallback"
                    );
                    return Ok(None);
                }
            };
            let k1 = match candle_quant_kernels::tp2_collective::Tp2CollectiveKernels::load(c1) {
                Ok(k) => k,
                Err(err) => {
                    tracing::warn!(
                        %err,
                        "tp2_collective kernel compilation failed on rank 1; using async pinned-host fallback"
                    );
                    return Ok(None);
                }
            };

            bind_ctx(ctx0, "mapped slab cuMemHostAlloc")?;
            let mut raw: *mut c_void = std::ptr::null_mut();
            let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
            // SAFETY: `ctx0` is bound, `raw` is a valid out-pointer, and `slab_bytes > 0`.
            let alloc_res = unsafe { sys::cuMemHostAlloc(&mut raw, slab_bytes, flags) };
            if alloc_res != sys::CUresult::CUDA_SUCCESS || raw.is_null() {
                tracing::warn!(
                    ?alloc_res,
                    slab_bytes,
                    "cuMemHostAlloc(PORTABLE | DEVICEMAP) declined; using async pinned-host fallback"
                );
                return Ok(None);
            }
            // Wrap immediately in RAII so any `?` below frees `raw` cleanly without leaking
            // non-pageable pinned RAM.
            let host_alloc = PinnedHostAlloc {
                ptr: raw,
                ctx: ctx0.clone(),
            };
            // SAFETY: `host_alloc.ptr` is freshly allocated with `slab_bytes` writable bytes;
            // zeroing initializes `flag0/1`, `err_flag/obs`, and payload buffers to 0.
            unsafe { std::ptr::write_bytes(host_alloc.ptr.cast::<u8>(), 0, slab_bytes) };

            let mut dev_ptr0: sys::CUdeviceptr = 0;
            let map0 =
                // SAFETY: `ctx0` is bound, `host_alloc.ptr` was allocated with `DEVICEMAP`, and
                // `dev_ptr0` is a valid out-pointer.
                unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr0, host_alloc.ptr, 0) };
            bind_ctx(ctx1, "mapped slab cuMemHostGetDevicePointer_v2 rank1")?;
            let mut dev_ptr1: sys::CUdeviceptr = 0;
            let map1 =
                // SAFETY: `ctx1` is bound, `host_alloc.ptr` was allocated with `PORTABLE | DEVICEMAP`,
                // and `dev_ptr1` is a valid out-pointer.
                unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr1, host_alloc.ptr, 0) };

            if map0 != sys::CUresult::CUDA_SUCCESS
                || map1 != sys::CUresult::CUDA_SUCCESS
                || dev_ptr0 == 0
                || dev_ptr1 == 0
            {
                drop(host_alloc);
                let _ = bind_ctx(ctx0, "mapped slab map-fail restore");
                tracing::warn!(
                    ?map0,
                    ?map1,
                    "cuMemHostGetDevicePointer_v2 failed; using async pinned-host fallback"
                );
                return Ok(None);
            }

            bind_ctx(ctx0, "mapped slab local counter0")?;
            let counter0 = Tensor::zeros(1, DType::U32, &devices[0])?;
            let counter_ptr0 = tensor_device_ptr(&counter0)?;
            bind_ctx(ctx1, "mapped slab local counter1")?;
            let counter1 = Tensor::zeros(1, DType::U32, &devices[1])?;
            let counter_ptr1 = tensor_device_ptr(&counter1)?;

            bind_ctx(ctx0, "mapped slab init restore")?;
            let slab = Self {
                host_alloc,
                dev_ptrs: [dev_ptr0, dev_ptr1],
                _local_counters: [counter0, counter1],
                counter_ptrs: [counter_ptr0, counter_ptr1],
                buf_stride,
                ctx0: ctx0.clone(),
                ctx1: ctx1.clone(),
                kernels: [k0, k1],
            };
            match slab.self_test(&[s0.clone(), s1.clone()], devices) {
                Ok(us_per_call) => {
                    tracing::info!(
                        us_per_call,
                        buf_stride,
                        "TP=2 zero-copy mapped host collective self-test passed"
                    );
                    Ok(Some(slab))
                }
                Err(err) => {
                    tracing::warn!(
                        %err,
                        "TP=2 zero-copy mapped host collective self-test failed; using async pinned-host fallback"
                    );
                    drop(slab);
                    let _ = bind_ctx(ctx0, "mapped slab fallback restore");
                    Ok(None)
                }
            }
        }
    }

    /// Fallback async pinned-host staging buffers + cross-stream CUDA events allocated ONLY when
    /// [`MappedSlab::try_new`] declines zero-copy device-mapped collectives.
    struct AsyncMemcpyStaging {
        /// Fixed preallocated portable pinned buffers (`>= staging_elems * staging_dtype.size_in_bytes()`).
        /// NEVER reallocated so captured CUDA graph memcpy nodes keep valid addresses for the
        /// lifetime of the owning `TpGroup` / model (which strictly outlives `GraphRunner<'m, M>`).
        host_staging: [PinnedBuf; 2],
        /// Fixed preallocated device receive buffers (`[staging_elems]`, `staging_dtype`) on each
        /// rank so capturable steps never dynamically allocate receive targets.
        recv_staging: [Tensor; 2],
        staging_elems: usize,
        staging_dtype: DType,
        ev_fork: OwnedEvent,
        ev_join: OwnedEvent,
        ev0_ready: OwnedEvent,
        ev1_ready: OwnedEvent,
        ev0_done: OwnedEvent,
        ev1_done: OwnedEvent,
    }

    enum PinnedFastPath {
        Mapped(Box<MappedSlab>),
        AsyncMemcpy(Box<AsyncMemcpyStaging>),
    }

    /// Graph-capturable async portable pinned-host collective backend (Windows WDDM & Linux when
    /// bidirectional CUDA P2P is unavailable).
    ///
    /// Prefers `PinnedFastPath::Mapped` (zero-copy device-mapped pinned host + NVRTC single-CTA
    /// collective kernels) so per-layer collectives require ZERO cross-adapter `CUevent` fences
    /// and allocate ZERO unused memcpy staging buffers or events. Falls back to permanent
    /// preallocated portable pinned buffers (`AsyncMemcpyStaging`) with cross-stream CUDA events
    /// only when mapped host memory or kernel compilation is unavailable. Non-captured oversized
    /// prefills fall back to `overflow_buffers`.
    pub(super) struct PinnedHostBackend {
        streams: [Arc<CudaStream>; 2],
        fast_path: PinnedFastPath,
        /// Small initial portable pinned buffers grown dynamically ONLY for non-captured oversized
        /// prefills (`bytes > buf_stride` or `elems > staging_elems || dtype != staging_dtype`).
        overflow_buffers: Mutex<[PinnedBuf; 2]>,
    }

    impl PinnedHostBackend {
        pub(super) fn new(
            c0: &CudaDevice,
            c1: &CudaDevice,
            devices: &[Device; 2],
            staging_elems: usize,
            dtype: DType,
        ) -> Result<Self> {
            let s0 = c0.cuda_stream();
            let s1 = c1.cuda_stream();
            let ctx0 = s0.context();
            let ctx1 = s1.context();
            let staging_bytes = staging_elems
                .checked_mul(dtype.size_in_bytes())
                .ok_or_else(|| Error::Config("TP=2 pinned staging byte size overflow".into()))?;
            let fast_path = if let Some(slab) = MappedSlab::try_new(c0, c1, devices, staging_bytes)?
            {
                PinnedFastPath::Mapped(Box::new(slab))
            } else {
                let h0 = PinnedBuf::new(ctx0, staging_bytes)?;
                let h1 = PinnedBuf::new(ctx1, staging_bytes)?;
                let recv0 = Tensor::zeros(staging_elems, dtype, &devices[0])?;
                let recv1 = Tensor::zeros(staging_elems, dtype, &devices[1])?;
                let ev_fork = OwnedEvent::new(ctx0)?;
                let ev_join = OwnedEvent::new(ctx1)?;
                let ev0_ready = OwnedEvent::new(ctx0)?;
                let ev1_ready = OwnedEvent::new(ctx1)?;
                let ev0_done = OwnedEvent::new(ctx0)?;
                let ev1_done = OwnedEvent::new(ctx1)?;
                PinnedFastPath::AsyncMemcpy(Box::new(AsyncMemcpyStaging {
                    host_staging: [h0, h1],
                    recv_staging: [recv0, recv1],
                    staging_elems,
                    staging_dtype: dtype,
                    ev_fork,
                    ev_join,
                    ev0_ready,
                    ev1_ready,
                    ev0_done,
                    ev1_done,
                }))
            };
            let ov0 = PinnedBuf::new(ctx0, 64)?;
            let ov1 = PinnedBuf::new(ctx1, 64)?;
            bind_ctx(ctx0, "pinned init restore")?;
            Ok(Self {
                streams: [s0, s1],
                fast_path,
                overflow_buffers: Mutex::new([ov0, ov1]),
            })
        }

        pub(super) fn uses_mapped_collective(&self) -> bool {
            matches!(self.fast_path, PinnedFastPath::Mapped(_))
        }

        pub(super) fn check_collective_error(&self) -> Result<()> {
            match &self.fast_path {
                PinnedFastPath::Mapped(slab) => slab.check_error(),
                PinnedFastPath::AsyncMemcpy(_) => Ok(()),
            }
        }

        pub(super) fn allowed_host_ranges(&self) -> Vec<(usize, usize)> {
            match &self.fast_path {
                PinnedFastPath::Mapped(_) => Vec::new(),
                PinnedFastPath::AsyncMemcpy(async_staging) => vec![
                    async_staging.host_staging[0].range(),
                    async_staging.host_staging[1].range(),
                ],
            }
        }

        pub(super) fn fork_from_rank0(&self) -> Result<()> {
            let PinnedFastPath::AsyncMemcpy(async_staging) = &self.fast_path else {
                // Zero-copy mapped collectives synchronize both ranks directly over the host slab
                // and capture independent per-rank CUDA graphs (`exec0` on GPU 0, `exec1` on GPU
                // 1). Emitting a cross-adapter WDDM `CUevent` here would both add a KMD fence and
                // risk packing `ev_fork.record(s0)` into the same WDDM command buffer as a
                // subsequent spinning `tp2_broadcast_bytes(rank=0)` kernel.
                return Ok(());
            };
            async_staging.ev_fork.record(&self.streams[0])?;
            async_staging.ev_fork.wait_on(&self.streams[1])?;
            bind_ctx(self.streams[0].context(), "pinned fork_from_rank0 restore")
        }

        pub(super) fn join_to_rank0(&self) -> Result<()> {
            let PinnedFastPath::AsyncMemcpy(async_staging) = &self.fast_path else {
                return Ok(());
            };
            async_staging.ev_join.record(&self.streams[1])?;
            async_staging.ev_join.wait_on(&self.streams[0])?;
            bind_ctx(self.streams[0].context(), "pinned join_to_rank0 restore")
        }

        pub(super) fn broadcast_from_rank0(&self, t0: &Tensor, dev1: &Device) -> Result<Tensor> {
            let t0 = t0.contiguous()?;
            let elems = t0.elem_count();
            let dtype = t0.dtype();
            let bytes = elems * dtype.size_in_bytes();
            let src_ptr = tensor_device_ptr(&t0)?;
            let ctx0 = self.streams[0].context();
            let ctx1 = self.streams[1].context();

            match &self.fast_path {
                PinnedFastPath::Mapped(slab) => {
                    if bytes <= slab.buf_stride {
                        if let Ok(nbytes_u32) = u32::try_from(bytes) {
                            bind_ctx(ctx1, "mapped broadcast alloc rank1")?;
                            let out1 = alloc_uninit_cuda_tensor(dev1, t0.shape(), dtype)?;
                            let dst1_ptr = tensor_device_ptr(&out1)?;
                            let stride_u64 = slab.buf_stride as u64;
                            bind_ctx(ctx0, "mapped broadcast launch rank0")?;
                            // SAFETY: `src_ptr` holds `bytes` valid bytes in `ctx0`, `slab.dev_ptrs[0]`
                            // and `slab.counter_ptrs[0]` are valid in `ctx0`, `bytes <= buf_stride`,
                            // and rank 1 launches the matching paired broadcast immediately below.
                            unsafe {
                                slab.kernels[0].launch_broadcast_bytes(
                                    &self.streams[0],
                                    src_ptr,
                                    0,
                                    slab.dev_ptrs[0],
                                    slab.counter_ptrs[0],
                                    stride_u64,
                                    nbytes_u32,
                                    0,
                                )?;
                            }
                            bind_ctx(ctx1, "mapped broadcast launch rank1")?;
                            // SAFETY: `dst1_ptr` holds `bytes` writable bytes in `ctx1` and
                            // `slab.dev_ptrs[1]`/`counter_ptrs[1]` are valid in `ctx1`.
                            unsafe {
                                slab.kernels[1].launch_broadcast_bytes(
                                    &self.streams[1],
                                    0,
                                    dst1_ptr,
                                    slab.dev_ptrs[1],
                                    slab.counter_ptrs[1],
                                    stride_u64,
                                    nbytes_u32,
                                    1,
                                )?;
                            }
                            if !is_stream_capturing(&self.streams[0])
                                && !is_stream_capturing(&self.streams[1])
                            {
                                flush_stream_wddm(&self.streams[0]);
                                flush_stream_wddm(&self.streams[1]);
                            }
                            bind_ctx(ctx0, "mapped broadcast restore")?;
                            return Ok(out1);
                        }
                    }
                }
                PinnedFastPath::AsyncMemcpy(async_staging) => {
                    if elems <= async_staging.staging_elems && dtype == async_staging.staging_dtype
                    {
                        // Graph-capturable async fast path using permanent `host_staging[0]` and
                        // `recv_staging[1]`: zero `cuStreamSynchronize` calls and zero Mutex locks.
                        let recv1 = async_staging.recv_staging[1]
                            .narrow(0, 0, elems)?
                            .reshape(t0.shape())?;
                        let recv1_ptr = tensor_device_ptr(&recv1)?;
                        let h0 = async_staging.host_staging[0].ptr.cast::<c_void>();

                        // Ensure rank 1 finished any prior read of `host_staging[0]` / `recv_staging[1]`.
                        async_staging.ev1_ready.record(&self.streams[1])?;
                        async_staging.ev1_ready.wait_on(&self.streams[0])?;

                        bind_ctx(ctx0, "pinned broadcast async dtoh")?;
                        cu_ok(
                            // SAFETY: `h0` holds `>= bytes` permanent portable pinned bytes, `src_ptr` holds
                            // `bytes` valid device bytes in `ctx0`, and `stream0` waited on `ev1_ready`.
                            unsafe {
                                sys::cuMemcpyDtoHAsync_v2(
                                    h0,
                                    src_ptr,
                                    bytes,
                                    self.streams[0].cu_stream(),
                                )
                            },
                            "pinned broadcast async dtoh",
                        )?;
                        async_staging.ev0_done.record(&self.streams[0])?;
                        async_staging.ev0_done.wait_on(&self.streams[1])?;

                        bind_ctx(ctx1, "pinned broadcast async htod")?;
                        cu_ok(
                            // SAFETY: `recv1_ptr` holds `bytes` valid device bytes in `ctx1`, `h0` holds
                            // `bytes` portable pinned bytes written before `ev0_done`, and `stream1` waited on
                            // `ev0_done`.
                            unsafe {
                                sys::cuMemcpyHtoDAsync_v2(
                                    recv1_ptr,
                                    h0.cast_const(),
                                    bytes,
                                    self.streams[1].cu_stream(),
                                )
                            },
                            "pinned broadcast async htod",
                        )?;
                        // Copy out of fixed `recv_staging[1]` so the returned tensor never aliases it
                        // across subsequent layer all-reduces or broadcasts.
                        let out1 = recv1.copy()?;
                        bind_ctx(ctx0, "pinned broadcast async restore")?;
                        return Ok(out1);
                    }
                }
            }

            // Oversized / non-staging-dtype fallback (non-captured prefill path).
            let out1 = Tensor::zeros(t0.shape(), dtype, dev1)?;
            let dst_ptr = tensor_device_ptr(&out1)?;
            let mut bufs = self
                .overflow_buffers
                .lock()
                .expect("TP pinned overflow mutex poisoned");
            bufs[0].ensure_capacity(bytes)?;
            let host_ptr = bufs[0].ptr.cast::<c_void>();

            bind_ctx(ctx0, "pinned broadcast dtoh")?;
            cu_ok(
                // SAFETY: `host_ptr` has `>= bytes` pinned portable bytes and `src_ptr` has `bytes`.
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(host_ptr, src_ptr, bytes, self.streams[0].cu_stream())
                },
                "pinned broadcast cuMemcpyDtoHAsync_v2",
            )?;
            cu_ok(
                // SAFETY: `self.streams[0]` is live with its context bound.
                unsafe { sys::cuStreamSynchronize(self.streams[0].cu_stream()) },
                "pinned broadcast sync rank0",
            )?;

            bind_ctx(ctx1, "pinned broadcast htod")?;
            cu_ok(
                // SAFETY: `host_ptr` is populated and synchronized; `dst_ptr` has `bytes` bytes.
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dst_ptr,
                        host_ptr.cast_const(),
                        bytes,
                        self.streams[1].cu_stream(),
                    )
                },
                "pinned broadcast cuMemcpyHtoDAsync_v2",
            )?;
            cu_ok(
                // SAFETY: synchronize before dropping the overflow buffer lock so the DMA finishes
                // reading `host_ptr` before any later call overwrites it.
                unsafe { sys::cuStreamSynchronize(self.streams[1].cu_stream()) },
                "pinned broadcast sync rank1",
            )?;
            bind_ctx(ctx0, "pinned broadcast restore")?;
            Ok(out1)
        }

        pub(super) fn all_reduce_sum(
            &self,
            t0: &Tensor,
            t1: &Tensor,
            devices: &[Device; 2],
        ) -> Result<(Tensor, Tensor)> {
            let t0 = t0.contiguous()?;
            let t1 = t1.contiguous()?;
            let elems = t0.elem_count();
            let dtype = t0.dtype();
            let bytes = elems * dtype.size_in_bytes();
            let ptr0 = tensor_device_ptr(&t0)?;
            let ptr1 = tensor_device_ptr(&t1)?;
            let ctx0 = self.streams[0].context();
            let ctx1 = self.streams[1].context();

            match &self.fast_path {
                PinnedFastPath::Mapped(slab) => {
                    if bytes <= slab.buf_stride
                        && matches!(dtype, DType::BF16 | DType::F16 | DType::F32)
                    {
                        if let Ok(elems_u32) = u32::try_from(elems) {
                            bind_ctx(ctx0, "mapped all_reduce alloc rank0")?;
                            let out0 = alloc_uninit_cuda_tensor(&devices[0], t0.shape(), dtype)?;
                            let out0_ptr = tensor_device_ptr(&out0)?;

                            bind_ctx(ctx1, "mapped all_reduce alloc rank1")?;
                            let out1 = alloc_uninit_cuda_tensor(&devices[1], t1.shape(), dtype)?;
                            let out1_ptr = tensor_device_ptr(&out1)?;

                            let stride_u64 = slab.buf_stride as u64;
                            bind_ctx(ctx0, "mapped all_reduce launch rank0")?;
                            // SAFETY: `ptr0`/`out0_ptr`, `slab.dev_ptrs[0]`, and `slab.counter_ptrs[0]`
                            // are valid in `ctx0`, `bytes <= buf_stride`, and rank 1 launches the
                            // matching paired all-reduce immediately below.
                            unsafe {
                                slab.kernels[0].launch_allreduce(
                                    &self.streams[0],
                                    dtype,
                                    ptr0,
                                    out0_ptr,
                                    slab.dev_ptrs[0],
                                    slab.counter_ptrs[0],
                                    stride_u64,
                                    elems_u32,
                                    0,
                                )?;
                            }
                            bind_ctx(ctx1, "mapped all_reduce launch rank1")?;
                            // SAFETY: `ptr1`/`out1_ptr`, `slab.dev_ptrs[1]`, and `slab.counter_ptrs[1]`
                            // are valid in `ctx1`.
                            unsafe {
                                slab.kernels[1].launch_allreduce(
                                    &self.streams[1],
                                    dtype,
                                    ptr1,
                                    out1_ptr,
                                    slab.dev_ptrs[1],
                                    slab.counter_ptrs[1],
                                    stride_u64,
                                    elems_u32,
                                    1,
                                )?;
                            }
                            if !is_stream_capturing(&self.streams[0])
                                && !is_stream_capturing(&self.streams[1])
                            {
                                flush_stream_wddm(&self.streams[0]);
                                flush_stream_wddm(&self.streams[1]);
                            }
                            bind_ctx(ctx0, "mapped all_reduce restore")?;
                            return Ok((out0, out1));
                        }
                    }
                }
                PinnedFastPath::AsyncMemcpy(async_staging) => {
                    if elems <= async_staging.staging_elems && dtype == async_staging.staging_dtype
                    {
                        // Graph-capturable async fast path: ZERO `cuStreamSynchronize`, ZERO host CPU
                        // loop, ZERO Mutex locks.
                        let recv0 = async_staging.recv_staging[0]
                            .narrow(0, 0, elems)?
                            .reshape(t0.shape())?;
                        let recv1 = async_staging.recv_staging[1]
                            .narrow(0, 0, elems)?
                            .reshape(t1.shape())?;
                        let recv0_ptr = tensor_device_ptr(&recv0)?;
                        let recv1_ptr = tensor_device_ptr(&recv1)?;
                        let h0 = async_staging.host_staging[0].ptr.cast::<c_void>();
                        let h1 = async_staging.host_staging[1].ptr.cast::<c_void>();

                        // Step 1: Both streams signal that prior reads of `host_staging` and
                        // `recv_staging` completed before either stream overwrites them.
                        async_staging.ev0_ready.record(&self.streams[0])?;
                        async_staging.ev1_ready.record(&self.streams[1])?;
                        async_staging.ev1_ready.wait_on(&self.streams[0])?;
                        async_staging.ev0_ready.wait_on(&self.streams[1])?;

                        // Step 2: Concurrent async DtoH from both GPUs into their fixed portable pinned
                        // host staging buffers.
                        bind_ctx(ctx0, "pinned all_reduce async dtoh0")?;
                        cu_ok(
                            // SAFETY: `h0` holds `>= bytes` permanent portable pinned bytes, `ptr0` holds
                            // `bytes` device bytes in `ctx0`, and `stream0` waited on `ev1_ready` so rank 1
                            // finished reading `h0` from any earlier collective.
                            unsafe {
                                sys::cuMemcpyDtoHAsync_v2(
                                    h0,
                                    ptr0,
                                    bytes,
                                    self.streams[0].cu_stream(),
                                )
                            },
                            "pinned all_reduce async dtoh0",
                        )?;
                        async_staging.ev0_done.record(&self.streams[0])?;

                        bind_ctx(ctx1, "pinned all_reduce async dtoh1")?;
                        cu_ok(
                            // SAFETY: `h1` holds `>= bytes` permanent portable pinned bytes, `ptr1` holds
                            // `bytes` device bytes in `ctx1`, and `stream1` waited on `ev0_ready` so rank 0
                            // finished reading `h1` from any earlier collective.
                            unsafe {
                                sys::cuMemcpyDtoHAsync_v2(
                                    h1,
                                    ptr1,
                                    bytes,
                                    self.streams[1].cu_stream(),
                                )
                            },
                            "pinned all_reduce async dtoh1",
                        )?;
                        async_staging.ev1_done.record(&self.streams[1])?;

                        // Step 3: Cross-stream waits ensure each rank observes the peer's completed host
                        // staging buffer.
                        async_staging.ev1_done.wait_on(&self.streams[0])?;
                        async_staging.ev0_done.wait_on(&self.streams[1])?;

                        // Step 4: Concurrent async HtoD into fixed device receive buffers, then GPU add in
                        // IDENTICAL operand order `(t0 + t1)` on both ranks so rank 0 and rank 1 remain
                        // bit-identical.
                        bind_ctx(ctx0, "pinned all_reduce async htod0")?;
                        cu_ok(
                            // SAFETY: `recv0_ptr` holds `bytes` device bytes in `ctx0`, `h1` holds `bytes`
                            // portable pinned bytes written before `ev1_done`, and `stream0` waited on
                            // `ev1_done`.
                            unsafe {
                                sys::cuMemcpyHtoDAsync_v2(
                                    recv0_ptr,
                                    h1.cast_const(),
                                    bytes,
                                    self.streams[0].cu_stream(),
                                )
                            },
                            "pinned all_reduce async htod0",
                        )?;
                        let out0 = (&t0 + &recv0)?;

                        bind_ctx(ctx1, "pinned all_reduce async htod1")?;
                        cu_ok(
                            // SAFETY: `recv1_ptr` holds `bytes` device bytes in `ctx1`, `h0` holds `bytes`
                            // portable pinned bytes written before `ev0_done`, and `stream1` waited on
                            // `ev0_done`.
                            unsafe {
                                sys::cuMemcpyHtoDAsync_v2(
                                    recv1_ptr,
                                    h0.cast_const(),
                                    bytes,
                                    self.streams[1].cu_stream(),
                                )
                            },
                            "pinned all_reduce async htod1",
                        )?;
                        let out1 = (&recv1 + &t1)?;

                        bind_ctx(ctx0, "pinned all_reduce async restore")?;
                        return Ok((out0, out1));
                    }
                }
            }

            // Oversized / non-staging-dtype fallback (non-captured prefill path).
            let out0 = Tensor::zeros(t0.shape(), dtype, &devices[0])?;
            let out1 = Tensor::zeros(t1.shape(), dtype, &devices[1])?;
            let out0_ptr = tensor_device_ptr(&out0)?;
            let out1_ptr = tensor_device_ptr(&out1)?;

            let mut bufs = self
                .overflow_buffers
                .lock()
                .expect("TP pinned overflow mutex poisoned");
            bufs[0].ensure_capacity(bytes)?;
            bufs[1].ensure_capacity(bytes)?;
            let h0 = bufs[0].ptr;
            let h1 = bufs[1].ptr;

            // Async DtoH from both GPUs concurrently.
            bind_ctx(ctx0, "pinned all_reduce dtoh0")?;
            cu_ok(
                // SAFETY: `h0` holds `>= bytes` portable pinned bytes; `ptr0` holds `bytes` bytes.
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        h0.cast::<c_void>(),
                        ptr0,
                        bytes,
                        self.streams[0].cu_stream(),
                    )
                },
                "pinned all_reduce dtoh0",
            )?;
            bind_ctx(ctx1, "pinned all_reduce dtoh1")?;
            cu_ok(
                // SAFETY: `h1` holds `>= bytes` portable pinned bytes; `ptr1` holds `bytes` bytes.
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        h1.cast::<c_void>(),
                        ptr1,
                        bytes,
                        self.streams[1].cu_stream(),
                    )
                },
                "pinned all_reduce dtoh1",
            )?;

            bind_ctx(ctx0, "pinned all_reduce sync0")?;
            cu_ok(
                // SAFETY: `self.streams[0]` is live with its context bound.
                unsafe { sys::cuStreamSynchronize(self.streams[0].cu_stream()) },
                "pinned all_reduce sync0",
            )?;
            bind_ctx(ctx1, "pinned all_reduce sync1")?;
            cu_ok(
                // SAFETY: `self.streams[1]` is live with its context bound.
                unsafe { sys::cuStreamSynchronize(self.streams[1].cu_stream()) },
                "pinned all_reduce sync1",
            )?;

            // Deterministic elementwise reduction `h0[i] = h0[i] + h1[i]` in the tensor's dtype.
            match dtype {
                DType::BF16 => {
                    let a =
                        // SAFETY: both pinned buffers are aligned (page-aligned from `cuMemHostAlloc`)
                        // and hold `elems` initialized `half::bf16` values after stream sync.
                        unsafe { std::slice::from_raw_parts_mut(h0.cast::<half::bf16>(), elems) };
                    // SAFETY: `h1` is page-aligned pinned host memory holding `elems` initialized elements after stream sync.
                    let b = unsafe { std::slice::from_raw_parts(h1.cast::<half::bf16>(), elems) };
                    for (x, &y) in a.iter_mut().zip(b.iter()) {
                        *x = half::bf16::from_f32(x.to_f32() + y.to_f32());
                    }
                }
                DType::F16 => {
                    let a =
                        // SAFETY: same as BF16 branch for `half::f16`.
                        unsafe { std::slice::from_raw_parts_mut(h0.cast::<half::f16>(), elems) };
                    // SAFETY: `h1` is page-aligned pinned host memory holding `elems` initialized elements after stream sync.
                    let b = unsafe { std::slice::from_raw_parts(h1.cast::<half::f16>(), elems) };
                    for (x, &y) in a.iter_mut().zip(b.iter()) {
                        *x = half::f16::from_f32(x.to_f32() + y.to_f32());
                    }
                }
                DType::F32 => {
                    // SAFETY: same as BF16 branch for `f32`.
                    let a = unsafe { std::slice::from_raw_parts_mut(h0.cast::<f32>(), elems) };
                    // SAFETY: `h1` is page-aligned pinned host memory holding `elems` initialized elements after stream sync.
                    let b = unsafe { std::slice::from_raw_parts(h1.cast::<f32>(), elems) };
                    for (x, &y) in a.iter_mut().zip(b.iter()) {
                        *x += y;
                    }
                }
                other => {
                    let _ = bind_ctx(ctx0, "pinned all_reduce unsupported dtype restore");
                    return Err(Error::Unsupported(format!(
                        "pinned-host TP=2 all_reduce unsupported dtype {other:?}"
                    )));
                }
            }

            // Broadcast reduced result back to both GPUs concurrently.
            bind_ctx(ctx0, "pinned all_reduce htod0")?;
            cu_ok(
                // SAFETY: `h0` holds the reduced `bytes` bytes; `out0_ptr` holds `bytes` bytes.
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        out0_ptr,
                        h0.cast::<c_void>().cast_const(),
                        bytes,
                        self.streams[0].cu_stream(),
                    )
                },
                "pinned all_reduce htod0",
            )?;
            bind_ctx(ctx1, "pinned all_reduce htod1")?;
            cu_ok(
                // SAFETY: `h0` holds the reduced `bytes` bytes; `out1_ptr` holds `bytes` bytes.
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        out1_ptr,
                        h0.cast::<c_void>().cast_const(),
                        bytes,
                        self.streams[1].cu_stream(),
                    )
                },
                "pinned all_reduce htod1",
            )?;
            // Synchronize both streams before releasing the overflow buffer lock.
            bind_ctx(ctx0, "pinned all_reduce final sync0")?;
            cu_ok(
                // SAFETY: live stream, bound context.
                unsafe { sys::cuStreamSynchronize(self.streams[0].cu_stream()) },
                "pinned all_reduce final sync0",
            )?;
            bind_ctx(ctx1, "pinned all_reduce final sync1")?;
            cu_ok(
                // SAFETY: live stream, bound context.
                unsafe { sys::cuStreamSynchronize(self.streams[1].cu_stream()) },
                "pinned all_reduce final sync1",
            )?;
            bind_ctx(ctx0, "pinned all_reduce restore")?;
            Ok((out0, out1))
        }
    }

    /// RAII owner for the two initialized NCCL communicators so any error after `comm_init_all`
    /// in [`NcclBackend::new`] destroys both handles without leaking.
    #[cfg(all(target_os = "linux", feature = "nccl"))]
    struct NcclComms {
        comms: [candle_core::cuda_backend::cudarc::nccl::sys::ncclComm_t; 2],
        streams: [Arc<CudaStream>; 2],
    }

    // SAFETY: `ncclComm_t` handles are exclusively owned by `NcclComms`, synchronized via stream
    // order, and destroyed exactly once on `Drop`.
    #[cfg(all(target_os = "linux", feature = "nccl"))]
    unsafe impl Send for NcclComms {}
    #[cfg(all(target_os = "linux", feature = "nccl"))]
    unsafe impl Sync for NcclComms {}

    #[cfg(all(target_os = "linux", feature = "nccl"))]
    impl Drop for NcclComms {
        fn drop(&mut self) {
            use candle_core::cuda_backend::cudarc::nccl::result;
            for (comm, stream) in self.comms.iter_mut().zip(&self.streams) {
                if !comm.is_null() && stream.context().bind_to_thread().is_ok() {
                    // SAFETY: `*comm` was initialized by `comm_init_all`, is exclusively owned by
                    // this struct, and is destroyed once.
                    let _ = unsafe { result::comm_destroy(*comm) };
                    *comm = std::ptr::null_mut();
                }
            }
        }
    }

    #[cfg(all(target_os = "linux", feature = "nccl"))]
    pub(super) struct NcclBackend {
        inner: NcclComms,
        ev_fork: OwnedEvent,
        ev_join: OwnedEvent,
    }

    #[cfg(all(target_os = "linux", feature = "nccl"))]
    impl NcclBackend {
        fn nccl_dtype(
            dtype: DType,
        ) -> Result<candle_core::cuda_backend::cudarc::nccl::sys::ncclDataType_t> {
            use candle_core::cuda_backend::cudarc::nccl::sys::ncclDataType_t;
            match dtype {
                DType::BF16 => Ok(ncclDataType_t::ncclBfloat16),
                DType::F16 => Ok(ncclDataType_t::ncclFloat16),
                DType::F32 => Ok(ncclDataType_t::ncclFloat32),
                other => Err(Error::Unsupported(format!(
                    "NCCL TP=2 unsupported dtype {other:?}"
                ))),
            }
        }

        pub(super) fn new(
            c0: &CudaDevice,
            c1: &CudaDevice,
            _devices: &[Device; 2],
            _staging_elems: usize,
            _dtype: DType,
        ) -> Result<Self> {
            use candle_core::cuda_backend::cudarc::nccl::{result, sys as nsys};
            let s0 = c0.cuda_stream();
            let s1 = c1.cuda_stream();
            let ordinals = [s0.context().ordinal() as i32, s1.context().ordinal() as i32];
            let mut comms: [nsys::ncclComm_t; 2] = [std::ptr::null_mut(), std::ptr::null_mut()];
            // SAFETY: `comms` and `ordinals` each hold 2 valid entries for `comm_init_all`.
            unsafe { result::comm_init_all(comms.as_mut_ptr(), 2, ordinals.as_ptr()) }
                .map_err(|e| Error::Msg(format!("NCCL comm_init_all failed: {e:?}")))?;
            let inner = NcclComms {
                comms,
                streams: [s0, s1],
            };
            let ev_fork = OwnedEvent::new(inner.streams[0].context())?;
            let ev_join = OwnedEvent::new(inner.streams[1].context())?;
            bind_ctx(inner.streams[0].context(), "nccl init restore")?;
            Ok(Self {
                inner,
                ev_fork,
                ev_join,
            })
        }

        pub(super) fn fork_from_rank0(&self) -> Result<()> {
            self.ev_fork.record(&self.inner.streams[0])?;
            self.ev_fork.wait_on(&self.inner.streams[1])?;
            bind_ctx(self.inner.streams[0].context(), "nccl fork restore")
        }

        pub(super) fn join_to_rank0(&self) -> Result<()> {
            self.ev_join.record(&self.inner.streams[1])?;
            self.ev_join.wait_on(&self.inner.streams[0])?;
            bind_ctx(self.inner.streams[0].context(), "nccl join restore")
        }

        pub(super) fn broadcast_from_rank0(&self, t0: &Tensor, dev1: &Device) -> Result<Tensor> {
            use candle_core::cuda_backend::cudarc::nccl::result;
            let t0 = t0.contiguous()?;
            let dt = Self::nccl_dtype(t0.dtype())?;
            let count = t0.elem_count();
            let src0 = tensor_device_ptr(&t0)? as *const c_void;
            let out0 = Tensor::zeros(t0.shape(), t0.dtype(), t0.device())?;
            let out1 = Tensor::zeros(t0.shape(), t0.dtype(), dev1)?;
            let dst0 = tensor_device_ptr(&out0)? as *mut c_void;
            let dst1 = tensor_device_ptr(&out1)? as *mut c_void;
            result::group_start().map_err(|e| Error::Msg(format!("nccl group_start: {e:?}")))?;
            // SAFETY: valid device pointers of `count` elements on each rank's stream.
            unsafe {
                result::broadcast(
                    src0,
                    dst0,
                    count,
                    dt,
                    0,
                    self.inner.comms[0],
                    self.inner.streams[0].cu_stream() as _,
                )
                .map_err(|e| Error::Msg(format!("nccl broadcast rank0: {e:?}")))?;
                result::broadcast(
                    std::ptr::null(),
                    dst1,
                    count,
                    dt,
                    0,
                    self.inner.comms[1],
                    self.inner.streams[1].cu_stream() as _,
                )
                .map_err(|e| Error::Msg(format!("nccl broadcast rank1: {e:?}")))?;
            }
            result::group_end().map_err(|e| Error::Msg(format!("nccl group_end: {e:?}")))?;
            bind_ctx(self.inner.streams[0].context(), "nccl broadcast restore")?;
            Ok(out1)
        }

        pub(super) fn all_reduce_sum(
            &self,
            t0: &Tensor,
            t1: &Tensor,
            devices: &[Device; 2],
        ) -> Result<(Tensor, Tensor)> {
            use candle_core::cuda_backend::cudarc::nccl::{result, sys as nsys};
            let t0 = t0.contiguous()?;
            let t1 = t1.contiguous()?;
            let dt = Self::nccl_dtype(t0.dtype())?;
            let count = t0.elem_count();
            let src0 = tensor_device_ptr(&t0)? as *const c_void;
            let src1 = tensor_device_ptr(&t1)? as *const c_void;
            let out0 = Tensor::zeros(t0.shape(), t0.dtype(), &devices[0])?;
            let out1 = Tensor::zeros(t1.shape(), t1.dtype(), &devices[1])?;
            let dst0 = tensor_device_ptr(&out0)? as *mut c_void;
            let dst1 = tensor_device_ptr(&out1)? as *mut c_void;
            result::group_start().map_err(|e| Error::Msg(format!("nccl group_start: {e:?}")))?;
            // SAFETY: valid device pointers of `count` elements on each rank's stream.
            unsafe {
                result::all_reduce(
                    src0,
                    dst0,
                    count,
                    dt,
                    nsys::ncclRedOp_t::ncclSum,
                    self.inner.comms[0],
                    self.inner.streams[0].cu_stream() as _,
                )
                .map_err(|e| Error::Msg(format!("nccl all_reduce rank0: {e:?}")))?;
                result::all_reduce(
                    src1,
                    dst1,
                    count,
                    dt,
                    nsys::ncclRedOp_t::ncclSum,
                    self.inner.comms[1],
                    self.inner.streams[1].cu_stream() as _,
                )
                .map_err(|e| Error::Msg(format!("nccl all_reduce rank1: {e:?}")))?;
            }
            result::group_end().map_err(|e| Error::Msg(format!("nccl group_end: {e:?}")))?;
            bind_ctx(self.inner.streams[0].context(), "nccl all_reduce restore")?;
            Ok((out0, out1))
        }
    }
}

/// Inspect an 8-slot mapped-slab header snapshot (`hdr[6] = err_flag`, `hdr[7] = observed_peer_seq`)
/// and fail closed if the `tp2_collective.cu` spin watchdog latched an error.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn check_mapped_slab_header_error(hdr: &[u32; 8]) -> Result<()> {
    if hdr[6] != 0 {
        return Err(Error::Msg(format!(
            "TP=2 mapped collective watchdog tripped: err_flag=0x{:08x}, observed_peer_seq={}, header={hdr:?}",
            hdr[6], hdr[7]
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_slab_header_error_fails_closed_on_nonzero_watchdog_flag() {
        assert!(check_mapped_slab_header_error(&[0; 8]).is_ok());
        let err = check_mapped_slab_header_error(&[1, 1, 0, 0, 0, 0, 0x0001_0007, 42])
            .expect_err("non-zero watchdog flag must fail closed");
        let msg = err.to_string();
        assert!(msg.contains("0x00010007"), "msg={msg}");
        assert!(msg.contains("42"), "msg={msg}");
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn tp_group_is_send_and_sync() {
        assert_send_sync::<TpGroup>();
    }
    use crate::models::qwen35::MoeParams;

    fn qwen38_27b_config() -> Qwen35Config {
        let json = serde_json::json!({
            "model_type": "qwen3_5_text",
            "vocab_size": 248320,
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 17408,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "full_attention_interval": 4,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0
        });
        Qwen35Config::from_json(&json).unwrap()
    }

    fn qwen4_35b_moe_config() -> Qwen35Config {
        let mut cfg = qwen38_27b_config();
        cfg.hidden_size = 2048;
        cfg.num_layers = 40;
        cfg.num_heads = 16;
        cfg.num_kv_heads = 2;
        cfg.head_dim = 256;
        cfg.linear_num_key_heads = 16;
        cfg.linear_num_value_heads = 32;
        cfg.moe = Some(MoeParams {
            num_experts: 256,
            experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
        });
        cfg
    }

    #[test]
    fn tp2_plan_validates_qwen38_27b_and_qwen4_35b_moe_geometries() {
        let dense = validate_qwen35_tp2(&qwen38_27b_config(), None).unwrap();
        assert_eq!(dense.world_size, 2);
        assert_eq!(dense.num_heads_per_rank, 12);
        assert_eq!(dense.num_kv_heads_per_rank, 2);
        assert_eq!(dense.linear_num_key_heads_per_rank, 8);
        assert_eq!(dense.linear_num_value_heads_per_rank, 24);
        assert_eq!(dense.linear_key_dim_per_rank, 1024);
        assert_eq!(dense.linear_value_dim_per_rank, 3072);
        assert_eq!(dense.linear_conv_dim_per_rank, 5120);
        assert_eq!(dense.intermediate_size_per_rank, 8704);
        assert_eq!(dense.moe_intermediate_size_per_rank, None);

        let moe = validate_qwen35_tp2(&qwen4_35b_moe_config(), None).unwrap();
        assert_eq!(moe.num_heads_per_rank, 8);
        assert_eq!(moe.num_kv_heads_per_rank, 1);
        assert_eq!(moe.linear_num_key_heads_per_rank, 8);
        assert_eq!(moe.linear_num_value_heads_per_rank, 16);
        assert_eq!(moe.moe_intermediate_size_per_rank, Some(256));
        assert_eq!(moe.shared_expert_intermediate_size_per_rank, Some(256));
    }

    #[test]
    fn tp2_plan_refuses_odd_heads_odd_intermediates_and_misaligned_quant() {
        let mut odd_kv = qwen38_27b_config();
        odd_kv.num_kv_heads = 3;
        assert!(matches!(
            validate_qwen35_tp2(&odd_kv, None),
            Err(Error::Unsupported(_))
        ));

        let mut odd_lin = qwen38_27b_config();
        odd_lin.linear_num_key_heads = 15;
        assert!(matches!(
            validate_qwen35_tp2(&odd_lin, None),
            Err(Error::Unsupported(_))
        ));

        let mut odd_inter = qwen38_27b_config();
        odd_inter.intermediate_size = 1025;
        assert!(matches!(
            validate_qwen35_tp2(&odd_inter, None),
            Err(Error::Unsupported(_))
        ));

        let mut odd_moe = qwen4_35b_moe_config();
        odd_moe.moe.as_mut().unwrap().moe_intermediate_size = 513;
        assert!(matches!(
            validate_qwen35_tp2(&odd_moe, None),
            Err(Error::Unsupported(_))
        ));

        // 48 / 2 = 24 is not 32-aligned for GGML quantization.
        let mut misaligned = qwen4_35b_moe_config();
        misaligned.moe.as_mut().unwrap().moe_intermediate_size = 48;
        let q8 = ProjectionFormat::from(crate::primitives::projection::QuantSpec::q8());
        assert!(matches!(
            validate_qwen35_tp2(&misaligned, Some(&q8)),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn deltanet_qkv_row_sharding_preserves_q_k_v_contiguous_layout() {
        // full_key_dim = 4 (Q: 0..4, K: 4..8), full_value_dim = 6 (V: 8..14), cols = 2
        let rows: Vec<f32> = (0..14 * 2).map(|i| i as f32).collect();
        let full = Tensor::from_vec(rows, (14, 2), &Device::Cpu).unwrap();
        let r0 = shard_deltanet_qkv_rows(&full, 4, 6, 0).unwrap();
        let r1 = shard_deltanet_qkv_rows(&full, 4, 6, 1).unwrap();
        assert_eq!(r0.dims(), &[7, 2]);
        assert_eq!(r1.dims(), &[7, 2]);
        // Rank 0 gets Q[0..2], K[4..6], V[8..11]
        assert_eq!(
            r0.to_vec2::<f32>().unwrap(),
            vec![
                vec![0.0, 1.0],
                vec![2.0, 3.0],
                vec![8.0, 9.0],
                vec![10.0, 11.0],
                vec![16.0, 17.0],
                vec![18.0, 19.0],
                vec![20.0, 21.0],
            ]
        );
        // Rank 1 gets Q[2..4], K[6..8], V[11..14]
        assert_eq!(
            r1.to_vec2::<f32>().unwrap(),
            vec![
                vec![4.0, 5.0],
                vec![6.0, 7.0],
                vec![12.0, 13.0],
                vec![14.0, 15.0],
                vec![22.0, 23.0],
                vec![24.0, 25.0],
                vec![26.0, 27.0],
            ]
        );
    }

    #[test]
    fn cpu_loopback_collective_and_transport_policy_parsing() {
        assert_eq!(
            TpTransportPolicy::parse(None).unwrap(),
            TpTransportPolicy::Auto
        );
        assert_eq!(
            TpTransportPolicy::parse(Some("p2p")).unwrap(),
            TpTransportPolicy::CudaP2p
        );
        assert_eq!(
            TpTransportPolicy::parse(Some("PINNED_HOST")).unwrap(),
            TpTransportPolicy::PinnedHost
        );
        assert_eq!(
            TpTransportPolicy::parse(Some("nccl")).unwrap(),
            TpTransportPolicy::Nccl
        );
        assert!(matches!(
            TpTransportPolicy::parse(Some("rdma")),
            Err(Error::Config(_))
        ));

        assert!(TpTransport::CudaP2p.supports_cuda_graph());
        assert!(TpTransport::Nccl.supports_cuda_graph());
        assert!(TpTransport::PinnedHost.supports_cuda_graph());
        assert!(!TpTransport::CpuLoopback.supports_cuda_graph());

        let tp = TpGroup::new_cpu_loopback(8, DType::F32);
        assert_eq!(tp.world_size(), 2);
        assert_eq!(tp.transport(), TpTransport::CpuLoopback);
        assert!(tp.graph_allowed_host_ranges().is_empty());
        let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 4), &Device::Cpu).unwrap();
        let b = Tensor::from_vec(vec![10.0f32, 20.0, 30.0, 40.0], (1, 1, 4), &Device::Cpu).unwrap();
        let (r0, r1) = tp.all_reduce_sum(&a, &b).unwrap();
        assert_eq!(
            r0.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![11.0, 22.0, 33.0, 44.0]
        );
        assert_eq!(
            r1.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![11.0, 22.0, 33.0, 44.0]
        );
        let bc = tp.broadcast_from_rank0(&a).unwrap();
        assert_eq!(
            bc.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn column_and_row_sharded_linear_algebra_identity() {
        // Pure linear-algebra check: W_down @ (W_up @ x) == W_down_0 @ (W_up_0 @ x) + W_down_1 @ (W_up_1 @ x)
        let x = Tensor::from_vec(vec![0.5f32, -1.25, 2.0, 0.75], (1, 4), &Device::Cpu).unwrap();
        let w_up = Tensor::from_vec(
            (0..24)
                .map(|i| ((i as f32) - 11.0) * 0.125)
                .collect::<Vec<_>>(),
            (6, 4),
            &Device::Cpu,
        )
        .unwrap();
        let w_down = Tensor::from_vec(
            (0..24)
                .map(|i| ((i as f32) - 7.0) * 0.125)
                .collect::<Vec<_>>(),
            (4, 6),
            &Device::Cpu,
        )
        .unwrap();
        let ref_y = x
            .matmul(&w_up.t().unwrap())
            .unwrap()
            .matmul(&w_down.t().unwrap())
            .unwrap();

        let w_up0 = shard_tensor_half(&w_up, 0, 0).unwrap();
        let w_up1 = shard_tensor_half(&w_up, 0, 1).unwrap();
        let w_down0 = shard_tensor_half(&w_down, 1, 0).unwrap();
        let w_down1 = shard_tensor_half(&w_down, 1, 1).unwrap();
        let y0 = x
            .matmul(&w_up0.t().unwrap())
            .unwrap()
            .matmul(&w_down0.t().unwrap())
            .unwrap();
        let y1 = x
            .matmul(&w_up1.t().unwrap())
            .unwrap()
            .matmul(&w_down1.t().unwrap())
            .unwrap();
        let tp = TpGroup::new_cpu_loopback(4, DType::F32);
        let (r0, r1) = tp.all_reduce_sum(&y0, &y1).unwrap();

        let got0 = r0.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let got1 = r1.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let want = ref_y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(got0, got1);
        for (g, w) in got0.iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-6, "got {g} != want {w}");
        }
    }
}
