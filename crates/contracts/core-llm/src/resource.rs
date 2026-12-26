//! Request-scoped memory admission for local LLM providers.

use crate::{Error, RequestResourceExhausted, Result};

/// Deterministic operational override used by CI and by discrete-device launchers.
pub const AVAILABLE_MEMORY_OVERRIDE: &str = "SCENEWORKS_LLM_AVAILABLE_MEMORY_BYTES";

/// Loaded decoder geometry used to price KV and eager-attention workspaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LlmMemoryGeometry {
    pub query_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub layers: u64,
    /// Scalar width of the K/V cache, decoder activations, and logits: the decoder's compute
    /// dtype (2 for a BF16 decoder, 4 for an F32 one).
    pub element_bytes: u64,
    /// Scalar width of the attention scores, additive mask, and softmax weights the attention
    /// workspace term prices. A backend whose score path upcasts (MLX's eager SDPA computes scores
    /// in F32 for a BF16 decoder) declares that width here rather than widening every other term.
    pub score_element_bytes: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub vocab_size: u64,
    pub recurrent_bytes: u64,
}

impl LlmMemoryGeometry {
    /// The K/V cache geometry these terms price.
    pub fn kv_shape(&self) -> crate::KvCacheShape {
        crate::KvCacheShape {
            layers: self.layers,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            element_bytes: self.element_bytes,
        }
    }
}

/// Conservative checked estimate for request-owned native memory.
///
/// With `mtp_width > 0` the recurrent-state term is charged three times — the live state plus the
/// copies a clone/replay MTP loop holds while it verifies and restores. A backend whose
/// `geometry.recurrent_bytes` already prices every rollback copy its cache holds uses
/// [`estimate_request_bytes_with_recurrent_copies`] instead.
pub fn estimate_request_bytes(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
) -> Option<u64> {
    estimate_request_bytes_with_recurrent_copies(
        prompt_tokens,
        max_new_tokens,
        geometry,
        vision_workspace_bytes,
        mtp_width,
        if mtp_width > 0 { 3 } else { 1 },
    )
}

/// [`estimate_request_bytes`] with the recurrent-state multiplier chosen by the caller:
/// `geometry.recurrent_bytes` is charged exactly `recurrent_copies` times, whatever `mtp_width`
/// is. Every other term is identical. The eager counterpart of
/// [`estimate_chunked_request_bytes_with_recurrent_copies`], with the same contract:
/// `recurrent_copies == 0` is refused (`None`).
pub fn estimate_request_bytes_with_recurrent_copies(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
    recurrent_copies: u64,
) -> Option<u64> {
    if recurrent_copies == 0 {
        return None;
    }
    let prompt = u64::try_from(prompt_tokens).ok()?;
    let total = prompt.checked_add(u64::from(max_new_tokens))?;
    // Eager prefill materializes scores, the additive mask, and softmax weights.
    let attention = prompt
        .checked_mul(prompt)?
        .checked_mul(geometry.query_heads)?
        .checked_mul(geometry.score_element_bytes)?
        .checked_mul(3)?;
    // K and V caches for every layer through the requested terminal position.
    let kv = total
        .checked_mul(geometry.layers)?
        .checked_mul(geometry.kv_heads)?
        .checked_mul(geometry.head_dim)?
        .checked_mul(geometry.element_bytes)?
        .checked_mul(2)?;
    // Include predictor cache, draft verification positions, and clone/replay rollback state.
    let mtp = if mtp_width > 0 {
        kv.checked_mul(2)?.checked_add(
            u64::from(mtp_width)
                .checked_mul(geometry.hidden_size.checked_add(geometry.vocab_size)?)?
                .checked_mul(geometry.element_bytes)?,
        )?
    } else {
        0
    };
    // Projection/MLP intermediates and logits are materialized during eager prefill.
    let activations = prompt
        .checked_mul(
            geometry
                .intermediate_size
                .checked_mul(3)?
                .checked_add(geometry.hidden_size.checked_mul(8)?)?
                .checked_add(geometry.vocab_size)?,
        )?
        .checked_mul(geometry.element_bytes)?;
    attention
        .checked_add(kv)?
        .checked_add(mtp)?
        .checked_add(vision_workspace_bytes)?
        .checked_add(activations)?
        .checked_add(geometry.recurrent_bytes.checked_mul(recurrent_copies)?)
}

/// Conservative checked estimate for a request whose attention implementation bounds the number
/// of simultaneously materialized query rows and whose prefill projects only the final hidden row
/// to vocabulary logits.
///
/// `max_attention_query_tokens` must be the same non-zero tile bound enforced by the backend's
/// attention runtime. KV, speculative rollback, media, decoder activation, and recurrent-state
/// costs remain fully priced; only the two prompt-scaled tensors proven absent from that runtime
/// path differ from [`estimate_request_bytes`].
///
/// With `mtp_width > 0` the recurrent-state term is charged three times — the live state plus the
/// copies a clone/replay MTP loop holds while it verifies and restores. A backend whose
/// `geometry.recurrent_bytes` already prices every rollback copy its cache holds uses
/// [`estimate_chunked_request_bytes_with_recurrent_copies`] instead.
pub fn estimate_chunked_request_bytes(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
    max_attention_query_tokens: usize,
) -> Option<u64> {
    estimate_chunked_request_bytes_with_recurrent_copies(
        prompt_tokens,
        max_new_tokens,
        geometry,
        vision_workspace_bytes,
        mtp_width,
        max_attention_query_tokens,
        if mtp_width > 0 { 3 } else { 1 },
    )
}

/// [`estimate_chunked_request_bytes`] with the recurrent-state multiplier chosen by the caller:
/// `geometry.recurrent_bytes` is charged exactly `recurrent_copies` times, whatever `mtp_width`
/// is. Every other term is identical.
///
/// Pass `1` when `geometry.recurrent_bytes` is already the whole recurrent footprint of the
/// request's cache — e.g. a cache that rolls back by selecting a slot of a preallocated
/// per-token checkpoint ring priced into the geometry, and never clones. A clone/replay MTP loop
/// keeps the `3` [`estimate_chunked_request_bytes`] applies. `recurrent_copies == 0` is refused
/// (`None`): it would drop the recurrent state from admission altogether.
pub fn estimate_chunked_request_bytes_with_recurrent_copies(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
    max_attention_query_tokens: usize,
    recurrent_copies: u64,
) -> Option<u64> {
    if max_attention_query_tokens == 0 {
        return None;
    }
    let prompt = u64::try_from(prompt_tokens).ok()?;
    let attention_rows = prompt.min(u64::try_from(max_attention_query_tokens).ok()?);
    let attention = prompt
        .checked_mul(attention_rows)?
        .checked_mul(geometry.query_heads)?
        .checked_mul(geometry.score_element_bytes)?
        .checked_mul(3)?;
    estimate_tiled_request_bytes_with_recurrent_copies(
        prompt_tokens,
        max_new_tokens,
        geometry,
        vision_workspace_bytes,
        mtp_width,
        attention,
        recurrent_copies,
    )
}

/// [`estimate_chunked_request_bytes_with_recurrent_copies`] with the prompt-scaled attention
/// workspace supplied by the backend instead of derived from a row bound: for an attention runtime
/// whose per-tile transient is not a per-head score/mask/softmax set (e.g. a fused kernel that
/// keeps scores on chip and only slices an explicit mask per tile). Every other term is identical;
/// `recurrent_copies == 0` is refused (`None`).
pub fn estimate_tiled_request_bytes_with_recurrent_copies(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
    attention_workspace_bytes: u64,
    recurrent_copies: u64,
) -> Option<u64> {
    let prompt = u64::try_from(prompt_tokens).ok()?;
    let total = prompt.checked_add(u64::from(max_new_tokens))?;
    let kv = geometry.kv_shape().dense_bytes(total)?;
    estimate_tiled_request_bytes_with_kv_bytes(
        prompt_tokens,
        geometry,
        vision_workspace_bytes,
        mtp_width,
        attention_workspace_bytes,
        recurrent_copies,
        kv,
    )
}

/// [`estimate_tiled_request_bytes_with_recurrent_copies`] with the request's K/V cache bytes
/// supplied by the backend instead of priced dense: for a request the backend serves from a
/// compressed cache ([`crate::compressed_kv_cache_bytes`]). `kv_cache_bytes` must cover every
/// position through the requested terminal one; every other term is identical, and
/// `recurrent_copies == 0` is refused (`None`).
pub fn estimate_tiled_request_bytes_with_kv_bytes(
    prompt_tokens: usize,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
    attention_workspace_bytes: u64,
    recurrent_copies: u64,
    kv_cache_bytes: u64,
) -> Option<u64> {
    if recurrent_copies == 0 {
        return None;
    }
    let attention = attention_workspace_bytes;
    let prompt = u64::try_from(prompt_tokens).ok()?;
    let kv = kv_cache_bytes;
    let mtp = if mtp_width > 0 {
        kv.checked_mul(2)?.checked_add(
            u64::from(mtp_width)
                .checked_mul(geometry.hidden_size.checked_add(geometry.vocab_size)?)?
                .checked_mul(geometry.element_bytes)?,
        )?
    } else {
        0
    };
    let activations = tiled_prefill_activation_bytes(prompt, geometry)?;
    attention
        .checked_add(kv)?
        .checked_add(mtp)?
        .checked_add(vision_workspace_bytes)?
        .checked_add(activations)?
        .checked_add(geometry.recurrent_bytes.checked_mul(recurrent_copies)?)
}

/// Decoder activations a tiled prefill of `prompt_tokens` holds at once: one decoder layer's live
/// projections, MLP tensors, and residuals across the whole prompt, plus one row of vocabulary
/// logits (the backend narrows the final hidden state before applying lm_head). This is the
/// activation term of [`estimate_tiled_request_bytes_with_recurrent_copies`], exposed so a caller
/// pricing a prompt's prefill outside a request admission prices it identically.
pub fn tiled_prefill_activation_bytes(
    prompt_tokens: u64,
    geometry: LlmMemoryGeometry,
) -> Option<u64> {
    prompt_tokens
        .checked_mul(
            geometry
                .intermediate_size
                .checked_mul(3)?
                .checked_add(geometry.hidden_size.checked_mul(8)?)?,
        )?
        .checked_mul(geometry.element_bytes)?
        .checked_add(geometry.vocab_size.checked_mul(geometry.element_bytes)?)
}

/// Reject an estimated request before native tensor allocation.
pub fn admit_request_memory(required: u64, available: u64) -> Result<()> {
    if required > available {
        return Err(Error::InvalidRequest(format!(
            "request requires an estimated {required} bytes of native workspace but only {available} bytes are available; reduce prompt/media length or max_new_tokens"
        )));
    }
    Ok(())
}

/// Reject a model **load** whose estimated resident weights and load-time conversions exceed the
/// available memory, before any weight is read (sc-24446). The same check as
/// [`admit_request_memory`], worded as the load refusal it is: a request-side remedy (shorter
/// prompt, fewer new tokens) cannot help a load.
pub fn admit_load_memory(required: u64, available: u64) -> Result<()> {
    if required > available {
        return Err(Error::InvalidRequest(format!(
            "load admission: loading this model requires an estimated {required} bytes of resident weights and load-time conversions but only {available} bytes are available; free memory or load a smaller model or quantization tier"
        )));
    }
    Ok(())
}

/// What a Qwen4 load leaves room for before it loads an accelerator: describing a photograph of a
/// megapixel (this many pixels a side) beside a few thousand tokens of text.
pub const DESCRIBED_PICTURE_SIDE: usize = 1024;

/// The prompt of that request, with the picture, and its reply.
pub const DESCRIBE_REQUEST_TOKENS: (usize, u32) = (3072, 512);

/// Whether a load that leaves `spare` bytes leaves a request the `needed` ones it works with: what is
/// optional in the model is left out where it does not.
pub fn admit_working_room(spare: u64, needed: u64) -> Result<()> {
    if needed > spare {
        return Err(Error::InvalidRequest(format!(
            "load admission: it leaves {spare} bytes for requests, and a request that describes a picture needs {needed}"
        )));
    }
    Ok(())
}

/// Load admission for a target plus a named draft model (epic sc-24432 E7, story sc-24436): the
/// draft's weights are admitted **beside** the target's, never instead of them. `Err` when the
/// target alone does not fit — the ordinary load refusal, a draft never masks it; `Ok(None)` when
/// both fit (load the draft); `Ok(Some(reason))` when the target fits but the draft does not
/// fit beside it — the draft is refused with that reason and the target loads alone (E2: a
/// draft never fails the load).
pub fn admit_draft_load(
    target_required: u64,
    draft_required: u64,
    available: u64,
) -> Result<Option<String>> {
    admit_load_memory(target_required, available)?;
    Ok(match target_required.checked_add(draft_required) {
        Some(both) if both <= available => None,
        _ => Some(format!(
            "draft model: its load needs an estimated {draft_required} bytes beside the \
             target's {target_required}, but only {available} bytes are available"
        )),
    })
}

/// Reject an architecturally valid generation request with typed preallocation evidence.
pub fn admit_request_memory_with_geometry(
    prompt_tokens: usize,
    max_new_tokens: u32,
    max_context_tokens: usize,
    required_bytes: u64,
    available_bytes: u64,
) -> Result<()> {
    if required_bytes > available_bytes {
        return Err(Error::RequestResourceExhausted(RequestResourceExhausted {
            mid_request: false,
            prompt_tokens,
            max_new_tokens,
            max_context_tokens,
            required_bytes,
            available_bytes,
        }));
    }
    Ok(())
}

/// An operational budget caps measured availability; it never substitutes for capacity.
pub fn operational_memory_override() -> Result<Option<u64>> {
    match std::env::var(AVAILABLE_MEMORY_OVERRIDE) {
        Ok(value) => parse_memory_budget(Some(&value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(Error::InvalidRequest(
            "memory budget is not valid Unicode".into(),
        )),
    }
}

fn parse_memory_budget(value: Option<&str>) -> Result<Option<u64>> {
    value
        .map(|value| {
            value.parse::<u64>().map_err(|_| {
                Error::InvalidRequest(format!(
                    "{AVAILABLE_MEMORY_OVERRIDE} must be an unsigned byte count"
                ))
            })
        })
        .transpose()
}

/// Fail closed when capacity is unknown, and cap a valid budget by current capacity.
pub fn effective_memory_budget(capacity: Option<u64>, budget: Option<u64>) -> Result<u64> {
    let capacity = capacity.ok_or_else(|| {
        Error::InvalidRequest(
            "request admission could not read current device/host available memory".into(),
        )
    })?;
    Ok(budget.map_or(capacity, |budget| capacity.min(budget)))
}

/// Fresh host/unified-memory availability snapshot. This is never used as CUDA capacity.
///
/// This is the one host-availability probe for both contracts: gen-core's MOSS recovery
/// (`gen_core_moss_image::moss_image_training::recovery::host::available_bytes`) wraps it (sc-27317). Every
/// arm queries the kernel in-process; it never spawns a helper process by bare name, so admission
/// carries no per-request process start-up cost and no Windows application-directory search
/// (sc-27306, sc-27311).
///
/// - Linux: `/proc/meminfo` `MemAvailable`.
/// - Windows: `GlobalMemoryStatusEx` `ullAvailPhys`.
/// - macOS: `host_statistics64(HOST_VM_INFO64)` free + purgeable + reclaimable file-backed pages
///   (external minus speculative, since the kernel free count already includes speculative
///   read-ahead). Inactive *anonymous* pages are deliberately not credited: reclaiming them means
///   compression or swap, so they are not available for a new allocation.
///
/// Returns `None` when the platform query fails or reports zero; callers fail closed through
/// [`effective_memory_budget`].
pub fn available_host_memory_bytes() -> Option<u64> {
    host_memory::available_bytes().filter(|bytes| *bytes > 0)
}

#[cfg(target_os = "linux")]
mod host_memory {
    pub(super) fn available_bytes() -> Option<u64> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kib = text.lines().find_map(|line| {
            line.strip_prefix("MemAvailable:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })?;
        kib.checked_mul(1024)
    }
}

#[cfg(target_os = "windows")]
mod host_memory {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    pub(super) fn available_bytes() -> Option<u64> {
        // SAFETY: MEMORYSTATUSEX is a plain-data struct for which all-zero bytes are valid.
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: `status` is a live, writable MEMORYSTATUSEX whose dwLength is set as the API
        // requires; the call only writes into it.
        if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
            return None;
        }
        Some(status.ullAvailPhys)
    }
}

#[cfg(target_os = "macos")]
mod host_memory {
    // libc 0.2.186 exposes the Mach types and host query, but not this System symbol.
    // Release the send right returned by mach_host_self.
    // SAFETY: the declaration matches `kern_return_t mach_port_deallocate(ipc_space_t task,
    // mach_port_name_t name)` from <mach/mach_port.h> (both port types are `mach_port_t`-sized
    // u32).
    unsafe extern "C" {
        fn mach_port_deallocate(
            task: libc::mach_port_t,
            name: libc::mach_port_t,
        ) -> libc::kern_return_t;
    }

    #[allow(deprecated)]
    pub(super) fn available_bytes() -> Option<u64> {
        // SAFETY: vm_statistics64 is a plain-data struct for which all-zero bytes are valid.
        let mut info: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: sysconf has no memory-safety preconditions.
        let page_size = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
        // SAFETY: mach_host_self has no preconditions; the send right is released below.
        let host = unsafe { libc::mach_host_self() };
        // SAFETY: `info` is a live vm_statistics64 and `count` holds its size in integer_t units,
        // which is exactly the buffer contract of HOST_VM_INFO64.
        let result = unsafe {
            libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                &mut info as *mut _ as libc::host_info64_t,
                &mut count,
            )
        };
        // SAFETY: `host` is the send right obtained above and is not used after this call.
        unsafe { mach_port_deallocate(libc::mach_task_self(), host) };
        if result != libc::KERN_SUCCESS || page_size == 0 || count != libc::HOST_VM_INFO64_COUNT {
            return None;
        }
        let reclaimable = info
            .external_page_count
            .saturating_sub(info.speculative_count);
        u64::from(info.free_count)
            .checked_add(u64::from(info.purgeable_count))
            .and_then(|pages| pages.checked_add(u64::from(reclaimable)))
            .and_then(|pages| pages.checked_mul(page_size))
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
mod host_memory {
    pub(super) fn available_bytes() -> Option<u64> {
        None
    }
}

/// Sum only checkpoint payload files without reading weights into memory.
pub fn checkpoint_payload_bytes(source: &std::path::Path) -> Result<u64> {
    let io_error = |error: std::io::Error| Error::Load(format!("checkpoint admission: {error}"));
    if source.is_file() {
        return source.metadata().map(|m| m.len()).map_err(io_error);
    }
    let mut total = 0u64;
    for entry in std::fs::read_dir(source).map_err(io_error)? {
        let path = entry.map_err(io_error)?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            total = total
                .checked_add(path.metadata().map_err(io_error)?.len())
                .ok_or_else(|| Error::Load("checkpoint byte count overflow".into()))?;
        }
    }
    Ok(total)
}

/// Largest checkpoint payload file loaded into a host buffer at one time.
///
/// Candle's safetensors loader processes a sharded directory sequentially: `std::fs::read` owns one
/// shard buffer, its tensors are copied to the target device, and that buffer is dropped before the
/// next shard. A single-file checkpoint has that file's full size as its staging requirement.
pub fn checkpoint_staging_bytes(source: &std::path::Path) -> Result<u64> {
    let io_error = |error: std::io::Error| Error::Load(format!("checkpoint admission: {error}"));
    if source.is_file() {
        return source.metadata().map(|m| m.len()).map_err(io_error);
    }
    let mut largest = 0u64;
    for entry in std::fs::read_dir(source).map_err(io_error)? {
        let path = entry.map_err(io_error)?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            largest = largest.max(path.metadata().map_err(io_error)?.len());
        }
    }
    Ok(largest)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// sc-27306 / sc-27311 / sc-27317: every supported host answers the availability probe
    /// in-process with a positive byte count (no helper process to find or fail to spawn).
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
    #[test]
    fn the_host_probe_reports_available_memory_in_process() {
        let available = available_host_memory_bytes();
        assert!(available.is_some_and(|bytes| bytes > 0), "{available:?}");
    }

    /// E7: a draft is admitted only beside the target; a target that does not fit is refused as
    /// before (a draft never masks it), and a draft without room is refused by name while the
    /// target still loads.
    #[test]
    fn a_draft_is_admitted_beside_the_target_or_refused_by_name() {
        assert_eq!(admit_draft_load(60, 40, 100).unwrap(), None);
        let why = admit_draft_load(60, 41, 100).unwrap().unwrap();
        assert!(
            why.starts_with("draft model:") && why.contains("41") && why.contains("100"),
            "{why}"
        );
        let target = admit_draft_load(101, 0, 100).expect_err("the target alone");
        assert!(target.to_string().contains("load admission:"), "{target}");
        assert!(admit_draft_load(60, u64::MAX, 100).unwrap().is_some());
    }

    #[test]
    fn estimate_is_checked_and_prices_quadratic_prefill() {
        let geometry = LlmMemoryGeometry {
            query_heads: 24,
            kv_heads: 4,
            head_dim: 128,
            layers: 40,
            element_bytes: 4,
            score_element_bytes: 4,
            hidden_size: 5120,
            intermediate_size: 17408,
            vocab_size: 248320,
            recurrent_bytes: 1024,
        };
        let short = estimate_request_bytes(1024, 16, geometry, 0, 0).unwrap();
        let long = estimate_request_bytes(131_072, 16, geometry, 0, 0).unwrap();
        assert!(long > short * 1_000);
        assert!(
            admit_request_memory(long, 102_171_148_288).is_err(),
            "architecturally valid long context must still fail closed when current capacity is insufficient"
        );
        assert!(estimate_request_bytes(usize::MAX, u32::MAX, geometry, 0, 3).is_none());
    }

    /// The tiled estimate is the chunked one with the attention term replaced by the caller's bytes:
    /// equal at the chunked term, and it moves one-for-one with the supplied workspace.
    #[test]
    fn tiled_estimate_is_the_chunked_estimate_with_a_supplied_attention_term() {
        let g = LlmMemoryGeometry {
            query_heads: 24,
            kv_heads: 8,
            head_dim: 128,
            layers: 28,
            element_bytes: 2,
            score_element_bytes: 4,
            hidden_size: 3072,
            intermediate_size: 8192,
            vocab_size: 128_256,
            recurrent_bytes: 0,
        };
        let (prompt, rows) = (4096u64, 8u64);
        let chunked_term = prompt * rows * g.query_heads * g.score_element_bytes * 3;
        let chunked =
            estimate_chunked_request_bytes_with_recurrent_copies(4096, 16, g, 0, 0, 8, 1).unwrap();
        let tiled = |attention| {
            estimate_tiled_request_bytes_with_recurrent_copies(4096, 16, g, 0, 0, attention, 1)
                .unwrap()
        };
        assert_eq!(tiled(chunked_term), chunked);
        assert_eq!(tiled(chunked_term + 12_345), chunked + 12_345);
        assert_eq!(
            estimate_tiled_request_bytes_with_recurrent_copies(4096, 16, g, 0, 0, 0, 0),
            None
        );
    }

    /// The supplied-KV estimator differs from the dense one only in the K/V term: dense pricing is
    /// `(prompt + max_new) · layers · kv_heads · head_dim · element_bytes · 2`.
    #[test]
    fn supplied_kv_bytes_replace_only_the_dense_kv_term() {
        let g = LlmMemoryGeometry {
            query_heads: 24,
            kv_heads: 8,
            head_dim: 128,
            layers: 28,
            element_bytes: 2,
            score_element_bytes: 4,
            hidden_size: 3072,
            intermediate_size: 8192,
            vocab_size: 128_256,
            recurrent_bytes: 0,
        };
        let dense_kv = (4096 + 16) * 28 * 8 * 128 * 2 * 2;
        assert_eq!(g.kv_shape().dense_bytes(4096 + 16), Some(dense_kv));
        let dense = estimate_tiled_request_bytes_with_recurrent_copies(4096, 16, g, 0, 0, 77, 1);
        let supplied =
            |kv| estimate_tiled_request_bytes_with_kv_bytes(4096, g, 0, 0, 77, 1, kv).unwrap();
        assert_eq!(dense, Some(supplied(dense_kv)));
        assert_eq!(supplied(dense_kv) - supplied(1_000), dense_kv - 1_000);
        assert_eq!(
            estimate_tiled_request_bytes_with_kv_bytes(4096, g, 0, 0, 77, 0, 1),
            None
        );
    }

    #[test]
    fn chunked_estimate_prices_runtime_tile_and_last_row_logits() {
        let geometry = LlmMemoryGeometry {
            query_heads: 40,
            kv_heads: 4,
            head_dim: 128,
            layers: 64,
            element_bytes: 4,
            score_element_bytes: 4,
            hidden_size: 5120,
            intermediate_size: 17_408,
            vocab_size: 248_320,
            recurrent_bytes: 0,
        };
        let chunked = estimate_chunked_request_bytes(29_600, 128, geometry, 0, 0, 8).unwrap();
        let eager = estimate_request_bytes(29_600, 128, geometry, 0, 0).unwrap();
        assert_eq!(chunked, 18_940_659_712);
        assert!(chunked < 36_000_000_000);
        assert!(eager > 400_000_000_000);
        assert!(estimate_chunked_request_bytes(128, 16, geometry, 0, 0, 0).is_none());
        assert!(estimate_chunked_request_bytes(usize::MAX, u32::MAX, geometry, 0, 3, 8).is_none());
    }

    /// sc-20671: the compute width prices K/V, activations, logits and MTP state; only the
    /// attention-score term takes the score width. A BF16 decoder with F32 eager scores must not
    /// be charged a 4-byte K/V cache, and must still be charged 4-byte scores.
    #[test]
    fn compute_and_score_widths_price_separate_terms() {
        let geometry = LlmMemoryGeometry {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 64,
            layers: 4,
            element_bytes: 2,
            score_element_bytes: 4,
            hidden_size: 256,
            intermediate_size: 512,
            vocab_size: 1024,
            recurrent_bytes: 4096,
        };
        let (prompt, new, rows, mtp) = (300_u64, 20_u64, 8_u64, 3_u64);
        let g = geometry;
        let kv = (prompt + new) * g.layers * g.kv_heads * g.head_dim * g.element_bytes * 2;
        let mtp_bytes = kv * 2 + mtp * (g.hidden_size + g.vocab_size) * g.element_bytes;
        let mlp = g.intermediate_size * 3 + g.hidden_size * 8;
        let eager = prompt * prompt * g.query_heads * g.score_element_bytes * 3
            + kv
            + mtp_bytes
            + prompt * (mlp + g.vocab_size) * g.element_bytes
            + g.recurrent_bytes * 3;
        assert_eq!(
            estimate_request_bytes(300, 20, geometry, 0, 3).unwrap(),
            eager
        );
        let chunked = prompt * rows * g.query_heads * g.score_element_bytes * 3
            + kv
            + mtp_bytes
            + prompt * mlp * g.element_bytes
            + g.vocab_size * g.element_bytes
            + g.recurrent_bytes * 3;
        assert_eq!(
            estimate_chunked_request_bytes(300, 20, geometry, 0, 3, 8).unwrap(),
            chunked
        );
    }

    #[test]
    fn recurrent_copies_scale_only_the_recurrent_term() {
        let recurrent = 7_000_003u64;
        let geometry = LlmMemoryGeometry {
            query_heads: 24,
            kv_heads: 4,
            head_dim: 128,
            layers: 64,
            element_bytes: 4,
            score_element_bytes: 4,
            hidden_size: 5120,
            intermediate_size: 17_408,
            vocab_size: 248_320,
            recurrent_bytes: recurrent,
        };
        let with = |mtp_width, copies| {
            estimate_chunked_request_bytes_with_recurrent_copies(
                1_000, 64, geometry, 0, mtp_width, 8, copies,
            )
        };
        let once = with(5, 1).unwrap();
        let thrice = with(5, 3).unwrap();
        assert_eq!(
            thrice - once,
            2 * recurrent,
            "only the recurrent term moves with the multiplier"
        );
        // The legacy entry point is the x3 clone/replay pricing with MTP and x1 without.
        assert_eq!(
            estimate_chunked_request_bytes(1_000, 64, geometry, 0, 5, 8),
            Some(thrice)
        );
        assert_eq!(
            estimate_chunked_request_bytes(1_000, 64, geometry, 0, 0, 8),
            with(0, 1)
        );
        // With x1 the MTP request differs from the MTP-off one only by the non-recurrent MTP
        // terms: the recurrent term is charged once either way.
        let no_recurrent = LlmMemoryGeometry {
            recurrent_bytes: 0,
            ..geometry
        };
        let mtp_terms = estimate_chunked_request_bytes(1_000, 64, no_recurrent, 0, 5, 8).unwrap()
            - estimate_chunked_request_bytes(1_000, 64, no_recurrent, 0, 0, 8).unwrap();
        assert_eq!(once - with(0, 1).unwrap(), mtp_terms);
        // Zero copies would drop the recurrent state from admission: refused.
        assert_eq!(with(5, 0), None);
        assert_eq!(with(5, u64::MAX / 2), None, "the multiplication is checked");

        // The eager estimate takes the same multiplier.
        let eager = |mtp_width, copies| {
            estimate_request_bytes_with_recurrent_copies(1_000, 64, geometry, 0, mtp_width, copies)
        };
        let once = eager(5, 1).unwrap();
        assert_eq!(eager(5, 3).unwrap() - once, 2 * recurrent);
        assert_eq!(
            estimate_request_bytes(1_000, 64, geometry, 0, 5),
            eager(5, 3)
        );
        assert_eq!(
            estimate_request_bytes(1_000, 64, geometry, 0, 0),
            eager(0, 1)
        );
        let mtp_terms = estimate_request_bytes(1_000, 64, no_recurrent, 0, 5).unwrap()
            - estimate_request_bytes(1_000, 64, no_recurrent, 0, 0).unwrap();
        assert_eq!(once - eager(0, 1).unwrap(), mtp_terms);
        assert_eq!(eager(5, 0), None);
    }

    #[test]
    fn budgets_cannot_inflate_capacity_or_hide_unknown_capacity() {
        assert_eq!(effective_memory_budget(Some(100), Some(1000)).unwrap(), 100);
        assert_eq!(effective_memory_budget(Some(100), Some(1)).unwrap(), 1);
        assert!(effective_memory_budget(None, Some(1000)).is_err());
        assert!(parse_memory_budget(Some("not-bytes")).is_err());
        assert!(parse_memory_budget(Some("-1")).is_err());
        assert_eq!(parse_memory_budget(Some("0")).unwrap(), Some(0));
    }

    #[test]
    fn rejection_is_actionable_and_names_estimate() {
        let error = admit_request_memory(200, 100).unwrap_err().to_string();
        assert!(error.contains("estimated 200 bytes"));
        assert!(error.contains("only 100 bytes are available"));
        assert!(error.contains("reduce prompt/media length or max_new_tokens"));
    }

    /// A load refusal names itself as one and never offers the request-side remedy.
    #[test]
    fn load_rejection_names_load_admission_not_request_length() {
        let error = admit_load_memory(200, 100).unwrap_err().to_string();
        assert!(error.contains("load admission:"), "{error}");
        assert!(error.contains("estimated 200 bytes"));
        assert!(error.contains("only 100 bytes are available"));
        assert!(!error.contains("max_new_tokens"), "{error}");
        assert!(admit_load_memory(100, 100).is_ok());
    }

    #[test]
    fn request_rejection_retains_exact_geometry_and_compatible_display() {
        let error = admit_request_memory_with_geometry(80, 16, 128, 200, 100).unwrap_err();
        assert_eq!(
            error.to_string(),
            admit_request_memory(200, 100).unwrap_err().to_string()
        );
        let Error::RequestResourceExhausted(evidence) = error else {
            panic!("request admission must remain typed");
        };
        assert_eq!(
            evidence,
            RequestResourceExhausted {
                mid_request: false,
                prompt_tokens: 80,
                max_new_tokens: 16,
                max_context_tokens: 128,
                required_bytes: 200,
                available_bytes: 100,
            }
        );
    }

    #[test]
    fn checkpoint_counts_total_residency_and_peak_shard_staging_separately() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model-1.safetensors"), [0u8; 7]).unwrap();
        std::fs::write(dir.path().join("model-2.safetensors"), [0u8; 11]).unwrap();
        std::fs::write(dir.path().join("config.json"), [0u8; 23]).unwrap();

        assert_eq!(checkpoint_payload_bytes(dir.path()).unwrap(), 18);
        assert_eq!(checkpoint_staging_bytes(dir.path()).unwrap(), 11);
    }
}
