//! Load-memory admission and pricing for [`LlamaProvider`](super::LlamaProvider) (E6, sc-24140):
//! the working set a load holds per allocation domain, the quantized / cast copies it builds
//! beside its source, the safetensors / GGUF header scans that price them without reading tensor
//! data, and the budgets they are admitted against. Split out of `provider.rs` as pure code motion
//! (sc-27302); the provider's tests still exercise it through the parent module.

use super::*;

/// One safetensors file's JSON header (every tensor's `dtype`, `shape` and offsets, plus any
/// `__metadata__`): the 8-byte length prefix and the header only, never tensor data.
pub(super) fn safetensors_header(path: &Path) -> Option<serde_json::Map<String, Value>> {
    read_safetensors_header(path).ok()
}

/// A real safetensors header is kilobytes to a few megabytes; never allocate for a corrupt length.
pub(crate) const MAX_SAFETENSORS_HEADER_BYTES: u64 = 256 << 20;

/// The fallible form of [`safetensors_header`] shared with the snapshot preparer (sc-27298): the
/// declared header length is bounded by [`MAX_SAFETENSORS_HEADER_BYTES`] *before* allocating, so a
/// corrupt or hostile length prefix is a typed error rather than an allocation abort.
pub(crate) fn read_safetensors_header(
    path: &Path,
) -> crate::error::Result<serde_json::Map<String, Value>> {
    use std::io::Read;
    let malformed = |why: String| {
        crate::error::Error::Msg(format!("safetensors header {}: {why}", path.display()))
    };
    let mut file = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len)
        .map_err(|e| malformed(format!("length prefix: {e}")))?;
    let len = u64::from_le_bytes(len);
    if len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(malformed(format!(
            "declared length {len} exceeds the {MAX_SAFETENSORS_HEADER_BYTES}-byte cap"
        )));
    }
    // Nor allocate more than the file backs: a tiny file declaring a cap-sized header is short.
    let file_len = file.metadata()?.len();
    if len > file_len.saturating_sub(8) {
        return Err(malformed(format!(
            "declared length {len} exceeds the {file_len}-byte file"
        )));
    }
    let mut header = vec![0u8; len as usize];
    file.read_exact(&mut header)
        .map_err(|e| malformed(format!("{len}-byte header: {e}")))?;
    match serde_json::from_slice(&header).map_err(|e| malformed(e.to_string()))? {
        Value::Object(map) => Ok(map),
        _ => Err(malformed("not a JSON object".into())),
    }
}

/// Bytes of the checkpoint file `path` that a weight load reads: all of it but the rows of a Qwen4
/// lookup table, which stay in the file.
pub(crate) fn loaded_file_bytes(path: &Path) -> std::io::Result<u64> {
    file_bytes_without(path, core_llm::qwen4::is_table_tensor)
}

/// Bytes of the checkpoint file `path` but for the tensors `skip` names.
fn file_bytes_without(path: &Path, skip: impl Fn(&str) -> bool) -> std::io::Result<u64> {
    let skipped: u64 = safetensors_header(path)
        .into_iter()
        .flatten()
        .filter(|(name, _)| skip(name))
        .filter_map(|(_, entry)| {
            let offsets = &entry["data_offsets"];
            offsets[1].as_u64()?.checked_sub(offsets[0].as_u64()?)
        })
        .sum();
    Ok(path.metadata()?.len().saturating_sub(skipped))
}

/// Whether `config` is a Qwen4 snapshot's.
pub(crate) fn is_qwen4(config: &Value) -> bool {
    matches!(Qwen4Moe::from_config(config), Ok(Some(_)))
}

/// Whether a snapshot's tensor belongs to its native MTP head.
pub(super) fn is_mtp_tensor(name: &str) -> bool {
    name.starts_with("mtp.")
}

/// What the native MTP head of the Qwen4 snapshot in `dir` settles to, from its config and its
/// files' headers: a head that will not run is neither priced nor read.
pub(super) fn qwen4_native_mtp(dir: &Path, qwen4: &Qwen4Moe) -> CoreResult<core_llm::NativeMtp> {
    let (layers, dedicated) = qwen4
        .mtp
        .map_or((0, false), |mtp| (mtp.layers, mtp.dedicated_embeddings));
    let stored = snapshot_tensor_headers(dir)?;
    core_llm::native_mtp_plan(layers, dedicated, stored.keys().any(|n| is_mtp_tensor(n)))
}

/// [`core_llm::checkpoint_payload_bytes`] and [`core_llm::checkpoint_staging_bytes`] of a Qwen4
/// snapshot, without its lookup table, without its MTP head unless `head`, and without its vision
/// encoder, which is read when a request first needs it ([`VisionTower`]). Refuses a snapshot without
/// one of the files its index names.
pub(super) fn qwen4_checkpoint_bytes(dir: &Path, head: bool) -> CoreResult<(u64, u64)> {
    core_llm::qwen4::weight_shards(dir)?;
    let skip = |name: &str| {
        core_llm::qwen4::is_table_tensor(name)
            || is_vision_tensor(name)
            || !head && is_mtp_tensor(name)
    };
    let mut bytes = (0u64, 0u64);
    for shard in snapshot_shards(dir)? {
        let read = file_bytes_without(&shard, skip)
            .map_err(|e| CoreError::Load(format!("checkpoint admission: {e}")))?;
        bytes = (bytes.0.saturating_add(read), bytes.1.max(read));
    }
    Ok(bytes)
}

/// Conservative load bounds for the two independent allocation domains.
///
/// Candle reads one safetensors shard into a host `Vec`, copies each tensor directly to CUDA at its
/// stored dtype, and drops the shard buffer before reading the next shard. The dense Qwen3.8
/// checkpoint is BF16 and `Tensor::to_dtype(BF16)` shares storage, so CUDA construction does not
/// retain a second expanded language-weight copy. The largest shard is therefore the host staging
/// bound; 25 percent device headroom covers constructor casts such as the BF16-to-F32 vision tower
/// while source tensors are still alive. CPU dense conversion retains source tensors plus
/// constructed F32 tensors. Packed CPU paths keep their existing two-copy upper bound, and external
/// projectors retain the audited four-copy conversion allowance.
///
/// The device holds the load's [`LoadWorkingSet`]: its resident source plus the 25 percent
/// headroom over it, and the copies the loader builds beside that source. A quantizing load
/// quantizes on the device while the source tensors are still resident (`Weights::from_dir` holds
/// every source tensor until the decoder is built), so the device additionally holds the growing
/// quantized copy of the projections the loader quantizes ([`snapshot_quantized_copy_bytes`]).
/// The GGML copies were unpriced until sc-24140's terminal measurement showed a Qwen3-8B Q8 load
/// peaking above the dense bound. The 25 percent headroom still covers the transient f32 copy of
/// the largest tensor the quantizer reads, and the CUDA pool's fragmentation around it.
///
/// A Qwen4 load that does not quantize needs less headroom ([`qwen4_headroom_bytes`]).
///
/// A llama-family GGUF ([`gguf_working_set`]) holds its dense f32 map as the source and, on a
/// host device, prices the host domain by the same working set: there the f32 map *is* host
/// memory.
pub(super) fn load_memory_requirements(
    payload: u64,
    staging: u64,
    projector: u64,
    cuda: bool,
    working: LoadWorkingSet,
) -> Option<(u64, Option<u64>)> {
    let projector_bound = projector.checked_mul(4)?;
    let headroom = working.source / 4;
    let working_bytes = working
        .source
        .checked_add(working.headroom_limit.map_or(headroom, |l| l.min(headroom)))?
        .checked_add(working.cast)?
        .checked_add(working.copy)?;
    let host = match (working.host, cuda) {
        // Plus the stored GGML blocks the weight reader has read onto the host at once (sc-19375).
        (HostRule::Dense, true) => staging.checked_add(working.held)?,
        (HostRule::Dense, false) => payload.checked_mul(3)?,
        (HostRule::Packed, _) | (HostRule::Gguf, true) => payload.checked_mul(2)?,
        (HostRule::Gguf, false) => working_bytes,
    }
    .checked_add(projector_bound)?;
    let device = if cuda {
        Some(working_bytes.checked_add(projector_bound)?)
    } else {
        None
    };
    Some((host, device))
}

/// What [`LlamaProvider::load`] must find free before it reads a weight (E6), per allocation
/// domain — the figure the load admits against ([`LlamaProvider::load_memory_estimate`]), with
/// the parts of the device bound broken out. Only the estimate builds one (`#[non_exhaustive]`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadMemoryEstimate {
    /// The checkpoint payload on disk: every `*.safetensors` shard of the snapshot, or the file.
    pub payload_bytes: u64,
    /// Host bytes the load needs: one shard of staging on a CUDA load of a dense snapshot; on a
    /// host device a llama-family GGUF's whole working set (the f32 map it dequantizes into plus
    /// its quantized copy).
    pub host_required_bytes: u64,
    /// Device bytes a CUDA load needs (`None` on a host device): `source_bytes`, at most 25 percent
    /// headroom over it, `cast_copy_bytes`, `quantized_copy_bytes`, any external projector's
    /// bound and `graph_param_cache_bytes`.
    pub device_required_bytes: Option<u64>,
    /// The cross-turn prefix cache's budget the load asks for (sc-24437):
    /// [`LoadSpec::prefix_cache_bytes`], else the backend's defaults-table budget
    /// ([`core_llm::DecodeDefaults::prefix_cache_bytes`]). Memory
    /// the loaded model may hold **beside** the required bytes, in the domain the cache lives in
    /// (the device's on CUDA, the host's otherwise). It is not part of either required figure:
    /// `load` clamps it to the headroom its admission leaves, so it never refuses a load by
    /// itself, and reports the settled budget in [`core_llm::LoadReport::prefix_cache_bytes`].
    pub prefix_cache_bytes: u64,
    /// The source the load holds resident on the device while it builds the decoder: the
    /// payload of a safetensors or Prism checkpoint, the dense f32 map a llama-family GGUF is
    /// dequantized into (`0` off CUDA).
    pub source_bytes: u64,
    /// The compute-dtype (bf16) casts the load builds beside that source for the tensors it
    /// keeps dense: a llama-family GGUF's, cast from its f32 map, and a safetensors snapshot's
    /// tensors stored in a float dtype other than bf16 (f16, f32) (`0` for a bf16 snapshot, a
    /// Prism checkpoint, and off CUDA).
    pub cast_copy_bytes: u64,
    /// The quantized projection copy the load builds beside the source: exactly the projections
    /// the loader stores in the requested (or a snapshot's persisted) format, at the bytes the
    /// quantizer allocates for them (`0` for a dense or Prism load, and off CUDA).
    pub quantized_copy_bytes: u64,
    /// What the CUDA-graph runner's captures leave resident in the vendored candle's parameter
    /// cache for the rest of the process
    /// ([`graph_param_cache_load_bytes`](crate::decode::graph_param_cache_load_bytes), sc-24441):
    /// priced once per load because the cache outlives every request and the model itself.
    /// `0` off CUDA, with the graph runner off, and for a resident draft (never wrapped).
    pub graph_param_cache_bytes: u64,
}

/// How a load prices its host domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HostRule {
    /// A dense safetensors snapshot: one shard of staging on CUDA; the source plus the constructed
    /// f32 tensors (three payloads) on a host device.
    Dense,
    /// A packed Prism checkpoint: two payloads.
    Packed,
    /// A llama-family GGUF: tensor-at-a-time staging within two payloads on CUDA; the working set
    /// itself on a host device.
    Gguf,
}

/// What a load holds on the device it loads onto while it builds the decoder (E6, sc-24140).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LoadWorkingSet {
    /// The source tensors held resident until the decoder is built.
    pub(super) source: u64,
    /// Compute-dtype casts of the tensors kept dense, built beside the source.
    pub(super) cast: u64,
    /// The quantized projection copy, built beside the source.
    pub(super) copy: u64,
    /// The most **host** bytes held at once of what is read there rather than onto the device: a
    /// prepared tier's stored GGML blocks, from which each `QTensor` is built once on the device
    /// (sc-19375), and a ModelOpt snapshot's packed triples. Not part of `source`.
    pub(super) held: u64,
    /// How the host domain is priced.
    pub(super) host: HostRule,
    /// The headroom over the source, where the load is known to need less than a quarter of it.
    pub(super) headroom_limit: Option<u64>,
}

impl LoadWorkingSet {
    /// A safetensors or Prism load: the payload itself is the resident source, plus the bf16
    /// `cast` of every tensor stored in another float dtype ([`snapshot_cast_copy_bytes`]) and
    /// the quantized `copy`.
    pub(super) fn resident_payload(payload: u64, cast: u64, copy: u64, packed: bool) -> Self {
        Self {
            source: payload,
            cast,
            copy,
            held: 0,
            host: if packed {
                HostRule::Packed
            } else {
                HostRule::Dense
            },
            headroom_limit: None,
        }
    }

    /// Move `bytes` of the resident source to the host, which holds at most `held` for them.
    pub(super) fn holding_on_host(self, bytes: u64, held: u64) -> Self {
        Self {
            source: self.source.saturating_sub(bytes),
            held,
            ..self
        }
    }
}

/// The payload bytes of a snapshot's stored GGML block tensors
/// ([`ggml_block_storage`](crate::primitives::quant::ggml_block_storage)) — what
/// [`Weights::from_dir`] leaves in its files and reads onto the host instead of the device
/// (sc-19375). `None` on overflow.
pub(super) fn stored_block_bytes(tensors: &SnapshotTensors) -> Option<u64> {
    tensors
        .values()
        .filter(|t| is_stored_block(t))
        .try_fold(0u64, |total, t| total.checked_add(t.elements()?))
}

/// The most host bytes a Qwen3.5 load holds of its stored GGML blocks: it frees them after the
/// embedding and the LM head, after each layer, and after the MTP head
/// ([`Weights::release_blocks`](crate::primitives::Weights::release_blocks)). Twice the largest of
/// these, because the blocks of several tensors are joined into one matrix. `None` on overflow.
pub(super) fn stored_block_window_bytes(tensors: &SnapshotTensors) -> Option<u64> {
    let held = bytes_by_layer(tensors, |t| match is_stored_block(t) {
        true => t.elements(),
        false => Some(0),
    })?;
    held.into_values().max().unwrap_or(0).checked_mul(2)
}

/// Refuse the snapshot in `dir` if it stores GGML blocks and its `config` does not say so: what the
/// blocks take on the device is priced from the format the config names. The rows of a Qwen4 lookup
/// table stay in their files and are not priced.
pub(super) fn refuse_undeclared_blocks(dir: &Path, config: &Value) -> CoreResult<()> {
    let decoder = PricedDecoder::from_config(Some(config));
    if decoder.is_packed() || decoder.format(None).is_some() {
        return Ok(());
    }
    let tensors = snapshot_tensor_headers(dir)?;
    let blocks = tensors
        .iter()
        .filter(|(name, t)| is_stored_block(t) && !core_llm::qwen4::is_table_tensor(name));
    match blocks.map(|(name, _)| name).min() {
        None => Ok(()),
        Some(name) => Err(CoreError::Load(format!(
            "`{name}` is stored as GGML blocks, but config.json has no quantization block with \
             `bits` 4 or 8 and `storage: \"ggml\"`"
        ))),
    }
}

fn is_stored_block(tensor: &TensorHeader) -> bool {
    crate::primitives::quant::ggml_block_storage(tensor.dtype == "U8", &tensor.shape).is_some()
}

/// The sums of `bytes` over the tensors of each decoder layer, over those of the MTP head, and over
/// the rest, which have no name here.
fn bytes_by_layer(
    tensors: &SnapshotTensors,
    bytes: impl Fn(&TensorHeader) -> Option<u64>,
) -> Option<std::collections::HashMap<&str, u64>> {
    let mut layers = std::collections::HashMap::<&str, u64>::new();
    for (name, tensor) in tensors {
        let layer = match name.split_once("layers.") {
            _ if is_mtp_tensor(name) => "mtp",
            Some((_, rest)) => rest.split('.').next().unwrap_or_default(),
            None => "",
        };
        let held = layers.entry(layer).or_default();
        *held = held.checked_add(bytes(tensor)?)?;
    }
    Some(layers)
}

/// The headroom a Qwen4 load needs beside its source when it does not quantize: three times its
/// largest layer. A dense load copies a layer's experts into stacks and frees what it read when the
/// layer is built, so it holds one layer twice at most. The other two are for what the CUDA
/// allocator rounds up and keeps of the tensors a layer freed. The vision encoder, whose f32 cast
/// is most of what other loads' headroom is for, is read later.
pub(super) fn qwen4_headroom_bytes(tensors: &SnapshotTensors) -> Option<u64> {
    // Qwen4 stores its dense tensors as BF16, and blocks are not read onto the device.
    let mut held = bytes_by_layer(tensors, |t| match t.dtype.as_str() {
        "U8" => Some(0),
        _ => t.elements()?.checked_mul(2),
    })?;
    held.remove("");
    held.into_values().max().unwrap_or(0).checked_mul(3)
}

/// Bytes of the token embedding a CUDA load keeps in system memory
/// ([`Qwen35Config::embedding_on_host`](crate::models::qwen35::Qwen35Config::embedding_on_host)):
/// one code byte per weight and the row scales under a GGML `format`, the bf16 table otherwise.
/// `None` on overflow.
pub(super) fn host_embedding_bytes(
    decoder: &PricedDecoder,
    root: Option<&str>,
    format: Option<CopyFormat>,
    tensors: &SnapshotTensors,
) -> Option<u64> {
    let Some(root) = root else {
        return Some(0);
    };
    let embed_key = if root.is_empty() {
        "embed_tokens.weight".to_string()
    } else {
        format!("{root}.embed_tokens.weight")
    };
    let Some(embedding) = tensors.get(&embed_key) else {
        return Some(0);
    };
    let stored =
        crate::primitives::quant::ggml_block_storage(embedding.dtype == "U8", &embedding.shape);
    match decoder {
        PricedDecoder::Qwen35(cfg, _) if cfg.embedding_on_host() => {
            let dims = stored
                .map(|(_, rows, cols)| (rows, cols))
                .or_else(|| embedding.dims2());
            let Some((rows, cols)) = dims else {
                return Some(0);
            };
            if stored.is_some() || matches!(format, Some(CopyFormat::Ggml(_))) {
                crate::primitives::quant::Q8RowEmbedding::device_bytes(rows, cols)
            } else {
                (rows as u64).checked_mul(cols as u64)?.checked_mul(2)
            }
        }
        PricedDecoder::Causal(cfg) => {
            if let Some((dt, rows, cols)) = stored {
                if dt == candle_core::quantized::GgmlDType::Q8_0 {
                    // Stored `Q8_0` embeddings load into device-resident `Q8RowEmbedding`.
                    return Some(0);
                }
                return ggml_device_bytes((rows as u64).checked_mul(cols as u64)?, dt);
            }
            let embed_stem = embed_key.strip_suffix(".weight").unwrap_or(&embed_key);
            if let (Some(scales), Some(biases)) = (
                tensors.get(&format!("{embed_stem}.scales")),
                tensors.get(&format!("{embed_stem}.biases")),
            ) {
                if let (Some(codes), Some(sc), Some(bi)) =
                    (embedding.dims2(), scales.dims2(), biases.dims2())
                {
                    let hint = match format {
                        Some(CopyFormat::Ggml(q)) => Some((q.bits() as usize, q.group_size())),
                        _ => None,
                    };
                    if let Some((bits, group_size)) =
                        crate::primitives::quant::infer_mlx_affine_geometry(
                            embedding.dtype == "U32",
                            codes,
                            sc,
                            bi,
                            usize::try_from(cfg.hidden_size).ok(),
                            hint,
                        )
                    {
                        let in_dim = sc.1.checked_mul(group_size)?;
                        let dt = match bits {
                            4 => candle_core::quantized::GgmlDType::Q4_0,
                            _ => candle_core::quantized::GgmlDType::Q8_0,
                        };
                        return ggml_device_bytes((codes.0 as u64).checked_mul(in_dim as u64)?, dt);
                    }
                }
            }
            Some(0)
        }
        _ => Some(0),
    }
}

/// The payload bytes of a ModelOpt NVFP4 snapshot's projection triples (SW-7099) — the packed
/// codes, block scales and scalar scales [`Weights::from_dir`] keeps on the **host** and stages
/// into the resident NVFP4 operand. `None` on overflow.
pub(super) fn modelopt_host_bytes(tensors: &SnapshotTensors) -> Option<u64> {
    tensors
        .iter()
        .filter(|(name, t)| {
            crate::primitives::weights::modelopt_host_tensor(name, t.dtype == "U8", &t.shape)
                && (core_llm::modelopt::is_companion(name)
                    || core_llm::modelopt::quantized_stem(name, |k| tensors.contains_key(k))
                        .is_some())
        })
        .try_fold(0u64, |total, (_, t)| {
            let elems = t
                .shape
                .iter()
                .try_fold(1u64, |n, &d| n.checked_mul(d as u64))?;
            // F32 scalars are 4 bytes; codes and E4M3 scales 1.
            let width = if t.dtype == "F32" { 4 } else { 1 };
            total.checked_add(elems.checked_mul(width)?)
        })
}

/// The logical `[rows, cols]` of a ModelOpt NVFP4 projection `key` (its U8 codes hold two
/// columns per byte), or `None` for a dense tensor.
fn modelopt_dims(
    key: &str,
    tensor: &TensorHeader,
    tensors: &SnapshotTensors,
) -> Option<(usize, usize)> {
    core_llm::modelopt::quantized_stem(key, |k| tensors.contains_key(k))?;
    let (rows, half) = tensor.dims2()?;
    Some((rows, half.checked_mul(2)?))
}

/// The projection format a load stores its quantized copy in, as admission prices it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CopyFormat {
    /// GGML Q4_K / Q8_0 (an explicit Q4 / Q8 request, or a snapshot's persisted block).
    Ggml(QuantSpec),
    /// NVFP4.
    Nvfp4,
}

impl CopyFormat {
    /// The format an explicit `spec.quantize` asks for — the specs `load` builds from it.
    pub(super) fn requested(quantize: Option<Quantize>) -> Option<Self> {
        Some(match quantize? {
            Quantize::Q4 => Self::Ggml(QuantSpec::q4()),
            Quantize::Q8 => Self::Ggml(QuantSpec::q8()),
            Quantize::Nvfp4 => Self::Nvfp4,
        })
    }

    /// Whether the loader keeps a `[rows, cols]` projection dense under this format: an NVFP4
    /// shape the FP4 GEMM cannot serve (the test `load_eligible` applies).
    pub(super) fn keeps_dense(self, rows: usize, cols: usize) -> bool {
        self == Self::Nvfp4 && nvfp4_device_bytes(rows, cols).is_none()
    }

    /// Device bytes of a dense `[rows, cols]` projection stored in this format: its GGML blocks,
    /// or its NVFP4 nibbles and scales — nothing for an NVFP4 shape `load_eligible` keeps dense
    /// (it shares the source's storage). `None` on overflow.
    pub(super) fn projection_bytes(self, rows: usize, cols: usize) -> Option<u64> {
        match self {
            Self::Ggml(quant) => {
                ggml_device_bytes((rows as u64).checked_mul(cols as u64)?, quant.dtype)
            }
            Self::Nvfp4 => Some(nvfp4_device_bytes(rows, cols).unwrap_or(0)),
        }
    }
}

/// The decoder a snapshot load builds, as admission prices its quantized copy (sc-24140).
pub(super) enum PricedDecoder {
    /// A Prism/Bonsai snapshot: packed blocks the loader wraps, never re-quantized.
    Prism,
    /// A llama-family [`CausalLm`].
    Causal(ModelConfig),
    /// The qwen3_5 hybrid ([`Qwen35Model`] and its [`Qwen35Mtp`]), and the stored-block format a
    /// prepared tier persists ([`crate::prepare::persisted_ggml_blocks`]).
    Qwen35(Qwen35Config, Option<QuantSpec>),
    /// No readable config, or one the loader refuses before it builds a projection.
    Refused,
}

impl PricedDecoder {
    /// An upper bound of the device tables the indexed MoE dispatch builds at a CUDA load
    /// (sc-24440): for every MoE layer (the MTP head's included), each of the three routed-expert
    /// projections holds [`MAX_TABLE_BYTES_PER_EXPERT`](candle_quant_kernels::MAX_TABLE_BYTES_PER_EXPERT)
    /// per expert at most. `0` for a dense model.
    #[cfg(test)]
    pub(super) fn moe_indexed_table_bytes(&self) -> u64 {
        self.moe_indexed_table_bytes_for_residency(false)
    }

    /// Residency-aware [`Self::moe_indexed_table_bytes`]: when `sequential` is true (`SW-7428` /
    /// `OPT-1`), at most one decoder layer is resident at once (plus any resident MTP head layers).
    pub(super) fn moe_indexed_table_bytes_for_residency(&self, sequential: bool) -> u64 {
        let per_layer = |experts: u64| {
            experts.saturating_mul(3 * candle_quant_kernels::MAX_TABLE_BYTES_PER_EXPERT as u64)
        };
        match self {
            PricedDecoder::Causal(cfg) => {
                if let Some(m) = cfg.moe {
                    let raw = cfg.num_layers.saturating_sub(m.first_k_dense_replace);
                    let layers = if sequential { raw.min(1) } else { raw } as u64;
                    layers.saturating_mul(per_layer(m.num_experts as u64))
                } else if let Some(m) = cfg.gemma4_moe() {
                    let layers = if sequential {
                        cfg.num_layers.min(1)
                    } else {
                        cfg.num_layers
                    } as u64;
                    layers.saturating_mul(per_layer(m.num_experts as u64))
                } else {
                    0
                }
            }
            PricedDecoder::Qwen35(cfg, _) => cfg.moe.as_ref().map_or(0, |m| {
                let decoder_layers = if sequential {
                    cfg.num_layers.min(1)
                } else {
                    cfg.num_layers
                };
                let layers = decoder_layers.saturating_add(cfg.mtp_num_hidden_layers) as u64;
                layers.saturating_mul(per_layer(m.num_experts.max(0) as u64))
            }),
            PricedDecoder::Prism | PricedDecoder::Refused => 0,
        }
    }

    /// Dispatch `config` exactly as `load_dir` does.
    pub(super) fn from_config(config: Option<&Value>) -> Self {
        let Some(config) = config else {
            return Self::Refused;
        };
        if config.get("model_type").and_then(Value::as_str) == Some("prism_hadamard_qwen35") {
            return Self::Prism;
        }
        match Architecture::from_config(config) {
            Ok(Architecture::Qwen35) => Qwen35Config::from_json(config)
                .map_or(Self::Refused, |cfg| {
                    Self::Qwen35(cfg, crate::prepare::persisted_ggml_blocks(config))
                }),
            Ok(_) => ModelConfig::from_json(config).map_or(Self::Refused, Self::Causal),
            Err(_) => Self::Refused,
        }
    }

    /// Resolve the decoder namespace against every logical key before native rows and
    /// their physical companions are removed from the dense-copy inventory.
    pub(super) fn snapshot_root(&self, tensors: &SnapshotTensors) -> Option<String> {
        match self {
            Self::Causal(cfg) => Some(crate::models::llama::decoder_root(cfg, "", |key| {
                tensors.contains_key(key)
            })),
            Self::Qwen35(..) => qwen35_dense_prefix(|key| tensors.contains_key(key))
                .ok()
                .map(str::to_owned),
            Self::Prism | Self::Refused => None,
        }
    }

    pub(super) fn is_packed(&self) -> bool {
        matches!(self, Self::Prism)
    }

    /// The format the loader stores the projections in: the request; else, for a `CausalLm`,
    /// the snapshot's persisted `quantization` block (a prepared Q4 / Q8 snapshot, which
    /// `load_dir` re-quantizes on load or reads as stored blocks). The qwen3_5 loader honours
    /// only a stored-block (`storage: "ggml"`) block, so a bare persisted block there is not
    /// priced: that load keeps its projections dense.
    pub(super) fn format(&self, requested: Option<CopyFormat>) -> Option<CopyFormat> {
        match self {
            Self::Causal(cfg) => requested.or(cfg.quantization.map(CopyFormat::Ggml)),
            Self::Qwen35(_, persisted) => requested.or(persisted.map(CopyFormat::Ggml)),
            Self::Prism | Self::Refused => None,
        }
    }
}

/// A checkpoint tensor as its safetensors header describes it (never its data).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TensorHeader {
    /// The safetensors dtype tag (`BF16`, `U32`, …).
    pub(super) dtype: String,
    /// The shape, outermost first.
    pub(super) shape: Vec<usize>,
}

impl TensorHeader {
    pub(super) fn dims2(&self) -> Option<(usize, usize)> {
        match self.shape[..] {
            [rows, cols] => Some((rows, cols)),
            _ => None,
        }
    }

    fn elements(&self) -> Option<u64> {
        let mut dims = self.shape.iter();
        dims.try_fold(1u64, |n, &d| n.checked_mul(d as u64))
    }
}

/// [`core_llm::checkpoint_payload_bytes`] and [`core_llm::checkpoint_staging_bytes`] of a
/// safetensors snapshot without its vision-encoder tensors (`model.visual.*` / `vision_tower.*`),
/// which stay on disk until an image/video request needs them under sequential residency.
pub(super) fn checkpoint_bytes_without_vision(dir: &Path, glimmer: bool) -> CoreResult<(u64, u64)> {
    let mut bytes = (0u64, 0u64);
    for shard in snapshot_shards(dir)? {
        let read = file_bytes_without(&shard, |name| {
            is_any_vision_tensor(name)
                || (glimmer && crate::models::glimmer_vision::is_vision(name))
        })
        .map_err(|e| CoreError::Load(format!("checkpoint admission: {e}")))?;
        bytes = (bytes.0.saturating_add(read), bytes.1.max(read));
    }
    Ok(bytes)
}

/// Fail-closed pre-allocation guard for `LoadSpec::layer_residency == Sequential` (`SW-7428` /
/// `OPT-1`): refuses unsupported LoRA combinations and GGUF before reading any tensor data.
pub(super) fn validate_sequential_layer_residency(spec: &LoadSpec) -> CoreResult<()> {
    if !spec.layer_residency.is_sequential() {
        return Ok(());
    }
    if spec.adapter.is_some()
        && !read_json(spec.source_path(), "config.json")
            .as_ref()
            .is_some_and(core_llm::glimmer::Config::recognizes)
    {
        return Err(CoreError::Unsupported(
            "LoRA adapter (`LoadSpec::adapter`) is not supported with sequential layer residency \
             (`LoadSpec::layer_residency == Sequential`)"
                .into(),
        ));
    }
    if crate::gguf::is_gguf_file_path(spec.source_path()) {
        return Err(CoreError::Unsupported(
            "sequential layer residency (`LoadSpec::layer_residency == Sequential`) requires a \
             safetensors checkpoint; GGUF checkpoints are unsupported"
                .into(),
        ));
    }
    Ok(())
}

/// Fail-closed pre-allocation guard for `LoadSpec::tensor_parallel` (`SW-7362`): validates world
/// size (`1 | 2`), rejects unsupported combinations (`Sequential`, LoRA, GGUF, quantized/Prism/
/// ModelOpt/non-Qwen35 checkpoints), and checks Qwen3.5/Qwen4 TP=2 divisibility before opening
/// devices or reading weights.
pub(super) fn validate_tensor_parallel_load(
    spec: &LoadSpec,
    config: Option<&Value>,
) -> CoreResult<usize> {
    let tp_size = spec.validate_tensor_parallel()?;
    if tp_size == 1 {
        return Ok(1);
    }
    if spec.layer_residency.is_sequential() {
        return Err(CoreError::Unsupported(
            "tensor_parallel=2 is not supported with layer_residency=Sequential".into(),
        ));
    }
    if spec.adapter.is_some() {
        return Err(CoreError::Unsupported(
            "tensor_parallel=2 is not supported with LoRA adapters (`LoadSpec::adapter`)".into(),
        ));
    }
    if spec.quantize.is_some() {
        return Err(CoreError::Unsupported(
            "tensor_parallel=2 currently supports unquantized BF16/dense checkpoints only".into(),
        ));
    }
    if crate::gguf::is_gguf_file_path(spec.source_path()) {
        return Err(CoreError::Unsupported(
            "tensor_parallel=2 requires a safetensors Qwen35 checkpoint; GGUF is unsupported"
                .into(),
        ));
    }
    let cfg = config.ok_or_else(|| {
        CoreError::Unsupported(
            "tensor_parallel=2 requires a safetensors directory with config.json".into(),
        )
    })?;
    if cfg.get("model_type").and_then(Value::as_str) == Some("prism_hadamard_qwen35") {
        return Err(CoreError::Unsupported(
            "tensor_parallel=2 is not supported on Prism/Bonsai packed checkpoints".into(),
        ));
    }
    if core_llm::modelopt::modelopt_nvfp4(cfg)
        .map_err(CoreError::Unsupported)?
        .is_some()
    {
        return Err(CoreError::Unsupported(
            "tensor_parallel=2 is not supported on ModelOpt NVFP4 checkpoints".into(),
        ));
    }
    if crate::prepare::persisted_ggml_blocks(cfg).is_some() {
        return Err(CoreError::Unsupported(
            "tensor_parallel=2 requires unquantized dense checkpoint weights; persisted GGML blocks are unsupported".into(),
        ));
    }
    let arch = Architecture::from_config(cfg).map_err(|e| to_core(e.into()))?;
    if arch != Architecture::Qwen35 {
        return Err(CoreError::Unsupported(format!(
            "tensor_parallel=2 is currently supported for Qwen35/Qwen4 decoders only, not `{}`",
            arch.family()
        )));
    }
    let qcfg = Qwen35Config::from_json(cfg).map_err(to_core)?;
    crate::tp::validate_qwen35_tp2(&qcfg, None).map_err(to_core)?;
    Ok(tp_size)
}

/// Whether a decoder-layer tensor key is split 50/50 across rank 0 and rank 1 under TP=2
/// (everything else in a decoder layer — norms, routers, Qwen4 residual-stream / lookup /
/// sparse-index projections — is replicated on both ranks).
pub(super) fn is_tp2_sharded_layer_tensor(key: &str) -> bool {
    const SHARDED_FRAGMENTS: &[&str] = &[
        ".self_attn.q_proj.",
        ".self_attn.k_proj.",
        ".self_attn.v_proj.",
        ".self_attn.o_proj.",
        ".linear_attn.in_proj_qkv.",
        ".linear_attn.in_proj_z.",
        ".linear_attn.in_proj_a.",
        ".linear_attn.in_proj_b.",
        ".linear_attn.conv1d.",
        ".linear_attn.A_log",
        ".linear_attn.dt_bias",
        ".linear_attn.out_proj.",
        ".mlp.gate_proj.",
        ".mlp.up_proj.",
        ".mlp.down_proj.",
        ".mlp.experts.",
        ".mlp.shared_expert.",
    ];
    SHARDED_FRAGMENTS.iter().any(|frag| key.contains(frag))
}

/// Per-rank resident weight bytes, per-rank load headroom (`3 × largest per-rank layer + staging`),
/// and bounded host staging bytes for a TP=2 dense load (`SW-7362`).
///
/// Returns `(host_required, rank0_resident_plus_headroom, rank1_resident_plus_headroom)`.
pub(super) fn tp2_per_rank_load_bytes(
    tensors: &SnapshotTensors,
    host_embedding: u64,
    hidden_size: usize,
) -> Option<(u64, u64, u64)> {
    let mut trunk_bytes = 0u64;
    let mut rank0_layers = 0u64;
    let mut rank1_layers = 0u64;
    let mut per_layer_full: std::collections::BTreeMap<usize, u64> =
        std::collections::BTreeMap::new();
    let mut per_layer_rank: std::collections::BTreeMap<usize, u64> =
        std::collections::BTreeMap::new();

    for (name, header) in tensors {
        let bytes = header
            .elements()?
            .checked_mul(dtype_byte_width(&header.dtype))?;
        if let Some(layer_idx) = crate::residency::layer_index_of(name) {
            let entry_full = per_layer_full.entry(layer_idx).or_insert(0);
            *entry_full = entry_full.checked_add(bytes)?;
            let per_rank = if is_tp2_sharded_layer_tensor(name) {
                bytes.div_ceil(2)
            } else {
                bytes
            };
            rank0_layers = rank0_layers.checked_add(per_rank)?;
            rank1_layers = rank1_layers.checked_add(per_rank)?;
            let entry_rank = per_layer_rank.entry(layer_idx).or_insert(0);
            *entry_rank = entry_rank.checked_add(per_rank)?;
        } else {
            trunk_bytes = trunk_bytes.checked_add(bytes)?;
        }
    }

    let rank0_trunk = trunk_bytes.saturating_sub(host_embedding);
    let max_rank_layer = per_layer_rank.into_values().max().unwrap_or(0);
    let max_full_layer = per_layer_full.into_values().max().unwrap_or(0);
    // 3x largest per-rank layer covers transient slicing/fusion + allocator rounding on each GPU,
    // matching `qwen4_headroom_bytes`, plus fixed P2P staging buffers (<= 64 tokens * hidden * 2).
    let tp_staging = (crate::tp::MAX_GRAPH_STAGING_TOKENS as u64)
        .checked_mul(hidden_size as u64)?
        .checked_mul(2)?
        .checked_mul(2)?;
    let headroom = max_rank_layer.checked_mul(3)?.checked_add(tp_staging)?;

    let rank0_required = rank0_trunk
        .checked_add(rank0_layers)?
        .checked_add(headroom)?;
    let rank1_required = rank1_layers.checked_add(headroom)?;
    // `from_source_tp2` streams layers one at a time on CPU: bounded host working set is trunk
    // (on host transiently while opening) + 2x largest single layer + any host-resident embedding.
    let host_required = trunk_bytes
        .checked_add(max_full_layer.checked_mul(2)?)?
        .checked_add(host_embedding)?;
    Some((host_required, rank0_required, rank1_required))
}

fn dtype_byte_width(dtype: &str) -> u64 {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "F32" | "I32" | "U32" => 4,
        "F64" | "I64" | "U64" => 8,
        _ => 2,
    }
}

/// Trunk + heaviest `window` decoder-layer payload bytes and bounded single-open staging bytes for
/// sequential layer residency (`SW-7428` / `OPT-1`), read from safetensors headers only.
pub(super) fn sequential_window_bytes(
    dir: &Path,
    skip_vision: bool,
    skip_mtp: bool,
    window: usize,
) -> CoreResult<(u64, u64)> {
    let shards = snapshot_shards(dir)?;
    sequential_window_bytes_for_shards(&shards, skip_vision, skip_mtp, window)
}

/// Like [`sequential_window_bytes`] over an explicit shard inventory (e.g. SenseNova-Loop).
pub(super) fn sequential_window_bytes_for_shards(
    shards: &[std::path::PathBuf],
    skip_vision: bool,
    skip_mtp: bool,
    window: usize,
) -> CoreResult<(u64, u64)> {
    window_bytes_filtered(shards, skip_vision, skip_mtp, window, is_any_vision_tensor)
}

pub(super) fn window_bytes_filtered(
    shards: &[std::path::PathBuf],
    skip_vision: bool,
    skip_mtp: bool,
    window: usize,
    is_vision: fn(&str) -> bool,
) -> CoreResult<(u64, u64)> {
    let mut trunk_bytes = 0u64;
    let mut layer_bytes: std::collections::BTreeMap<usize, u64> = std::collections::BTreeMap::new();
    let mut max_shard_read = 0u64;
    for shard in shards {
        let header = read_safetensors_header(shard)
            .map_err(|e| CoreError::Load(format!("checkpoint admission: {e}")))?;
        let mut shard_trunk = 0u64;
        let mut shard_layers: std::collections::BTreeMap<usize, u64> =
            std::collections::BTreeMap::new();
        for (name, entry) in &header {
            if name == "__metadata__" || core_llm::qwen4::is_table_tensor(name) {
                continue;
            }
            if (skip_vision && is_vision(name)) || (skip_mtp && is_mtp_tensor(name)) {
                continue;
            }
            let Some([start, end]) = entry
                .get("data_offsets")
                .and_then(Value::as_array)
                .and_then(|arr| {
                    if arr.len() == 2 {
                        Some([arr[0].as_u64()?, arr[1].as_u64()?])
                    } else {
                        None
                    }
                })
            else {
                continue;
            };
            let bytes = end.saturating_sub(start);
            match crate::residency::layer_index_of(name) {
                None => {
                    trunk_bytes = trunk_bytes.saturating_add(bytes);
                    shard_trunk = shard_trunk.saturating_add(bytes);
                }
                Some(idx) => {
                    *layer_bytes.entry(idx).or_default() += bytes;
                    *shard_layers.entry(idx).or_default() += bytes;
                }
            }
        }
        max_shard_read = max_shard_read.max(shard_trunk);
        for bytes in shard_layers.into_values() {
            max_shard_read = max_shard_read.max(bytes);
        }
    }
    let mut sorted_layers: Vec<u64> = layer_bytes.into_values().collect();
    sorted_layers.sort_unstable_by(|a, b| b.cmp(a));
    let window_bytes: u64 = sorted_layers
        .into_iter()
        .take(window.max(1))
        .fold(0u64, u64::saturating_add);
    let payload = trunk_bytes.saturating_add(window_bytes);
    let staging = max_shard_read.max(window_bytes).min(payload);
    Ok((payload, staging))
}

/// Retain all non-decoder-layer tensors plus only the heaviest `window` physical decoder layers in
/// `tensors` so downstream cast/quantized-copy/block-window pricing reflects sequential residency
/// (`SW-7428` / `OPT-1`).
pub(super) fn keep_largest_decoder_layer_window(tensors: &mut SnapshotTensors, window: usize) {
    let mut layer_sizes: std::collections::BTreeMap<usize, u64> = std::collections::BTreeMap::new();
    for (name, header) in tensors.iter() {
        if let Some(idx) = crate::residency::layer_index_of(name) {
            let elems = header.elements().unwrap_or(0);
            let bytes = elems.saturating_mul(dtype_byte_width(&header.dtype));
            *layer_sizes.entry(idx).or_default() += bytes;
        }
    }
    if layer_sizes.len() <= window.max(1) {
        return;
    }
    let mut ranked: Vec<(usize, u64)> = layer_sizes.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let keep: std::collections::HashSet<usize> = ranked
        .into_iter()
        .take(window.max(1))
        .map(|(idx, _)| idx)
        .collect();
    tensors.retain(|name, _| match crate::residency::layer_index_of(name) {
        None => true,
        Some(idx) => keep.contains(&idx),
    });
}

/// Every tensor header of a snapshot, keyed by name.
pub(crate) type SnapshotTensors = std::collections::HashMap<String, TensorHeader>;

/// The tensor headers of the shards `Weights::from_dir` reads — every `*.safetensors` file in
/// `dir`, in name order, a later shard's tensor replacing an earlier one's — from each shard's
/// JSON header only. An unreadable directory or header is [`CoreError::Load`] (the load would
/// fail reading it too).
pub(crate) fn snapshot_tensor_headers(dir: &Path) -> CoreResult<SnapshotTensors> {
    let shards = snapshot_shards(dir)?;
    snapshot_tensor_headers_for_shards(&shards)
}

/// The tensor headers of an explicit list of safetensors shards, in order.
pub(crate) fn snapshot_tensor_headers_for_shards(
    shards: &[std::path::PathBuf],
) -> CoreResult<SnapshotTensors> {
    tensor_headers(shards, false)
}

pub(super) fn snapshot_tensor_headers_strict(dir: &Path) -> CoreResult<SnapshotTensors> {
    tensor_headers(&snapshot_shards(dir)?, true)
}

fn tensor_headers(shards: &[std::path::PathBuf], strict: bool) -> CoreResult<SnapshotTensors> {
    let mut tensors = SnapshotTensors::new();
    for shard in shards {
        let malformed = || {
            CoreError::Load(format!(
                "checkpoint admission: unreadable safetensors header in {}",
                shard.display()
            ))
        };
        for (name, entry) in safetensors_header(shard).ok_or_else(malformed)? {
            if name == "__metadata__" || (!strict && core_llm::qwen4::is_table_tensor(&name)) {
                continue;
            }
            let dtype = entry.get("dtype").and_then(Value::as_str);
            let shape = entry
                .get("shape")
                .and_then(Value::as_array)
                .and_then(|dims| {
                    dims.iter()
                        .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
                        .collect::<Option<Vec<usize>>>()
                });
            let (Some(dtype), Some(shape)) = (dtype, shape) else {
                return Err(malformed());
            };
            if strict && tensors.contains_key(&name) {
                return Err(CoreError::Load(format!("duplicate tensor {name}")));
            }
            tensors.insert(
                name,
                TensorHeader {
                    dtype: dtype.to_string(),
                    shape,
                },
            );
        }
    }
    Ok(tensors)
}

pub(super) fn snapshot_shards(dir: &Path) -> CoreResult<Vec<std::path::PathBuf>> {
    let io_error =
        |error: std::io::Error| CoreError::Load(format!("checkpoint admission: {error}"));
    let mut shards: Vec<_> = if dir.is_file() {
        vec![dir.to_owned()]
    } else if read_json(dir, "config.json")
        .as_ref()
        .is_some_and(|v| v["model_type"] == "sensenova_loop")
    {
        crate::sensenova_loop::shards(dir)
    } else {
        std::fs::read_dir(dir)
            .map_err(io_error)?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("safetensors"))
            .collect()
    };
    shards.sort();
    Ok(shards)
}

/// Replace the physical bytes of a checkpoint-authored projection with the chosen device's
/// plan. Leave unrecognized coefficient roles conservatively priced at f32 and account for
/// a tied output head separately from its input embedding.
pub(super) fn price_checkpoint_rows(
    dir: &Path,
    device: &Device,
    decoder: &PricedDecoder,
    root: Option<&str>,
    tensors: &mut SnapshotTensors,
) -> CoreResult<Option<(u64, u64)>> {
    price_source_rows(dir, device, tensors, |key, _| {
        let head = key == "lm_head.weight" || key.ends_with(".lm_head.weight");
        let embedding = key.ends_with("embed_tokens.weight");
        let (projection, tied) = match decoder {
            PricedDecoder::Causal(cfg) => (
                root.is_some_and(|root| crate::models::llama::loads_quantized(cfg, root, key)),
                cfg.tie_word_embeddings,
            ),
            PricedDecoder::Qwen35(cfg, _) => (
                root.is_some_and(|root| crate::models::qwen35::loads_quantized(cfg, root, key)),
                cfg.tie_word_embeddings,
            ),
            _ => (false, false),
        };
        if projection || head {
            SourceUse::Projection(None)
        } else if embedding && tied {
            SourceUse::TiedEmbedding
        } else {
            SourceUse::Coefficients
        }
    })
}

enum SourceUse {
    Projection(Option<[usize; 2]>),
    Coefficients,
    TiedEmbedding,
}

/// Apply the device's projection plan while accounting for explicitly consumed coefficient views.
fn price_source_rows(
    dir: &Path,
    device: &Device,
    tensors: &mut SnapshotTensors,
    roles: impl Fn(&str, &[usize]) -> SourceUse,
) -> CoreResult<Option<(u64, u64)>> {
    if !tensors.iter().any(|(key, t)| {
        key.ends_with(".comfy_quant")
            || (t.dtype.starts_with("F8_") && !core_llm::modelopt::is_companion(key))
    }) {
        return Ok(None);
    }
    let files = snapshot_shards(dir)?;
    let Ok(source) = Weights::checkpoint_source(&files, device).map_err(to_core)? else {
        return Ok(None);
    };
    let plan = source.reader().plan();
    let mut resident = plan
        .companions
        .iter()
        .map(|c| c.resident_bytes)
        .sum::<u64>();
    let overflow = || CoreError::Load("checkpoint admission: resident size overflow".into());
    for row in &plan.tensors {
        let role = roles(&row.logical_key, &row.shape);
        let expected = match role {
            SourceUse::Projection(Some(shape)) => {
                source
                    .reader()
                    .validate_matrix_shape(&row.logical_key, shape)
                    .map_err(|e| CoreError::Load(e.to_string()))?;
                Some(shape)
            }
            _ => None,
        };
        let shape = expected
            .as_ref()
            .map_or(row.shape.as_slice(), |dims| dims.as_slice());
        let dense_bytes = |width| {
            shape
                .iter()
                .try_fold(width, |a: u64, &b| a.checked_mul(b as u64))
                .ok_or_else(overflow)
        };
        let packed = source.reader().planned_packed_bytes(&row.logical_key);
        let bytes = match role {
            SourceUse::Projection(_) => match packed {
                Some(bytes) => bytes,
                None => dense_bytes(if device.is_cuda() { 2 } else { 4 })?,
            },
            SourceUse::TiedEmbedding => {
                // Without a native head the model reuses its embedding.
                dense_bytes(4)?
                    .checked_add(packed.unwrap_or(0))
                    .ok_or_else(overflow)?
            }
            SourceUse::Coefficients => row.residency.resident_bytes.max(dense_bytes(4)?),
        };
        resident = resident.checked_add(bytes).ok_or_else(overflow)?;
    }
    for key in plan.all_physical_keys() {
        tensors.remove(key);
    }
    Ok(Some((plan.source_bytes, resident)))
}

/// The quantized projection copy a snapshot load builds on the device beside its resident source
/// tensors (E6, sc-24140): exactly the tensors the loader stores in `format`, chosen by the
/// loader's own rule — for a `CausalLm` the layer projections
/// ([`quantizes_layer_tensor`](crate::models::llama::quantizes_layer_tensor) under
/// [`decoder_root`](crate::models::llama::decoder_root)) and the head
/// ([`head_source_key`](crate::models::llama::head_source_key)) under NVFP4 or stored packed; for the
/// qwen3_5 hybrid [`quantizes_tensor`](crate::models::qwen35::quantizes_tensor) over the decoder
/// and a configured MTP, and the head under every format — each at the bytes the quantizer
/// allocates for its shape ([`CopyFormat::projection_bytes`]). A tied head is quantized from a
/// copy of the embedding, so the embedding's shape prices it. Embeddings, norms, a GGML-dense
/// head and any vision tower are never priced: the loader never copies them.
///
/// A GGML format over an MLX-affine triple (a `.scales` sidecar) is a Q8_0 repack, priced only
/// where the loader performs one ([`affine_q8_repack_bytes`]). Returns the copy's bytes and the
/// float tensors the loader consumes into it whole — never kept dense, so never cast beside
/// their source ([`snapshot_cast_copy_bytes`]). `None` on overflow.
pub(super) fn snapshot_quantized_copy_bytes<'a>(
    decoder: &PricedDecoder,
    root: Option<&str>,
    format: CopyFormat,
    tensors: &'a SnapshotTensors,
) -> Option<(u64, std::collections::HashSet<&'a str>)> {
    use crate::models::{llama, qwen35, split_layer_key};
    let Some(root) = root else {
        return Some((0, Default::default()));
    };
    let mut total = 0u64;
    let mut consumed = std::collections::HashSet::new();
    let mut add = |bytes: u64| -> Option<()> {
        total = total.checked_add(bytes)?;
        Some(())
    };
    match decoder {
        PricedDecoder::Causal(cfg) => {
            for (key, tensor) in tensors {
                // The loader's own selection — the rule the preparer stores blocks by, too.
                if !llama::loads_quantized(cfg, root, key) {
                    continue;
                }
                let Some((_, layer, suffix)) = split_layer_key(key) else {
                    continue;
                };
                // A stored GGML block tensor (a prepared Q4 / Q8 snapshot, sc-19375) is rebuilt
                // as `QTensor`s on the device — a fused one part by part — while its source
                // bytes stay on the host ([`stored_block_bytes`]).
                let stored = crate::primitives::quant::ggml_block_storage(
                    tensor.dtype == "U8",
                    &tensor.shape,
                );
                let stem = key.strip_suffix(".weight").unwrap_or(key);
                if let (None, Some(scales)) = (stored, tensors.get(&format!("{stem}.scales"))) {
                    // Repacked whole, a fused `qkv_proj` / `gate_up_proj` or stacked MoE included.
                    let biases = tensors.get(&format!("{stem}.biases"));
                    add(affine_q8_repack_bytes(format, tensor, scales, biases)?)?;
                    continue;
                }
                if stored.is_none() {
                    if let [experts, rows, cols] = tensor.shape[..] {
                        let per_expert = match (suffix, cfg.gemma4_moe()) {
                            ("experts.gate_up_proj", Some(moe)) => {
                                Some((moe.moe_intermediate_size as usize, 2usize))
                            }
                            ("experts.down_proj", Some(_)) => Some((rows, 1usize)),
                            _ => None,
                        };
                        if let Some((part_rows, parts_per_expert)) = per_expert {
                            if !format.keeps_dense(part_rows, cols) {
                                consumed.insert(key.as_str());
                            }
                            let slice = format.projection_bytes(part_rows, cols)?;
                            for _ in 0..experts.saturating_mul(parts_per_expert) {
                                add(slice)?;
                            }
                            continue;
                        }
                    }
                }
                let Some((rows, cols)) = stored
                    .map(|(_, rows, cols)| (rows, cols))
                    .or_else(|| tensor.dims2())
                else {
                    continue;
                };
                // The loader splits a fused tensor into its q / k / v or gate / up rows and
                // quantizes each part on its own.
                let parts = match suffix {
                    "self_attn.qkv_proj.weight" => {
                        let la = cfg.layer_attention(layer);
                        let head_dim = la.head_dim as usize;
                        let kvd = la.num_kv_heads as usize * head_dim;
                        vec![cfg.num_heads as usize * head_dim, kvd, kvd]
                    }
                    "mlp.gate_up_proj.weight" => {
                        let inter = match cfg.gemma4.as_deref() {
                            Some(g) => g.layer_intermediate_size(layer, cfg.intermediate_size),
                            None => cfg.intermediate_size,
                        } as usize;
                        vec![inter, inter]
                    }
                    _ => vec![rows],
                };
                if let Some((dtype, _, _)) = stored {
                    for part in parts {
                        add(ggml_device_bytes(
                            (part as u64).checked_mul(cols as u64)?,
                            dtype,
                        )?)?;
                    }
                    continue;
                }
                // An NVFP4 part the FP4 GEMM cannot serve stays dense (as its source's cast).
                if !parts.iter().any(|&part| format.keeps_dense(part, cols)) {
                    consumed.insert(key.as_str());
                }
                for part in parts {
                    add(format.projection_bytes(part, cols)?)?;
                }
            }
            // Stored `Q8_0` embeddings load into device-resident `Q8RowEmbedding`; `CausalLm`
            // quantizes a dense head only under NVFP4, and repacks an affine triple or stored GGML
            // head (tied heads are built from the embedding).
            let embed = llama::embed_source_key(cfg, |key| tensors.contains_key(key));
            if let Some(tensor) = tensors.get(&embed) {
                if let Some((candle_core::quantized::GgmlDType::Q8_0, rows, cols)) =
                    crate::primitives::quant::ggml_block_storage(
                        tensor.dtype == "U8",
                        &tensor.shape,
                    )
                {
                    add(crate::primitives::quant::Q8RowEmbedding::device_bytes(
                        rows, cols,
                    )?)?;
                }
            }
            let head = llama::head_source_key(cfg, |key| tensors.contains_key(key));
            if let Some((head, tensor)) = tensors.get_key_value(&head) {
                let stem = head.strip_suffix(".weight").unwrap_or(head);
                if let Some(scales) = tensors.get(&format!("{stem}.scales")) {
                    let biases = tensors.get(&format!("{stem}.biases"));
                    add(affine_q8_repack_bytes(format, tensor, scales, biases)?)?;
                } else if let Some((dtype, rows, cols)) =
                    crate::primitives::quant::ggml_block_storage(
                        tensor.dtype == "U8",
                        &tensor.shape,
                    )
                {
                    add(ggml_device_bytes(
                        (rows as u64).checked_mul(cols as u64)?,
                        dtype,
                    )?)?;
                } else if let (CopyFormat::Nvfp4, Some((rows, cols))) = (format, tensor.dims2()) {
                    // A tied head is a copy; the embedding itself stays dense.
                    if !cfg.tie_word_embeddings && !format.keeps_dense(rows, cols) {
                        consumed.insert(head.as_str());
                    }
                    add(format.projection_bytes(rows, cols)?)?;
                }
            }
        }
        PricedDecoder::Qwen35(cfg, _) => {
            let prefix = root;
            let join = |s: &str| -> String {
                if prefix.is_empty() {
                    s.to_string()
                } else {
                    format!("{prefix}.{s}")
                }
            };
            // In a ModelOpt checkpoint a weight without `.weight_scale` loads dense, as its
            // source's cast (`keyed_projection`), never in the load's format.
            let modelopt = tensors
                .keys()
                .any(|key| key.ends_with(core_llm::modelopt::WEIGHT_SCALE));
            let mut handled = std::collections::HashSet::<String>::new();

            let try_price_horiz = |keys: &[&str],
                                   quantized_slots: &[bool],
                                   total: &mut u64,
                                   consumed: &mut std::collections::HashSet<&'a str>,
                                   handled: &mut std::collections::HashSet<String>|
             -> Option<bool> {
                if modelopt || keys.len() < 2 {
                    return Some(false);
                }
                let mut entry_keys = Vec::with_capacity(keys.len());
                let mut headers = Vec::with_capacity(keys.len());
                for &k in keys {
                    let Some((stored_key, header)) = tensors.get_key_value(k) else {
                        return Some(false);
                    };
                    let stem = k.strip_suffix(".weight").unwrap_or(k);
                    if modelopt_dims(k, header, tensors).is_some()
                        || tensors.contains_key(&format!("{stem}.scales"))
                    {
                        return Some(false);
                    }
                    entry_keys.push(stored_key.as_str());
                    headers.push(header);
                }
                let storeds: Vec<Option<(candle_core::quantized::GgmlDType, usize, usize)>> =
                    headers
                        .iter()
                        .map(|t| {
                            if t.shape.len() == 3 {
                                crate::primitives::quant::ggml_block_storage(
                                    t.dtype == "U8",
                                    &t.shape,
                                )
                            } else {
                                None
                            }
                        })
                        .collect();
                let stored_format = |k: &str| -> Option<CopyFormat> {
                    let stem = k.strip_suffix(".weight").unwrap_or(k);
                    match (format, cfg.stored_overrides.get(stem)) {
                        (CopyFormat::Ggml(_), Some(spec)) => Some(CopyFormat::Ggml(*spec)),
                        (CopyFormat::Nvfp4, _) => None,
                        (f, _) => Some(f),
                    }
                };
                if storeds.iter().all(Option::is_some) {
                    let mut infos = storeds.into_iter().map(Option::unwrap);
                    let Some((dt0, mut total_rows, cols0)) = infos.next() else {
                        return Some(false);
                    };
                    for (dt, r, c) in infos {
                        if dt != dt0 || c != cols0 {
                            return Some(false);
                        }
                        total_rows = total_rows.checked_add(r)?;
                    }
                    let Some(fmt0) = stored_format(keys[0]) else {
                        return Some(false);
                    };
                    if keys[1..].iter().any(|k| stored_format(k) != Some(fmt0)) {
                        return Some(false);
                    }
                    let bytes =
                        ggml_device_bytes((total_rows as u64).checked_mul(cols0 as u64)?, dt0)?;
                    *total = total.checked_add(bytes)?;
                    for k in entry_keys {
                        consumed.insert(k);
                        handled.insert(k.to_string());
                    }
                    return Some(true);
                }
                if headers.iter().any(|t| {
                    crate::primitives::quant::ggml_block_storage(t.dtype == "U8", &t.shape)
                        .is_some()
                }) {
                    return Some(false);
                }
                let mut total_rows = 0usize;
                let mut cols0 = None;
                for t in &headers {
                    let Some((r, c)) = t.dims2() else {
                        return Some(false);
                    };
                    match cols0 {
                        None => cols0 = Some(c),
                        Some(prev) if prev != c => return Some(false),
                        Some(_) => {}
                    }
                    total_rows = total_rows.checked_add(r)?;
                }
                let cols0 = cols0?;
                let eff_fmt = |k: &str, quantized_slot: bool| -> Option<CopyFormat> {
                    if !quantized_slot {
                        return None;
                    }
                    let stem = k.strip_suffix(".weight").unwrap_or(k);
                    Some(match (format, cfg.stored_overrides.get(stem)) {
                        (CopyFormat::Ggml(_), Some(spec)) => CopyFormat::Ggml(*spec),
                        (f, _) => f,
                    })
                };
                let fmt0 = eff_fmt(keys[0], quantized_slots[0]);
                if keys
                    .iter()
                    .zip(quantized_slots)
                    .skip(1)
                    .any(|(k, &qs)| eff_fmt(k, qs) != fmt0)
                {
                    return Some(false);
                }
                if fmt0 == Some(CopyFormat::Nvfp4)
                    && (headers
                        .iter()
                        .filter_map(|t| t.dims2())
                        .any(|(r, c)| nvfp4_device_bytes(r, c).is_none())
                        || nvfp4_device_bytes(total_rows, cols0).is_none())
                {
                    return Some(false);
                }
                if let Some(f) = fmt0 {
                    let bytes = f.projection_bytes(total_rows, cols0)?;
                    *total = total.checked_add(bytes)?;
                    if !f.keeps_dense(total_rows, cols0) {
                        for k in &entry_keys {
                            consumed.insert(k);
                        }
                    }
                }
                for k in entry_keys {
                    handled.insert(k.to_string());
                }
                Some(true)
            };

            for i in 0..cfg.num_layers {
                let lp = |s: &str| join(&format!("layers.{i}.{s}"));
                if cfg.is_linear(i) {
                    let k_qkv = lp("linear_attn.in_proj_qkv.weight");
                    let k_z = lp("linear_attn.in_proj_z.weight");
                    let k_a = lp("linear_attn.in_proj_a.weight");
                    let k_b = lp("linear_attn.in_proj_b.weight");
                    if !try_price_horiz(
                        &[&k_qkv, &k_z, &k_a, &k_b],
                        &[true, true, false, false],
                        &mut total,
                        &mut consumed,
                        &mut handled,
                    )? {
                        let _ = try_price_horiz(
                            &[&k_qkv, &k_z],
                            &[true, true],
                            &mut total,
                            &mut consumed,
                            &mut handled,
                        )?;
                        let _ = try_price_horiz(
                            &[&k_a, &k_b],
                            &[false, false],
                            &mut total,
                            &mut consumed,
                            &mut handled,
                        )?;
                    }
                } else {
                    let k_q = lp("self_attn.q_proj.weight");
                    let k_k = lp("self_attn.k_proj.weight");
                    let k_v = lp("self_attn.v_proj.weight");
                    let _ = try_price_horiz(
                        &[&k_q, &k_k, &k_v],
                        &[true, true, true],
                        &mut total,
                        &mut consumed,
                        &mut handled,
                    )?;
                }
                if cfg.moe.is_none() {
                    let k_g = lp("mlp.gate_proj.weight");
                    let k_u = lp("mlp.up_proj.weight");
                    let _ = try_price_horiz(
                        &[&k_g, &k_u],
                        &[true, true],
                        &mut total,
                        &mut consumed,
                        &mut handled,
                    )?;
                }
            }
            if cfg.mtp_num_hidden_layers == 1 {
                let _ = try_price_horiz(
                    &[
                        "mtp.layers.0.self_attn.q_proj.weight",
                        "mtp.layers.0.self_attn.k_proj.weight",
                        "mtp.layers.0.self_attn.v_proj.weight",
                    ],
                    &[true, true, true],
                    &mut total,
                    &mut consumed,
                    &mut handled,
                )?;
                if cfg.moe.is_none() {
                    let _ = try_price_horiz(
                        &[
                            "mtp.layers.0.mlp.gate_proj.weight",
                            "mtp.layers.0.mlp.up_proj.weight",
                        ],
                        &[true, true],
                        &mut total,
                        &mut consumed,
                        &mut handled,
                    )?;
                }
            }

            let mut add = |bytes: u64| -> Option<()> {
                total = total.checked_add(bytes)?;
                Some(())
            };
            for (key, tensor) in tensors {
                if handled.contains(key.as_str()) {
                    continue;
                }
                // The loader's own selection — the rule the preparer stores blocks by, too.
                if !qwen35::loads_quantized(cfg, prefix, key) {
                    continue;
                }
                let staged = modelopt_dims(key, tensor, tensors);
                if modelopt && staged.is_none() {
                    continue;
                }
                // A ModelOpt NVFP4 projection (SW-7099) is staged at its logical shape.
                if let Some((rows, cols)) = staged {
                    consumed.insert(key.as_str());
                    add(format.projection_bytes(rows, cols)?)?;
                    continue;
                }
                // The stacked MoE experts are quantized one expert slice at a time: a
                // `[mi, hidden]` gate and up from `gate_up_proj`, a `[hidden, mi]` down. A
                // per-expert snapshot's `experts.{e}.*_proj.weight` (sc-24438) is an ordinary
                // 2-D projection.
                let stacked = key
                    .rsplit_once(".mlp.experts.")
                    .map(|(_, name)| name)
                    .filter(|name| matches!(*name, "gate_up_proj" | "down_proj"));
                // A prepared tier's stored GGML blocks (sc-19375) are rebuilt exactly as stored. The
                // experts of a stack are rows of one matrix.
                if let Some((dtype, rows, cols)) = crate::primitives::quant::ggml_block_storage(
                    tensor.dtype == "U8",
                    &tensor.shape,
                ) {
                    consumed.insert(key.as_str());
                    if stacked.is_none() || cfg.moe.is_some() {
                        let elements = (rows as u64).checked_mul(cols as u64)?;
                        add(ggml_device_bytes(elements, dtype)?)?;
                    }
                    continue;
                }
                match (stacked, cfg.moe, &tensor.shape[..]) {
                    (Some("gate_up_proj"), Some(moe), &[_, _, hidden]) => {
                        let inter = moe.moe_intermediate_size as usize;
                        consumed.insert(key.as_str());
                        let slice = format.projection_bytes(inter, hidden)?;
                        for _ in 0..2 * moe.num_experts {
                            add(slice)?;
                        }
                    }
                    (Some("down_proj"), Some(moe), &[_, rows, cols]) => {
                        consumed.insert(key.as_str());
                        let slice = format.projection_bytes(rows, cols)?;
                        for _ in 0..moe.num_experts {
                            add(slice)?;
                        }
                    }
                    (Some(_), _, _) => {}
                    (None, _, _) => {
                        if let Some((rows, cols)) = tensor.dims2() {
                            consumed.insert(key.as_str());
                            add(format.projection_bytes(rows, cols)?)?;
                        }
                    }
                }
            }
            // A fully quantized tier (SW-7201) also stores the embedding, the head and every
            // `in_proj_a` / `in_proj_b` as GGML blocks, read from the host onto the device: the
            // head and the decay / delta-strength inputs as `QTensor`s, the embedding as one code
            // byte per weight plus an f16 scale per block (and, tied, as the head's `QTensor`).
            // Their dims are not rank 2, so the head pricing below never counts them again.
            let embed_key = format!("{prefix}.embed_tokens.weight");
            for (key, tensor) in tensors {
                if handled.contains(key.as_str()) {
                    continue;
                }
                let Some((dtype, rows, cols)) = crate::primitives::quant::ggml_block_storage(
                    tensor.dtype == "U8",
                    &tensor.shape,
                ) else {
                    continue;
                };
                let blocks = ggml_device_bytes((rows as u64).checked_mul(cols as u64)?, dtype)?;
                let in_proj = split_layer_key(key).is_some_and(|(root, layer, suffix)| {
                    root == prefix
                        && layer < cfg.num_layers
                        && matches!(
                            suffix,
                            "linear_attn.in_proj_a.weight" | "linear_attn.in_proj_b.weight"
                        )
                });
                if *key == embed_key && cfg.embedding_on_host() {
                    continue;
                } else if *key == embed_key {
                    add(crate::primitives::quant::Q8RowEmbedding::device_bytes(
                        rows, cols,
                    )?)?;
                    if cfg.tie_word_embeddings {
                        add(blocks)?;
                    }
                } else if in_proj || (key == "lm_head.weight" && !cfg.tie_word_embeddings) {
                    add(blocks)?;
                }
            }
            // The qwen3_5 head is quantized under every format; a tied one from the embedding.
            let head = if cfg.tie_word_embeddings {
                format!("{prefix}.embed_tokens.weight")
            } else {
                "lm_head.weight".to_string()
            };
            let head_dims = tensors.get(&head).and_then(|t| {
                modelopt_dims(&head, t, tensors).or_else(|| t.dims2().filter(|_| !modelopt))
            });
            if let Some((rows, cols)) = head_dims {
                if !cfg.tie_word_embeddings && !format.keeps_dense(rows, cols) {
                    consumed.insert("lm_head.weight");
                }
                let format = match format {
                    CopyFormat::Ggml(_) if cfg.is_qwen4_vocabulary_matrix(&head) => {
                        CopyFormat::Ggml(QuantSpec::q8())
                    }
                    other => other,
                };
                add(format.projection_bytes(rows, cols)?)?;
            }
        }
        PricedDecoder::Prism | PricedDecoder::Refused => {}
    }
    Some((total, consumed))
}

/// The compute-dtype casts a CUDA load of a safetensors snapshot builds beside its resident
/// source (E6, sc-24140 review). The decoder takes every tensor it keeps dense through
/// `to_dtype(bf16)`, which shares a bf16 tensor's storage but copies any other float: an f16 or
/// f32 snapshot holds a second, 2-byte copy of each such tensor beside its source until the
/// decoder is built. So every float tensor not stored in bf16 is charged 2 bytes per element,
/// except those the loader consumes whole into its quantized copy (`consumed` — cast only
/// transiently, one projection at a time, inside the headroom) and an MLX-affine triple's
/// `.scales` / `.biases`, which the loader converts on the host. A tensor a multimodal tower casts
/// to f32 instead is charged its bf16 size; the rest of that cast stays in the headroom, as it
/// does for a bf16 snapshot. `None` on overflow.
/// Peak single-layer dense copy transient on CUDA (`SW-7358` / `SW-7409`):
///
/// - `Qwen35`: `Qwen35Model::from_weights_format_consuming` drops fused source tensors from
///   `Weights` right after each layer finishes, so at most one layer's dense concatenated
///   projections exist beside their source tensors at a time.
/// - `Causal`: `CausalLm::from_weights_format_consuming` splits fused dense tensors
///   (`experts.gate_up_proj`, `self_attn.qkv_proj.weight`, `mlp.gate_up_proj.weight`) into
///   contiguous slice tensors and drops the fused source tensor immediately after each layer, so
///   at most one layer's split copy exists beside `Weights` at a time.
///
/// Returns `Some(0)` when no single-layer dense consuming split/concat applies or on ModelOpt
/// checkpoints; `None` on overflow.
pub(super) fn dense_consuming_window_bytes(
    decoder: &PricedDecoder,
    root: Option<&str>,
    format: Option<CopyFormat>,
    tensors: &SnapshotTensors,
) -> Option<u64> {
    let Some(prefix) = root else {
        return Some(0);
    };
    if tensors
        .keys()
        .any(|k| core_llm::modelopt::quantized_stem(k, |n| tensors.contains_key(n)).is_some())
    {
        return Some(0);
    }
    let join = |s: &str| {
        if prefix.is_empty() {
            s.to_string()
        } else {
            format!("{prefix}.{s}")
        }
    };
    if let PricedDecoder::Causal(cfg) = decoder {
        if format.is_some() {
            return Some(0);
        }
        let split_copy_bytes = |key: &str, rank: usize| -> Option<u64> {
            let Some(t) = tensors.get(key) else {
                return Some(0);
            };
            let stem = key.strip_suffix(".weight").unwrap_or(key);
            let has_bias =
                key.ends_with(".weight") && tensors.contains_key(&format!("{stem}.bias"));
            if t.shape.len() != rank
                || is_stored_block(t)
                || tensors.contains_key(&format!("{stem}.scales"))
                || (rank == 2 && has_bias)
            {
                return Some(0);
            }
            t.elements()?.checked_mul(2)
        };
        let mut max_layer = 0u64;
        for i in 0..cfg.num_layers {
            let lp = |s: &str| join(&format!("layers.{i}.{s}"));
            let mut layer_bytes = 0u64;
            if cfg.gemma4_moe().is_some() {
                layer_bytes =
                    layer_bytes.checked_add(split_copy_bytes(&lp("experts.gate_up_proj"), 3)?)?;
            } else {
                layer_bytes = layer_bytes
                    .checked_add(split_copy_bytes(&lp("mlp.gate_up_proj.weight"), 2)?)?;
            }
            layer_bytes =
                layer_bytes.checked_add(split_copy_bytes(&lp("self_attn.qkv_proj.weight"), 2)?)?;
            max_layer = max_layer.max(layer_bytes);
        }
        return Some(max_layer);
    }
    let PricedDecoder::Qwen35(cfg, _) = decoder else {
        return Some(0);
    };
    let dense_group_bytes = |keys: &[&str]| -> Option<u64> {
        let mut total_rows = 0u64;
        let mut cols0: Option<u64> = None;
        for &k in keys {
            let Some(t) = tensors.get(k) else {
                return Some(0);
            };
            let stem = k.strip_suffix(".weight").unwrap_or(k);
            if tensors.contains_key(&format!("{stem}.scales"))
                || crate::primitives::quant::ggml_block_storage(t.dtype == "U8", &t.shape).is_some()
            {
                return Some(0);
            }
            let Some((r, c)) = t.dims2() else {
                return Some(0);
            };
            match cols0 {
                None => cols0 = Some(c as u64),
                Some(c0) if c0 != c as u64 => return Some(0),
                Some(_) => {}
            }
            total_rows = total_rows.checked_add(r as u64)?;
        }
        total_rows.checked_mul(cols0?)?.checked_mul(2)
    };
    let mut max_layer = 0u64;
    for i in 0..cfg.num_layers {
        let lp = |s: &str| join(&format!("layers.{i}.{s}"));
        let mut layer_bytes = 0u64;
        if cfg.is_linear(i) {
            let k_qkv = lp("linear_attn.in_proj_qkv.weight");
            let k_z = lp("linear_attn.in_proj_z.weight");
            let k_a = lp("linear_attn.in_proj_a.weight");
            let k_b = lp("linear_attn.in_proj_b.weight");
            if format.is_none() {
                layer_bytes =
                    layer_bytes.checked_add(dense_group_bytes(&[&k_qkv, &k_z, &k_a, &k_b])?)?;
            } else {
                layer_bytes = layer_bytes.checked_add(dense_group_bytes(&[&k_a, &k_b])?)?;
            }
        } else if format.is_none() {
            let k_q = lp("self_attn.q_proj.weight");
            let k_k = lp("self_attn.k_proj.weight");
            let k_v = lp("self_attn.v_proj.weight");
            layer_bytes = layer_bytes.checked_add(dense_group_bytes(&[&k_q, &k_k, &k_v])?)?;
        }
        if format.is_none() && cfg.moe.is_none() {
            let k_g = lp("mlp.gate_proj.weight");
            let k_u = lp("mlp.up_proj.weight");
            layer_bytes = layer_bytes.checked_add(dense_group_bytes(&[&k_g, &k_u])?)?;
        }
        max_layer = max_layer.max(layer_bytes);
    }
    if format.is_none() && cfg.mtp_num_hidden_layers == 1 {
        let mut mtp_bytes = dense_group_bytes(&[
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight",
        ])?;
        if cfg.moe.is_none() {
            mtp_bytes = mtp_bytes.checked_add(dense_group_bytes(&[
                "mtp.layers.0.mlp.gate_proj.weight",
                "mtp.layers.0.mlp.up_proj.weight",
            ])?)?;
        }
        max_layer = max_layer.max(mtp_bytes);
    }
    Some(max_layer)
}

pub(super) fn snapshot_cast_copy_bytes(
    tensors: &SnapshotTensors,
    consumed: &std::collections::HashSet<&str>,
) -> Option<u64> {
    let mut total = 0u64;
    for (key, tensor) in tensors {
        // `F16`, `F32`, `F64`, `F8_*`: every safetensors float tag but `BF16`.
        if !tensor.dtype.starts_with('F')
            || consumed.contains(key.as_str())
            || core_llm::modelopt::is_companion(key)
        {
            continue;
        }
        let sidecar = [".scales", ".biases"].iter().any(|sidecar| {
            key.strip_suffix(sidecar)
                .is_some_and(|stem| tensors.contains_key(&format!("{stem}.weight")))
        });
        if sidecar {
            continue;
        }
        let elems = tensor
            .shape
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d as u64))?;
        total = total.checked_add(elems.checked_mul(2)?)?;
    }
    Some(total)
}

/// The Q8_0 copy the loader repacks an MLX-affine triple into (`Projection::load_mlx_affine_q8`),
/// priced only where it performs the repack: a GGML format of 8 bits over an 8-bit triple — the
/// geometry [`mlx_affine_q8_in_dim`] accepts for the format's group size. Any other triple (a
/// 4-bit pack, a 4-bit format, NVFP4, or no format at all) is the loader's typed refusal, which
/// builds no copy: `Some(0)`. `None` on overflow.
pub(super) fn affine_q8_repack_bytes(
    format: CopyFormat,
    weight: &TensorHeader,
    scales: &TensorHeader,
    biases: Option<&TensorHeader>,
) -> Option<u64> {
    let CopyFormat::Ggml(quant) = format else {
        return Some(0);
    };
    let (experts, codes, scales, biases) = match (
        &weight.shape[..],
        &scales.shape[..],
        biases.map(|b| &b.shape[..]),
    ) {
        (&[wr, wc], &[sr, sc], Some(&[br, bc])) => (1usize, (wr, wc), (sr, sc), (br, bc)),
        (&[e, wr, wc], &[es, sr, sc], Some(&[eb, br, bc])) if e == es && e == eb => {
            (e, (wr, wc), (sr, sc), (br, bc))
        }
        _ => return Some(0),
    };
    let in_dim = (quant.bits() == 8)
        .then(|| {
            crate::primitives::quant::mlx_affine_q8_in_dim(
                weight.dtype == "U32",
                codes,
                scales,
                biases,
                quant.group_size(),
            )
        })
        .flatten();
    match in_dim {
        Some(in_dim) => ggml_device_bytes(
            (experts as u64)
                .checked_mul(codes.0 as u64)?
                .checked_mul(in_dim as u64)?,
            candle_core::quantized::GgmlDType::Q8_0,
        ),
        None => Some(0),
    }
}

/// What a llama-family GGUF load holds on its device while it builds the decoder (E6, sc-24140).
///
/// [`GgufCheckpoint::open`] reads each tensor the loader maps ([`crate::gguf::remap_key`]) and
/// dequantizes it to a dense **f32** tensor on the loading device, keeping the whole map until the
/// provider is built — so the source is 4 bytes per element, several times the block-quantized
/// file. `CausalLm::from_weights_with` then builds the decoder beside that map: every tensor it
/// keeps dense is cast to the compute dtype (bf16 on CUDA — a second copy, 2 bytes per element;
/// on a host device the f32 compute dtype shares the source), and under a Q4 / Q8 request the
/// layer projections ([`quantizes_layer_tensor`](crate::models::llama::quantizes_layer_tensor))
/// are quantized to GGML ([`ggml_device_bytes`]). Read from the GGUF header with candle's own
/// reader, never tensor data. A Prism GGUF (packed blocks the loader wraps) is priced by
/// [`LoadWorkingSet::resident_payload`] instead.
pub(super) fn gguf_working_set(
    path: &Path,
    requested: Option<CopyFormat>,
    cuda: bool,
) -> CoreResult<LoadWorkingSet> {
    use crate::models::{llama, split_layer_key};
    let unreadable = |error: String| {
        CoreError::Load(format!(
            "checkpoint admission: gguf {}: {error}",
            path.display()
        ))
    };
    let mut file = std::fs::File::open(path).map_err(|e| unreadable(e.to_string()))?;
    let content = candle_core::quantized::gguf_file::Content::read_with_path(&mut file, path)
        .map_err(|e| unreadable(e.to_string()))?;
    // A GGUF load re-quantizes only to GGML; NVFP4 refuses a GGUF before admission.
    let quant = match requested {
        Some(CopyFormat::Ggml(quant)) => Some(quant),
        Some(CopyFormat::Nvfp4) | None => None,
    };
    let (mut source, mut cast, mut copy) = (0u64, 0u64, 0u64);
    let mut price = |key: &str, elems: u64| -> Option<()> {
        source = source.checked_add(elems.checked_mul(4)?)?;
        let projection = split_layer_key(key)
            .is_some_and(|(_, _, suffix)| llama::quantizes_layer_tensor(suffix));
        match quant.filter(|_| projection) {
            Some(quant) => copy = copy.checked_add(ggml_device_bytes(elems, quant.dtype)?)?,
            None if cuda => cast = cast.checked_add(elems.checked_mul(2)?)?,
            None => {}
        }
        Some(())
    };
    for (name, info) in &content.tensor_infos {
        if let Some(key) = crate::gguf::remap_key(name) {
            price(&key, info.shape.elem_count() as u64)
                .ok_or_else(|| CoreError::Load("load memory estimate overflow".into()))?;
        }
    }
    Ok(LoadWorkingSet {
        source,
        cast,
        copy,
        held: 0,
        host: HostRule::Gguf,
        headroom_limit: None,
    })
}

#[cfg(test)]
thread_local! {
    /// A test's operational load budget on this thread ([`with_load_budget`]); the process-wide
    /// [`core_llm::AVAILABLE_MEMORY_OVERRIDE`] would leak into every concurrently loading test.
    static LOAD_BUDGET: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with load admission's operational budget at `budget` bytes on this thread.
#[cfg(test)]
pub(super) fn with_load_budget<R>(budget: u64, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOAD_BUDGET.with(|b| b.set(self.0));
        }
    }
    let _restore = Restore(LOAD_BUDGET.with(|b| b.replace(Some(budget))));
    f()
}

/// The operational budget admission caps measured availability with
/// ([`core_llm::operational_memory_override`]) — the host domain's on a host device, the
/// device domain's on CUDA.
pub(super) fn load_memory_budget() -> CoreResult<Option<u64>> {
    #[cfg(test)]
    if let Some(budget) = LOAD_BUDGET.with(std::cell::Cell::get) {
        return Ok(Some(budget));
    }
    core_llm::operational_memory_override()
}

/// Resident bytes a companion MTP head adds to a load (epic sc-24432 E7, story sc-24444), from
/// its safetensors headers only: the payload (held on the load device while the predictor is
/// built) plus what the build allocates beside it — the Q8_0 repack of every MLX affine triple
/// ([`Projection::load_mlx_affine`](crate::primitives::projection::Projection::load_mlx_affine)),
/// a compute-dtype copy (priced at f32) of every other matrix, and the `1 + w` result of every
/// norm vector (f32). The head's per-request attention cache is priced by request admission on
/// the `mtp` route.
pub(super) fn companion_head_bytes(dir: &Path, device: Option<&Device>) -> CoreResult<u64> {
    let payload = core_llm::companion_head_payload_bytes(dir)?;
    let overflow = || CoreError::Load("companion MTP head admission overflow".into());
    let source = core_llm::companion_head_weight_source(dir);
    let mut tensors = snapshot_tensor_headers(&source)?;
    let mut retained = payload;
    let config = read_json(dir, "config.json");
    let geometry = config
        .as_ref()
        .and_then(|v| Qwen35Config::from_json(v).ok())
        .map(|c| c.companion_mtp_geometry().matrices());
    if let Some(device) = device {
        if let Some((source, resident)) =
            price_source_rows(&source, device, &mut tensors, |key, shape| {
                if shape.len() != 2 {
                    return SourceUse::Coefficients;
                }
                let name = key
                    .strip_prefix("mtp.")
                    .unwrap_or(key)
                    .strip_suffix(".weight");
                let declared = geometry.as_ref().and_then(|matrices| {
                    matrices
                        .iter()
                        .find(|(base, _)| Some(*base) == name)
                        .map(|(_, shape)| *shape)
                });
                SourceUse::Projection(declared)
            })?
        {
            retained = payload
                .checked_sub(source)
                .and_then(|rest| rest.checked_add(resident))
                .ok_or_else(overflow)?;
        }
    }
    let group_size = config.as_ref().and_then(|config| {
        let quant = config
            .get("text_config")
            .and_then(|t| t.get("quantization"))
            .or_else(|| config.get("quantization"))?;
        quant.get("group_size")?.as_u64()
    });
    let mut built = 0u64;
    for (key, tensor) in &tensors {
        let stem = key.strip_suffix(".weight");
        let sidecar = [".scales", ".biases"].iter().any(|sidecar| {
            key.strip_suffix(sidecar)
                .is_some_and(|stem| tensors.contains_key(&format!("{stem}.weight")))
        });
        if sidecar {
            continue;
        }
        let scales = stem.and_then(|stem| tensors.get(&format!("{stem}.scales")));
        let bytes = match (tensor.dims2(), scales.and_then(TensorHeader::dims2)) {
            // An affine triple: its repacked `[rows, groups · group_size]`, or — with no group
            // size declared — the widest a U32 word packs (eight 4-bit codes).
            (Some((rows, words)), Some((_, groups))) if tensor.dtype == "U32" => {
                let cols = match group_size {
                    Some(group) => (groups as u64).checked_mul(group),
                    None => (words as u64).checked_mul(8),
                }
                .ok_or_else(overflow)?;
                crate::primitives::projection::ggml_device_bytes(
                    (rows as u64).checked_mul(cols).ok_or_else(overflow)?,
                    candle_core::quantized::GgmlDType::Q8_0,
                )
            }
            _ => tensor
                .shape
                .iter()
                .try_fold(4u64, |n, &d| n.checked_mul(d as u64)),
        }
        .ok_or_else(overflow)?;
        built = built.checked_add(bytes).ok_or_else(overflow)?;
    }
    retained.checked_add(built).ok_or_else(overflow)
}

/// Admit a companion MTP head's resident bytes on top of what the load already admitted — the
/// target and any admitted draft (E7) — in the host domain `(admitted, available)` and, on CUDA,
/// the device domain too ([`core_llm::admit_companion_head`], the rule MLX admits by), returning
/// the head and its bytes. `Err` is the named load fallback (E2): the head is unreadable, or the
/// admitted bytes plus the head's exceed a budget.
pub(super) fn admit_companion_head<'a>(
    head: &'a Path,
    host: (u64, u64),
    device: Option<(u64, u64)>,
    load_device: &Device,
) -> Result<(&'a Path, u64), String> {
    core_llm::admit_companion_head(
        head,
        companion_head_bytes(head, Some(load_device)),
        std::iter::once(("host", host.0, host.1))
            .chain(device.map(|(admitted, available)| ("device", admitted, available))),
    )
}

/// The process-wide override caps the execution-memory domain. On a discrete CUDA device, host
/// source staging has its own measured capacity and must not be capped by a VRAM snapshot.
pub(super) fn host_load_budget(cuda: bool, budget: Option<u64>) -> Option<u64> {
    (!cuda).then_some(budget).flatten()
}

pub(super) fn request_available_memory(device: &Device) -> CoreResult<u64> {
    let capacity = if device.is_cuda() {
        #[cfg(feature = "cuda")]
        {
            settled_memory(device)?.map(|memory| memory.usable)
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    } else {
        core_llm::available_host_memory_bytes()
    };
    core_llm::effective_memory_budget(capacity, load_memory_budget()?)
}

/// Wait for a CUDA device, hand back unused graph memory and read what there is. `None` when the
/// driver does not say.
#[cfg(feature = "cuda")]
fn settled_memory(
    device: &Device,
) -> CoreResult<Option<candle_quant_kernels::cuda_mempool::DeviceMemory>> {
    // Candle frees asynchronous allocations on this device's stream. Complete those frees
    // before sampling the pool so admission observes the reusable post-load/request state.
    sync_device(device).map_err(|e| to_core(e.into()))?;
    Ok(device.as_cuda_device().ok().and_then(|d| {
        let stream = d.cuda_stream();
        let context = stream.context();
        // Graph allocations use a separate allocator from the ordinary async pool.
        // Recover idle graph reservations after the synchronization above, including
        // captures abandoned on an earlier error/demotion path. Crediting the ordinary
        // pool alone can otherwise refuse a fresh chat while its VRAM is reclaimable.
        use candle_core::cuda_backend::cudarc::driver::sys;
        context.bind_to_thread().ok()?;
        let mut graph_reserved = 0_u64;
        // SAFETY: the live context is bound, the device belongs to it and the out
        // pointer is a u64 as required by the graph-memory attribute.
        let graph_status = unsafe {
            sys::cuDeviceGetGraphMemAttribute(
                context.cu_device(),
                sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT,
                (&mut graph_reserved as *mut u64).cast(),
            )
        };
        // SAFETY: all work on this stream was synchronized above; CUDA releases only
        // unused graph memory, preserving allocations used by any other live launch.
        let trim_status = unsafe { sys::cuDeviceGraphMemTrim(context.cu_device()) };
        if trim_status != sys::CUresult::CUDA_SUCCESS {
            tracing::warn!(
                ?trim_status,
                "Could not reclaim unused CUDA graph memory before admission"
            );
        }
        let memory = candle_quant_kernels::cuda_mempool::device_memory(device)?;
        tracing::debug!(
            event = "llm_cuda_memory_admission",
            driver_free_bytes = memory.driver_free,
            device_total_bytes = memory.total,
            async_pool_reserved_bytes = memory.pool.map(|(reserved, _)| reserved),
            async_pool_used_bytes = memory.pool.map(|(_, used)| used),
            graph_reserved_before_trim_bytes =
                (graph_status == sys::CUresult::CUDA_SUCCESS).then_some(graph_reserved),
            usable_bytes = memory.usable,
        );
        Some(memory)
    }))
}

/// The memory that a Glimmer request may count on, and what evictions can make of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct DriverMemory {
    /// What the driver has, after the pool has handed back the idle memory that it can. What stays idle
    /// lies in blocks that live tensors hold, and a request may not find it large enough.
    pub available: u64,
    /// The most that `available` can become if every stored prefix goes.
    pub most: u64,
    /// Whether `available` can rise by all that is stored.
    pub rises: bool,
}

#[cfg(any(test, feature = "cuda"))]
impl DriverMemory {
    /// From what the driver has and what is `usable` with the idle memory, for `stored` bytes of
    /// prefixes. The pool hands nothing back while another request runs, so then it is not
    /// `released`, and evictions add nothing that the driver could give.
    ///
    /// An operational `budget` caps what a request may count on. Evicted prefixes do not raise it:
    /// otherwise whether a request fits the budget would depend on what earlier ones left behind.
    pub(super) fn new(
        driver_free: u64,
        usable: u64,
        released: bool,
        stored: u64,
        budget: Option<u64>,
    ) -> CoreResult<Self> {
        let capped = |bytes| core_llm::effective_memory_budget(Some(bytes), budget);
        // The blocks of the prefixes hold no more than the prefixes and all idle memory.
        let most = if released && stored > 0 {
            usable.max(driver_free).saturating_add(stored)
        } else {
            driver_free
        };
        let (available, most) = (capped(driver_free)?, capped(most)?);
        Ok(Self {
            available,
            most,
            rises: most >= available.saturating_add(stored),
        })
    }
}

/// Read [`DriverMemory`] for a decoder on `devices`: the least of them, as in
/// [`request_available_memory_for_devices`].
#[cfg(feature = "cuda")]
pub(super) fn driver_memory(devices: &[Device], stored: u64) -> CoreResult<DriverMemory> {
    let mut least: Option<DriverMemory> = None;
    for device in devices {
        let released = candle_quant_kernels::cuda_mempool::release_unkept(device);
        let memory = settled_memory(device)?.ok_or_else(|| {
            CoreError::InvalidRequest("request admission could not read the CUDA memory".into())
        })?;
        #[cfg(test)]
        let memory = on_small_card(memory);
        let budget = load_memory_budget()?;
        let (free, usable) = (memory.driver_free, memory.usable);
        let read = DriverMemory::new(free, usable, released, stored, budget)?;
        #[cfg(test)]
        crate::glimmer_witness::update(|c| c.readings.push((read.available, memory)));
        least = Some(least.map_or(read, |least| DriverMemory {
            available: least.available.min(read.available),
            most: least.most.min(read.most),
            rises: least.rises && read.rises,
        }));
    }
    least.ok_or_else(|| CoreError::Load("no devices available for memory admission".into()))
}
#[cfg(not(feature = "cuda"))]
pub(super) fn driver_memory(_: &[Device], _: u64) -> CoreResult<DriverMemory> {
    Err(CoreError::Load("no CUDA support in this build".into()))
}

#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static SMALL_CARD: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Run `f` as if its device had `bytes` in all and only the pool of this process on it, for the
/// readings of [`driver_memory`] on this thread. What other processes take does not change them.
#[cfg(all(test, feature = "cuda"))]
pub(super) fn with_small_card<R>(bytes: u64, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SMALL_CARD.set(self.0);
        }
    }
    let _restore = Restore(SMALL_CARD.replace(Some(bytes)));
    f()
}

#[cfg(all(test, feature = "cuda"))]
fn on_small_card(
    memory: candle_quant_kernels::cuda_mempool::DeviceMemory,
) -> candle_quant_kernels::cuda_mempool::DeviceMemory {
    let Some(total) = SMALL_CARD.get() else {
        return memory;
    };
    let (reserved, used) = memory.pool.unwrap();
    let driver_free = total.saturating_sub(reserved);
    candle_quant_kernels::cuda_mempool::DeviceMemory {
        driver_free,
        total,
        usable: driver_free + (reserved - used),
        ..memory
    }
}

/// Available memory across all devices backing a decoder (`min(avail_0, avail_1)` under TP=2 so
/// per-device request admission guarantees every rank fits before allocation).
pub(super) fn request_available_memory_for_devices(devices: &[Device]) -> CoreResult<u64> {
    let mut min_avail: Option<u64> = None;
    for dev in devices {
        let avail = request_available_memory(dev)?;
        min_avail = Some(min_avail.map_or(avail, |cur| cur.min(avail)));
    }
    min_avail.ok_or_else(|| CoreError::Load("no devices available for memory admission".into()))
}

/// Keep each adapter bound to its authenticated base before allocation. Qwen4 accepts
/// dense weights and Candle's prepared GGML tiers. Dense Qwen3.5/3.8 keeps its original
/// architecture and weight-format restrictions. Shared validation authenticates the
/// PEFT configuration, projection headers and checkpoint identity.
#[derive(Debug)]
pub(super) enum ValidatedAdapter {
    Qwen(Box<core_llm::ValidatedLlmAdapter>),
    Glimmer(Box<core_llm::adapter::glimmer::Adapter>),
}

pub(super) fn validated_adapter_for_load(spec: &LoadSpec) -> CoreResult<Option<ValidatedAdapter>> {
    let Some(_) = spec.adapter.as_ref() else {
        return Ok(None);
    };
    if let Some(raw) =
        read_json(spec.source_path(), "config.json").filter(core_llm::glimmer::Config::recognizes)
    {
        let package = GlimmerPackage::parse(&raw)?;
        package.select(core_llm::DecodeBackend::CandleCuda, None)?;
        return core_llm::adapter::glimmer::validate_adapter_load(spec, package.variant())
            .map(|a| a.map(|a| ValidatedAdapter::Glimmer(Box::new(a))));
    }
    core_llm::adapter::reject_quantized_adapter_load(spec.quantize)?;
    let source = spec.source_path();
    if crate::gguf::is_gguf_file_path(source) {
        return Err(CoreError::Unsupported(
            "LoRA adapter requires a dense safetensors Qwen3.5/3.8 checkpoint; GGUF checkpoints are unsupported".into(),
        ));
    }
    if source.is_dir() {
        if let Some(cfg) = read_json(source, "config.json") {
            if is_qwen4(&cfg) {
                if let Some(quantization) = cfg
                    .get("quantization")
                    .or_else(|| cfg.pointer("/text_config/quantization"))
                    .filter(|block| !block.is_null())
                {
                    if quantization.get("storage").and_then(Value::as_str)
                        != Some(crate::prepare::GGML_STORAGE)
                    {
                        return Err(CoreError::Unsupported(
                            "Candle Qwen4 LoRA requires a dense or prepared GGML base".into(),
                        ));
                    }
                }
                return core_llm::adapter::validate_qwen_adapter_load(spec)
                    .map(|a| a.map(Box::new).map(ValidatedAdapter::Qwen));
            }
            let root_model_type = cfg.get("model_type").and_then(Value::as_str).map(str::trim);
            let text_model_type = cfg
                .pointer("/text_config/model_type")
                .and_then(Value::as_str)
                .map(str::trim);
            if matches!(
                root_model_type,
                Some("prism_hadamard_qwen35" | "sensenova_loop" | "qwen3_5_moe")
            ) || matches!(text_model_type, Some("qwen3_5_moe"))
                || cfg.get("num_experts").is_some_and(|v| !v.is_null())
                || cfg
                    .pointer("/text_config/num_experts")
                    .is_some_and(|v| !v.is_null())
            {
                return Err(CoreError::Unsupported(
                    "LoRA adapter supports dense unquantized Qwen3.5/3.8 decoders only".into(),
                ));
            }
            match Architecture::from_config(&cfg) {
                Ok(Architecture::Qwen35) => {}
                Ok(other) => {
                    return Err(CoreError::Unsupported(format!(
                        "LoRA adapter supports dense Qwen3.5/3.8 decoders only, not `{}`",
                        other.family()
                    )));
                }
                Err(core_llm::model_config::ModelConfigError::Unsupported(why)) => {
                    return Err(CoreError::Unsupported(why));
                }
                Err(core_llm::model_config::ModelConfigError::Config(_)) => {}
            }
            if let Some(reason) = packed_affine_refusal(source, &cfg) {
                return Err(CoreError::Unsupported(format!(
                    "LoRA adapter requires a dense unquantized base: {reason}"
                )));
            }
            if core_llm::modelopt::modelopt_nvfp4(&cfg)
                .map_err(CoreError::Unsupported)?
                .is_some()
            {
                return Err(CoreError::Unsupported(
                    "LoRA adapter requires a dense unquantized base; ModelOpt NVFP4 checkpoints are unsupported".into(),
                ));
            }
        }
        if let Ok(headers) = snapshot_tensor_headers(source) {
            if headers.iter().any(|(k, t)| {
                k.ends_with(".comfy_quant")
                    || k.ends_with(".scales")
                    || k.ends_with(".biases")
                    || k.ends_with(".weight_scale")
                    || t.dtype == "U32"
                    || (t.dtype == "U8" && k.ends_with(".weight") && t.shape.len() == 3)
                    || (t.dtype.starts_with("F8_") && !core_llm::modelopt::is_companion(k))
            }) {
                return Err(CoreError::Unsupported(
                    "LoRA adapter requires a dense unquantized base checkpoint".into(),
                ));
            }
        }
    }
    core_llm::adapter::validate_qwen_adapter_load(spec)
        .map(|a| a.map(Box::new).map(ValidatedAdapter::Qwen))
}

/// Host staging/resident bytes and device `(source_bytes, resident_copy_bytes)` needed by a
/// validated PEFT LoRA adapter during load.
pub(super) fn adapter_load_memory_bytes(
    validated: &ValidatedAdapter,
    cuda: bool,
) -> CoreResult<(u64, u64, u64)> {
    let validated = match validated {
        ValidatedAdapter::Glimmer(a) if cuda => return CausalLm::glimmer_lora_load_bytes(a),
        ValidatedAdapter::Glimmer(_) => {
            return Err(CoreError::Unsupported(
                "Glimmer adapters require CUDA".into(),
            ))
        }
        ValidatedAdapter::Qwen(a) => a,
    };
    let overflow = || CoreError::Load("adapter memory estimate overflow".into());
    let adapter_source = validated.identity.adapter_weight_bytes;
    let adapter_file_len = std::fs::metadata(&validated.weights_path)
        .map_err(|e| {
            CoreError::Load(format!(
                "adapter admission: unreadable {}: {e}",
                validated.weights_path.display()
            ))
        })?
        .len();
    let adapter_resident = validated
        .projections
        .iter()
        .try_fold(0u64, |acc, p| {
            let dtype_bytes = if cuda {
                p.dtype.byte_size()
            } else {
                p.dtype.byte_size().max(4)
            };
            let elems = (p.rank as u64)
                .checked_mul((p.in_features as u64).checked_add(p.out_features as u64)?)?;
            let routed = p.projection.is_expert_parameter();
            let experts = if routed {
                validated.geometry.num_experts as u64
            } else {
                1
            };
            let factors = elems.checked_mul(experts)?.checked_mul(dtype_bytes)?;
            // IndexedExperts retains one device address per expert per factor.
            let tables = if cuda && routed {
                experts.checked_mul(16)?
            } else {
                0
            };
            acc.checked_add(factors)?.checked_add(tables)
        })
        .ok_or_else(overflow)?;
    let host_bytes = if cuda {
        adapter_file_len.max(adapter_source)
    } else {
        adapter_source
            .checked_add(adapter_source / 4)
            .and_then(|n| n.checked_add(adapter_resident))
            .ok_or_else(overflow)?
            .max(adapter_file_len)
    };
    Ok((host_bytes, adapter_source, adapter_resident))
}
