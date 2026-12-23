//! Persisted MLX snapshot writer, shared by the GGUF and HF-safetensors ingest paths (epic 7153,
//! story 7660).
//!
//! A *snapshot* is the `{config.json, model.safetensors, tokenizer.json, tokenizer_config.json}`
//! directory the engine loads ([`crate::models::CausalLm::from_weights`]). Two producers feed it:
//! the GGUF converter ([`mod@crate::gguf::convert`], story 7165) and — added here — a Hugging Face
//! safetensors directory. Both funnel their dense tensor set through one sink, [`write_snapshot`],
//! so the requant + write logic lives in a single place.
//!
//! [`write_snapshot`] optionally re-quantizes the attention/MLP **projection** weights to MLX
//! group-wise Q4/Q8 ([`QuantizedLinear::quantize`]) and stores them as packed
//! `weight`/`scales`/`biases`, keeping embeddings, the LM head, and norms dense — the engine's
//! quant invariant. It writes a `config.json` carrying a matching `quantization` block (so the
//! loader reads the projections through its existing pre-quantized branch, llama.rs:69, with no
//! loader change) and drops the tokenizer files through verbatim.
//!
//! [`write_hf_snapshot`] is the HF leaf: load a dense HF model directory via [`Weights`] and persist
//! it as such a snapshot. With `quantize: None` the weights are written through unchanged, so the
//! snapshot reloads bit-identically to loading the source directly. Quantization selects projection
//! weights by name and mirrors the llama-family loader's coverage exactly ([`crate::models::CausalLm::from_weights_with`]):
//! split GQA `q/k/v/o_proj`, the packed Phi-3 / GLM-4 `qkv_proj` / `gate_up_proj` (split into the
//! standard projections **before** quantizing, exactly as the loader splits before load-time quant,
//! so the snapshot reads back through the loader's split-key pre-quantized branch), dense and
//! per-expert / shared-expert MoE MLPs, and the DeepSeek-V2 MLA low-rank projections. VLM vision
//! towers stay dense (their loaders are dense-only, matching load-time behavior). Anything else that
//! looks like an attention/FFN projection but is not recognized is a **loud [`Error::Unsupported`]**,
//! never a silent dense fallback. Qwen3.5/3.6's hybrid `linear_attn.*` projections and stacked MoE
//! experts are covered explicitly so prepared and load-time quantization have the same surface.
//!
//! A **fully quantized** Qwen3.5 tier ([`write_snapshot_tier`] / [`write_hf_snapshot_tier`],
//! SW-7201) additionally stores the LM head, the embedding and every `in_proj_a` / `in_proj_b` at
//! 8 bits ([`REMAINING_MATRIX_SPEC`]); under a 4-bit body the `quantization` block carries one
//! mlx-lm-keyed per-module entry for each, which the Qwen3.5 loader reads per tensor.

use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use mlx_rs::ops::{concatenate_axis, split_sections, stack_axis};
use mlx_rs::{Array, Dtype};
use serde_json::{json, Value};

use crate::config::{Architecture, ModelConfig};
use crate::error::{Error, Result};
use crate::models::qwen35::Qwen35Config;
use crate::primitives::quant::QuantizedLinear;
use crate::primitives::QuantSpec;
use crate::primitives::Weights;

/// The engine's bf16 compute/storage dtype. Projection weights are cast to it before requant so a
/// quantized snapshot matches the loader's compute path (and the GGUF converter's behavior).
const STORE_DTYPE: Dtype = Dtype::Bfloat16;

struct StagedTensor {
    dtype: &'static str,
    shape: Vec<usize>,
    path: PathBuf,
    len: usize,
}

static STAGE_NONCE: AtomicU64 = AtomicU64::new(0);

fn create_stage_dir(out_dir: &Path) -> Result<PathBuf> {
    if out_dir.exists() && (!out_dir.is_dir() || std::fs::read_dir(out_dir)?.next().is_some()) {
        return Err(Error::Msg(format!(
            "snapshot output already exists and is not empty: {}",
            out_dir.display()
        )));
    }
    let name = out_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("snapshot");
    let parent = out_dir.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    for _ in 0..128 {
        let nonce = STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
        let stage = parent.join(format!(".{name}.tmp-{}-{nonce}", std::process::id()));
        match std::fs::create_dir(&stage) {
            Ok(()) => return Ok(stage),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err(Error::Msg(format!(
        "could not allocate unique staging directory beside {}",
        out_dir.display()
    )))
}

/// Write a snapshot while retaining at most one source tensor and its transformed outputs.
/// Tensor payloads are spooled to disk, then assembled in canonical `(dtype, name)` order.
pub(crate) fn write_streaming_snapshot(
    out_dir: &Path,
    keys: &[String],
    config: Value,
    tokenizer: &SnapshotTokenizer,
    quantize: Option<QuantSpec>,
    load: impl FnMut(&str) -> Result<Array>,
) -> Result<SnapshotReport> {
    write_streaming_snapshot_with_sidecars(out_dir, keys, config, tokenizer, quantize, load, None)
}

fn write_streaming_snapshot_with_sidecars(
    out_dir: &Path,
    keys: &[String],
    mut config: Value,
    tokenizer: &SnapshotTokenizer,
    quantize: Option<QuantSpec>,
    mut load: impl FnMut(&str) -> Result<Array>,
    sidecars: Option<&Path>,
) -> Result<SnapshotReport> {
    if let Some(spec) = quantize {
        config
            .as_object_mut()
            .ok_or_else(|| Error::Config("snapshot config.json is not a JSON object".into()))?
            .insert(
                "quantization".into(),
                json!({"group_size": spec.group_size, "bits": spec.bits}),
            );
    }
    let stage = create_stage_dir(out_dir)?;
    let result = (|| {
        let mut staged = BTreeMap::new();
        let mut quantized_projections = 0;
        for (index, key) in keys.iter().enumerate() {
            let arr = load(key)?;
            let arr = if config.get("sensenova_mlx").is_some() {
                arr
            } else {
                arr.as_dtype(STORE_DTYPE)?
            };
            let outputs = if let Some(spec) = quantize.filter(|_| is_projection(key)) {
                let base = key.strip_suffix(".weight").unwrap();
                let q = QuantizedLinear::quantize(&arr, spec.group_size, spec.bits, None)?;
                quantized_projections += 1;
                vec![
                    (format!("{base}.weight"), q.weight),
                    (format!("{base}.scales"), q.scales),
                    (format!("{base}.biases"), q.biases),
                ]
            } else {
                vec![(key.clone(), arr)]
            };
            for (part, (name, value)) in outputs.into_iter().enumerate() {
                let (dtype, bytes) = array_payload(&value)?;
                let path = stage.join(format!("tensor-{index}-{part}"));
                std::fs::write(&path, &bytes)?;
                staged.insert(
                    name,
                    StagedTensor {
                        dtype,
                        shape: value.shape().iter().map(|&d| d as usize).collect(),
                        path,
                        len: bytes.len(),
                    },
                );
            }
        }
        if quantize.is_some() && quantized_projections == 0 {
            return Err(Error::Unsupported(
                "cannot quantize snapshot: no attention/MLP projection weights matched".into(),
            ));
        }
        let mut order: Vec<_> = staged.iter().collect();
        order.sort_by(|(an, a), (bn, b)| b.dtype.cmp(a.dtype).then(an.cmp(bn)));
        let mut offset = 0usize;
        let mut header = serde_json::Map::new();
        for (name, tensor) in &order {
            header.insert((*name).clone(), json!({"dtype": tensor.dtype, "shape": tensor.shape, "data_offsets": [offset, offset + tensor.len]}));
            offset += tensor.len;
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header))
            .map_err(|e| Error::Msg(format!("serialize safetensors header: {e}")))?;
        header_bytes.resize(header_bytes.len().div_ceil(8) * 8, b' ');
        let model = stage.join("model.safetensors");
        let mut writer = BufWriter::new(std::fs::File::create(&model)?);
        writer.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        writer.write_all(&header_bytes)?;
        for (_, tensor) in order {
            std::io::copy(&mut std::fs::File::open(&tensor.path)?, &mut writer)?;
        }
        writer.flush()?;
        write_json_string(&stage.join("config.json"), &config)?;
        if let Some(t) = &tokenizer.tokenizer_json {
            std::fs::write(stage.join("tokenizer.json"), t)?;
        }
        if let Some(t) = &tokenizer.tokenizer_config_json {
            std::fs::write(stage.join("tokenizer_config.json"), t)?;
        }
        for tensor in staged.values() {
            std::fs::remove_file(&tensor.path)?;
        }
        if let Some(source) = sidecars {
            copy_snapshot_sidecars(source, &stage)?;
        }
        std::fs::rename(&stage, out_dir)?;
        Ok(SnapshotReport {
            num_tensors: staged.len(),
            quantized: quantize,
            quantized_projections,
            quantized_remaining: 0,
            out_dir: out_dir.to_path_buf(),
        })
    })();
    let _ = std::fs::remove_dir_all(&stage);
    result
}

fn array_payload(array: &Array) -> Result<(&'static str, Vec<u8>)> {
    use half::bf16;
    match array.dtype() {
        Dtype::Bfloat16 => Ok((
            "BF16",
            array
                .as_slice::<bf16>()
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect(),
        )),
        Dtype::Float32 => Ok((
            "F32",
            array
                .as_slice::<f32>()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        )),
        Dtype::Uint32 => Ok((
            "U32",
            array
                .as_slice::<u32>()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        )),
        other => Err(Error::Unsupported(format!(
            "streaming safetensors dtype {other:?}"
        ))),
    }
}

/// The attention/MLP projection weight suffixes quantization targets, mirroring the set the
/// llama-family loader quantizes on load ([`crate::models::CausalLm::from_weights_with`]): split
/// GQA attention, the DeepSeek-V2 MLA low-rank query/KV projections, and the gated-MLP triplet.
/// The MLP suffixes are bare (no `mlp.` prefix) so per-expert (`mlp.experts.{e}.gate_proj.weight`)
/// and shared-expert (`mlp.shared_expert(s).gate_proj.weight`) keys match alongside the dense
/// `mlp.gate_proj.weight` — exactly the keys the loader routes through its quantizing projection
/// loader. Embeddings (`model.embed_tokens.weight`), the LM head (`lm_head.weight`), norms, the MoE
/// router (`mlp.gate.weight`), and the shared-expert gate never match and so stay dense — the
/// engine's quant invariant. Packed Phi-3 / GLM-4 tensors are handled separately (split first, see
/// [`write_snapshot`]), and keys under a VLM vision tower are excluded entirely
/// (vision loaders are dense-only). The Qwen3.5/3.8 native MTP head's `mtp.fc` fusion projection
/// is one too: the Qwen3.5 loader reads it through the same quantizing projection loader as the
/// body, so a stored-quantized snapshot must carry its `weight`/`scales`/`biases` triple.
pub const PROJECTION_SUFFIXES: [&str; 17] = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    // DeepSeek-V2 Multi-head Latent Attention low-rank projections.
    "self_attn.q_a_proj.weight",
    "self_attn.q_b_proj.weight",
    "self_attn.kv_a_proj_with_mqa.weight",
    "self_attn.kv_b_proj.weight",
    // Qwen3.5/3.6 Gated DeltaNet. in_proj_a/b intentionally stay dense.
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.out_proj.weight",
    // Gated MLP — bare so dense, per-expert, and shared-expert keys all match.
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
    // Qwen3.5/3.8 native MTP head: concat(embedding, hidden) → hidden fusion.
    "mtp.fc.weight",
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
];

/// Packed Phi-3 q‖k‖v attention projection, split into `q/k/v_proj` before quantizing.
const PACKED_QKV_SUFFIX: &str = "self_attn.qkv_proj.weight";
/// Packed Phi-3 / GLM-4 gate‖up MLP projection, split into `gate/up_proj` before quantizing.
const PACKED_GATE_UP_SUFFIX: &str = "mlp.gate_up_proj.weight";
const QWEN35_EXPERT_GATE_UP_SUFFIX: &str = "mlp.experts.gate_up_proj";
const QWEN35_EXPERT_DOWN_SUFFIX: &str = "mlp.experts.down_proj";

/// Weight-key roots of VLM vision towers / projectors (JoyCaption's SigLIP + LLaVA projector,
/// Qwen3-VL's ViT, Gemma 4's `vision_tower` + `embed_vision`). Vision weights are never quantized —
/// every tier keeps them BF16.
const VISION_ROOTS: [&str; 6] = [
    "vision_tower.",
    "model.vision_tower.",
    "model.embed_vision.",
    "model.visual.",
    "visual.",
    "multi_modal_projector.",
];

/// Whether a weight key lives under a VLM vision tower / projector (kept dense BF16).
fn under_vision_root(key: &str) -> bool {
    VISION_ROOTS.iter().any(|r| key.starts_with(r))
}

/// Whether `key` is a Gemma 4 3-D stacked MoE expert bank (`layers.{i}.experts.gate_up_proj` or
/// `layers.{i}.experts.down_proj`, without `.mlp.`).
fn is_gemma4_stacked_expert(key: &str) -> bool {
    !under_vision_root(key)
        && !is_qwen35_stacked_expert(key)
        && (key.ends_with(".experts.gate_up_proj") || key.ends_with(".experts.down_proj"))
}

/// Validate that a tensor's shape matches expected rank and `group_size` divisibility before any
/// quantization kernel or staging write runs.
fn validate_quantizable_shape(
    key: &str,
    shape: &[i32],
    spec: QuantSpec,
    expected_rank: Option<usize>,
) -> Result<()> {
    if let Some(rank) = expected_rank {
        if shape.len() != rank {
            return Err(Error::Unsupported(format!(
                "cannot quantize projection `{key}` with shape {shape:?} (rank {}): expected a \
                 rank-{rank} weight tensor",
                shape.len()
            )));
        }
    }
    let in_dim = *shape.last().unwrap_or(&0);
    if spec.group_size <= 0 || in_dim <= 0 || in_dim % spec.group_size != 0 {
        return Err(Error::Unsupported(format!(
            "cannot quantize `{key}` with shape {shape:?} at group_size {}: input dimension \
             {in_dim} must be a positive multiple of group_size",
            spec.group_size
        )));
    }
    Ok(())
}

fn validate_gemma4_stacked_shape(
    key: &str,
    shape: &[i32],
    moe: Option<(i32, i32, i32)>,
    spec: QuantSpec,
) -> Result<()> {
    let (num_experts, inter, hidden) = moe.ok_or_else(|| {
        Error::Unsupported(format!(
            "cannot quantize stacked Gemma 4 expert tensor `{key}` without MoE config"
        ))
    })?;
    let expected = if key.ends_with(".experts.gate_up_proj") {
        [num_experts, 2 * inter, hidden]
    } else {
        [num_experts, hidden, inter]
    };
    if shape != expected {
        return Err(Error::Config(format!(
            "stacked `{key}` has shape {shape:?}; expected {expected:?} from config"
        )));
    }
    validate_quantizable_shape(key, shape, spec, Some(3))
}

/// Whether a weight key is a quantization-eligible attention/MLP projection (packed Phi-3 / GLM-4
/// tensors are handled separately by [`write_snapshot`] — they are split first).
pub fn is_projection(key: &str) -> bool {
    !under_vision_root(key)
        && !is_packed_projection(key)
        && PROJECTION_SUFFIXES.iter().any(|s| key.ends_with(s))
}

/// Whether a weight key is a packed projection that must be split before quantizing.
fn is_packed_projection(key: &str) -> bool {
    !under_vision_root(key)
        && (key.ends_with(PACKED_QKV_SUFFIX) || key.ends_with(PACKED_GATE_UP_SUFFIX))
}

fn is_qwen35_stacked_expert(key: &str) -> bool {
    key.ends_with(QWEN35_EXPERT_GATE_UP_SUFFIX) || key.ends_with(QWEN35_EXPERT_DOWN_SUFFIX)
}

/// Whether a key that stayed dense under a quantize request looks like an attention/FFN projection
/// the writer does not know how to cover. Used as the loud-refusal net: matching keys abort the
/// write instead of silently producing a mixed-tier snapshot. Tensors the loader deliberately keeps
/// dense — q/k norms, the `q_a`/`kv_a` layernorms, the MoE router `mlp.gate.weight`, the
/// shared-expert gate, biases, and everything under a vision tower — are exempt.
fn is_unrecognized_projection(key: &str, arr: &Array) -> bool {
    if under_vision_root(key) {
        return false;
    }
    if ![
        ".self_attn.",
        ".mlp.",
        ".linear_attn.",
        ".experts.",
        ".router.",
    ]
    .iter()
    .any(|b| key.contains(b))
    {
        return false;
    }
    if key.ends_with("norm.weight")
        || key.ends_with(".mlp.gate.weight")
        || key.ends_with(".router.proj.weight")
        || key.ends_with("shared_expert_gate.weight")
        || key.ends_with("linear_attn.in_proj_a.weight")
        || key.ends_with("linear_attn.in_proj_b.weight")
        || key.ends_with("linear_attn.conv1d.weight")
        || key.ends_with("self_attn.indexer.index_qk_proj.weight")
    {
        return false;
    }
    // A matrix-or-stacked-matrices `.weight` operand, or a projection tensor without the `.weight`
    // suffix (e.g. Qwen3.5-MoE's stacked `mlp.experts.gate_up_proj`). Refuse ndim > 2 too: a future
    // stacked-expert layout must get an explicit quantization path rather than reaching the 2-D
    // `QuantizedLinear` implementation and failing with an opaque shape error.
    (key.ends_with(".weight") && arr.shape().len() >= 2) || key.ends_with("_proj")
}

/// Tokenizer files to drop into a snapshot, written verbatim. The GGUF path supplies its
/// reconstructed `tokenizer.json` / `tokenizer_config.json` (serialized); the HF path supplies the
/// source files read through byte-for-byte. Either may be `None` (no file written).
#[derive(Clone, Debug, Default)]
pub struct SnapshotTokenizer {
    /// `tokenizer.json` contents.
    pub tokenizer_json: Option<String>,
    /// `tokenizer_config.json` contents.
    pub tokenizer_config_json: Option<String>,
}

/// What writing a snapshot produced.
#[derive(Clone, Debug)]
pub struct SnapshotReport {
    /// Number of weight tensors written (a quantized projection contributes three:
    /// `weight`/`scales`/`biases`).
    pub num_tensors: usize,
    /// The requant scheme applied to the projections, if any (`None` ⇒ dense). Only reported when
    /// every recognized projection was actually quantized — a request the writer cannot cover fully
    /// fails loudly instead of returning a report with silent dense fallbacks.
    pub quantized: Option<QuantSpec>,
    /// Number of projection matrices quantized (`0` for a dense write). A packed tensor split into
    /// its standard projections counts each split part.
    pub quantized_projections: usize,
    /// Number of the matrices plain tiers keep dense — `lm_head`, `embed_tokens`, every Gated
    /// DeltaNet `in_proj_a` / `in_proj_b` — that a fully quantized tier stored at 8 bits
    /// ([`write_hf_snapshot_tier`]); `0` otherwise.
    pub quantized_remaining: usize,
    /// Directory the snapshot was written to.
    pub out_dir: PathBuf,
}

/// Write a loadable MLX snapshot to `out_dir` from a dense, HF-keyed tensor set.
///
/// When `quantize` is `Some`, each attention/MLP projection weight ([`is_projection`]) is cast to
/// bf16 and re-quantized to MLX group-wise Q4/Q8, stored as packed `weight`/`scales`/`biases`;
/// packed Phi-3 / GLM-4 `qkv_proj` / `gate_up_proj` tensors are cast to bf16 and **split into the
/// standard projections first** (the same split the loader performs before load-time quant), then
/// quantized and stored under the split keys so the loader reads them through its pre-quantized
/// branch. Every other tensor (embeddings, LM head, norms, biases, VLM vision towers, anything
/// else) is written through unchanged, and a matching `quantization` block is added to `config`.
/// When `quantize` is `None` every tensor is written through unchanged — a dense snapshot.
///
/// # Errors
///
/// A quantize request fails with [`Error::Unsupported`] — writing nothing rather than a snapshot
/// with silent dense fallbacks — when:
/// - the tensor set contains attention/FFN projection-like keys the writer does not recognize, or
/// - no projection matched at all (the "quantized" snapshot would be entirely dense).
pub fn write_snapshot(
    out_dir: &Path,
    tensors: impl IntoIterator<Item = (String, Array)>,
    config: Value,
    tokenizer: &SnapshotTokenizer,
    quantize: Option<QuantSpec>,
) -> Result<SnapshotReport> {
    write_snapshot_tier(out_dir, tensors, config, tokenizer, quantize, false)
}

/// The fixed format a fully quantized tier stores the matrices plain tiers keep dense in
/// (SW-7201): 8-bit affine, group size 64 — the q8 body's own format. `lm_head` and
/// `embed_tokens` are the most error-sensitive matrices and 4 bits would save only ~1.3 GB on
/// Qwen3.8-27B; `in_proj_a` / `in_proj_b` feed the recurrent decay and delta strength, whose
/// error compounds through the Gated DeltaNet state, and are ~0.5 MB each, so 4 bits would save
/// ~12 MB in all.
pub const REMAINING_MATRIX_SPEC: QuantSpec = QuantSpec {
    group_size: 64,
    bits: 8,
    grid: crate::primitives::projection::QuantGrid::Computed,
};

/// Whether `key` is a language-model matrix plain tiers keep dense that a fully quantized tier
/// stores at [`REMAINING_MATRIX_SPEC`]: the untied `lm_head`, the decoder's `embed_tokens` (not an
/// MTP head's own), and every Gated DeltaNet `in_proj_a` / `in_proj_b` (decoder and MTP layers).
/// Vision towers stay dense.
pub fn is_remaining_matrix(key: &str) -> bool {
    !under_vision_root(key)
        && (key == "lm_head.weight"
            || (key.ends_with("embed_tokens.weight") && !key.starts_with("mtp."))
            || key.ends_with("linear_attn.in_proj_a.weight")
            || key.ends_with("linear_attn.in_proj_b.weight"))
}

/// [`write_snapshot`], and with `quantize_remaining` a **fully quantized** tier (SW-7201): every
/// [`is_remaining_matrix`] tensor is stored too, at [`REMAINING_MATRIX_SPEC`], so no
/// language-model matrix stays bf16. Where that format differs from `quantize` (a 4-bit body),
/// the `quantization` block names each such tensor's own `{group_size, bits}` under its mlx-lm
/// module path ([`crate::models::qwen35::mlx_lm_module_path`]) — the per-module entries mlx-lm
/// and the Qwen3.5 loader both read. Only a Qwen3.5 snapshot carries such a tier (other loaders
/// read one quantization format per snapshot); anything else is refused.
pub fn write_snapshot_tier(
    out_dir: &Path,
    tensors: impl IntoIterator<Item = (String, Array)>,
    mut config: Value,
    tokenizer: &SnapshotTokenizer,
    quantize: Option<QuantSpec>,
    quantize_remaining: bool,
) -> Result<SnapshotReport> {
    crate::config::reject_generic_glimmer(&config)?;
    let tensors: Vec<(String, Array)> = tensors.into_iter().collect();
    if quantize_remaining {
        if quantize.is_none() {
            return Err(Error::Unsupported(
                "a fully quantized tier needs a body format (q4 or q8)".into(),
            ));
        }
        if !matches!(
            Architecture::from_config(&config).ok(),
            Some(Architecture::Qwen35 | Architecture::Gemma4)
        ) {
            return Err(Error::Unsupported(
                "a fully quantized tier (quantized lm_head / embed_tokens) is a qwen3_5 snapshot \
                 format; this architecture's loader reads one quantization format per snapshot"
                    .into(),
            ));
        }
    }

    let mut split_dims: Option<(i32, i32, i32)> = None; // (q_dim, kv_dim, intermediate)
    let mut qwen35_moe: Option<(i32, i32, i32)> = None; // (experts, expert_inter, hidden)
    let mut gemma4_moe: Option<(i32, i32, i32)> = None; // (experts, expert_inter, hidden)
    let mut gemma4_tier = false;
    if let Some(spec) = quantize {
        let arch = Architecture::from_config(&config)
            .map_err(|e| Error::Unsupported(format!("cannot quantize snapshot: {e}")))?;
        gemma4_tier = arch == Architecture::Gemma4;
        if arch == Architecture::Qwen35 {
            let cfg = Qwen35Config::from_json(&config)?;
            qwen35_moe = cfg
                .moe
                .map(|moe| (moe.num_experts, moe.moe_intermediate_size, cfg.hidden_size));
        } else if gemma4_tier {
            let cfg = ModelConfig::from_json(&config)?;
            gemma4_moe = cfg.gemma4_moe().map(|moe| {
                (
                    i32::try_from(moe.num_experts).unwrap_or(i32::MAX),
                    moe.moe_intermediate_size,
                    cfg.hidden_size,
                )
            });
        }
        // Both packed and ordinary recognized projections feed rank-2 quantization operations.
        // Validate the common invariant before dispatch so neither branch can reach MLX with an
        // opaque shape failure (and before any output directory is created).
        for (key, arr) in &tensors {
            if is_packed_projection(key) || is_projection(key) {
                validate_quantizable_shape(key, arr.shape(), spec, Some(2))?;
            } else if gemma4_tier && is_gemma4_stacked_expert(key) {
                validate_gemma4_stacked_shape(key, arr.shape(), gemma4_moe, spec)?;
            } else if (quantize_remaining && is_remaining_matrix(key))
                || (gemma4_tier && is_vocabulary_matrix(key))
            {
                validate_quantizable_shape(key, arr.shape(), REMAINING_MATRIX_SPEC, Some(2))?;
            }
        }
        // Splitting packed Phi-3 / GLM-4 tensors needs the config's head/intermediate dims, derived
        // through the same `ModelConfig` parse the loader uses so the split points are identical.
        if tensors.iter().any(|(k, _)| is_packed_projection(k)) {
            let cfg = ModelConfig::from_json(&config)?;
            split_dims = Some((
                cfg.num_heads * cfg.head_dim,
                cfg.num_kv_heads * cfg.head_dim,
                cfg.intermediate_size,
            ));
        }
    }

    // Build the safetensors set: projections optionally requantized (cast to bf16 first, packed
    // tensors split first), the rest written through unchanged. Projection-like keys a quantize
    // request leaves dense are collected and refused after the pass.
    let mut out: Vec<(String, Array)> = Vec::new();
    let mut quantized_projections = 0usize;
    let mut remaining: Vec<String> = Vec::new();
    let mut uncovered: Vec<String> = Vec::new();
    for (key, arr) in tensors {
        match quantize {
            Some(spec) if is_qwen35_stacked_expert(&key) => {
                let (num_experts, inter, hidden) = qwen35_moe.ok_or_else(|| {
                    Error::Unsupported(format!(
                        "cannot quantize stacked Qwen3.5 expert tensor `{key}` without MoE config"
                    ))
                })?;
                let expected = if key.ends_with(QWEN35_EXPERT_GATE_UP_SUFFIX) {
                    vec![num_experts, 2 * inter, hidden]
                } else {
                    vec![num_experts, hidden, inter]
                };
                if arr.shape() != expected {
                    return Err(Error::Config(format!(
                        "stacked `{key}` has shape {:?}; expected {:?} from config",
                        arr.shape(),
                        expected
                    )));
                }
                let w = read_then_cast(&arr)?;
                drop(arr);
                let stem = key
                    .strip_suffix(if key.ends_with(QWEN35_EXPERT_GATE_UP_SUFFIX) {
                        QWEN35_EXPERT_GATE_UP_SUFFIX
                    } else {
                        QWEN35_EXPERT_DOWN_SUFFIX
                    })
                    .unwrap();
                for expert in 0..num_experts {
                    let selected = w
                        .take_axis(Array::from_slice(&[expert], &[1]), 0)?
                        .reshape(&expected[1..])?;
                    if key.ends_with(QWEN35_EXPERT_GATE_UP_SUFFIX) {
                        let parts = split_sections(&selected, &[inter], 0)?;
                        push_quantized(
                            &mut out,
                            &format!("{stem}mlp.experts.{expert}.gate_proj"),
                            &parts[0],
                            spec,
                        )?;
                        push_quantized(
                            &mut out,
                            &format!("{stem}mlp.experts.{expert}.up_proj"),
                            &parts[1],
                            spec,
                        )?;
                        quantized_projections += 2;
                    } else {
                        push_quantized(
                            &mut out,
                            &format!("{stem}mlp.experts.{expert}.down_proj"),
                            &selected,
                            spec,
                        )?;
                        quantized_projections += 1;
                    }
                }
            }
            Some(spec) if is_packed_projection(&key) => {
                let (q_dim, kv_dim, inter) = split_dims.expect("packed key implies parsed dims");
                let w = read_then_cast(&arr)?;
                drop(arr);
                let rows = w.shape()[0];
                let (stem, names, points): (&str, &[&str], Vec<i32>) =
                    if key.ends_with(PACKED_QKV_SUFFIX) {
                        if rows != q_dim + 2 * kv_dim {
                            return Err(Error::Config(format!(
                                "packed `{key}` has {rows} rows; expected q+2·kv = {} from config",
                                q_dim + 2 * kv_dim
                            )));
                        }
                        (
                            key.strip_suffix("qkv_proj.weight").unwrap(),
                            &["q_proj", "k_proj", "v_proj"],
                            vec![q_dim, q_dim + kv_dim],
                        )
                    } else {
                        if rows != 2 * inter {
                            return Err(Error::Config(format!(
                                "packed `{key}` has {rows} rows; expected 2·intermediate = {} \
                                 from config",
                                2 * inter
                            )));
                        }
                        (
                            key.strip_suffix("gate_up_proj.weight").unwrap(),
                            &["gate_proj", "up_proj"],
                            vec![inter],
                        )
                    };
                let parts = split_sections(&w, &points, 0)?;
                for (name, part) in names.iter().zip(parts.iter()) {
                    push_quantized(&mut out, &format!("{stem}{name}"), part, spec)?;
                    quantized_projections += 1;
                }
            }
            Some(spec) if gemma4_tier && is_gemma4_stacked_expert(&key) => {
                let w = read_then_cast(&arr)?;
                drop(arr);
                push_quantized(&mut out, &key, &w, spec)?;
                quantized_projections += 1;
            }
            Some(spec) if is_projection(&key) => {
                let w = read_then_cast(&arr)?;
                drop(arr);
                let base = key.strip_suffix(".weight").unwrap_or(&key);
                push_quantized(&mut out, base, &w, spec)?;
                quantized_projections += 1;
            }
            Some(_)
                if (quantize_remaining && is_remaining_matrix(&key))
                    || (gemma4_tier && is_vocabulary_matrix(&key)) =>
            {
                let w = read_then_cast(&arr)?;
                drop(arr);
                let base = key.strip_suffix(".weight").unwrap_or(&key);
                push_quantized(&mut out, base, &w, REMAINING_MATRIX_SPEC)?;
                remaining.push(base.to_string());
            }
            Some(_) if gemma4_tier && under_vision_root(&key) => {
                out.push((key, vision_bf16(arr)?));
            }
            Some(_) if is_unrecognized_projection(&key, &arr) => {
                uncovered.push(key.clone());
                out.push((key, arr));
            }
            _ => out.push((key, arr)),
        }
    }
    if quantize.is_some() {
        if !uncovered.is_empty() {
            uncovered.sort();
            return Err(Error::Unsupported(format!(
                "cannot quantize snapshot: {} projection-like tensor(s) are not covered by the \
                 quantizer and would be silently written dense: {}",
                uncovered.len(),
                uncovered.join(", ")
            )));
        }
        if quantized_projections == 0 {
            return Err(Error::Unsupported(
                "cannot quantize snapshot: no attention/MLP projection weights matched — the \
                 \"quantized\" snapshot would be entirely dense"
                    .to_string(),
            ));
        }
    }
    let num_tensors = out.len();

    std::fs::create_dir_all(out_dir)?;

    if let Some(spec) = quantize {
        stamp_quantization(&mut config, spec, &remaining)?;
    }
    write_json_string(&out_dir.join("config.json"), &config)?;

    // Every quantized output is already resident (per tensor, above); what can still be lazy is the
    // pass-through set. Read it here in bounded batches so `save_safetensors` evaluates nothing —
    // see [`materialize_outputs`].
    materialize_outputs(&out)?;
    Array::save_safetensors(
        out.iter().map(|(k, v)| (k.as_str(), v)),
        None,
        out_dir.join("model.safetensors"),
    )
    .map_err(|e| Error::Msg(format!("write model.safetensors: {e}")))?;

    if let Some(t) = &tokenizer.tokenizer_json {
        std::fs::write(out_dir.join("tokenizer.json"), t)?;
    }
    if let Some(t) = &tokenizer.tokenizer_config_json {
        std::fs::write(out_dir.join("tokenizer_config.json"), t)?;
    }

    Ok(SnapshotReport {
        num_tensors,
        quantized: quantize,
        quantized_projections,
        quantized_remaining: remaining.len(),
        out_dir: out_dir.to_path_buf(),
    })
}

/// Mark a snapshot pre-quantized, so the loader reads the stored projections as they are instead of
/// quantizing again. `remaining` names the matrices stored at [`REMAINING_MATRIX_SPEC`]: where that
/// is not the body's format, each gets its own entry.
fn stamp_quantization(config: &mut Value, spec: QuantSpec, remaining: &[String]) -> Result<()> {
    let mut block = json!({ "group_size": spec.group_size, "bits": spec.bits });
    if (REMAINING_MATRIX_SPEC.bits, REMAINING_MATRIX_SPEC.group_size)
        != (spec.bits, spec.group_size)
    {
        let vlm = config.get("text_config").is_some();
        let entries = block.as_object_mut().expect("a JSON object literal");
        for base in remaining {
            entries.insert(
                crate::models::qwen35::mlx_lm_module_path(base, vlm),
                json!({
                    "group_size": REMAINING_MATRIX_SPEC.group_size,
                    "bits": REMAINING_MATRIX_SPEC.bits,
                }),
            );
        }
    }
    let Value::Object(map) = config else {
        return Err(Error::Config(
            "snapshot config.json is not a JSON object".into(),
        ));
    };
    map.insert("quantization".into(), block.clone());
    if let Some(Value::Object(text)) = map.get_mut("text_config") {
        text.insert("quantization".into(), block);
    }
    Ok(())
}

/// Preserve floating vision weights in `BF16` (`STORE_DTYPE`) in every tier.
fn vision_bf16(arr: Array) -> Result<Array> {
    if matches!(arr.dtype(), Dtype::Float32 | Dtype::Float16) {
        read_then_cast(&arr)
    } else {
        Ok(arr)
    }
}

/// Quantize a dense (bf16) projection weight and push its packed `weight`/`scales`/`biases` under
/// `base` (the key with the `.weight` suffix stripped).
fn push_quantized(
    out: &mut Vec<(String, Array)>,
    base: &str,
    w: &Array,
    spec: QuantSpec,
) -> Result<()> {
    let q = QuantizedLinear::quantize(w, spec.group_size, spec.bits, None)?;
    // Evaluate the packed triple now, while `w` is the only dense transient: the GPU quantize runs
    // over an already-resident input ([`read_then_cast`]) and the snapshot's dense peak stays one
    // tensor instead of the whole model accumulating as a lazy graph for the save to evaluate.
    {
        use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
        mlx_layers::exec_policy::MlxExecPolicy::new()
            .materialize_all([&q.weight, &q.scales, &q.biases])?;
    }
    out.push((format!("{base}.weight"), q.weight));
    out.push((format!("{base}.scales"), q.scales));
    out.push((format!("{base}.biases"), q.biases));
    Ok(())
}

/// Read a projection's source bytes on the CPU, then cast it to [`STORE_DTYPE`] and evaluate the
/// cast (sc-24245).
///
/// A [`Weights`] tensor is a lazy safetensors `Load`, which MLX runs on its CPU stream. A GPU op
/// (the bf16 cast, the quantize kernel) over a not-yet-read `Load` makes the Metal command buffer
/// wait on the disk read; with every projection of a multi-gigabyte model folded into the one eval
/// `save_safetensors` performs, those waits outlast the GPU watchdog on a slow or cold drive
/// (`kIOGPUCommandBufferCallbackErrorTimeout`, the JoyCaption Q4 prepare in the sc-24245 campaign).
/// Reading the pending loads first ([`mlx_rs::transforms::eval_pending_loads`]) leaves every GPU op
/// with a resident input. The same pattern as `mlx_gen::quant::quantize_map` and
/// `mlx_gen::weights::Weights::materialize_batch`, which this crate cannot depend on (mlx-gen
/// depends on mlx-llm).
fn read_then_cast(arr: &Array) -> Result<Array> {
    use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
    let policy = mlx_layers::exec_policy::MlxExecPolicy::new();
    policy.materialize_pending_loads([arr])?;
    let w = arr.as_dtype(STORE_DTYPE)?;
    policy.materialize(&w)?;
    Ok(w)
}

/// Upper bound on the bytes one [`materialize_outputs`] batch evaluates at once — the same bound as
/// [`Weights::VERIFY_BATCH_BYTES`].
const OUTPUT_BATCH_BYTES: usize = Weights::VERIFY_BATCH_BYTES;

/// Force every snapshot output resident before `save_safetensors`, in batches of at most
/// [`OUTPUT_BATCH_BYTES`], each batch's pending `Load`s read on the CPU stream before anything
/// derived from them is evaluated (sc-24245; mirrors `mlx_gen::weights::Weights::materialize_batch`).
/// The save therefore evaluates no graph at all, so no Metal command buffer can wait on the disk.
/// Peak memory is unchanged: `save_safetensors` holds every output resident while it writes anyway.
fn materialize_outputs(out: &[(String, Array)]) -> Result<()> {
    let mut start = 0;
    let mut bytes = 0usize;
    for end in 0..out.len() {
        bytes = bytes.saturating_add(out[end].1.nbytes());
        if bytes >= OUTPUT_BATCH_BYTES || end + 1 == out.len() {
            let batch = &out[start..=end];
            {
                use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                let policy = mlx_layers::exec_policy::MlxExecPolicy::new();
                policy.materialize_pending_loads(batch.iter().map(|(_, a)| a))?;
                policy.materialize_all(batch.iter().map(|(_, a)| a))?;
            }
            start = end + 1;
            bytes = 0;
        }
    }
    Ok(())
}

/// Persist a dense Hugging Face safetensors model directory as an MLX snapshot, optionally
/// quantizing the projections to Q4/Q8.
///
/// The dense tensor set is loaded via [`Weights`] (single file or sharded) and handed to
/// [`write_snapshot`]; `config.json` is read through (with a `quantization` block added when
/// quantizing — every other key preserved) and `tokenizer.json` / `tokenizer_config.json` are
/// copied verbatim when present, as are the other files the loader reads from a snapshot
/// ([`SNAPSHOT_SIDECARS`]: the generation EOS set, the sidecar chat template, the Gemma 4
/// processor config). With `quantize: None` the weights are written unchanged, so the snapshot
/// reloads bit-identically to loading the source directly.
pub fn write_hf_snapshot(
    source_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    quantize: Option<QuantSpec>,
) -> Result<SnapshotReport> {
    write_hf_snapshot_inner(
        source_dir.as_ref(),
        out_dir.as_ref(),
        quantize,
        false,
        false,
    )
}

/// [`write_hf_snapshot`] for a **fully quantized** Qwen3.5 tier (SW-7201, [`write_snapshot_tier`]):
/// the `quantize` body plus `lm_head`, `embed_tokens` and every `in_proj_a` / `in_proj_b` at
/// 8 bits. `quantize` Q8 is the int8 tier (every language-model matrix int8); Q4 is the 4-bit
/// tier (4-bit body, 8-bit head, embedding and decay / delta-strength inputs). Vision towers stay
/// dense and the native MTP head is quantized exactly as in the plain tier (dropped with
/// `drop_native_mtp`, as [`write_hf_snapshot_without_native_mtp`] does).
pub fn write_hf_snapshot_tier(
    source_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    quantize: QuantSpec,
    drop_native_mtp: bool,
) -> Result<SnapshotReport> {
    write_hf_snapshot_inner(
        source_dir.as_ref(),
        out_dir.as_ref(),
        Some(quantize),
        drop_native_mtp,
        true,
    )
}

/// [`write_hf_snapshot`] without the checkpoint's native MTP head: every `mtp.*` tensor is dropped
/// and `mtp_num_hidden_layers` (top level and `text_config`) is set to `0`, so the snapshot loads as
/// the plain decoder on every runtime — including one that refuses the head itself, as the
/// pre-epic-sc-24432 MLX loader refuses a Qwen3.5-MoE predictor. The decode-speedups benchmark
/// (sc-24446) measures such a model's `off` rows on both revisions from one such snapshot.
pub fn write_hf_snapshot_without_native_mtp(
    source_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    quantize: Option<QuantSpec>,
) -> Result<SnapshotReport> {
    write_hf_snapshot_inner(source_dir.as_ref(), out_dir.as_ref(), quantize, true, false)
}

fn write_hf_snapshot_inner(
    source: &Path,
    out_dir: &Path,
    quantize: Option<QuantSpec>,
    drop_native_mtp: bool,
    quantize_remaining: bool,
) -> Result<SnapshotReport> {
    // config.json is required — it carries the architecture + shapes the loader dispatches on. Read
    // it as a Value so the writer can add the quantization block; all other keys pass through.
    let config_path = source.join("config.json");
    let config_text = crate::__model_input_reader!(
std::fs::read_to_string(&config_path),
"crates/llm/mlx-llm/src/snapshot.rs::write_hf_snapshot_inner::std::fs::read_to_string@32724",
ArtifactInput,
&config_path,
|__model_input_path| std::fs::read_to_string(__model_input_path)
)
    .map_err(|e| Error::Config(format!("read {}: {e}", config_path.display())))?;
    let mut config: Value = serde_json::from_str(&config_text)
        .map_err(|e| Error::Config(format!("parse {}: {e}", config_path.display())))?;
    crate::config::reject_generic_glimmer(&config)?;
    // A ModelOpt NVFP4 source stores packed U8 projections plus scale companions; re-quantizing
    // those bytes as ordinary weights writes a snapshot that cannot load. Refuse before any write.
    if quantize.is_some() && core_llm::modelopt::modelopt_nvfp4(&config) != Ok(None) {
        return Err(Error::Unsupported(format!(
            "{} is a ModelOpt-quantized checkpoint and cannot be re-quantized to Q4/Q8; run \
             convert_snapshot_to_bf16 (candle-llm) on it first, then prepare the bf16 output",
            source.display()
        )));
    }
    if !matches!(core_llm::qwen4::Qwen4Moe::from_config(&config), Ok(None)) {
        if drop_native_mtp {
            return Err(Error::Unsupported(
                "every Qwen4 tier keeps the MTP head; a load that cannot hold it leaves it out"
                    .into(),
            ));
        }
        if quantize_remaining {
            return Err(Error::Unsupported(
                "a Qwen4 tier already stores its embedding and LM head at 8 bits; prepare the plain \
                 Q4 or Q8"
                    .into(),
            ));
        }
        return write_qwen4_tier(source, out_dir, config, quantize);
    }
    if Architecture::from_config(&config).ok() == Some(Architecture::Gemma4) {
        if let Some(spec) = quantize {
            return write_gemma4_tier(source, out_dir, config, spec);
        }
    }
    if drop_native_mtp {
        fn no_mtp_layers(map: &mut serde_json::Map<String, Value>) {
            if map.contains_key("mtp_num_hidden_layers") {
                map.insert("mtp_num_hidden_layers".into(), json!(0));
            }
        }
        if let Value::Object(map) = &mut config {
            no_mtp_layers(map);
            if let Some(Value::Object(text)) = map.get_mut("text_config") {
                no_mtp_layers(text);
            }
        }
    }

    let tokenizer = || -> Result<SnapshotTokenizer> {
        Ok(SnapshotTokenizer {
            tokenizer_json: read_to_string_if_exists(&source.join("tokenizer.json"))?,
            tokenizer_config_json: read_to_string_if_exists(&source.join("tokenizer_config.json"))?,
        })
    };

    if crate::sensenova_snapshot::tier(&config)?.is_some() {
        if config.get("quantization").is_some() || drop_native_mtp {
            return Err(Error::Config(
                "SenseNova-Loop-9B preparation requires the original BF16 target".into(),
            ));
        }
        if quantize_remaining {
            return Err(Error::Unsupported(
                "SenseNova-Loop-9B has no fully quantized tier; prepare the native affine Q4 or Q8"
                    .into(),
            ));
        }
        if let Some(spec) = quantize {
            if ![QuantSpec::q4(), QuantSpec::q8()].contains(&spec) {
                return Err(Error::Unsupported(
                    "SenseNova-Loop-9B requires the native affine Q4 or Q8 preparation scheme"
                        .into(),
                ));
            }
            let weights = Weights::from_configured_dir(source, &config)?;
            config["sensenova_mlx"] = crate::sensenova_snapshot::manifest(spec.bits);
            let mut inputs = weights.into_map();
            let mut keys: Vec<_> = inputs.keys().cloned().collect();
            keys.sort();
            return write_streaming_snapshot_with_sidecars(
                out_dir,
                &keys,
                config,
                &tokenizer()?,
                quantize,
                |key| {
                    inputs
                        .remove(key)
                        .ok_or_else(|| Error::MissingTensor(key.into()))
                },
                Some(source),
            );
        }
        return copy_sensenova_bf16(source, out_dir, &config_text);
    }
    let mut tensors = Weights::from_dir(source)?.into_map();
    if drop_native_mtp {
        tensors.retain(|key, _| !key.starts_with("mtp."));
    }
    let report = write_snapshot_tier(
        out_dir,
        tensors,
        config,
        &tokenizer()?,
        quantize,
        quantize_remaining,
    )?;
    copy_snapshot_sidecars(source, out_dir)?;
    Ok(report)
}

/// Bytes of arrays a Qwen4 tier is written in at a time, which bounds what a preparation holds.
const QWEN4_FILE_BYTES: usize = 4_000_000_000;

enum ChunkedAction {
    Body,
    Vocabulary,
    VisionBf16,
    PassThrough,
}

fn ensure_unquantized_source(config: &Value, source: &Path, family: &str) -> Result<()> {
    if ["quantization", "quantization_config"]
        .iter()
        .any(|key| !config[key].is_null() || !config["text_config"][key].is_null())
    {
        return Err(Error::Unsupported(format!(
            "{} is already quantized; prepare a {family} tier from the original bf16 snapshot",
            source.display()
        )));
    }
    Ok(())
}

/// Shared bounded-memory streaming tier writer used by multi-shard Qwen4 and Gemma 4 models:
/// classifies every tensor ahead of writing, quantizes/materializes in [`QWEN4_FILE_BYTES`] chunks
/// with [`mlx_rs::memory::clear_cache`] between shards, stamps `quantization`, and writes single
/// `model.safetensors` or sharded `model-NNNNN.safetensors` + `model.safetensors.index.json`.
#[allow(clippy::too_many_arguments)]
fn write_chunked_tier(
    source: &Path,
    out_dir: &Path,
    mut config: Value,
    spec: QuantSpec,
    mut inputs: BTreeMap<String, Array>,
    always_sharded: bool,
    classify: impl Fn(&str) -> ChunkedAction,
    post_shards: impl FnOnce(&Path) -> Result<(u64, Vec<(String, String)>)>,
) -> Result<SnapshotReport> {
    let stage = create_stage_dir(out_dir)?;
    let result = (|| {
        let mut remaining = Vec::new();
        let mut quantized_projections = 0;
        let mut weight_map = serde_json::Map::new();
        let mut total_bytes = 0u64;
        let mut files = 0usize;
        let mut out: Vec<(String, Array)> = Vec::new();
        while let Some((key, arr)) = inputs.pop_first() {
            let base = key.strip_suffix(".weight").unwrap_or(&key);
            match classify(&key) {
                ChunkedAction::Body => {
                    push_quantized(&mut out, base, &read_then_cast(&arr)?, spec)?;
                    quantized_projections += 1;
                }
                ChunkedAction::Vocabulary => {
                    push_quantized(
                        &mut out,
                        base,
                        &read_then_cast(&arr)?,
                        REMAINING_MATRIX_SPEC,
                    )?;
                    remaining.push(base.to_string());
                }
                ChunkedAction::VisionBf16 => {
                    out.push((key, vision_bf16(arr)?));
                }
                ChunkedAction::PassThrough => {
                    out.push((key, arr));
                }
            }
            let held: usize = out.iter().map(|(_, a)| a.nbytes()).sum();
            if held < QWEN4_FILE_BYTES && !inputs.is_empty() {
                continue;
            }
            files += 1;
            let name = if files == 1 && inputs.is_empty() && !always_sharded {
                "model.safetensors".to_string()
            } else {
                format!("model-{files:05}.safetensors")
            };
            materialize_outputs(&out)?;
            Array::save_safetensors(
                out.iter().map(|(k, v)| (k.as_str(), v)),
                None,
                stage.join(&name),
            )
            .map_err(|e| Error::Msg(format!("write {name}: {e}")))?;
            weight_map.extend(out.drain(..).map(|(k, _)| (k, json!(name))));
            total_bytes += held as u64;
            mlx_rs::memory::clear_cache();
        }
        let (extra_bytes, extra_map) = post_shards(&stage)?;
        total_bytes += extra_bytes;
        let has_extra = !extra_map.is_empty();
        weight_map.extend(extra_map.into_iter().map(|(k, f)| (k, json!(f))));

        stamp_quantization(&mut config, spec, &remaining)?;
        write_json_string(&stage.join("config.json"), &config)?;
        let num_tensors = weight_map.len();
        if always_sharded || files > 1 || has_extra {
            write_json_string(
                &stage.join("model.safetensors.index.json"),
                &json!({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}),
            )?;
        }
        let mut tokenizer = source.join("tokenizer.json");
        if !tokenizer.is_file() {
            tokenizer = source.join("tokenizer-compat/tokenizer.json");
        }
        if tokenizer.is_file() {
            std::fs::copy(&tokenizer, stage.join("tokenizer.json"))
                .map_err(|e| Error::Msg(format!("copy {}: {e}", tokenizer.display())))?;
        }
        let tokenizer_config = source.join("tokenizer_config.json");
        if tokenizer_config.is_file() {
            std::fs::copy(tokenizer_config, stage.join("tokenizer_config.json"))?;
        }
        copy_snapshot_sidecars(source, &stage)?;
        std::fs::rename(&stage, out_dir)?;
        Ok(SnapshotReport {
            num_tensors,
            quantized: Some(spec),
            quantized_projections,
            quantized_remaining: remaining.len(),
            out_dir: out_dir.to_path_buf(),
        })
    })();
    if result.is_err() {
        let _ = std::fs::remove_dir_all(stage);
    }
    result
}

/// Write the Q4 or Q8 tier of a published Qwen4 snapshot.
///
/// It differs from the tiers [`write_snapshot_tier`] writes in what is too large for one array set
/// or one file:
/// - The lookup table never becomes an array. [`core_llm::qwen4::write_table`] streams it into
///   files of its own, as Q4 or Q8 rows.
/// - The weights are read, quantized and written a few gigabytes at a time.
/// - A layer's routed experts stay one bank (`experts.gate_up_proj.{weight,scales,biases}`, and
///   `down_proj`), which the loader uses as it is stored. A source with one tensor per expert gives
///   the same banks.
///
/// The embedding and the LM head are stored at [`REMAINING_MATRIX_SPEC`]. The body and the MTP head
/// take the tier's format. The vision encoder, the norms, the routers and the small matrices of the
/// residual streams, the attention index and the lookup are copied.
fn write_qwen4_tier(
    source: &Path,
    out_dir: &Path,
    config: Value,
    quantize: Option<QuantSpec>,
) -> Result<SnapshotReport> {
    let core = |e: core_llm::Error| Error::Msg(e.to_string());
    let Some(spec) = quantize else {
        return Err(Error::Unsupported(
            "the published Qwen4 snapshot is the bf16 tier; use it as it is".into(),
        ));
    };
    let table_format = qwen4_table_format(spec)?;
    ensure_unquantized_source(&config, source, "Qwen4")?;
    let experts = Qwen35Config::from_json(&config)?
        .moe
        .map_or(0, |moe| moe.num_experts);
    let mut inputs: BTreeMap<String, Array> = Weights::from_lookup_dir(source)?
        .into_map()
        .into_iter()
        .collect();
    fuse_experts(&mut inputs, experts)?;
    if let Some((key, arr)) = inputs
        .iter()
        .find(|(key, arr)| is_unrecognized_projection(key, arr) && !is_qwen4_tier_matrix(key))
    {
        return Err(Error::Unsupported(format!(
            "cannot quantize snapshot: `{key}` {:?} is not a matrix a Qwen4 tier knows how to store",
            arr.shape()
        )));
    }
    let tokenizer = source.join("tokenizer.json");
    let compat_tokenizer = source.join("tokenizer-compat/tokenizer.json");
    if !tokenizer.is_file() && !compat_tokenizer.is_file() {
        return Err(Error::Msg(format!(
            "copy {}: missing tokenizer.json",
            tokenizer.display()
        )));
    }
    write_chunked_tier(
        source,
        out_dir,
        config,
        spec,
        inputs,
        true,
        |key| {
            if is_qwen4_tier_matrix(key) {
                ChunkedAction::Body
            } else if is_vocabulary_matrix(key) {
                ChunkedAction::Vocabulary
            } else {
                ChunkedAction::PassThrough
            }
        },
        |stage| {
            let table = core_llm::qwen4::write_table(source, stage, table_format).map_err(core)?;
            Ok((table.bytes, table.weight_map.into_iter().collect()))
        },
    )
}

/// Write the Q4 or Q8 tier of a Gemma 4 (31B dense or 26B-A4B MoE) snapshot in bounded shards:
/// - `model.vision_tower.*` and `model.embed_vision.*` remain BF16 in every tier.
/// - `router.proj.weight`, `router.scale`, `router.per_expert_scale`, `layer_scalar`, and norms
///   remain dense BF16.
/// - Decoder `embed_tokens` and untied `lm_head` are stored at [`REMAINING_MATRIX_SPEC`] (8-bit).
/// - Decoder body linears and 3-D stacked experts (`experts.{gate_up_proj,down_proj}`) are stored
///   in the tier's `spec` (4-bit in Q4, 8-bit in Q8), preserving 3-D stacked banks.
fn write_gemma4_tier(
    source: &Path,
    out_dir: &Path,
    config: Value,
    spec: QuantSpec,
) -> Result<SnapshotReport> {
    ensure_unquantized_source(&config, source, "Gemma 4")?;
    let cfg = ModelConfig::from_json(&config)?;
    let gemma4_moe = cfg.gemma4_moe().map(|moe| {
        (
            i32::try_from(moe.num_experts).unwrap_or(i32::MAX),
            moe.moe_intermediate_size,
            cfg.hidden_size,
        )
    });
    let inputs: BTreeMap<String, Array> =
        Weights::from_dir(source)?.into_map().into_iter().collect();
    if inputs.keys().any(|k| k.ends_with(".scales")) {
        return Err(Error::Unsupported(format!(
            "{} is already quantized (contains `.scales`); prepare from the original bf16 snapshot",
            source.display()
        )));
    }
    let mut quantized_count = 0usize;
    for (key, arr) in &inputs {
        if is_projection(key) {
            validate_quantizable_shape(key, arr.shape(), spec, Some(2))?;
            quantized_count += 1;
        } else if is_gemma4_stacked_expert(key) {
            validate_gemma4_stacked_shape(key, arr.shape(), gemma4_moe, spec)?;
            quantized_count += 1;
        } else if is_vocabulary_matrix(key) {
            validate_quantizable_shape(key, arr.shape(), REMAINING_MATRIX_SPEC, Some(2))?;
        } else if is_unrecognized_projection(key, arr) {
            return Err(Error::Unsupported(format!(
                "cannot quantize snapshot: `{key}` {:?} is not covered by the Gemma 4 tier writer",
                arr.shape()
            )));
        }
    }
    if quantized_count == 0 {
        return Err(Error::Unsupported(
            "cannot quantize Gemma 4 snapshot: no attention/MLP/expert projection weights matched"
                .into(),
        ));
    }
    write_chunked_tier(
        source,
        out_dir,
        config,
        spec,
        inputs,
        false,
        |key| {
            if is_projection(key) || is_gemma4_stacked_expert(key) {
                ChunkedAction::Body
            } else if is_vocabulary_matrix(key) {
                ChunkedAction::Vocabulary
            } else if under_vision_root(key) {
                ChunkedAction::VisionBf16
            } else {
                ChunkedAction::PassThrough
            }
        },
        |_| Ok((0, Vec::new())),
    )
}

/// The lookup table's rows in the tier whose body is stored as `spec`.
pub(crate) fn qwen4_table_format(spec: QuantSpec) -> Result<core_llm::qwen4::RowBlocks> {
    match spec.bits {
        4 => Ok(core_llm::qwen4::RowBlocks::Q4),
        8 => Ok(core_llm::qwen4::RowBlocks::Q8),
        bits => Err(Error::Unsupported(format!(
            "a Qwen4 tier is Q4 or Q8, not Q{bits}"
        ))),
    }
}

/// Whether a Qwen4 tier stores `key` in the body's format.
fn is_qwen4_tier_matrix(key: &str) -> bool {
    is_projection(key) || is_qwen35_stacked_expert(key)
}

/// The token embedding or the LM head, stored at [`REMAINING_MATRIX_SPEC`] (8-bit affine).
pub(crate) fn is_vocabulary_matrix(key: &str) -> bool {
    !under_vision_root(key)
        && (key == "lm_head.weight"
            || key.ends_with(".lm_head.weight")
            || (key.ends_with("embed_tokens.weight") && !key.starts_with("mtp.")))
}

/// Join each layer's experts into the two banks of the published layout: each expert's gate rows,
/// then its up rows, and the down projections. The joins stay lazy.
fn fuse_experts(tensors: &mut BTreeMap<String, Array>, experts: i32) -> Result<()> {
    let first = "mlp.experts.0.gate_proj.weight";
    let layers: Vec<String> = tensors
        .keys()
        .filter_map(|key| key.strip_suffix(first).map(str::to_string))
        .collect();
    for layer in layers {
        let mut take = |expert: i32, name: &str| {
            let key = format!("{layer}mlp.experts.{expert}.{name}.weight");
            tensors.remove(&key).ok_or(Error::MissingTensor(key))
        };
        let (mut gate_up, mut down) = (Vec::new(), Vec::new());
        for expert in 0..experts {
            let halves = [take(expert, "gate_proj")?, take(expert, "up_proj")?];
            gate_up.push(concatenate_axis(&halves, 0)?);
            down.push(take(expert, "down_proj")?);
        }
        for (suffix, bank) in [
            (QWEN35_EXPERT_GATE_UP_SUFFIX, gate_up),
            (QWEN35_EXPERT_DOWN_SUFFIX, down),
        ] {
            tensors.insert(format!("{layer}{suffix}"), stack_axis(&bank, 0)?);
        }
    }
    Ok(())
}

/// A dense export keeps the release index loadable and authenticates the staged
/// bytes before publishing. Auxiliary weights outside that index are excluded.
fn copy_sensenova_bf16(source: &Path, out_dir: &Path, config_text: &str) -> Result<SnapshotReport> {
    use core_llm::sensenova_loop::{
        target_tensors, validate_sidecars, validate_source_shards, TARGET_SHARDS,
    };
    let stage = create_stage_dir(out_dir)?;
    let result = (|| {
        let copy = |name: &str| -> Result<()> {
            let from = source.join(name);
            std::fs::copy(&from, stage.join(name))
                .map_err(|e| Error::Msg(format!("copy {}: {e}", from.display())))?;
            Ok(())
        };
        copy("model.safetensors.index.json")?;
        for name in ["tokenizer.json", "tokenizer_config.json"]
            .into_iter()
            .chain(SNAPSHOT_SIDECARS)
        {
            copy(name)?;
        }
        validate_sidecars(&stage).map_err(Error::Config)?;
        for &(shard, _) in TARGET_SHARDS {
            copy(shard)?;
        }
        validate_source_shards(&stage).map_err(Error::Config)?;
        std::fs::write(stage.join("config.json"), config_text)?;
        std::fs::rename(&stage, out_dir)?;
        Ok(SnapshotReport {
            out_dir: out_dir.to_path_buf(),
            num_tensors: target_tensors().count(),
            quantized: None,
            quantized_projections: 0,
            quantized_remaining: 0,
        })
    })();
    if result.is_err() {
        let _ = std::fs::remove_dir_all(stage);
    }
    result
}

/// Snapshot files besides `config.json`, the tokenizer files and the weights that the loader reads
/// and that change what a loaded model does: `generation_config.json` carries the generation EOS
/// set ([`crate::provider::eos_token_ids`] — Qwen3.6's `<|im_end|>` lives only there),
/// `chat_template.jinja` the sidecar template that wins over the tokenizer config's, and
/// `processor_config.json` the Gemma 4 multimodal front-end's geometry.
pub const SNAPSHOT_SIDECARS: [&str; 5] = [
    "generation_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
];

/// Copy every [`SNAPSHOT_SIDECARS`] file `source` has into `out_dir`, byte for byte, so a written
/// snapshot generates as its source does.
pub fn copy_snapshot_sidecars(source: &Path, out_dir: &Path) -> Result<()> {
    for name in SNAPSHOT_SIDECARS {
        let from = source.join(name);
        if from.is_file() {
            std::fs::copy(&from, out_dir.join(name))
                .map_err(|e| Error::Msg(format!("copy {}: {e}", from.display())))?;
        }
    }
    Ok(())
}

/// Write a JSON value to `path`, pretty-printed (the snapshot's `config.json`).
fn write_json_string(path: &Path, value: &Value) -> Result<()> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| Error::Msg(format!("serialize {}: {e}", path.display())))?;
    std::fs::write(path, text).map_err(|e| Error::Msg(format!("write {}: {e}", path.display())))?;
    Ok(())
}

/// Read a file to a string, returning `None` if it does not exist (other IO errors propagate).
fn read_to_string_if_exists(path: &Path) -> Result<Option<String>> {
    match crate::__model_input_reader!(
std::fs::read_to_string(path),
"crates/llm/mlx-llm/src/snapshot.rs::read_to_string_if_exists::std::fs::read_to_string@35710",
ArtifactInput,
path,
|__model_input_path| std::fs::read_to_string(__model_input_path)
) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(Error::Msg(format!("read {}: {e}", path.display()))),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn sensenova_dense_export_failure_preserves_the_destination() {
        let root = tempfile::tempdir().unwrap();
        let src = root.path().join("source");
        let dst = root.path().join("destination");
        std::fs::create_dir(&src).unwrap();
        std::fs::create_dir(&dst).unwrap();
        std::fs::write(
            src.join("config.json"),
            include_bytes!("../../../contracts/core-llm/src/sensenova_loop.json"),
        )
        .unwrap();
        let error = write_hf_snapshot(&src, &dst, None).unwrap_err();
        assert!(error.to_string().contains("model.safetensors.index.json"));
        assert_eq!(std::fs::read_dir(&dst).unwrap().count(), 0);
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 2);
        std::fs::write(dst.join("preserve"), "original").unwrap();
        assert!(write_hf_snapshot(&src, &dst, None)
            .unwrap_err()
            .to_string()
            .contains("not empty"));
        assert_eq!(
            std::fs::read_to_string(dst.join("preserve")).unwrap(),
            "original"
        );
    }

    /// A quantized write of a ModelOpt-quantized source is refused before anything is written, and
    /// the refusal names `convert_snapshot_to_bf16`. Config-only: no tensor is read.
    #[test]
    fn write_hf_snapshot_refuses_a_modelopt_source_without_writing() {
        let root = tempfile::tempdir().unwrap();
        let src = root.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(
            src.join("config.json"),
            serde_json::json!({
                "model_type": "llama",
                "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4",
                                        "group_size": 16}
            })
            .to_string(),
        )
        .unwrap();
        let out = root.path().join("out");
        let err = write_hf_snapshot(&src, &out, Some(QuantSpec::q4())).unwrap_err();
        assert!(
            err.to_string().contains("convert_snapshot_to_bf16"),
            "{err}"
        );
        assert!(!out.exists(), "nothing is written on refusal");
    }
    use crate::config::ModelConfig;
    use crate::models::{CausalLm, Qwen35Config, Qwen35Model};
    use crate::primitives::sampler::{SplitMix64, TokenRng};
    use crate::test_fixture::{assert_fixture_is_a_guarded_entry, Fixture};
    use std::collections::HashMap;

    /// A guarded fixture path the writers are free to create (sc-17768).
    ///
    /// The path points at an entry *inside* a `TempDir` root rather than at the root itself: the
    /// snapshot writers refuse a non-empty output directory and allocate their staging dir as a
    /// sibling of it, so both land inside the guard and leave with it on `Drop` — including out of
    /// a panicking test, which the trailing `remove_dir_all` lines this replaced never covered.
    /// Uniqueness comes from the call (`tempfile` mints a fresh root each time), not from the PID.
    fn unique_dir(label: &str) -> Fixture {
        Fixture::new(&format!("mlx-llm-snapshot-{label}-"), Some("out"))
    }

    fn randn(shape: &[i32], rng: &mut SplitMix64) -> Array {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.4).collect();
        Array::from_slice(&data, shape)
    }

    /// A complete tiny Llama tensor set + matching config.json. Widths are multiples of the Q4/Q8
    /// group size (64) so the projections' input dim is quantizable: hidden 64 (head_dim 32 ×
    /// 2 heads), intermediate 128.
    fn tiny_model() -> (Vec<(String, Array)>, Value) {
        let (h, v, inter, qd, kvd, layers) = (64i32, 4i32, 128i32, 64i32, 32i32, 2usize);
        let mut rng = SplitMix64::new(0xABCDEF);
        let mut t: Vec<(String, Array)> = Vec::new();
        t.push(("model.embed_tokens.weight".into(), randn(&[v, h], &mut rng)));
        t.push((
            "model.norm.weight".into(),
            Array::ones::<f32>(&[h]).unwrap(),
        ));
        t.push(("lm_head.weight".into(), randn(&[v, h], &mut rng)));
        for i in 0..layers {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            t.push((
                p("input_layernorm.weight"),
                Array::ones::<f32>(&[h]).unwrap(),
            ));
            t.push((
                p("post_attention_layernorm.weight"),
                Array::ones::<f32>(&[h]).unwrap(),
            ));
            t.push((p("self_attn.q_proj.weight"), randn(&[qd, h], &mut rng)));
            t.push((p("self_attn.k_proj.weight"), randn(&[kvd, h], &mut rng)));
            t.push((p("self_attn.v_proj.weight"), randn(&[kvd, h], &mut rng)));
            t.push((p("self_attn.o_proj.weight"), randn(&[h, qd], &mut rng)));
            t.push((p("mlp.gate_proj.weight"), randn(&[inter, h], &mut rng)));
            t.push((p("mlp.up_proj.weight"), randn(&[inter, h], &mut rng)));
            t.push((p("mlp.down_proj.weight"), randn(&[h, inter], &mut rng)));
        }
        let config = json!({
            "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": layers,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": v,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": false,
            "eos_token_id": 99
        });
        (t, config)
    }

    pub(crate) fn tiny_qwen35(moe: bool) -> (Vec<(String, Array)>, Value) {
        let (h, vocab, inter, layers) = (64i32, 8i32, 128i32, 4usize);
        let mut rng = SplitMix64::new(if moe { 0x35A3B } else { 0x3527B });
        let mut t = Vec::new();
        let pfx = "model.language_model";
        t.push((
            format!("{pfx}.embed_tokens.weight"),
            randn(&[vocab, h], &mut rng),
        ));
        t.push((format!("{pfx}.norm.weight"), randn(&[h], &mut rng)));
        t.push(("lm_head.weight".into(), randn(&[vocab, h], &mut rng)));
        for i in 0..layers {
            let p = |s: &str| format!("{pfx}.layers.{i}.{s}");
            t.push((p("input_layernorm.weight"), randn(&[h], &mut rng)));
            t.push((p("post_attention_layernorm.weight"), randn(&[h], &mut rng)));
            if i < 3 {
                t.push((
                    p("linear_attn.in_proj_qkv.weight"),
                    randn(&[192, h], &mut rng),
                ));
                t.push((p("linear_attn.in_proj_z.weight"), randn(&[64, h], &mut rng)));
                t.push((p("linear_attn.in_proj_a.weight"), randn(&[2, h], &mut rng)));
                t.push((p("linear_attn.in_proj_b.weight"), randn(&[2, h], &mut rng)));
                t.push((
                    p("linear_attn.conv1d.weight"),
                    randn(&[192, 1, 4], &mut rng),
                ));
                t.push((p("linear_attn.A_log"), randn(&[2], &mut rng)));
                t.push((p("linear_attn.dt_bias"), randn(&[2], &mut rng)));
                t.push((p("linear_attn.norm.weight"), randn(&[32], &mut rng)));
                t.push((p("linear_attn.out_proj.weight"), randn(&[h, 64], &mut rng)));
            } else {
                t.push((p("self_attn.q_proj.weight"), randn(&[128, h], &mut rng)));
                t.push((p("self_attn.k_proj.weight"), randn(&[64, h], &mut rng)));
                t.push((p("self_attn.v_proj.weight"), randn(&[64, h], &mut rng)));
                t.push((p("self_attn.o_proj.weight"), randn(&[h, 64], &mut rng)));
                t.push((p("self_attn.q_norm.weight"), randn(&[32], &mut rng)));
                t.push((p("self_attn.k_norm.weight"), randn(&[32], &mut rng)));
            }
            if moe {
                t.push((p("mlp.experts.gate_up_proj"), randn(&[2, 128, h], &mut rng)));
                t.push((p("mlp.experts.down_proj"), randn(&[2, h, 64], &mut rng)));
                t.push((p("mlp.gate.weight"), randn(&[2, h], &mut rng)));
                for (name, shape) in [
                    ("gate_proj.weight", vec![64, h]),
                    ("up_proj.weight", vec![64, h]),
                    ("down_proj.weight", vec![h, 64]),
                ] {
                    t.push((
                        p(&format!("mlp.shared_expert.{name}")),
                        randn(&shape, &mut rng),
                    ));
                }
                t.push((p("mlp.shared_expert_gate.weight"), randn(&[1, h], &mut rng)));
            } else {
                t.push((p("mlp.gate_proj.weight"), randn(&[inter, h], &mut rng)));
                t.push((p("mlp.up_proj.weight"), randn(&[inter, h], &mut rng)));
                t.push((p("mlp.down_proj.weight"), randn(&[h, inter], &mut rng)));
            }
        }
        let mut text = json!({
            "model_type": if moe { "qwen3_5_moe" } else { "qwen3_5_text" },
            "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": layers,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 32,
            "vocab_size": vocab, "rms_norm_eps": 1e-6, "full_attention_interval": 4,
            "linear_num_value_heads": 2, "linear_num_key_heads": 2,
            "linear_key_head_dim": 32, "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4, "partial_rotary_factor": 0.5,
            "tie_word_embeddings": false
        });
        if moe {
            let obj = text.as_object_mut().unwrap();
            obj.insert("num_experts".into(), json!(2));
            obj.insert("num_experts_per_tok".into(), json!(1));
            obj.insert("moe_intermediate_size".into(), json!(64));
            obj.insert("shared_expert_intermediate_size".into(), json!(64));
        }
        (t, json!({ "model_type": "qwen3_5", "text_config": text }))
    }

    /// [`tiny_qwen35`] with a configured native MTP head — one predictor layer whose FFN follows
    /// the body (dense, or the sparse-MoE block of the 35B-A3B release) — as the Qwen3.8-27B and
    /// Qwen3.6-35B-A3B checkpoints ship it.
    fn tiny_qwen35_mtp(moe: bool) -> (Vec<(String, Array)>, Value) {
        let (mut t, mut config) = tiny_qwen35(moe);
        let (h, inter) = (64i32, 128i32);
        let mut rng = SplitMix64::new(if moe { 0x03A3_B0FC } else { 0x0038_00FC });
        let p = |s: &str| format!("mtp.layers.0.{s}");
        t.push(("mtp.fc.weight".into(), randn(&[h, 2 * h], &mut rng)));
        for norm in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"] {
            t.push((format!("mtp.{norm}.weight"), randn(&[h], &mut rng)));
        }
        t.push((p("input_layernorm.weight"), randn(&[h], &mut rng)));
        t.push((p("post_attention_layernorm.weight"), randn(&[h], &mut rng)));
        t.push((p("self_attn.q_proj.weight"), randn(&[128, h], &mut rng)));
        t.push((p("self_attn.k_proj.weight"), randn(&[64, h], &mut rng)));
        t.push((p("self_attn.v_proj.weight"), randn(&[64, h], &mut rng)));
        t.push((p("self_attn.o_proj.weight"), randn(&[h, 64], &mut rng)));
        t.push((p("self_attn.q_norm.weight"), randn(&[32], &mut rng)));
        t.push((p("self_attn.k_norm.weight"), randn(&[32], &mut rng)));
        if moe {
            t.push((p("mlp.experts.gate_up_proj"), randn(&[2, 128, h], &mut rng)));
            t.push((p("mlp.experts.down_proj"), randn(&[2, h, 64], &mut rng)));
            t.push((p("mlp.gate.weight"), randn(&[2, h], &mut rng)));
            for (name, shape) in [
                ("gate_proj.weight", vec![64, h]),
                ("up_proj.weight", vec![64, h]),
                ("down_proj.weight", vec![h, 64]),
            ] {
                t.push((
                    p(&format!("mlp.shared_expert.{name}")),
                    randn(&shape, &mut rng),
                ));
            }
            t.push((p("mlp.shared_expert_gate.weight"), randn(&[1, h], &mut rng)));
        } else {
            t.push((p("mlp.gate_proj.weight"), randn(&[inter, h], &mut rng)));
            t.push((p("mlp.up_proj.weight"), randn(&[inter, h], &mut rng)));
            t.push((p("mlp.down_proj.weight"), randn(&[h, inter], &mut rng)));
        }
        let text = config["text_config"].as_object_mut().unwrap();
        text.insert("mtp_num_hidden_layers".into(), json!(1));
        text.insert("mtp_use_dedicated_embeddings".into(), json!(false));
        (t, config)
    }

    /// A Qwen3.5 checkpoint's native MTP head survives a quantized snapshot (sc-24446): its `mtp.fc`
    /// fusion is stored as a quantized triple — the loader reads it through the quantizing
    /// projection path, so a dense `mtp.fc` under a `quantization` block fails the load — and the
    /// stored head drafts exactly what the load-time-quantized head drafts, dense and MoE.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn qwen35_native_mtp_head_round_trips_through_a_quantized_snapshot() {
        for moe in [false, true] {
            let spec = QuantSpec::q4();
            let dir = unique_dir(&format!("qwen35-mtp-{}", if moe { "moe" } else { "dense" }));
            let (tensors, config) = tiny_qwen35_mtp(moe);
            let dense = Weights::from_map(tensors.iter().cloned().collect());
            let cfg = Qwen35Config::from_json(&config).unwrap();
            let load_time =
                Qwen35Model::from_weights_with(&dense, "model.language_model", cfg, Some(spec))
                    .unwrap();
            assert!(
                load_time.has_mtp(),
                "fixture loads its head at load-time quant"
            );

            write_snapshot(
                &dir,
                tensors,
                config,
                &SnapshotTokenizer::default(),
                Some(spec),
            )
            .unwrap();
            let stored_weights = Weights::from_dir(&dir).unwrap();
            for part in ["weight", "scales", "biases"] {
                assert!(
                    stored_weights.contains(&format!("mtp.fc.{part}")),
                    "mtp.fc.{part}"
                );
            }
            let stored_json: Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                    .unwrap();
            let stored = Qwen35Model::from_weights_with(
                &stored_weights,
                "model.language_model",
                Qwen35Config::from_json(&stored_json).unwrap(),
                None,
            )
            .unwrap_or_else(|e| panic!("moe={moe}: the stored snapshot must load: {e}"));
            assert!(stored.has_mtp(), "moe={moe}: the stored head is built");

            let ids = Array::from_slice(&[1i32, 2], &[1, 2]);
            let hidden = Array::from_slice(
                &(0..128)
                    .map(|i| (i as f32 - 64.0) / 64.0)
                    .collect::<Vec<_>>(),
                &[1, 2, 64],
            );
            let draft = |model: &Qwen35Model| {
                let mut cache = model.new_mtp_cache().unwrap();
                let (_, logits) = model.mtp_step(&ids, &hidden, &mut cache, 0).unwrap();
                let logits = logits.as_dtype(Dtype::Float32).unwrap();
                logits.eval().unwrap();
                logits.as_slice::<f32>().to_vec()
            };
            let (expected, actual) = (draft(&load_time), draft(&stored));
            let max_abs = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 1e-5,
                "moe={moe}: stored/load-time MTP parity max_abs={max_abs}"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED snapshot::tests::qwen35_native_mtp_head_round_trips_through_a_quantized_snapshot");
    }

    /// `write_hf_snapshot_without_native_mtp` (sc-24446) writes the plain decoder: no `mtp.*`
    /// tensor, `mtp_num_hidden_layers: 0`, a model without a head whose body is the full
    /// snapshot's — dense and MoE.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn qwen35_snapshot_without_native_mtp_loads_the_plain_decoder() {
        for moe in [false, true] {
            let label = if moe { "moe" } else { "dense" };
            let src = unique_dir(&format!("qwen35-nomtp-src-{label}"));
            std::fs::create_dir_all(&src).unwrap();
            let (tensors, config) = tiny_qwen35_mtp(moe);
            std::fs::write(src.join("config.json"), config.to_string()).unwrap();
            let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, a)| (k.as_str(), a)).collect();
            Array::save_safetensors(refs, None, src.join("model.safetensors")).unwrap();
            let spec = QuantSpec::q4();
            let (full, plain) = (
                unique_dir(&format!("qwen35-full-{label}")),
                unique_dir(&format!("qwen35-nomtp-{label}")),
            );
            write_hf_snapshot(&src, &full, Some(spec)).unwrap();
            write_hf_snapshot_without_native_mtp(&src, &plain, Some(spec)).unwrap();

            let load = |dir: &Path| {
                let json: Value = serde_json::from_str(
                    &std::fs::read_to_string(dir.join("config.json")).unwrap(),
                )
                .unwrap();
                let weights = Weights::from_dir(dir).unwrap();
                let model = Qwen35Model::from_weights_with(
                    &weights,
                    "model.language_model",
                    Qwen35Config::from_json(&json).unwrap(),
                    None,
                )
                .unwrap();
                (json, weights, model)
            };
            let (_, _, with_head) = load(&full);
            let (json, weights, without) = load(&plain);
            assert!(
                with_head.has_mtp(),
                "moe={moe}: the full snapshot keeps its head"
            );
            assert!(!without.has_mtp(), "moe={moe}: the head is gone");
            assert!(
                without.mtp_fallback().is_none(),
                "moe={moe}: absent, not a fallback"
            );
            assert_eq!(json["text_config"]["mtp_num_hidden_layers"], 0);
            assert!(
                weights.keys().all(|k| !k.starts_with("mtp.")),
                "moe={moe}: mtp.* dropped"
            );
            assert_eq!(
                json["quantization"]["bits"], 4,
                "moe={moe}: the body is still q4"
            );

            let ids = Array::from_slice(&[1i32, 2], &[1, 2]);
            let logits = |model: &Qwen35Model| {
                let out = model.forward(&ids, &mut model.new_cache(), 0).unwrap();
                let out = out.as_dtype(Dtype::Float32).unwrap();
                out.eval().unwrap();
                out.as_slice::<f32>().to_vec()
            };
            assert_eq!(logits(&with_head), logits(&without), "moe={moe}: same body");
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED snapshot::tests::qwen35_snapshot_without_native_mtp_loads_the_plain_decoder");
    }

    fn qwen35_load_error(result: Result<Qwen35Model>, context: &str) -> Error {
        match result {
            Ok(_) => panic!("{context}"),
            Err(error) => error,
        }
    }

    #[test]
    fn projection_predicate_selects_only_attn_mlp_projections() {
        for k in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.7.self_attn.o_proj.weight",
            "model.layers.3.mlp.down_proj.weight",
            // DeepSeek-V2 MLA low-rank projections
            "model.layers.1.self_attn.q_a_proj.weight",
            "model.layers.1.self_attn.q_b_proj.weight",
            "model.layers.1.self_attn.kv_a_proj_with_mqa.weight",
            "model.layers.1.self_attn.kv_b_proj.weight",
            // MoE per-expert and shared-expert MLPs
            "model.layers.2.mlp.experts.13.gate_proj.weight",
            "model.layers.2.mlp.experts.0.down_proj.weight",
            "model.layers.2.mlp.shared_experts.up_proj.weight", // DeepSeek plural
            "model.layers.2.mlp.shared_expert.gate_proj.weight", // Qwen2-MoE singular
            // Qwen3-VL nested decoder
            "model.language_model.layers.0.self_attn.q_proj.weight",
            // Qwen3.5/3.8 native MTP head fusion and its predictor layer
            "mtp.fc.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
        ] {
            assert!(is_projection(k), "{k} should be a projection");
        }
        for k in [
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.q_norm.weight", // Qwen3 q/k norm stays dense
            "model.layers.0.self_attn.q_a_layernorm.weight", // MLA norms stay dense
            "model.layers.0.mlp.gate.weight",         // MoE router stays dense
            "model.layers.0.mlp.shared_expert_gate.weight", // Qwen2-MoE gate stays dense
            "model.layers.0.mlp.gate_up_proj.weight", // packed: split before quantizing
            // VLM vision towers stay dense (their loaders are dense-only)
            "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight",
            "model.visual.blocks.0.attn.proj.weight",
        ] {
            assert!(!is_projection(k), "{k} should NOT be a projection");
        }
        for k in [
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.in_proj_z.weight",
            "model.layers.0.linear_attn.out_proj.weight",
        ] {
            assert!(is_projection(k), "{k} should be a Qwen3.5 projection");
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn qwen35_dense_and_moe_q4_q8_round_trip_match_load_time_quantization() {
        for moe in [false, true] {
            for spec in [QuantSpec::q4(), QuantSpec::q8()] {
                let dir = unique_dir(&format!(
                    "qwen35-{}-q{}",
                    if moe { "moe" } else { "dense" },
                    spec.bits
                ));
                let (tensors, config) = tiny_qwen35(moe);
                let dense_weights = Weights::from_map(tensors.iter().cloned().collect());
                let dense_cfg = Qwen35Config::from_json(&config).unwrap();
                let load_time = Qwen35Model::from_weights_with(
                    &dense_weights,
                    "model.language_model",
                    dense_cfg,
                    Some(spec),
                )
                .unwrap();

                let report = write_snapshot(
                    &dir,
                    tensors,
                    config,
                    &SnapshotTokenizer::default(),
                    Some(spec),
                )
                .unwrap();
                assert_eq!(report.quantized_projections, if moe { 49 } else { 25 });

                let stored_weights = Weights::from_dir(&dir).unwrap();
                let stored_json: Value = serde_json::from_str(
                    &std::fs::read_to_string(dir.join("config.json")).unwrap(),
                )
                .unwrap();
                assert_eq!(stored_json["quantization"]["bits"], spec.bits);
                assert_eq!(
                    stored_json["text_config"]["quantization"]["bits"],
                    spec.bits
                );
                let stored_cfg = Qwen35Config::from_json(&stored_json).unwrap();
                assert_eq!(stored_cfg.quantization, Some(spec));
                let stored = Qwen35Model::from_weights_with(
                    &stored_weights,
                    "model.language_model",
                    stored_cfg,
                    None,
                )
                .unwrap();
                assert!(stored.is_quantized());

                for base in [
                    "model.language_model.layers.0.linear_attn.in_proj_qkv",
                    "model.language_model.layers.0.linear_attn.in_proj_z",
                    "model.language_model.layers.0.linear_attn.out_proj",
                    "model.language_model.layers.3.self_attn.q_proj",
                    "model.language_model.layers.3.self_attn.k_proj",
                    "model.language_model.layers.3.self_attn.v_proj",
                    "model.language_model.layers.3.self_attn.o_proj",
                ] {
                    assert!(stored_weights.contains(&format!("{base}.scales")), "{base}");
                }
                for dense in [
                    "model.language_model.layers.0.linear_attn.in_proj_a.scales",
                    "model.language_model.layers.0.linear_attn.in_proj_b.scales",
                    "model.language_model.layers.0.linear_attn.conv1d.scales",
                    "model.language_model.layers.0.linear_attn.norm.scales",
                ] {
                    assert!(!stored_weights.contains(dense), "{dense} must stay dense");
                }
                if moe {
                    assert!(!stored_weights
                        .contains("model.language_model.layers.0.mlp.experts.gate_up_proj"));
                    for base in [
                        "model.language_model.layers.0.mlp.experts.0.gate_proj",
                        "model.language_model.layers.0.mlp.experts.0.up_proj",
                        "model.language_model.layers.0.mlp.experts.0.down_proj",
                        "model.language_model.layers.0.mlp.shared_expert.gate_proj",
                    ] {
                        assert!(stored_weights.contains(&format!("{base}.scales")), "{base}");
                    }
                    assert!(
                        !stored_weights.contains("model.language_model.layers.0.mlp.gate.scales")
                    );
                    assert!(!stored_weights
                        .contains("model.language_model.layers.0.mlp.shared_expert_gate.scales"));
                } else {
                    assert!(stored_weights
                        .contains("model.language_model.layers.0.mlp.gate_proj.scales"));
                }

                let ids = Array::from_slice(&[1i32, 2], &[1, 2]);
                let expected = load_time
                    .forward(&ids, &mut load_time.new_cache(), 0)
                    .unwrap();
                let actual = stored.forward(&ids, &mut stored.new_cache(), 0).unwrap();
                expected.eval().unwrap();
                actual.eval().unwrap();
                let expected = expected.as_dtype(Dtype::Float32).unwrap();
                let actual = actual.as_dtype(Dtype::Float32).unwrap();
                let max_abs = expected
                    .as_slice::<f32>()
                    .iter()
                    .zip(actual.as_slice::<f32>())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_abs <= 1e-5, "stored/load-time parity max_abs={max_abs}");
            }
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED snapshot::tests::qwen35_dense_and_moe_q4_q8_round_trip_match_load_time_quantization");
    }

    #[test]
    fn streaming_writer_is_semantically_equivalent_and_canonical() {
        let (tensors, config) = tiny_model();
        let keys: Vec<_> = tensors.iter().map(|(k, _)| k.clone()).collect();
        let source: HashMap<_, _> = tensors.into_iter().collect();
        let a = unique_dir("stream-a");
        let b = unique_dir("stream-b");
        for out in [&a, &b] {
            write_streaming_snapshot(
                out,
                &keys,
                config.clone(),
                &SnapshotTokenizer::default(),
                None,
                |key| Ok(source[key].clone()),
            )
            .unwrap();
        }
        assert_eq!(
            std::fs::read(a.join("model.safetensors")).unwrap(),
            std::fs::read(b.join("model.safetensors")).unwrap()
        );
        let loaded = Array::load_safetensors(a.join("model.safetensors")).unwrap();
        assert_eq!(loaded.len(), source.len());
        for (key, expected) in source {
            let got = &loaded[&key];
            assert_eq!(got.shape(), expected.shape());
            assert_eq!(got.dtype(), Dtype::Bfloat16);
            let expected = expected.as_dtype(Dtype::Bfloat16).unwrap();
            assert_eq!(
                got.as_slice::<half::bf16>(),
                expected.as_slice::<half::bf16>(),
                "{key}"
            );
        }
    }

    #[test]
    fn streaming_writer_cleans_staging_after_error() {
        let out = unique_dir("stream-error");
        let sibling = out.with_file_name(format!(
            ".{}-unrelated",
            out.file_name().unwrap().to_string_lossy()
        ));
        std::fs::write(&sibling, b"keep").unwrap();
        let error = write_streaming_snapshot(
            &out,
            &["broken".into()],
            json!({}),
            &SnapshotTokenizer::default(),
            None,
            |_| Err(Error::Msg("injected".into())),
        )
        .unwrap_err();
        assert!(error.to_string().contains("injected"));
        assert!(!out.join("model.safetensors").exists());
        assert_eq!(std::fs::read(&sibling).unwrap(), b"keep");
    }

    #[test]
    fn streaming_writer_refuses_nonempty_output_without_touching_it() {
        let out = unique_dir("stream-no-overwrite");
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join("sentinel"), b"keep").unwrap();
        assert!(write_streaming_snapshot(
            &out,
            &[],
            json!({}),
            &SnapshotTokenizer::default(),
            None,
            |_| unreachable!()
        )
        .is_err());
        assert_eq!(std::fs::read(out.join("sentinel")).unwrap(), b"keep");
    }

    #[test]
    fn stage_allocation_skips_collision_without_deleting_it() {
        let out = unique_dir("stream-collision");
        let parent = out.parent().unwrap();
        let name = out.file_name().unwrap().to_string_lossy();
        let nonce = STAGE_NONCE.load(Ordering::Relaxed);
        let collision = parent.join(format!(".{name}.tmp-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&collision).unwrap();
        std::fs::write(collision.join("sentinel"), b"keep").unwrap();
        let allocated = create_stage_dir(&out).unwrap();
        assert_ne!(allocated, collision);
        assert!(
            allocated.is_dir(),
            "create_stage_dir must allocate a real directory"
        );
        assert_eq!(std::fs::read(collision.join("sentinel")).unwrap(), b"keep");
    }

    #[test]
    fn concurrent_stage_allocations_are_unique() {
        let out = unique_dir("stream-concurrent");
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let out = out.to_path_buf();
                std::thread::spawn(move || create_stage_dir(&out).unwrap())
            })
            .collect();
        let mut allocated: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        allocated.sort();
        allocated.dedup();
        assert_eq!(allocated.len(), 8);
        // The eight staging dirs are siblings of `out`, i.e. inside the fixture's guarded root, so
        // they leave with it — no explicit removal loop.
        for path in &allocated {
            assert!(path.is_dir(), "{} is not a real directory", path.display());
            assert!(
                path.starts_with(out.root()),
                "{} escaped the fixture root",
                path.display()
            );
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn streaming_q4_q8_match_direct_quantization() {
        let key = "model.layers.0.self_attn.q_proj.weight".to_string();
        let data: Vec<f32> = (0..128)
            .map(|i| ((i * 17 % 101) as f32 - 50.0) / 37.0)
            .collect();
        let dense = Array::from_slice(&data, &[2, 64]);
        for spec in [QuantSpec::q4(), QuantSpec::q8()] {
            let out = unique_dir(&format!("stream-q{}", spec.bits));
            write_streaming_snapshot(
                &out,
                std::slice::from_ref(&key),
                json!({}),
                &SnapshotTokenizer::default(),
                Some(spec),
                |_| Ok(dense.clone()),
            )
            .unwrap();
            let loaded = Array::load_safetensors(out.join("model.safetensors")).unwrap();
            assert_eq!(loaded[&key].dtype(), Dtype::Uint32);
            assert_eq!(
                loaded[&key].shape(),
                &[2, if spec.bits == 4 { 8 } else { 16 }]
            );
            assert_eq!(
                loaded["model.layers.0.self_attn.q_proj.scales"].shape(),
                &[2, 1]
            );
            assert_eq!(
                loaded["model.layers.0.self_attn.q_proj.biases"].shape(),
                &[2, 1]
            );
            let direct = QuantizedLinear::quantize(
                &dense.as_dtype(Dtype::Bfloat16).unwrap(),
                spec.group_size,
                spec.bits,
                None,
            )
            .unwrap();
            assert_eq!(
                loaded[&key].as_slice::<u32>(),
                direct.weight.as_slice::<u32>()
            );
            let reloaded = QuantizedLinear {
                weight: loaded[&key].clone(),
                scales: loaded["model.layers.0.self_attn.q_proj.scales"].clone(),
                biases: loaded["model.layers.0.self_attn.q_proj.biases"].clone(),
                group_size: spec.group_size,
                bits: spec.bits,
                bias: None,
            };
            let x = Array::from_slice(
                &(0..64)
                    .map(|i| ((i * 11 % 47) as f32 - 23.0) / 19.0)
                    .collect::<Vec<_>>(),
                &[1, 64],
            );
            assert_eq!(
                reloaded.forward(&x).unwrap().as_slice::<f32>(),
                direct.forward(&x).unwrap().as_slice::<f32>(),
                "Q{} reloaded forward must equal load-time quantization",
                spec.bits
            );
            let config: Value =
                serde_json::from_str(&std::fs::read_to_string(out.join("config.json")).unwrap())
                    .unwrap();
            assert_eq!(config["quantization"]["bits"], spec.bits);
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED snapshot::tests::streaming_q4_q8_match_direct_quantization");
    }

    /// Scaled synthetic RSS probe: 16 × 2048² f32 source tensors (256 MiB aggregate,
    /// 128 MiB bf16 output). Run under `/usr/bin/time -l`; the writer must not retain the aggregate.
    #[test]
    #[ignore = "manual peak-RSS measurement harness"]
    fn streaming_writer_scaled_rss_probe() {
        let keys: Vec<_> = (0..16).map(|i| format!("probe.tensor.{i:02}")).collect();
        let out = unique_dir("stream-rss");
        write_streaming_snapshot(
            &out,
            &keys,
            json!({}),
            &SnapshotTokenizer::default(),
            None,
            |_| Ok(Array::zeros::<f32>(&[2048, 2048]).unwrap()),
        )
        .unwrap();
        assert!(
            std::fs::metadata(out.join("model.safetensors"))
                .unwrap()
                .len()
                > 128 * 1024 * 1024
        );
    }

    #[test]
    fn qwen35_quantization_config_is_strict_and_unambiguous() {
        let (_, wrapper) = tiny_qwen35(false);
        for (label, block) in [
            ("non-object", json!("q4")),
            ("missing field", json!({ "bits": 4 })),
            ("unsupported bits", json!({ "group_size": 64, "bits": 3 })),
            ("unsupported group", json!({ "group_size": 32, "bits": 4 })),
        ] {
            let mut bad = wrapper.clone();
            bad["text_config"]["quantization"] = block;
            assert!(
                Qwen35Config::from_json(&bad).is_err(),
                "{label} quantization block must fail"
            );
        }
        let mut conflict = wrapper;
        conflict["quantization"] = json!({ "group_size": 64, "bits": 4 });
        conflict["text_config"]["quantization"] = json!({ "group_size": 64, "bits": 8 });
        let err = Qwen35Config::from_json(&conflict).unwrap_err().to_string();
        assert!(err.contains("conflicting"), "{err}");
    }

    #[test]
    fn qwen35_rejects_mislabeled_mixed_and_corrupt_stored_quantization() {
        for moe in [false, true] {
            let dir = unique_dir(if moe {
                "qwen35-corrupt-moe"
            } else {
                "qwen35-corrupt-dense"
            });
            let (dense_tensors, dense_json) = tiny_qwen35(moe);
            let dense_weights = Weights::from_map(dense_tensors.iter().cloned().collect());

            let mut mislabeled_json = dense_json.clone();
            let q4 = json!({ "group_size": 64, "bits": 4 });
            mislabeled_json["quantization"] = q4.clone();
            mislabeled_json["text_config"]["quantization"] = q4;
            let mislabeled_cfg = Qwen35Config::from_json(&mislabeled_json).unwrap();
            let err = qwen35_load_error(
                Qwen35Model::from_weights_with(
                    &dense_weights,
                    "model.language_model",
                    mislabeled_cfg,
                    None,
                ),
                "mislabeled dense snapshot must fail",
            )
            .to_string();
            assert!(
                err.contains("incomplete"),
                "dense snapshot must not be mislabeled: {err}"
            );

            write_snapshot(
                &dir,
                dense_tensors,
                dense_json.clone(),
                &SnapshotTokenizer::default(),
                Some(QuantSpec::q4()),
            )
            .unwrap();
            let stored_json: Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                    .unwrap();
            let stored_cfg = Qwen35Config::from_json(&stored_json).unwrap();
            let packed = Weights::from_dir(&dir).unwrap().into_map();
            let base = if moe {
                "model.language_model.layers.0.mlp.experts.0.gate_proj"
            } else {
                "model.language_model.layers.0.mlp.gate_proj"
            };

            let no_config = Qwen35Config::from_json(&dense_json).unwrap();
            let err = qwen35_load_error(
                Qwen35Model::from_weights_with(
                    &Weights::from_map(packed.clone()),
                    "model.language_model",
                    no_config,
                    None,
                ),
                "packed parts without config must fail",
            )
            .to_string();
            assert!(err.contains("no `quantization` block"), "{err}");

            let err = qwen35_load_error(
                Qwen35Model::from_weights_with(
                    &Weights::from_map(packed.clone()),
                    "model.language_model",
                    stored_cfg.clone(),
                    Some(QuantSpec::q4()),
                ),
                "stored and load-time quantization must conflict",
            )
            .to_string();
            assert!(err.contains("cannot combine"), "{err}");

            for missing in ["scales", "biases"] {
                let mut corrupt = packed.clone();
                corrupt.remove(&format!("{base}.{missing}"));
                let err = qwen35_load_error(
                    Qwen35Model::from_weights_with(
                        &Weights::from_map(corrupt),
                        "model.language_model",
                        stored_cfg.clone(),
                        None,
                    ),
                    "incomplete packed projection must fail",
                )
                .to_string();
                assert!(err.contains("incomplete") && err.contains(missing), "{err}");
            }

            let mut corrupt_shape = packed;
            corrupt_shape.insert(
                format!("{base}.scales"),
                Array::zeros::<f32>(&[1, 1]).unwrap(),
            );
            let err = qwen35_load_error(
                Qwen35Model::from_weights_with(
                    &Weights::from_map(corrupt_shape),
                    "model.language_model",
                    stored_cfg,
                    None,
                ),
                "invalid packed shapes must fail",
            )
            .to_string();
            assert!(err.contains("invalid part shapes"), "{err}");
        }
    }

    /// Everything the llama-family loader would quantize on load but this writer leaves dense must
    /// be flagged; everything the loader deliberately keeps dense must not be.
    #[test]
    fn unrecognized_projection_net_flags_uncovered_keys_only() {
        let m = Array::zeros::<f32>(&[64, 64]).unwrap(); // 2-D matmul operand
        let v = Array::zeros::<f32>(&[64]).unwrap(); // 1-D vector
        let stacked = Array::zeros::<f32>(&[4, 128, 64]).unwrap(); // stacked experts
        for (k, a) in [
            ("model.layers.0.self_attn.w_qkv.weight", &m), // unknown layout
            ("model.layers.0.mlp.experts.w1.weight", &stacked), // future stacked-expert layout
        ] {
            assert!(is_unrecognized_projection(k, a), "{k} must be refused");
        }
        for (k, a) in [
            ("model.layers.0.self_attn.q_norm.weight", &v),
            ("model.layers.0.self_attn.q_a_layernorm.weight", &v),
            ("model.layers.0.mlp.gate.weight", &m), // MoE router
            ("model.layers.0.mlp.shared_expert_gate.weight", &m),
            ("model.layers.0.self_attn.q_proj.bias", &v),
            ("model.layers.0.input_layernorm.weight", &v),
            (
                "vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.weight",
                &m,
            ),
            ("model.visual.blocks.0.mlp.linear_fc1.weight", &m),
        ] {
            assert!(!is_unrecognized_projection(k, a), "{k} must not be flagged");
        }
    }

    /// Dense write: every tensor reloads bit-identical and config carries no quantization block.
    #[test]
    fn dense_write_round_trips_bit_identical() {
        let dir = unique_dir("dense");
        let (tensors, config) = tiny_model();
        let original: HashMap<String, Vec<u8>> = tensors
            .iter()
            .map(|(k, a)| (k.clone(), bytes_of(a)))
            .collect();

        let report =
            write_snapshot(&dir, tensors, config, &SnapshotTokenizer::default(), None).unwrap();
        assert_eq!(report.quantized, None);

        let reloaded = Weights::from_dir(&dir).unwrap();
        assert_eq!(reloaded.len(), original.len(), "tensor count preserved");
        for (k, want) in &original {
            let got = bytes_of(reloaded.require(k).unwrap());
            assert_eq!(&got, want, "tensor {k} must reload bit-identical");
        }
        // No quantization block was added.
        assert_eq!(ModelConfig::from_dir(&dir).unwrap().quantization, None);
    }

    /// Quantized write: projections expand to weight/scales/biases, config gains the quantization
    /// block, and the snapshot loads through the loader's pre-quantized branch and runs a forward.
    #[test]
    fn quantized_write_loads_through_prequantized_branch() {
        let dir = unique_dir("q8");
        let (tensors, config) = tiny_model();
        let spec = QuantSpec::q8();

        let report = write_snapshot(
            &dir,
            tensors,
            config,
            &SnapshotTokenizer::default(),
            Some(spec),
        )
        .unwrap();
        assert_eq!(report.quantized, Some(spec));
        assert_eq!(report.quantized_projections, 14, "2 layers × 7 projections");

        let w = Weights::from_dir(&dir).unwrap();
        // A projection was stored as packed parts; a dense tensor was not.
        let base = "model.layers.0.self_attn.q_proj";
        assert!(w.contains(&format!("{base}.weight")));
        assert!(w.contains(&format!("{base}.scales")));
        assert!(w.contains(&format!("{base}.biases")));
        assert!(
            !w.contains("model.embed_tokens.scales"),
            "embeddings stay dense"
        );

        let cfg = ModelConfig::from_dir(&dir).unwrap();
        assert_eq!(
            cfg.quantization,
            Some(spec),
            "config carries quantization block"
        );

        // Loads through `from_weights` (no load-time quant) as a quantized model and runs.
        let model = CausalLm::from_weights(&w, "", cfg).unwrap();
        assert!(model.is_quantized(), "snapshot must load as quantized");
    }

    /// The HF leaf: a dense source dir written through with `None` reloads bit-identical, and the
    /// tokenizer files pass through verbatim.
    #[test]
    fn hf_dense_passthrough_round_trips() {
        let src = unique_dir("hf-src");
        let out = unique_dir("hf-out");
        std::fs::create_dir_all(&src).unwrap();

        let (tensors, config) = tiny_model();
        let original: HashMap<String, Vec<u8>> = tensors
            .iter()
            .map(|(k, a)| (k.clone(), bytes_of(a)))
            .collect();
        std::fs::write(
            src.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();
        std::fs::write(src.join("tokenizer.json"), "{\"tok\":true}").unwrap();
        std::fs::write(src.join("tokenizer_config.json"), "{\"cfg\":true}").unwrap();
        for name in SNAPSHOT_SIDECARS {
            std::fs::write(src.join(name), format!("sidecar {name}")).unwrap();
        }
        std::fs::write(src.join("README.md"), "not read by the loader").unwrap();
        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, a)| (k.as_str(), a)).collect();
        Array::save_safetensors(refs, None, src.join("model.safetensors")).unwrap();

        let report = write_hf_snapshot(&src, &out, None).unwrap();
        // Every file the loader reads besides config/tokenizer/weights is copied verbatim
        // (sc-24446: a snapshot without `generation_config.json` loses the generation EOS set).
        for name in SNAPSHOT_SIDECARS {
            assert_eq!(
                std::fs::read_to_string(out.join(name)).unwrap(),
                format!("sidecar {name}"),
                "{name} copied verbatim"
            );
        }
        assert!(
            !out.join("README.md").exists(),
            "only loader-read files are copied"
        );
        assert_eq!(report.quantized, None);

        let reloaded = Weights::from_dir(&out).unwrap();
        for (k, want) in &original {
            assert_eq!(
                &bytes_of(reloaded.require(k).unwrap()),
                want,
                "tensor {k} bit-identical"
            );
        }
        // Tokenizer files copied verbatim.
        assert_eq!(
            std::fs::read_to_string(out.join("tokenizer.json")).unwrap(),
            "{\"tok\":true}"
        );
        assert_eq!(
            std::fs::read_to_string(out.join("tokenizer_config.json")).unwrap(),
            "{\"cfg\":true}"
        );
        assert_eq!(ModelConfig::from_dir(&out).unwrap().quantization, None);
    }

    /// The HF leaf with quantization: source dir → quantized snapshot loads as quantized and runs.
    #[test]
    fn hf_quantized_loads_as_quantized() {
        let src = unique_dir("hfq-src");
        let out = unique_dir("hfq-out");
        std::fs::create_dir_all(&src).unwrap();

        let (tensors, config) = tiny_model();
        std::fs::write(
            src.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();
        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, a)| (k.as_str(), a)).collect();
        Array::save_safetensors(refs, None, src.join("model.safetensors")).unwrap();

        let report = write_hf_snapshot(&src, &out, Some(QuantSpec::q4())).unwrap();
        assert_eq!(report.quantized, Some(QuantSpec::q4()));

        let cfg = ModelConfig::from_dir(&out).unwrap();
        assert_eq!(cfg.quantization, Some(QuantSpec::q4()));
        let model = CausalLm::from_weights(&Weights::from_dir(&out).unwrap(), "", cfg).unwrap();
        assert!(model.is_quantized());
    }

    fn assert_bit_equal(key: &str, got: &Array, expected: &Array) {
        assert_eq!(got.shape(), expected.shape(), "{key}: shape");
        assert_eq!(got.dtype(), expected.dtype(), "{key}: dtype");
        let same = mlx_rs::ops::eq(got, expected)
            .and_then(|m| m.all(None))
            .and_then(|a| a.try_item::<bool>());
        assert!(matches!(same, Ok(true)), "{key}: values differ ({same:?})");
    }

    /// sc-24245: the quantize-prepare path reads each projection's source bytes on the CPU and
    /// evaluates its packed triple before returning, instead of leaving `Load → cast → quantize`
    /// lazy for `save_safetensors` to evaluate as one GPU graph waiting on the disk.
    ///
    /// MUTATION: drop the `eval_pending_loads`/`eval` from `read_then_cast` and the triple `eval`
    /// from `push_quantized`, and the truncated source makes the outputs unreadable — RED.
    #[test]
    fn quantize_prepare_reads_the_source_before_returning() {
        let src = unique_dir("lazy-src");
        std::fs::create_dir_all(&src).unwrap();
        let path = src.join("model.safetensors");
        let mut rng = SplitMix64::new(0x24245);
        let dense = randn(&[128, 64], &mut rng);
        Array::save_safetensors([("m.q_proj.weight", &dense)], None, &path).unwrap();
        let spec = QuantSpec::q4();
        let eager = QuantizedLinear::quantize(
            &dense.as_dtype(STORE_DTYPE).unwrap(),
            spec.group_size,
            spec.bits,
            None,
        )
        .unwrap();

        let lazy = Weights::from_file(&path).unwrap().into_map();
        let mut out = Vec::new();
        let w = read_then_cast(&lazy["m.q_proj.weight"]).unwrap();
        push_quantized(&mut out, "m.q_proj", &w, spec).unwrap();
        drop((w, lazy));
        // Nothing downstream has evaluated yet: pull the bytes out from under any deferred read.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();

        let got: HashMap<_, _> = out.into_iter().collect();
        assert_bit_equal("weight", &got["m.q_proj.weight"], &eager.weight);
        assert_bit_equal("scales", &got["m.q_proj.scales"], &eager.scales);
        assert_bit_equal("biases", &got["m.q_proj.biases"], &eager.biases);
    }

    /// The HF prepare leaf end to end over a lazily loaded tiny snapshot: every projection is
    /// stored as exactly the packed triple a direct bf16 → Q4 quantization produces, and every
    /// other tensor round-trips unchanged.
    #[test]
    fn hf_q4_prepare_matches_direct_quantization_and_passes_the_rest_through() {
        let src = unique_dir("hfq-direct-src");
        let out = unique_dir("hfq-direct-out");
        std::fs::create_dir_all(&src).unwrap();
        let (tensors, config) = tiny_model();
        std::fs::write(
            src.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();
        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, a)| (k.as_str(), a)).collect();
        Array::save_safetensors(refs, None, src.join("model.safetensors")).unwrap();

        let spec = QuantSpec::q4();
        let report = write_hf_snapshot(&src, &out, Some(spec)).unwrap();
        assert_eq!(report.quantized_projections, 14, "2 layers × 7 projections");

        let stored = Weights::from_dir(&out).unwrap().into_map();
        assert_eq!(stored.len(), report.num_tensors);
        for (key, dense) in &tensors {
            if is_projection(key) {
                let base = key.strip_suffix(".weight").unwrap();
                let q = QuantizedLinear::quantize(
                    &dense.as_dtype(STORE_DTYPE).unwrap(),
                    spec.group_size,
                    spec.bits,
                    None,
                )
                .unwrap();
                assert_eq!(q.weight.shape(), &[dense.shape()[0], dense.shape()[1] / 8]);
                assert_bit_equal(key, &stored[&format!("{base}.weight")], &q.weight);
                assert_bit_equal(key, &stored[&format!("{base}.scales")], &q.scales);
                assert_bit_equal(key, &stored[&format!("{base}.biases")], &q.biases);
            } else {
                assert_bit_equal(key, &stored[key], dense);
            }
        }
    }

    /// A complete tiny Phi-3 tensor set (packed `qkv_proj` + `gate_up_proj`) with matching config:
    /// hidden 64 (head_dim 32 × 2 heads, 1 kv head ⇒ qkv rows 64 + 2·32 = 128), intermediate 128
    /// (gate_up rows 256).
    fn tiny_phi3() -> (Vec<(String, Array)>, Value) {
        let (h, v, inter) = (64i32, 4i32, 128i32);
        let mut rng = SplitMix64::new(0x5EED);
        let mut t: Vec<(String, Array)> = Vec::new();
        t.push(("model.embed_tokens.weight".into(), randn(&[v, h], &mut rng)));
        t.push((
            "model.norm.weight".into(),
            Array::ones::<f32>(&[h]).unwrap(),
        ));
        t.push(("lm_head.weight".into(), randn(&[v, h], &mut rng)));
        let p = |s: &str| format!("model.layers.0.{s}");
        t.push((
            p("input_layernorm.weight"),
            Array::ones::<f32>(&[h]).unwrap(),
        ));
        t.push((
            p("post_attention_layernorm.weight"),
            Array::ones::<f32>(&[h]).unwrap(),
        ));
        t.push((p("self_attn.qkv_proj.weight"), randn(&[128, h], &mut rng)));
        t.push((p("self_attn.o_proj.weight"), randn(&[h, 64], &mut rng)));
        t.push((
            p("mlp.gate_up_proj.weight"),
            randn(&[2 * inter, h], &mut rng),
        ));
        t.push((p("mlp.down_proj.weight"), randn(&[h, inter], &mut rng)));
        let config = json!({
            "architectures": ["Phi3ForCausalLM"], "model_type": "phi3",
            "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": v,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": false,
            "eos_token_id": 99
        });
        (t, config)
    }

    /// Packed Phi-3: `qkv_proj` / `gate_up_proj` are split into the standard projections and
    /// quantized — bit-identically to the loader's own split-then-quantize load-time path — and the
    /// snapshot loads back through the loader's split-key pre-quantized branch as quantized.
    #[test]
    fn phi3_packed_projections_split_quantize_and_load() {
        let dir = unique_dir("phi3");
        let (tensors, config) = tiny_phi3();
        let qkv = tensors
            .iter()
            .find(|(k, _)| k.ends_with("self_attn.qkv_proj.weight"))
            .map(|(_, a)| a.clone())
            .unwrap();
        let spec = QuantSpec::q8();

        let report = write_snapshot(
            &dir,
            tensors,
            config,
            &SnapshotTokenizer::default(),
            Some(spec),
        )
        .unwrap();
        assert_eq!(report.quantized, Some(spec));
        assert_eq!(report.quantized_projections, 7, "q,k,v,o + gate,up,down");

        let w = Weights::from_dir(&dir).unwrap();
        // The packed keys are gone; the split projections are stored as packed quantized parts.
        assert!(!w.contains("model.layers.0.self_attn.qkv_proj.weight"));
        assert!(!w.contains("model.layers.0.mlp.gate_up_proj.weight"));
        for base in [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
        ] {
            assert!(w.contains(&format!("{base}.weight")), "{base}.weight");
            assert!(w.contains(&format!("{base}.scales")), "{base}.scales");
            assert!(w.contains(&format!("{base}.biases")), "{base}.biases");
        }

        // Mirror-the-loader check: the stored q_proj equals quantizing the loader's own split of
        // the bf16 packed tensor (identical math ⇒ snapshot-quant ≡ load-time-quant).
        let qkv_bf16 = qkv.as_dtype(STORE_DTYPE).unwrap();
        let parts = split_sections(&qkv_bf16, &[64, 96], 0).unwrap();
        let expected =
            QuantizedLinear::quantize(&parts[0], spec.group_size, spec.bits, None).unwrap();
        let stored_w = w.require("model.layers.0.self_attn.q_proj.weight").unwrap();
        assert_eq!(
            stored_w.as_slice::<u32>(),
            expected.weight.as_slice::<u32>(),
            "stored packed q_proj must equal the loader-equivalent split-then-quantize"
        );
        let f32s = |a: &Array| -> Vec<f32> {
            a.as_dtype(Dtype::Float32)
                .unwrap()
                .as_slice::<f32>()
                .to_vec()
        };
        let stored_s = w.require("model.layers.0.self_attn.q_proj.scales").unwrap();
        assert_eq!(f32s(stored_s), f32s(&expected.scales), "scales match");

        // Loads through the loader's split-key pre-quantized branch as a quantized model.
        let cfg = ModelConfig::from_dir(&dir).unwrap();
        assert_eq!(cfg.quantization, Some(spec));
        let model = CausalLm::from_weights(&Weights::from_dir(&dir).unwrap(), "", cfg).unwrap();
        assert!(
            model.is_quantized(),
            "packed snapshot must load as quantized"
        );
    }

    /// MoE expert / shared-expert and DeepSeek MLA projections are quantized (they previously fell
    /// through as silent dense), while the router and MLA norms stay dense without tripping the
    /// refusal net.
    #[test]
    fn moe_and_mla_projections_are_quantized() {
        let dir = unique_dir("moe-mla");
        let (h, inter) = (64i32, 128i32);
        let mut rng = SplitMix64::new(0xD5EE);
        let p = |s: &str| format!("model.layers.0.{s}");
        let mut t: Vec<(String, Array)> = Vec::new();
        t.push(("model.embed_tokens.weight".into(), randn(&[4, h], &mut rng)));
        for key in [
            "self_attn.q_a_proj.weight",
            "self_attn.q_b_proj.weight",
            "self_attn.kv_a_proj_with_mqa.weight",
            "self_attn.kv_b_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.experts.0.gate_proj.weight",
            "mlp.experts.0.up_proj.weight",
            "mlp.experts.1.gate_proj.weight",
            "mlp.shared_experts.gate_proj.weight",
        ] {
            t.push((p(key), randn(&[inter, h], &mut rng)));
        }
        t.push((
            p("mlp.experts.0.down_proj.weight"),
            randn(&[h, inter], &mut rng),
        ));
        t.push((
            p("self_attn.q_a_layernorm.weight"),
            Array::ones::<f32>(&[h]).unwrap(),
        ));
        t.push((p("mlp.gate.weight"), randn(&[4, h], &mut rng))); // MoE router — dense
        let config = json!({ "model_type": "deepseek_v2" });

        let report = write_snapshot(
            &dir,
            t,
            config,
            &SnapshotTokenizer::default(),
            Some(QuantSpec::q4()),
        )
        .unwrap();
        assert_eq!(report.quantized_projections, 10);

        let w = Weights::from_dir(&dir).unwrap();
        for base in [
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.q_b_proj",
            "model.layers.0.self_attn.kv_a_proj_with_mqa",
            "model.layers.0.self_attn.kv_b_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.experts.0.gate_proj",
            "model.layers.0.mlp.experts.0.up_proj",
            "model.layers.0.mlp.experts.0.down_proj",
            "model.layers.0.mlp.experts.1.gate_proj",
            "model.layers.0.mlp.shared_experts.gate_proj",
        ] {
            assert!(
                w.contains(&format!("{base}.scales")),
                "{base} must be quantized"
            );
        }
        // Router and MLA norm stay dense.
        assert!(w.contains("model.layers.0.mlp.gate.weight"));
        assert!(!w.contains("model.layers.0.mlp.gate.scales"));
        assert!(w.contains("model.layers.0.self_attn.q_a_layernorm.weight"));
        assert!(!w.contains("model.layers.0.self_attn.q_a_layernorm.scales"));
    }

    /// Projection-like keys the writer does not cover abort the write (loud refusal, never a silent
    /// mixed-tier snapshot). Dense writes of the same set still pass through fine.
    #[test]
    fn quantize_refuses_unrecognized_projection_keys() {
        let dir = unique_dir("refuse-unknown");
        let make = || {
            vec![
                (
                    "model.layers.0.self_attn.q_proj.weight".to_string(),
                    randn(&[64, 64], &mut SplitMix64::new(2)),
                ),
                (
                    "model.layers.0.linear_attn.unknown_proj.weight".to_string(),
                    randn(&[128, 64], &mut SplitMix64::new(3)),
                ),
            ]
        };
        let config = json!({ "model_type": "llama" }); // stripped config: arch gate alone won't catch it
        match write_snapshot(
            &dir,
            make(),
            config.clone(),
            &SnapshotTokenizer::default(),
            Some(QuantSpec::q8()),
        ) {
            Err(Error::Unsupported(msg)) => {
                assert!(
                    msg.contains("model.layers.0.linear_attn.unknown_proj.weight"),
                    "message lists the uncovered key: {msg}"
                );
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
        assert!(!dir.exists(), "a refused quantize must write nothing");

        // The same tensor set writes fine dense.
        let report =
            write_snapshot(&dir, make(), config, &SnapshotTokenizer::default(), None).unwrap();
        assert_eq!(report.quantized, None);
        assert_eq!(report.quantized_projections, 0);
    }

    /// A recognized projection suffix with a future stacked-expert layout must fail before the
    /// rank-2 quantizer, naming the offending key and shape, and must not create a partial snapshot.
    #[test]
    fn quantize_refuses_rank_three_recognized_projection() {
        let dir = unique_dir("refuse-rank-three-projection");
        let key = "model.layers.0.mlp.experts.gate_proj.weight";
        let tensors = vec![(key.to_string(), Array::zeros::<f32>(&[4, 128, 64]).unwrap())];
        let config = json!({ "model_type": "llama" });

        match write_snapshot(
            &dir,
            tensors,
            config,
            &SnapshotTokenizer::default(),
            Some(QuantSpec::q4()),
        ) {
            Err(Error::Unsupported(msg)) => {
                assert!(msg.contains(key), "message names the key: {msg}");
                assert!(
                    msg.contains("[4, 128, 64]"),
                    "message gives the shape: {msg}"
                );
                assert!(
                    msg.contains("rank 3"),
                    "message gives the actual rank: {msg}"
                );
                assert!(
                    msg.contains("rank-2"),
                    "message gives the expected rank: {msg}"
                );
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
        assert!(!dir.exists(), "a refused quantize must write nothing");
    }

    /// Packed projections share the same rank guard; malformed packed shapes must be rejected
    /// before the split logic indexes rows or invokes the rank-2 quantizer.
    #[test]
    fn quantize_refuses_rank_three_packed_projection() {
        let dir = unique_dir("refuse-rank-three-packed");
        let key = "model.layers.0.mlp.gate_up_proj.weight";
        let tensors = vec![(key.to_string(), Array::zeros::<f32>(&[2, 128, 64]).unwrap())];
        let (_, config) = tiny_phi3();

        match write_snapshot(
            &dir,
            tensors,
            config,
            &SnapshotTokenizer::default(),
            Some(QuantSpec::q4()),
        ) {
            Err(Error::Unsupported(msg)) => {
                assert!(msg.contains(key), "message names the key: {msg}");
                assert!(
                    msg.contains("[2, 128, 64]"),
                    "message gives the shape: {msg}"
                );
                assert!(
                    msg.contains("rank 3"),
                    "message gives the actual rank: {msg}"
                );
                assert!(
                    msg.contains("rank-2"),
                    "message gives the expected rank: {msg}"
                );
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
        assert!(!dir.exists(), "a refused quantize must write nothing");
    }

    /// A quantize request that matches no projections at all is refused — the report must never
    /// claim `quantized` for a snapshot that is entirely dense.
    #[test]
    fn quantize_refuses_zero_projection_coverage() {
        let dir = unique_dir("refuse-zero");
        let t = vec![(
            "model.embed_tokens.weight".to_string(),
            Array::zeros::<f32>(&[4, 64]).unwrap(),
        )];
        let config = json!({ "model_type": "llama" });
        match write_snapshot(
            &dir,
            t,
            config,
            &SnapshotTokenizer::default(),
            Some(QuantSpec::q4()),
        ) {
            Err(Error::Unsupported(msg)) => {
                assert!(msg.contains("no attention/MLP projection"), "{msg}");
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
        assert!(!dir.exists(), "a refused quantize must write nothing");
    }

    /// Drop-regression for this suite's fixture helper: the guarded root — the writer's output dir
    /// *and* the staging sibling allocated next to it — leaves with the value. Flip
    /// [`Fixture::new`]'s builder to `disable_cleanup(true)` and this goes RED.
    #[test]
    fn snapshot_fixture_is_self_removing() {
        let fixture = unique_dir("guard");
        write_snapshot(
            &fixture,
            [(
                "model.embed_tokens.weight".to_string(),
                Array::zeros::<f32>(&[4, 64]).unwrap(),
            )],
            json!({ "model_type": "llama" }),
            &SnapshotTokenizer::default(),
            None,
        )
        .unwrap();
        assert!(
            fixture.join("model.safetensors").is_file(),
            "fixture did not receive a snapshot to clean up"
        );
        assert_fixture_is_a_guarded_entry(fixture);
    }

    /// Raw little-endian bytes of an array's values, for bit-identity checks (dtype preserved).
    fn bytes_of(a: &Array) -> Vec<u8> {
        // Compare in the stored dtype without converting: read the f32 view is lossy for bf16, so
        // round-trip through the array's own element bytes via safetensors-equivalent f32 cast only
        // when float — here all tiny-model tensors are f32, so a direct f32 slice is exact.
        a.as_slice::<f32>()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect()
    }

    /// SW-7201: [`tiny_qwen35_mtp`] plus a vision-tower matrix, written as a fully quantized tier.
    fn write_full_tier(label: &str, spec: QuantSpec) -> (Fixture, SnapshotReport) {
        let dir = unique_dir(label);
        let (mut tensors, config) = tiny_qwen35_mtp(false);
        let mut rng = SplitMix64::new(0x7201);
        tensors.push((
            "model.visual.blocks.0.attn.qkv.weight".into(),
            randn(&[192, 64], &mut rng),
        ));
        let report = write_snapshot_tier(
            &dir,
            tensors,
            config,
            &SnapshotTokenizer::default(),
            Some(spec),
            true,
        )
        .unwrap();
        (dir, report)
    }

    /// SW-7201: a fully quantized tier stores `lm_head`, `embed_tokens` and every `in_proj_a` /
    /// `in_proj_b` at 8 bits beside the body; the vision tower stays dense and the MTP head is
    /// stored as in the plain tier. Under a 4-bit body each of those tensors gets its own
    /// mlx-lm-keyed `quantization` entry (top level and `text_config`); under an 8-bit body the
    /// block stays the plain one. The tier loads (constructor only, no forward).
    #[test]
    fn full_tier_stores_every_language_matrix_and_names_mixed_formats() {
        let remaining = [
            "lm_head",
            "model.language_model.embed_tokens",
            "model.language_model.layers.0.linear_attn.in_proj_a",
            "model.language_model.layers.0.linear_attn.in_proj_b",
            "model.language_model.layers.1.linear_attn.in_proj_a",
            "model.language_model.layers.1.linear_attn.in_proj_b",
            "model.language_model.layers.2.linear_attn.in_proj_a",
            "model.language_model.layers.2.linear_attn.in_proj_b",
        ];
        for spec in [QuantSpec::q4(), QuantSpec::q8()] {
            let (dir, report) = write_full_tier(&format!("full-q{}", spec.bits), spec);
            assert_eq!(report.quantized_remaining, remaining.len());
            assert_eq!(
                report.quantized_projections,
                25 + 8,
                "body + MTP fc, attention, MLP"
            );
            let stored = Weights::from_dir(&dir).unwrap();
            let words = |stem: &str| stored.get(&format!("{stem}.weight")).unwrap().shape()[1];
            for stem in remaining {
                for part in ["scales", "biases"] {
                    assert!(stored.contains(&format!("{stem}.{part}")), "{stem}.{part}");
                }
                assert_eq!(words(stem), 64 * 8 / 32, "{stem} is 8-bit");
            }
            assert_eq!(
                words("model.language_model.layers.0.linear_attn.in_proj_qkv"),
                64 * spec.bits / 32,
                "the body keeps its own bits"
            );
            assert!(stored.contains("mtp.fc.scales"));
            assert!(!stored.contains("model.visual.blocks.0.attn.qkv.scales"));

            let json: Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                    .unwrap();
            for block in [&json["quantization"], &json["text_config"]["quantization"]] {
                let entries = block.as_object().unwrap();
                assert_eq!(entries["bits"], spec.bits);
                if spec.bits == 8 {
                    assert_eq!(entries.len(), 2, "an int8 tier needs no per-module entry");
                    continue;
                }
                assert_eq!(entries.len(), 2 + remaining.len());
                for path in [
                    "language_model.lm_head",
                    "language_model.model.embed_tokens",
                    "language_model.model.layers.2.linear_attn.in_proj_b",
                ] {
                    assert_eq!(block[path], json!({"group_size": 64, "bits": 8}), "{path}");
                }
            }
            let cfg = Qwen35Config::from_json(&json).unwrap();
            assert_eq!(cfg.quantization, Some(spec));
            for stem in remaining {
                assert_eq!(cfg.stored_spec(stem), Some(QuantSpec::q8()), "{stem}");
            }
            assert_eq!(
                cfg.stored_spec("model.language_model.layers.3.self_attn.q_proj"),
                Some(spec)
            );
            let model = Qwen35Model::from_weights_with(&stored, "model.language_model", cfg, None)
                .unwrap_or_else(|e| panic!("q{}: the full tier must load: {e}", spec.bits));
            assert!(model.is_quantized());
            assert!(model.has_mtp());
        }
    }

    /// SW-7201: a fully quantized tier is a Qwen3.5 format and needs a body format.
    #[test]
    fn full_tier_refuses_other_architectures_and_a_dense_body() {
        let (tensors, config) = tiny_model();
        let err = write_snapshot_tier(
            &unique_dir("full-llama"),
            tensors,
            config,
            &SnapshotTokenizer::default(),
            Some(QuantSpec::q8()),
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("qwen3_5"), "{err}");
        let (tensors, config) = tiny_qwen35(false);
        let err = write_snapshot_tier(
            &unique_dir("full-dense"),
            tensors,
            config,
            &SnapshotTokenizer::default(),
            None,
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("body format"), "{err}");
    }

    /// SW-7201: a 4-bit tier whose config lost its per-module entries reads its 8-bit embedding
    /// at the wrong width; the loader names the disagreement instead of failing in a norm.
    #[test]
    fn a_mixed_tier_without_its_entries_is_refused_by_width() {
        let (dir, _) = write_full_tier("full-q4-bare", QuantSpec::q4());
        let mut json: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let bare = json!({"group_size": 64, "bits": 4});
        json["quantization"] = bare.clone();
        json["text_config"]["quantization"] = bare;
        let cfg = Qwen35Config::from_json(&json).unwrap();
        let err = Qwen35Model::from_weights_with(
            &Weights::from_dir(&dir).unwrap(),
            "model.language_model",
            cfg,
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("stored quantized `model.language_model.embed_tokens`"),
            "{err}"
        );
    }

    /// SW-7201: per-module `quantization` entries are keyed as mlx-lm keys modules — a VLM's
    /// `language_model.model.*` / `language_model.lm_head`, a text-only config's own stems — and
    /// read back to checkpoint stems; nested and top-level entries must agree; a malformed entry
    /// or entries without a default format are refused.
    #[test]
    fn qwen35_config_reads_per_module_quantization_entries() {
        use crate::models::qwen35::mlx_lm_module_path;
        for (stem, vlm, path) in [
            ("lm_head", true, "language_model.lm_head"),
            (
                "model.language_model.embed_tokens",
                true,
                "language_model.model.embed_tokens",
            ),
            ("model.embed_tokens", false, "model.embed_tokens"),
        ] {
            assert_eq!(mlx_lm_module_path(stem, vlm), path);
        }
        let (_, base) = tiny_qwen35(false);
        let with = |top: Value, nested: Value| {
            let mut config = base.clone();
            config["quantization"] = top;
            config["text_config"]["quantization"] = nested;
            Qwen35Config::from_json(&config)
        };
        let block = json!({
            "group_size": 64, "bits": 4, "mode": "affine",
            "language_model.lm_head": {"group_size": 64, "bits": 8},
            "language_model.model.layers.0.linear_attn.in_proj_a": false,
        });
        let cfg = with(block.clone(), block.clone()).unwrap();
        assert_eq!(cfg.stored_spec("lm_head"), Some(QuantSpec::q8()));
        assert_eq!(
            cfg.stored_spec("model.language_model.layers.0.linear_attn.in_proj_a"),
            Some(QuantSpec::q4())
        );
        assert_eq!(cfg.quantization_overrides.len(), 1);
        let other = json!({
            "group_size": 64, "bits": 4,
            "language_model.model.embed_tokens": {"group_size": 64, "bits": 8},
        });
        assert!(with(block.clone(), other).is_err(), "conflicting entries");
        let bad = json!({"group_size": 64, "bits": 4, "language_model.lm_head": 8});
        assert!(with(bad.clone(), bad).is_err(), "malformed entry");

        let mut text_only = base["text_config"].clone();
        text_only["quantization"] = json!({
            "group_size": 64, "bits": 4,
            "lm_head": {"group_size": 64, "bits": 8},
        });
        let cfg = Qwen35Config::from_json(&text_only).unwrap();
        assert_eq!(cfg.stored_spec("lm_head"), Some(QuantSpec::q8()));
        text_only["quantization"] = json!({"lm_head": {"group_size": 64, "bits": 8}});
        assert!(Qwen35Config::from_json(&text_only).is_err(), "no default");
    }

    /// SW-7201 (AC2 on the tiny fixture): each fully quantized tier decodes like the plain tier of
    /// the same body bits — its logits stay within a small fraction of the plain tier's range, and
    /// at every prompt position the greedy token agrees unless the plain tier's top two are
    /// nearer than the logit difference between the tiers (a near-tie).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn qwen35_full_tiers_decode_like_the_plain_tier() {
        for spec in [QuantSpec::q4(), QuantSpec::q8()] {
            let (full_dir, _) = write_full_tier(&format!("decode-full-q{}", spec.bits), spec);
            let plain_dir = unique_dir(&format!("decode-plain-q{}", spec.bits));
            let (tensors, config) = tiny_qwen35_mtp(false);
            write_snapshot(
                &plain_dir,
                tensors,
                config,
                &SnapshotTokenizer::default(),
                Some(spec),
            )
            .unwrap();
            let load = |dir: &Path| {
                let json: Value = serde_json::from_str(
                    &std::fs::read_to_string(dir.join("config.json")).unwrap(),
                )
                .unwrap();
                Qwen35Model::from_weights_with(
                    &Weights::from_dir(dir).unwrap(),
                    "model.language_model",
                    Qwen35Config::from_json(&json).unwrap(),
                    None,
                )
                .unwrap()
            };
            let (full, plain) = (load(&full_dir), load(&plain_dir));
            let ids = Array::from_slice(&[1i32, 5, 2, 7, 3, 0, 6, 4], &[1, 8]);
            let logits = |model: &Qwen35Model| {
                let out = model.forward(&ids, &mut model.new_cache(), 0).unwrap();
                out.as_dtype(Dtype::Float32)
                    .unwrap()
                    .as_slice::<f32>()
                    .to_vec()
            };
            let (full_logits, plain_logits) = (logits(&full), logits(&plain));
            assert!(full_logits.iter().all(|v| v.is_finite()));
            let diff = full_logits
                .iter()
                .zip(&plain_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let range = plain_logits.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(
                diff <= 0.1 * range,
                "q{}: full/plain logit difference {diff} vs range {range}",
                spec.bits
            );
            let vocab = 8;
            for (pos, (f, p)) in full_logits
                .chunks(vocab)
                .zip(plain_logits.chunks(vocab))
                .enumerate()
            {
                let argmax = |row: &[f32]| {
                    (0..row.len())
                        .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                        .unwrap()
                };
                if argmax(f) != argmax(p) {
                    let mut sorted = p.to_vec();
                    sorted.sort_by(|a, b| b.total_cmp(a));
                    assert!(
                        sorted[0] - sorted[1] <= 2.0 * diff,
                        "q{} position {pos}: greedy tokens differ outside a near-tie",
                        spec.bits
                    );
                }
            }
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED snapshot::tests::qwen35_full_tiers_decode_like_the_plain_tier");
    }

    fn copy_gemma4_fixture(src: &Path, dst: &Path, moe_inter: Option<i32>, untie_head: bool) {
        std::fs::create_dir_all(dst).unwrap();
        let mut cfg: Value =
            serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap())
                .unwrap();
        if let Some(mi) = moe_inter {
            cfg["text_config"]["moe_intermediate_size"] = json!(mi);
        }
        if untie_head {
            cfg["tie_word_embeddings"] = json!(false);
            cfg["text_config"]["tie_word_embeddings"] = json!(false);
        }
        std::fs::write(dst.join("config.json"), cfg.to_string()).unwrap();
        for sidecar in [
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "processor_config.json",
        ] {
            let p = src.join(sidecar);
            if p.is_file() {
                std::fs::copy(p, dst.join(sidecar)).unwrap();
            }
        }
        let mut raw = Weights::from_file(src.join("model.safetensors"))
            .unwrap()
            .into_map();
        if let Some(mi) = moe_inter {
            let cur_mi = 16;
            let copies = (mi / cur_mi) as usize;
            let keys: Vec<String> = raw.keys().cloned().collect();
            for key in keys {
                if key.ends_with(".experts.gate_up_proj") {
                    let arr = raw.remove(&key).unwrap();
                    let cur = arr.shape()[1] / 2;
                    let gate = mlx_rs::ops::indexing::IndexOp::index(&arr, (.., ..cur, ..));
                    let up = mlx_rs::ops::indexing::IndexOp::index(&arr, (.., cur.., ..));
                    let gates: Vec<Array> = vec![gate; copies];
                    let ups: Vec<Array> = vec![up; copies];
                    let g_cat = concatenate_axis(&gates.iter().collect::<Vec<_>>(), 1).unwrap();
                    let u_cat = concatenate_axis(&ups.iter().collect::<Vec<_>>(), 1).unwrap();
                    raw.insert(key, concatenate_axis(&[&g_cat, &u_cat], 1).unwrap());
                } else if key.ends_with(".experts.down_proj") {
                    let arr = raw.remove(&key).unwrap();
                    let downs: Vec<Array> = vec![arr; copies];
                    raw.insert(
                        key,
                        concatenate_axis(&downs.iter().collect::<Vec<_>>(), 2).unwrap(),
                    );
                }
            }
        }
        if untie_head {
            let emb = raw["model.language_model.embed_tokens.weight"].clone();
            raw.insert("lm_head.weight".to_string(), emb);
        }
        materialize_outputs(
            &raw.iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        Array::save_safetensors(
            raw.iter().map(|(k, v)| (k.as_str(), v)),
            None,
            dst.join("model.safetensors"),
        )
        .unwrap();
    }

    fn read_safetensors_header_json(path: &Path) -> Value {
        use std::io::Read;
        let mut f = std::fs::File::open(path).unwrap();
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).unwrap();
        let n = u64::from_le_bytes(len_buf) as usize;
        let mut hdr = vec![0u8; n];
        f.read_exact(&mut hdr).unwrap();
        serde_json::from_slice(&hdr).unwrap()
    }

    /// SW-7410 AC1 + E7/E9 (MLX): prepared `q4` and `q8` snapshots of BOTH Gemma 4 31B dense and
    /// 26B-A4B MoE store 8-bit `embed_tokens` (+ untied `lm_head`), BF16 `vision_tower` &
    /// `embed_vision`, dense BF16 `router.proj.weight`/norms/scalars, and 4/8-bit body linears +
    /// 3-D stacked experts, and load into `LlamaProvider` without quantizing at load.
    #[test]
    fn gemma4_31b_and_26b_prepare_q4_and_q8_and_load_without_requantizing() {
        let testdata = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/gemma4"));
        let tiny_31b = testdata.join("tiny_31b");
        let tiny_26b = testdata.join("tiny_26b_moe");
        let aligned_26b = unique_dir("gemma4-26b-aligned");
        copy_gemma4_fixture(&tiny_26b, &aligned_26b, Some(64), false);

        // Unaligned 26B fixture (`moe_intermediate_size=16`, not divisible by group_size=64) refuses cleanly.
        let bad_out = unique_dir("gemma4-26b-unaligned-out");
        let _ = std::fs::remove_dir_all(&bad_out);
        let unaligned_err = crate::prepare::prepare(&core_llm::PrepareSpec::quantized(
            &tiny_26b,
            &bad_out,
            core_llm::Quantize::Q4,
        ))
        .unwrap_err();
        assert!(
            unaligned_err.to_string().contains("group_size"),
            "{unaligned_err}"
        );
        assert!(!bad_out.exists());

        // Real Google & huihui configs parse identically (build-agnostic, E9) and all dim widths divide 64.
        for (google, huihui) in [
            ("google_31b_config.json", "huihui_31b_config.json"),
            ("google_26b_config.json", "huihui_26b_config.json"),
        ] {
            let g_json: Value =
                serde_json::from_str(&std::fs::read_to_string(testdata.join(google)).unwrap())
                    .unwrap();
            let h_json: Value =
                serde_json::from_str(&std::fs::read_to_string(testdata.join(huihui)).unwrap())
                    .unwrap();
            let g_cfg = ModelConfig::from_json(&g_json).unwrap();
            let h_cfg = ModelConfig::from_json(&h_json).unwrap();
            assert_eq!(g_cfg, h_cfg, "{google} vs {huihui} must parse identically");
            assert_eq!(g_cfg.hidden_size % 64, 0);
            assert_eq!(g_cfg.intermediate_size % 64, 0);
            if let Some(moe) = g_cfg.gemma4_moe() {
                assert_eq!(moe.moe_intermediate_size % 64, 0);
            }
        }

        // Dense passthrough returns source untouched.
        let dense_out = unique_dir("gemma4-dense-pass");
        let _ = std::fs::remove_dir_all(&dense_out);
        let passthrough =
            crate::prepare::prepare(&core_llm::PrepareSpec::dense(&tiny_31b, &dense_out)).unwrap();
        assert!(passthrough.passthrough && passthrough.out_dir == tiny_31b && !dense_out.exists());

        // Prepare untied-head variant + tied 31B and aligned 26B in Q4 and Q8.
        let untied_31b = unique_dir("gemma4-31b-untied");
        copy_gemma4_fixture(&tiny_31b, &untied_31b, None, true);

        for (label, src, is_moe, untied) in [
            ("31b", tiny_31b.as_path(), false, false),
            ("31b-untied", &*untied_31b, false, true),
            ("26b", &*aligned_26b, true, false),
        ] {
            for quant in [core_llm::Quantize::Q4, core_llm::Quantize::Q8] {
                let body_bits = match quant {
                    core_llm::Quantize::Q4 => 4,
                    core_llm::Quantize::Q8 => 8,
                    _ => unreachable!(),
                };
                let out = unique_dir(&format!("gemma4-{label}-q{body_bits}"));
                let _ = std::fs::remove_dir_all(&out);
                let report =
                    crate::prepare::prepare(&core_llm::PrepareSpec::quantized(src, &out, quant))
                        .unwrap();
                assert!(!report.passthrough);
                assert!(out.join("processor_config.json").is_file());
                let hdr = read_safetensors_header_json(&out.join("model.safetensors"));

                // Embedding (and untied head) MUST be 8-bit in BOTH Q4 and Q8.
                for vocab_base in std::iter::once("model.language_model.embed_tokens")
                    .chain(untied.then_some("lm_head"))
                {
                    let w = &hdr[&format!("{vocab_base}.weight")];
                    let s = &hdr[&format!("{vocab_base}.scales")];
                    let b = &hdr[&format!("{vocab_base}.biases")];
                    assert_eq!(w["dtype"], "U32", "{label} q{body_bits} {vocab_base}");
                    assert_eq!(s["dtype"], "BF16", "{label} q{body_bits} {vocab_base}");
                    assert_eq!(b["dtype"], "BF16", "{label} q{body_bits} {vocab_base}");
                    let cols = w["shape"][1].as_i64().unwrap();
                    let groups = s["shape"][1].as_i64().unwrap();
                    assert_eq!(
                        cols * 32 / (groups * 64),
                        8,
                        "{vocab_base} must be 8-bit even in Q4"
                    );
                }

                // Vision encoder & projector stay dense BF16 in every tier.
                for vis_key in [
                    "model.embed_vision.embedding_projection.weight",
                    "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
                    "model.vision_tower.patch_embedder.input_proj.weight",
                ] {
                    assert_eq!(hdr[vis_key]["dtype"], "BF16", "{vis_key} must stay BF16");
                    let stem = vis_key.strip_suffix(".weight").unwrap_or(vis_key);
                    assert!(
                        hdr.get(format!("{stem}.scales")).is_none(),
                        "{vis_key} must not quantize"
                    );
                }

                // Body linear matches tier bits.
                let q_proj = &hdr["model.language_model.layers.0.self_attn.q_proj.weight"];
                let q_scales = &hdr["model.language_model.layers.0.self_attn.q_proj.scales"];
                assert_eq!(q_proj["dtype"], "U32");
                assert_eq!(
                    q_proj["shape"][1].as_i64().unwrap() * 32
                        / (q_scales["shape"][1].as_i64().unwrap() * 64),
                    body_bits
                );

                // Norms, layer_scalar, and MoE routers/scales stay dense BF16; 3-D stacked experts match tier bits.
                assert_eq!(
                    hdr["model.language_model.layers.0.layer_scalar"]["dtype"],
                    "BF16"
                );
                assert_eq!(
                    hdr["model.language_model.layers.0.input_layernorm.weight"]["dtype"],
                    "BF16"
                );
                if is_moe {
                    for dense_moe_key in [
                        "model.language_model.layers.0.router.proj.weight",
                        "model.language_model.layers.0.router.scale",
                        "model.language_model.layers.0.router.per_expert_scale",
                    ] {
                        assert_eq!(
                            hdr[dense_moe_key]["dtype"], "BF16",
                            "{dense_moe_key} must stay BF16"
                        );
                        let stem = dense_moe_key
                            .strip_suffix(".weight")
                            .unwrap_or(dense_moe_key);
                        assert!(hdr.get(format!("{stem}.scales")).is_none());
                    }
                    for exp_base in [
                        "model.language_model.layers.0.experts.gate_up_proj",
                        "model.language_model.layers.0.experts.down_proj",
                    ] {
                        let ew = &hdr[&format!("{exp_base}.weight")];
                        let es = &hdr[&format!("{exp_base}.scales")];
                        let eb = &hdr[&format!("{exp_base}.biases")];
                        assert_eq!(ew["dtype"], "U32");
                        assert_eq!(es["dtype"], "BF16");
                        assert_eq!(eb["dtype"], "BF16");
                        assert_eq!(
                            ew["shape"].as_array().unwrap().len(),
                            3,
                            "{exp_base} stays 3-D stacked"
                        );
                        let ew_cols = ew["shape"][2].as_i64().unwrap();
                        let es_cols = es["shape"][2].as_i64().unwrap();
                        assert_eq!(ew_cols * 32 / (es_cols * 64), body_bits, "{exp_base} bits");
                    }
                }

                // Re-preparing an already-prepared Gemma 4 tier refuses before creating output.
                let again_out = unique_dir(&format!("gemma4-{label}-q{body_bits}-again"));
                let _ = std::fs::remove_dir_all(&again_out);
                let again = write_hf_snapshot(&out, &again_out, Some(QuantSpec::q4())).unwrap_err();
                assert!(again.to_string().contains("already quantized"), "{again}");
                assert!(!again_out.exists());

                // Load into `LlamaProvider` WITHOUT load-time `quantize` (constructor only, 0 forwards).
                let provider = crate::LlamaProvider::load(&core_llm::LoadSpec::dense(
                    out.to_string_lossy().to_string(),
                ))
                .unwrap();
                assert!(
                    provider.is_quantized(),
                    "{label} q{body_bits} must load quantized"
                );
                assert!(
                    core_llm::TextLlm::descriptor(&provider)
                        .capabilities
                        .supports_vision
                );
            }
        }
    }
}
