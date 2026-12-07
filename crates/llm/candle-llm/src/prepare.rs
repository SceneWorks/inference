//! Persisted, backend-neutral model-snapshot preparation (story 7662): the candle backend's
//! [`core_llm::SnapshotPreparerRegistration`].
//!
//! `core-llm` owns format detection, the explicit preparer registry, and dispatch (story 7659); a
//! backend supplies the *tensor work* — turn a downloaded model (an HF-safetensors snapshot directory
//! or a `*.gguf` container) into a persisted, loadable snapshot, optionally re-quantizing the
//! projections on the way out. This is candle's peer of the mlx-llm impl: candle already passes
//! `core-llm` conformance, so a working preparer here de-provisionalizes the *convert+quantize* seam
//! across a second backend.
//!
//! # What it writes
//! A prepared snapshot is the HF shape [`TextLlmRegistry::load_for_model`](core_llm::TextLlmRegistry::load_for_model) already consumes:
//! `config.json` + the safetensors weights (via [`candle_core::safetensors::save`]) + `tokenizer.json`
//! and the [`SNAPSHOT_SIDECARS`] the loader reads (tokenizer config, chat template, generation EOS
//! set, processor config). An HF source is read and written **one shard at a time**
//! ([`Weights::from_file_host_raw`]): each output shard keeps its source shard's file name, and a
//! sharded source gets a fresh `model.safetensors.index.json`, so peak host memory is one shard, not
//! the model (SW-7099: a 27B bf16 snapshot is ~54 GB). A GGUF is read whole through
//! [`GgufCheckpoint::open`] (Candle's native reader dequantizes every GGML block type for free) and
//! written as one `model.safetensors`.
//!
//! A qwen3_5 VLM snapshot (a `text_config` decoder plus a Qwen3-VL `vision_config` tower, e.g.
//! MiniMax-H3-Image-PE) is prepared like its text decoder: the selection below never names a
//! `model.visual.*` tensor, so the vision tower is written dense at every tier — the policy the
//! Qwen-Image 2.1 text-encoder tiers use (`mlx_gen_qwen_image_2_1::convert`) and the MLX preparer
//! applies. Any other `vision_config` snapshot (LLaVA) is declined: it belongs to the vision
//! provider.
//!
//! # How quantization is persisted
//! A Q4 / Q8 snapshot stores its layer projections **already quantized** (sc-19375), so a tier
//! directory holds only the bytes of the tier a user picked — never a dense bundle re-quantized at
//! load. Every tensor the loader would quantize at load — for a llama-family [`CausalLm`](crate::CausalLm)
//! the layer projections `llama::loads_quantized` selects (Phi-3's fused `qkv_proj` /
//! `gate_up_proj` included), for the qwen3_5 hybrid the decoder and MTP projections
//! `qwen35::loads_quantized` selects (its stacked MoE experts included) — is quantized once by
//! Candle's quantizer and written as a **stored GGML block tensor**: a `U8` `[rows,
//! blocks_per_row, block_bytes]` tensor holding the raw GGML blocks (a stacked `[experts, rows,
//! cols]` weight keeps its leading dimension), see
//! [`to_ggml_block_tensor`](crate::primitives::quant::to_ggml_block_tensor); the block type is
//! recovered from `block_bytes`, see `ggml_block_storage`. The loader rebuilds each `QTensor`
//! straight from those bytes onto the target device — no dequantize → re-quantize — carving a
//! fused part or an expert out by rows (each row is whole blocks), so a prepared snapshot loads
//! to exactly the model a dense load quantized at load time would build. `config.json` carries
//! `quantization: { bits, storage: "ggml" }`. The selection is the one load admission prices the
//! quantized copy by, so a tier never stores a tensor admission does not price.
//!
//! Every other tensor — embeddings, norms, the LM head (which the qwen3_5 loader quantizes at load
//! from its dense weight, per the contract's tensor-level invariant), and any tensor the loader
//! does not build — is written exactly as read. Snapshots prepared before sc-19375 carry dense
//! weights with the quantization rounding and a bare `quantization` block; they load exactly as
//! before (a llama-family load re-quantizes them; the qwen3_5 loader honours only a `storage:
//! "ggml"` block, so it loads them dense).
//!
//! A **fully quantized** qwen3_5 tier ([`prepare_fully_quantized`], SW-7201) also stores the LM
//! head, the embedding and every Gated DeltaNet `in_proj_a` / `in_proj_b` as Q8_0 blocks, at both
//! body widths; where that differs from the body's `bits`, the `quantization` block names each such
//! tensor stem with its own `{"bits": 8}` (`persisted_ggml_overrides`), which the loader and load
//! admission read per tensor.
//!
//! A **Qwen4** tier stores the embedding and the LM head as Q8 (with the same `quantization`
//! entries), its MTP head like the body, and its n-gram lookup table as blocks of the tier's own
//! width in files of their own, streamed from the source
//! ([`core_llm::qwen4::write_table`]). What stays BF16: the vision encoder, the residual-stream
//! mixers, the attention index, the lookup's own projections, and what a qwen3_5 tier keeps dense.
//!
//! Q4 is Q4_K (256-weight blocks), falling back to Q4_0 (32-weight blocks, the same 4.5
//! bits/weight) for a projection whose input dimension is 32- but not 256-aligned; Q8 is Q8_0
//! (32-weight blocks). A projection aligned to neither is a clear error, not a silent dense
//! fallback, matching quantize-on-load.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use candle_core::quantized::QTensor;
use candle_core::{DType, Device, Tensor};
use serde_json::{Map, Value as Json};

use core_llm::{
    detect_format, ModelFormat, PrepareReport, PrepareSpec, Quantize, Result as CoreResult,
    SnapshotPreparerRegistration,
};

use crate::config::{Architecture, ModelConfig};
use crate::error::to_core;
use crate::error::{Error, Result};
use crate::gguf::GgufCheckpoint;
use crate::models::{llama, qwen35, Qwen35Config};
use crate::primitives::projection::QuantSpec;
use crate::primitives::Weights;

/// The backend tag this preparer registers under (matches the provider's `backend` field).
const BACKEND: &str = "candle";

fn backend() -> &'static str {
    BACKEND
}

/// Weightless probe: can the candle backend prepare `spec.source`? A `*.gguf` container is accepted;
/// an HF source must be a directory holding `config.json` and must not be a multimodal snapshot the
/// text decoder does not own (a non-qwen3_5 `vision_config` block belongs to the vision provider's
/// preparer; a qwen3_5 VLM is the text provider's, as at load). Reads only `config.json`, never a
/// weight shard — mirrors [`provider::can_load`](crate::provider::can_load).
pub fn can_prepare(spec: &PrepareSpec) -> bool {
    match detect_format(&spec.source) {
        Ok(ModelFormat::Gguf) => true,
        Ok(ModelFormat::Safetensors) => {
            spec.source.is_dir()
                && spec.source.join("config.json").is_file()
                && !has_foreign_vision_config(&spec.source.join("config.json"))
        }
        Err(_) => false,
    }
}

/// Materialize a persisted, loadable snapshot per `spec`. The detected format selects the reader; the
/// `quantize` knob selects dense vs. projection re-quantization. A dense HF source that is already a
/// loadable snapshot is returned as-is ([`PrepareReport::passthrough`]); everything else is written
/// to `spec.out_dir`.
pub fn prepare(spec: &PrepareSpec) -> CoreResult<PrepareReport> {
    match detect_format(&spec.source)? {
        ModelFormat::Gguf => prepare_gguf(spec).map_err(to_core),
        ModelFormat::Safetensors => prepare_hf(spec, false).map_err(to_core),
    }
}

/// [`prepare`] for a **fully quantized** qwen3_5 tier (SW-7201) from an HF-safetensors source:
/// the `spec.quantize` body (Q4 or Q8) plus `lm_head`, the decoder `embed_tokens` and every Gated
/// DeltaNet `in_proj_a` / `in_proj_b` (`is_remaining_matrix`) stored as Q8_0 GGML blocks
/// ([`REMAINING_MATRIX_SPEC`]). Q8 is the int8 tier (every language-model matrix Q8_0); Q4 is the
/// 4-bit tier (Q4_K body, Q8_0 head, embedding and decay / delta-strength inputs). Where a
/// tensor's format differs from the body's, `config.json`'s `quantization` block names it with
/// its own `bits` (`persisted_ggml_overrides`). The vision tower stays dense and the MTP head is
/// stored exactly as in the plain tier. Any other architecture, a GGUF source or a dense request
/// is refused.
pub fn prepare_fully_quantized(spec: &PrepareSpec) -> CoreResult<PrepareReport> {
    match detect_format(&spec.source)? {
        ModelFormat::Gguf => Err(to_core(Error::Unsupported(
            "prepare: a fully quantized tier is prepared from an HF-safetensors qwen3_5 source"
                .into(),
        ))),
        ModelFormat::Safetensors => prepare_hf(spec, true).map_err(to_core),
    }
}

/// The format a fully quantized tier (SW-7201) stores the matrices plain tiers keep dense in:
/// Q8_0 in both tiers. `lm_head` and `embed_tokens` are the most error-sensitive matrices and
/// 4 bits would save only ~1.3 GB on Qwen3.8-27B; `in_proj_a` / `in_proj_b` feed the recurrent
/// decay and delta strength, whose error compounds through the Gated DeltaNet state, and 4 bits
/// would save ~12 MB in all.
pub const REMAINING_MATRIX_SPEC: QuantSpec = QuantSpec::q8();

/// Whether `key` is a qwen3_5 matrix the plain tiers keep dense that a fully quantized tier stores
/// at [`REMAINING_MATRIX_SPEC`]: the untied `lm_head`, the decoder's `embed_tokens` under
/// `prefix`, and the `in_proj_a` / `in_proj_b` of every loaded decoder layer.
fn is_remaining_matrix(cfg: &Qwen35Config, prefix: &str, key: &str) -> bool {
    if key == "lm_head.weight" {
        return !cfg.tie_word_embeddings;
    }
    if key == format!("{prefix}.embed_tokens.weight") {
        return true;
    }
    crate::models::split_layer_key(key).is_some_and(|(root, layer, suffix)| {
        root == prefix
            && layer < cfg.num_layers
            && matches!(
                suffix,
                "linear_attn.in_proj_a.weight" | "linear_attn.in_proj_b.weight"
            )
    })
}

/// Prepare from an HF-safetensors snapshot directory. Dense + already-loadable ⇒ passthrough;
/// quantized ⇒ per source shard, read it, store the selected projections as GGML blocks, and write
/// it out under the same file name; then the config, index and sidecars.
fn prepare_hf(spec: &PrepareSpec, quantize_remaining: bool) -> Result<PrepareReport> {
    let src = &spec.source;
    let config_path = src.join("config.json");
    if !config_path.is_file() {
        return Err(Error::Unsupported(format!(
            "prepare: HF source {} has no config.json",
            src.display()
        )));
    }
    let mut config = read_json(&config_path)?;
    let qwen4 = crate::provider::is_qwen4(&config);
    let mut tokenizer_path = src.join("tokenizer.json");
    if qwen4 && !tokenizer_path.is_file() {
        tokenizer_path = src.join("tokenizer-compat/tokenizer.json");
    }
    if !tokenizer_path.is_file() {
        return Err(Error::Unsupported(format!(
            "prepare: HF source {} has no tokenizer.json (cannot build a self-contained snapshot)",
            src.display()
        )));
    }

    if quantize_remaining && spec.quantize.is_none() {
        return Err(Error::Unsupported(
            "prepare: a fully quantized tier needs a body format (Q4 or Q8)".into(),
        ));
    }
    if qwen4 && spec.quantize.is_some() && persisted_ggml_blocks(&config).is_some() {
        return Err(Error::Unsupported(format!(
            "prepare: {} is already a Qwen4 tier; prepare Q4 / Q8 from the original snapshot",
            src.display()
        )));
    }
    if matches!(Architecture::from_config(&config), Ok(Architecture::Gemma4))
        && spec.quantize.is_some()
        && persisted_ggml_blocks(&config).is_some()
    {
        return Err(Error::Unsupported(format!(
            "prepare: {} is already a stored GGML tier; prepare Q4 / Q8 from the original dense snapshot",
            src.display()
        )));
    }
    if qwen4 && quantize_remaining {
        return Err(Error::Unsupported(
            "prepare: a Qwen4 tier already stores its embedding and LM head as Q8; prepare the \
             plain Q4 or Q8 tier"
                .into(),
        ));
    }
    let loop_model =
        core_llm::sensenova_loop::SenseNovaLoop::from_config(&config).map_err(Error::Config)?;
    if loop_model.is_some() {
        let tier = crate::sensenova_loop::tier(&config, None)?;
        if quantize_remaining {
            return Err(Error::Unsupported(
                "SenseNova-Loop: no fully quantized tier; prepare the Q4 or Q8 body format".into(),
            ));
        }
        if tier.is_some() && spec.quantize.is_some() {
            return Err(Error::Config(
                "SenseNova-Loop: prepare quantized tiers from the original BF16 snapshot".into(),
            ));
        }
        crate::sensenova_loop::validate_snapshot(src, tier)?;
        if tier.is_none() {
            core_llm::sensenova_loop::validate_source_shards(src).map_err(Error::Config)?;
        }
    }
    let Some(q) = spec.quantize.map(quant_spec).transpose()? else {
        // Dense: the source is already a loadable snapshot, so return it untouched (write nothing).
        let num_tensors = if loop_model.is_some() {
            core_llm::sensenova_loop::target_tensors().count()
        } else {
            count_safetensors_tensors(src)?
        };
        if num_tensors == 0 {
            return Err(Error::Msg(format!(
                "prepare: HF source {} has no safetensors tensors",
                src.display()
            )));
        }
        return Ok(PrepareReport {
            input_format: ModelFormat::Safetensors,
            quantized: None,
            out_dir: src.clone(),
            num_tensors,
            passthrough: true,
        });
    };

    // Quantized. The selection's decoder-root probe needs every key of the snapshot, read from the
    // shard headers only; then each shard is read, rounded and written on its own, so peak host
    // memory is one shard. The source dtype is preserved (the loader casts to its compute dtype).
    // A ModelOpt NVFP4 source stores packed U8 projections plus scale companions; quantizing those
    // bytes as ordinary weights would write a snapshot that cannot load. Refuse before any write.
    if core_llm::modelopt::modelopt_nvfp4(&config) != Ok(None) {
        return Err(Error::Unsupported(format!(
            "prepare: {} is a ModelOpt-quantized checkpoint and cannot be re-quantized to Q4/Q8; \
             run convert_snapshot_to_bf16 on it first, then prepare the bf16 output",
            src.display()
        )));
    }
    let shards = if loop_model.is_some() {
        crate::sensenova_loop::shards(src)
    } else if qwen4 {
        core_llm::qwen4::weight_shards(src).map_err(|e| Error::Msg(format!("prepare: {e}")))?
    } else {
        safetensors_shards(src)?
    };
    if shards.is_empty() {
        return Err(Error::Msg(format!(
            "prepare: HF source {} has no safetensors tensors",
            src.display()
        )));
    }
    let mut keys = HashSet::new();
    for shard in &shards {
        let header = crate::provider::read_safetensors_header(shard)
            .map_err(|e| Error::Msg(format!("prepare: {e}")))?;
        keys.extend(header.into_iter().map(|(k, _)| k));
    }
    keys.remove("__metadata__");
    keys.retain(|key| !core_llm::qwen4::is_table_tensor(key));
    // An MLX-affine source holds packed U32 codes: blocks quantized from the code words would write
    // a snapshot of noise. Refuse before any write, as for ModelOpt above.
    if let Some(stem) = keys
        .iter()
        .filter_map(|key| key.strip_suffix(".scales"))
        .filter(|stem| keys.contains(&format!("{stem}.weight")))
        .min()
    {
        return Err(Error::Unsupported(format!(
            "prepare: {} is already quantized (`{stem}` is an MLX affine triple); prepare Q4 / Q8 \
             from the original dense snapshot",
            src.display()
        )));
    }
    let gemma4 = matches!(Architecture::from_config(&config), Ok(Architecture::Gemma4));
    let selection = QuantizedTensors::from_config(&config, |key| keys.contains(key))?;
    let mut remaining_keys: Vec<String> =
        match (&selection, quantize_remaining) {
            (QuantizedTensors::Qwen35 { cfg, prefix }, _) => keys
                .iter()
                .filter(|key| {
                    cfg.is_qwen4_vocabulary_matrix(key)
                        || quantize_remaining && is_remaining_matrix(cfg, prefix, key)
                })
                .cloned()
                .collect(),
            (QuantizedTensors::Causal { cfg, root }, _) if gemma4 => keys
                .iter()
                .filter(|key| is_gemma4_vocabulary_matrix(root, cfg.tie_word_embeddings, key))
                .cloned()
                .collect(),
            (QuantizedTensors::Causal { .. }, false) => Vec::new(),
            (QuantizedTensors::Causal { .. }, true) => return Err(Error::Unsupported(
                "prepare: a fully quantized tier (quantized lm_head / embed_tokens) is a qwen3_5 \
                 snapshot format"
                    .into(),
            )),
        };
    remaining_keys.sort();

    check_output(spec)?;
    let existed = spec.out_dir.exists();
    let result = (|| -> Result<PrepareReport> {
        std::fs::create_dir_all(&spec.out_dir)?;
        let mut stored = 0;
        let mut num_tensors = 0;
        let mut total_bytes = 0;
        let mut weight_map = BTreeMap::new(); // sorted, so a tier is the same bytes every time
        for shard in &shards {
            let name = shard
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| Error::Msg(format!("prepare: shard name {}", shard.display())))?;
            let mut tensors = Weights::from_file_host_raw(shard)?.try_into_map()?;
            if gemma4 {
                for (key, t) in &mut tensors {
                    if (key.starts_with("model.vision_tower.")
                        || key.starts_with("model.embed_vision."))
                        && matches!(t.dtype(), DType::F32 | DType::F16)
                    {
                        *t = t.to_dtype(DType::BF16)?;
                    }
                }
            }
            stored += quantize_selected(&mut tensors, q, &selection)?;
            for key in &remaining_keys {
                if tensors.contains_key(key) {
                    store_blocks(&mut tensors, key, REMAINING_MATRIX_SPEC)?;
                    stored += 1;
                }
            }
            save_safetensors(&tensors, &spec.out_dir.join(name))?;
            for (key, t) in &tensors {
                weight_map.insert(key.clone(), Json::from(name));
                total_bytes += t.elem_count() * t.dtype().size_in_bytes();
            }
            num_tensors += tensors.len();
        }
        if qwen4 {
            let format = spec.quantize.and_then(core_llm::qwen4::RowBlocks::of);
            let format = format.expect("a Qwen4 tier is Q4 or Q8");
            let table = core_llm::qwen4::write_table(src, &spec.out_dir, format)
                .map_err(|e| Error::Msg(format!("prepare: {e}")))?;
            num_tensors += table.weight_map.len();
            total_bytes += table.bytes as usize;
            let files = table.weight_map.into_iter();
            weight_map.extend(files.map(|(key, file)| (key, Json::from(file))));
        }

        stamp_tier_config(
            &mut config,
            q,
            stored,
            &remaining_keys,
            loop_model.is_some(),
        );
        if loop_model.is_some() {
            for name in ["preprocessor_config.json", "video_preprocessor_config.json"] {
                copy_optional(src, &spec.out_dir, name)?;
            }
        }
        write_json(&spec.out_dir.join("config.json"), &config)?;
        if shards.len() > 1 || qwen4 {
            let index = serde_json::json!({
                "metadata": {"total_size": total_bytes},
                "weight_map": weight_map,
            });
            write_json(&spec.out_dir.join("model.safetensors.index.json"), &index)?;
        }
        std::fs::copy(&tokenizer_path, spec.out_dir.join("tokenizer.json"))?;
        for name in SNAPSHOT_SIDECARS {
            copy_optional(src, &spec.out_dir, name)?;
        }

        Ok(PrepareReport {
            input_format: ModelFormat::Safetensors,
            quantized: spec.quantize,
            out_dir: spec.out_dir.clone(),
            num_tensors,
            passthrough: false,
        })
    })();
    if result.is_err() && !existed {
        let _ = std::fs::remove_dir_all(&spec.out_dir);
    }
    result
}

/// [`core_llm::check_prepare_output`] for a preparation that writes: a re-prepare into a directory
/// holding an earlier tier would leave its shards for the loader to read beside (and over) the new.
fn check_output(spec: &PrepareSpec) -> Result<()> {
    core_llm::check_prepare_output(&spec.source, &spec.out_dir)
        .map_err(|e| Error::Msg(format!("prepare: {e}")))
}

/// Files besides `config.json`, `tokenizer.json` and the weights that a prepared HF tier carries
/// over byte for byte, because the loader reads them: the tokenizer config and special-token map,
/// the sidecar `chat_template.jinja` (which wins over the tokenizer config's template),
/// `generation_config.json` (the generation EOS set) and `processor_config.json` (the multimodal
/// front-end's geometry). Nothing else is copied — in particular never a model's licensed
/// `prompt/` directory (SW-7099).
pub const SNAPSHOT_SIDECARS: [&str; 5] = [
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
];

/// Prepare from a `*.gguf` container: Candle's native reader dequantizes every block type, then this
/// writes an HF-shaped snapshot (reconstructed `config.json`, a `tokenizer.json` rebuilt from the
/// GGUF metadata, and `model.safetensors`). Always writes — a GGUF is not itself an HF snapshot — so
/// it is never a passthrough. The dequantized tensors are stored as f16 (a GGUF dequantizes to f32,
/// and f16 keeps the snapshot from bloating).
fn prepare_gguf(spec: &PrepareSpec) -> Result<PrepareReport> {
    let gguf_path = resolve_gguf_path(&spec.source)?;
    let ck = GgufCheckpoint::open(&gguf_path, &Device::Cpu)?;

    // Pull everything needed off the checkpoint before consuming its weights.
    let tokenizer_json = ck.tokenizer_json_from_metadata()?;
    let mut config = ck.config_json.clone();
    let stop_tokens = ck.stop_tokens.clone();
    let chat_template = ck.chat_template.clone();
    let bos_token = ck.bos_token.clone();
    let eos_token = ck.eos_token.clone();
    let mut tensors = ck.weights.try_into_map()?;

    // Store dense tensors as f16 (GGUF dequantizes to f32).
    for t in tensors.values_mut() {
        *t = t.to_dtype(DType::F16)?;
    }
    let quant = spec.quantize.map(quant_spec).transpose()?;
    if let Some(q) = quant {
        let stored = quantize_projections(&mut tensors, q, &config)?;
        stamp_quantization(&mut config, q, stored);
    }

    // The GGUF reconstructed config carries no stop-token ids; stamp them from the GGUF metadata so
    // the converted snapshot stops correctly without the original GGUF.
    if let Some(obj) = config.as_object_mut() {
        if !obj.contains_key("eos_token_id") && !stop_tokens.is_empty() {
            let ids: Vec<Json> = stop_tokens.iter().map(|&i| Json::from(i)).collect();
            obj.insert("eos_token_id".into(), Json::Array(ids));
        }
    }

    check_output(spec)?;
    std::fs::create_dir_all(&spec.out_dir)?;
    write_json(&spec.out_dir.join("config.json"), &config)?;
    save_safetensors(&tensors, &spec.out_dir.join("model.safetensors"))?;
    std::fs::write(spec.out_dir.join("tokenizer.json"), &tokenizer_json)?;
    if let Some(template) = chat_template {
        let mut tc = Map::new();
        tc.insert("chat_template".into(), Json::String(template));
        if let Some(b) = bos_token {
            tc.insert("bos_token".into(), Json::String(b));
        }
        if let Some(e) = eos_token {
            tc.insert("eos_token".into(), Json::String(e));
        }
        write_json(
            &spec.out_dir.join("tokenizer_config.json"),
            &Json::Object(tc),
        )?;
    }

    Ok(PrepareReport {
        input_format: ModelFormat::Gguf,
        quantized: spec.quantize,
        out_dir: spec.out_dir.clone(),
        num_tensors: tensors.len(),
        passthrough: false,
    })
}

/// Map the contract's [`Quantize`] knob to the engine's [`QuantSpec`].
fn quant_spec(q: Quantize) -> Result<QuantSpec> {
    match q {
        Quantize::Q4 => Ok(QuantSpec::q4()),
        Quantize::Q8 => Ok(QuantSpec::q8()),
        // NVFP4 is a load-time CUDA capability (sc-24135): quantized on the device at load, never
        // persisted into a prepared snapshot.
        Quantize::Nvfp4 => Err(Error::Unsupported(
            "nvfp4: NVFP4 is quantized at load on a CUDA sm_120 device and is never persisted by \
             snapshot preparation; prepare a dense snapshot and load it with Quantize::Nvfp4"
                .into(),
        )),
    }
}

/// The tensors a load of a snapshot quantizes at load time — the decoder family's own selection,
/// the one load admission prices the quantized copy by ([`llama::loads_quantized`],
/// [`qwen35::loads_quantized`]).
enum QuantizedTensors {
    /// A llama-family [`CausalLm`](crate::CausalLm), its decoder under `root`.
    Causal { cfg: ModelConfig, root: String },
    /// The qwen3_5 hybrid, its decoder under `prefix`.
    Qwen35 { cfg: Qwen35Config, prefix: String },
}

impl QuantizedTensors {
    /// Dispatch `config` as the loader does. A quantized tier exists only for a decoder the loader
    /// quantizes: Prism/Bonsai is already packed, and a config neither decoder reads would write a
    /// snapshot no loader opens — both refused.
    fn from_config(config: &Json, has_key: impl Fn(&str) -> bool) -> Result<Self> {
        if config.get("model_type").and_then(Json::as_str) == Some("prism_hadamard_qwen35") {
            return Err(Error::Unsupported(
                "prepare: a Prism/Bonsai snapshot is already packed affine-2; it has no Q4 / Q8 \
                 tier"
                    .into(),
            ));
        }
        match Architecture::from_config(config)? {
            Architecture::Qwen35 => {
                let cfg = Qwen35Config::from_json(config)?;
                let prefix = crate::provider::qwen35_dense_prefix(has_key)
                    .map_err(|e| Error::Unsupported(format!("prepare: {e}")))?;
                Ok(Self::Qwen35 {
                    cfg,
                    prefix: prefix.to_string(),
                })
            }
            _ => {
                let cfg = ModelConfig::from_json(config)?;
                let root = llama::decoder_root(&cfg, "", has_key);
                Ok(Self::Causal { cfg, root })
            }
        }
    }

    /// Whether the loader stores `key` in the requested projection format.
    fn contains(&self, key: &str) -> bool {
        match self {
            Self::Causal { cfg, root } => llama::loads_quantized(cfg, root, key),
            Self::Qwen35 { cfg, prefix } => qwen35::loads_quantized(cfg, prefix, key),
        }
    }
}

/// Whether `key` is a Gemma 4 vocabulary matrix (`embed_tokens` under `root`, and untied
/// `lm_head` when `tie_word_embeddings` is false) stored at [`REMAINING_MATRIX_SPEC`] (`Q8_0`).
fn is_gemma4_vocabulary_matrix(root: &str, tied: bool, key: &str) -> bool {
    let embed = if root.is_empty() {
        "embed_tokens.weight".to_string()
    } else {
        format!("{root}.embed_tokens.weight")
    };
    if key == embed {
        return true;
    }
    !tied
        && (key == "lm_head.weight"
            || (!root.is_empty() && key == format!("{root}.lm_head.weight")))
}

/// Replace every tensor the loader of this `config` quantizes at load ([`QuantizedTensors`]) by
/// its stored GGML block tensor at `q` — the representation a load-time quantization builds:
/// `q`'s type for the tensor's input dimension ([`QuantSpec::dtype_for_in_dim`]), each row of a
/// fused or stacked tensor quantized on its own. Everything else is left exactly as read. Returns
/// how many tensors were stored as blocks.
fn quantize_projections(
    tensors: &mut HashMap<String, Tensor>,
    q: QuantSpec,
    config: &Json,
) -> Result<usize> {
    let selection = QuantizedTensors::from_config(config, |key| tensors.contains_key(key))?;
    quantize_selected(tensors, q, &selection)
}

/// [`quantize_projections`] over a `selection` resolved once for the whole snapshot, applied to the
/// tensors of one shard (an HF source is prepared shard by shard).
fn quantize_selected(
    tensors: &mut HashMap<String, Tensor>,
    q: QuantSpec,
    selection: &QuantizedTensors,
) -> Result<usize> {
    let mut keys: Vec<String> = tensors
        .keys()
        .filter(|k| selection.contains(k))
        .cloned()
        .collect();
    keys.sort(); // deterministic order so an error names the first offender stably
    for key in &keys {
        store_blocks(tensors, key, q)?;
    }
    Ok(keys.len())
}

/// Replace the tensor `key` by its stored GGML block tensor at `q` ([`quantize_selected`]).
fn store_blocks(tensors: &mut HashMap<String, Tensor>, key: &str, q: QuantSpec) -> Result<()> {
    {
        let w = &tensors[key];
        let dims = w.dims().to_vec();
        let [lead @ .., cols] = dims.as_slice() else {
            return Err(Error::Unsupported(format!(
                "prepare: `{key}` is a scalar, not a projection"
            )));
        };
        if lead.is_empty() {
            return Err(Error::Unsupported(format!(
                "prepare: `{key}` {dims:?} is not a projection matrix"
            )));
        }
        // A stacked `[experts, rows, cols]` weight quantizes as its `[experts * rows, cols]` rows.
        let rows: usize = lead.iter().product();
        let ggml = q.dtype_for_in_dim(*cols);
        let flat = w.to_dtype(DType::F32)?.reshape((rows, *cols))?;
        let qt = QTensor::quantize(&flat, ggml).map_err(|e| {
            Error::Unsupported(format!(
                "prepare: cannot quantize `{key}` {dims:?} to {ggml:?}: {e} — the input dimension \
                 must be a multiple of the block size (Q4_K=256, falling back to Q4_0=32; Q8_0=32)"
            ))
        })?;
        let blocks = crate::primitives::quant::to_ggml_block_tensor(&qt)?;
        let mut shape = lead.to_vec();
        shape.extend_from_slice(&blocks.dims()[1..]);
        tensors.insert(key.to_string(), blocks.reshape(shape)?);
    }
    Ok(())
}

/// Stamp a `quantization` block (`{ "bits": 4 | 8 }`) into a `config.json` value so the loader
/// builds quantized projections; `"storage": "ggml"` is added when `stored` projections were
/// persisted as GGML block tensors (a snapshot that needs a block-aware loader).
fn stamp_quantization(config: &mut Json, q: QuantSpec, stored: usize) {
    if let Some(obj) = config.as_object_mut() {
        let mut block = Map::new();
        block.insert("bits".into(), Json::from(q.bits()));
        if stored > 0 {
            block.insert("storage".into(), Json::from(GGML_STORAGE));
        }
        obj.insert("quantization".into(), Json::Object(block));
    }
}

/// The prepared tier's `quantization` block: the tier's own `bits` / `storage`
/// ([`stamp_quantization`]), a `{"bits": 8}` entry per remaining matrix stored at
/// [`REMAINING_MATRIX_SPEC`] when the body is another width, and for a SenseNova-Loop tier the
/// tier-level `format` and `source_revision` its loader requires (`sensenova_loop::tier`).
fn stamp_tier_config(
    config: &mut Json,
    q: QuantSpec,
    stored: usize,
    remaining_keys: &[String],
    sensenova_loop: bool,
) {
    stamp_quantization(config, q, stored);
    if REMAINING_MATRIX_SPEC.bits() != q.bits() {
        if let Some(block) = config.get_mut("quantization").and_then(Json::as_object_mut) {
            for key in remaining_keys {
                let stem = key.strip_suffix(".weight").unwrap_or(key);
                block.insert(
                    stem.to_string(),
                    serde_json::json!({ "bits": REMAINING_MATRIX_SPEC.bits() }),
                );
            }
        }
    }
    if sensenova_loop {
        config["quantization"]["format"] = Json::from(crate::sensenova_loop::format_name(q));
        config["quantization"]["source_revision"] =
            Json::from(core_llm::sensenova_loop::MODEL_REVISION);
    }
}

/// The `quantization` block's tier-level fields — never a per-tensor entry: the tier's own
/// `bits` / `storage`, the SenseNova-Loop tier's `format` / `source_revision`
/// ([`stamp_tier_config`]), and the MLX-affine `group_size` / `mode` a quantization block may
/// carry.
const TIER_METADATA_KEYS: [&str; 6] = [
    "bits",
    "storage",
    "format",
    "source_revision",
    "group_size",
    "mode",
];

/// The `quantization.storage` tag of a snapshot whose projections are stored GGML blocks.
pub const GGML_STORAGE: &str = "ggml";

/// The format a prepared tier's `config.json` persists for its stored GGML blocks: the
/// `quantization` block (top level, or under `text_config`) when it says `storage: "ggml"` and
/// `bits` 4 or 8. `None` for any other config — a dense snapshot, or one prepared before sc-19375
/// (a bare block over dense-rounded weights). The qwen3_5 loader and its load admission honour
/// only this block, so an older qwen3_5 tier keeps loading dense exactly as it did.
pub(crate) fn persisted_ggml_blocks(config: &Json) -> Option<QuantSpec> {
    let block = config.get("quantization").or_else(|| {
        config
            .get("text_config")
            .and_then(|text| text.get("quantization"))
    })?;
    if block.get("storage").and_then(Json::as_str) != Some(GGML_STORAGE) {
        return None;
    }
    match block.get("bits").and_then(Json::as_u64)? {
        4 => Some(QuantSpec::q4()),
        8 => Some(QuantSpec::q8()),
        _ => None,
    }
}

/// The per-tensor entries of a prepared tier's stored-block `quantization` block (SW-7201): each
/// key other than the tier-level fields ([`TIER_METADATA_KEYS`]) is a checkpoint tensor stem (`lm_head`,
/// `model.language_model.embed_tokens`) whose stored blocks are `{"bits": 4 | 8}` rather than the
/// block's own `bits` — a 4-bit tier's Q8_0 head and embedding. Empty for any config
/// [`persisted_ggml_blocks`] does not honour; an entry that is not `{"bits": 4 | 8}` is an error.
pub(crate) fn persisted_ggml_overrides(
    config: &Json,
) -> Result<std::collections::BTreeMap<String, QuantSpec>> {
    let mut out = std::collections::BTreeMap::new();
    if persisted_ggml_blocks(config).is_none() {
        return Ok(out);
    }
    let block = config
        .get("quantization")
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|text| text.get("quantization"))
        })
        .and_then(Json::as_object);
    for (key, entry) in block.into_iter().flatten() {
        if TIER_METADATA_KEYS.contains(&key.as_str()) {
            continue;
        }
        let spec = entry
            .get("bits")
            .and_then(Json::as_u64)
            .and_then(|bits| u32::try_from(bits).ok())
            .and_then(QuantSpec::from_bits)
            .filter(|_| entry.as_object().is_some_and(|o| o.len() == 1))
            .ok_or_else(|| {
                Error::Config(format!(
                    "quantization.{key} must be a per-tensor entry {{\"bits\": 4 | 8}}, got \
                     {entry}"
                ))
            })?;
        out.insert(key.clone(), spec);
    }
    Ok(out)
}

/// Resolve a GGUF source to the `*.gguf` file: a file path is used directly; a directory is searched
/// for the first `*.gguf`.
fn resolve_gguf_path(source: &Path) -> Result<PathBuf> {
    if source.is_file() {
        return Ok(source.to_path_buf());
    }
    std::fs::read_dir(source)?
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|x| x.to_str()) == Some("gguf"))
        .ok_or_else(|| Error::Unsupported(format!("prepare: no *.gguf in {}", source.display())))
}

/// Whether a `config.json` declares a `vision_config` the text preparer declines: any multimodal
/// snapshot except a qwen3_5 VLM, whose `text_config` decoder this backend's text provider loads
/// (the LLaVA probe declines it the same way, [`crate::llava::can_load`]). Any read/parse failure ⇒
/// `false` (the format probe handles non-snapshots).
fn has_foreign_vision_config(config_json: &Path) -> bool {
    std::fs::read_to_string(config_json)
        .ok()
        .and_then(|t| serde_json::from_str::<Json>(&t).ok())
        .is_some_and(|v| {
            v.get("vision_config").is_some_and(|vc| !vc.is_null())
                && !matches!(
                    Architecture::from_config(&v),
                    Ok(Architecture::Qwen35 | Architecture::Gemma4)
                )
        })
}

/// Every `*.safetensors` shard in `dir`, sorted (the loader's merge order).
fn safetensors_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut shards = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            shards.push(path);
        }
    }
    shards.sort();
    Ok(shards)
}

/// Count weight tensors across every `*.safetensors` shard in `dir` by reading only the headers (no
/// tensor data) — cheap enough for the dense passthrough's `num_tensors`.
fn count_safetensors_tensors(dir: &Path) -> Result<usize> {
    let mut total = 0;
    for path in safetensors_shards(dir)? {
        total += count_header_tensors(&path)?;
    }
    Ok(total)
}

/// Count tensors in one safetensors file from its header (an 8-byte little-endian length prefix
/// followed by that many bytes of JSON), excluding the reserved `__metadata__` key. The header read
/// is the provider's capped reader, so a corrupt length is an error, not an abort (sc-27298).
fn count_header_tensors(path: &Path) -> Result<usize> {
    let obj = crate::provider::read_safetensors_header(path)
        .map_err(|e| Error::Msg(format!("prepare: {e}")))?;
    Ok(obj.keys().filter(|k| k.as_str() != "__metadata__").count())
}

fn save_safetensors(tensors: &HashMap<String, Tensor>, path: &Path) -> Result<()> {
    candle_core::safetensors::save(tensors, path)
        .map_err(|e| Error::Msg(format!("prepare: write {}: {e}", path.display())))
}

fn read_json(path: &Path) -> Result<Json> {
    let text = crate::__model_input_reader!(
        std::fs::read_to_string(path),
        "crates/llm/candle-llm/src/prepare.rs::read_json::std::fs::read_to_string@20434",
        ArtifactInput,
        path,
        |__model_input_path| std::fs::read_to_string(__model_input_path)
    )?;
    serde_json::from_str(&text)
        .map_err(|e| Error::Config(format!("prepare: parse {}: {e}", path.display())))
}

fn write_json(path: &Path, value: &Json) -> Result<()> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| Error::Msg(format!("prepare: serialize {}: {e}", path.display())))?;
    std::fs::write(path, text)?;
    Ok(())
}

/// Copy `name` from `src` to `out` when it exists (an optional sidecar like `tokenizer_config.json`).
fn copy_optional(src: &Path, out: &Path, name: &str) -> Result<()> {
    let from = src.join(name);
    if from.is_file() {
        std::fs::copy(&from, out.join(name))?;
    }
    Ok(())
}

pub const REGISTRATION: SnapshotPreparerRegistration = SnapshotPreparerRegistration {
    backend,
    can_prepare,
    prepare,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// sc-27298: a safetensors shard whose length prefix declares an absurd header (u64::MAX, or
    /// just above the cap) is a typed error from the dense passthrough's tensor count — never an
    /// attempt to allocate the declared size.
    #[test]
    fn count_safetensors_tensors_rejects_a_hostile_header_length() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("model.safetensors");
        for len in [u64::MAX, crate::provider::MAX_SAFETENSORS_HEADER_BYTES + 1] {
            let mut bytes = len.to_le_bytes().to_vec();
            bytes.extend_from_slice(b"{}");
            std::fs::write(&shard, &bytes).unwrap();
            let err = count_safetensors_tensors(dir.path()).unwrap_err();
            assert!(err.to_string().contains("exceeds"), "{err}");
        }
        // A short header (length larger than the file) and a non-object header are errors too.
        let mut bytes = 64u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        std::fs::write(&shard, &bytes).unwrap();
        let err = count_safetensors_tensors(dir.path()).unwrap_err();
        assert!(err.to_string().contains("-byte file"), "{err}");
        let mut bytes = 2u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"[]");
        std::fs::write(&shard, &bytes).unwrap();
        assert!(count_safetensors_tensors(dir.path()).is_err());
        // A well-formed header counts its tensors, excluding `__metadata__`.
        let json = br#"{"__metadata__":{},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(json);
        bytes.extend_from_slice(&[0; 4]);
        std::fs::write(&shard, &bytes).unwrap();
        assert_eq!(count_safetensors_tensors(dir.path()).unwrap(), 1);
    }

    /// SW-7099 review: a quantized prepare refuses an output that already holds files — the
    /// loader reads every `*.safetensors`, so an earlier tier's shard would load beside the new one
    /// — or that is the source or inside it, before writing anything.
    #[test]
    fn a_quantized_prepare_refuses_a_stale_or_nested_output() {
        let root = tempfile::tempdir().unwrap();
        let src = root.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 8,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0
        });
        std::fs::write(src.join("config.json"), config.to_string()).unwrap();
        std::fs::write(src.join("tokenizer.json"), "{}").unwrap();
        let json =
            br#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut shard = (json.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(json);
        shard.extend_from_slice(&[0; 4]);
        std::fs::write(src.join("model.safetensors"), &shard).unwrap();

        let stale = root.path().join("stale");
        std::fs::create_dir_all(&stale).unwrap();
        std::fs::write(stale.join("model.safetensors"), b"old tier").unwrap();
        let err = prepare(&PrepareSpec::quantized(&src, &stale, Quantize::Q4)).unwrap_err();
        assert!(err.to_string().contains("not empty"), "{err}");
        assert_eq!(
            std::fs::read(stale.join("model.safetensors")).unwrap(),
            b"old tier"
        );

        for out in [src.clone(), src.join("q4")] {
            let err = prepare(&PrepareSpec::quantized(&src, &out, Quantize::Q4)).unwrap_err();
            assert!(
                err.to_string().contains("inside it"),
                "{}: {err}",
                out.display()
            );
        }
        assert!(!src.join("q4").exists());
    }

    /// A Q4/Q8 prepare of a ModelOpt-quantized source is refused before anything is written, and
    /// the refusal names `convert_snapshot_to_bf16`; the dense passthrough is unaffected.
    #[test]
    fn a_quantized_prepare_refuses_a_modelopt_source_without_writing() {
        let root = tempfile::tempdir().unwrap();
        let src = root.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 8,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4",
                                    "group_size": 16}
        });
        std::fs::write(src.join("config.json"), config.to_string()).unwrap();
        std::fs::write(src.join("tokenizer.json"), "{}").unwrap();
        let json =
            br#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut shard = (json.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(json);
        shard.extend_from_slice(&[0; 4]);
        std::fs::write(src.join("model.safetensors"), &shard).unwrap();

        let out = root.path().join("out");
        for q in [Quantize::Q4, Quantize::Q8] {
            let err = prepare(&PrepareSpec::quantized(&src, &out, q)).unwrap_err();
            assert!(
                err.to_string().contains("convert_snapshot_to_bf16"),
                "{err}"
            );
            assert!(!out.exists(), "nothing is written on refusal");
        }
        assert!(
            prepare(&PrepareSpec::dense(&src, &out))
                .unwrap()
                .passthrough
        );
    }

    /// A Q4/Q8 prepare of an MLX-affine source is refused by name before anything is written:
    /// quantizing the packed U32 code words would store noise.
    #[test]
    fn a_quantized_prepare_refuses_an_mlx_affine_source_without_writing() {
        let root = tempfile::tempdir().unwrap();
        let src = root.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 8,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "quantization": {"bits": 8, "group_size": 32}
        });
        std::fs::write(src.join("config.json"), config.to_string()).unwrap();
        std::fs::write(src.join("tokenizer.json"), "{}").unwrap();
        let stem = "model.layers.0.self_attn.q_proj";
        let group = Tensor::ones((32, 1), DType::F32, &Device::Cpu).unwrap();
        let tensors = HashMap::from([
            (
                format!("{stem}.weight"),
                Tensor::zeros((32, 8), DType::U32, &Device::Cpu).unwrap(),
            ),
            (format!("{stem}.scales"), group.clone()),
            (format!("{stem}.biases"), group),
        ]);
        save_safetensors(&tensors, &src.join("model.safetensors")).unwrap();

        let out = root.path().join("out");
        for q in [Quantize::Q4, Quantize::Q8] {
            let err = prepare(&PrepareSpec::quantized(&src, &out, q))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(stem) && err.contains("already quantized"),
                "{err}"
            );
            assert!(!out.exists(), "nothing is written on refusal");
        }
    }

    /// sc-19375: the preparer stores blocks for exactly the tensors the loader quantizes and load
    /// admission prices — the shared `loads_quantized` rule — so a projection-named tensor outside
    /// the decoder the loader builds (a layer past `num_hidden_layers`, another root) and every
    /// dense tensor (embeddings, head, norms, router) are left exactly as read.
    #[test]
    fn projection_selection_is_the_loaders() {
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 8,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0
        });
        let selected = [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.self_attn.o_proj.weight",
            "model.layers.1.mlp.down_proj.weight",
            "model.layers.0.self_attn.qkv_proj.weight",
            "model.layers.1.mlp.gate_up_proj.weight",
            "model.layers.1.mlp.experts.7.up_proj.weight",
        ];
        let untouched = [
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.mlp.gate.weight", // MoE router stays dense
            "model.layers.2.self_attn.q_proj.weight", // past num_hidden_layers
            "mtp.layers.0.self_attn.q_proj.weight", // another root
            "model.visual.blocks.0.attn.o_proj.weight",
        ];
        let mut tensors: HashMap<String, Tensor> = selected
            .iter()
            .chain(&untouched)
            .map(|k| {
                let t = Tensor::ones((2, 32), DType::BF16, &Device::Cpu).unwrap();
                (k.to_string(), t)
            })
            .collect();
        let stored = quantize_projections(&mut tensors, QuantSpec::q8(), &config).unwrap();
        assert_eq!(stored, selected.len());
        for k in selected {
            assert_eq!(tensors[k].dtype(), DType::U8, "{k} is stored as blocks");
            assert_eq!(tensors[k].dims(), &[2, 1, 34], "{k}");
        }
        for k in untouched {
            assert_eq!(tensors[k].dtype(), DType::BF16, "{k} is left as read");
        }
    }

    /// Only a `storage: "ggml"` block is a persisted block-storage format; a bare (pre-sc-19375)
    /// block is not.
    #[test]
    fn persisted_ggml_blocks_needs_the_storage_tag() {
        let with = |block: Json| serde_json::json!({ "quantization": block });
        assert_eq!(
            persisted_ggml_blocks(&with(serde_json::json!({"bits": 4, "storage": "ggml"}))),
            Some(QuantSpec::q4())
        );
        assert_eq!(
            persisted_ggml_blocks(&serde_json::json!({
                "text_config": {"quantization": {"bits": 8, "storage": "ggml"}}
            })),
            Some(QuantSpec::q8())
        );
        assert_eq!(
            persisted_ggml_blocks(&with(serde_json::json!({"bits": 8}))),
            None
        );
        assert_eq!(
            persisted_ggml_blocks(&with(serde_json::json!({"bits": 3, "storage": "ggml"}))),
            None
        );
    }

    /// A tiny qwen3_5 VLM `config.json`: a `text_config` decoder plus a Qwen3-VL `vision_config`
    /// tower, the MiniMax-H3-Image-PE shape (SW-7099).
    fn qwen35_vlm_config() -> Json {
        serde_json::json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text", "hidden_size": 32, "num_hidden_layers": 1,
                "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
                "head_dim": 16, "vocab_size": 8, "linear_num_value_heads": 2,
                "linear_num_key_heads": 1, "linear_key_head_dim": 16, "linear_value_head_dim": 16
            },
            "vision_config": { "model_type": "qwen3_vl", "depth": 1, "hidden_size": 32 }
        })
    }

    fn write_config(dir: &Path, config: &Json) {
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    }

    /// SW-7099: a qwen3_5 VLM snapshot is the text preparer's (as it is the text provider's at
    /// load); any other `vision_config` snapshot (LLaVA) is still declined.
    #[test]
    fn a_qwen35_vlm_is_preparable_and_llava_is_not() {
        let vlm = tempfile::tempdir().unwrap();
        write_config(vlm.path(), &qwen35_vlm_config());
        std::fs::write(vlm.path().join("model.safetensors"), b"\x00").unwrap();
        let out = vlm.path().join("out");
        assert!(can_prepare(&PrepareSpec::quantized(
            vlm.path(),
            &out,
            Quantize::Q8
        )));

        let llava = tempfile::tempdir().unwrap();
        write_config(
            llava.path(),
            &serde_json::json!({
                "architectures": ["LlavaForConditionalGeneration"], "model_type": "llava",
                "text_config": {"architectures": ["LlamaForCausalLM"]},
                "vision_config": {"hidden_size": 16}
            }),
        );
        std::fs::write(llava.path().join("model.safetensors"), b"\x00").unwrap();
        assert!(!can_prepare(&PrepareSpec::quantized(
            llava.path(),
            llava.path().join("out"),
            Quantize::Q8
        )));
    }

    /// SW-7099: a sharded qwen3_5 VLM source is prepared shard by shard — each output shard keeps
    /// its source name, a fresh index maps every tensor to its shard, the decoder projections are
    /// stored as GGML blocks while the vision tower, embeddings and head stay dense, the runtime
    /// sidecars are copied, and the licensed `prompt/` directory and stale index are not.
    #[test]
    fn a_sharded_qwen35_vlm_tier_is_written_per_shard_with_a_dense_vision_tower() {
        let src = tempfile::tempdir().unwrap();
        write_config(src.path(), &qwen35_vlm_config());
        let t = |rows: usize, cols: usize| Tensor::ones((rows, cols), DType::BF16, &Device::Cpu);
        let shard1: HashMap<String, Tensor> = [
            ("model.language_model.embed_tokens.weight", t(8, 32)),
            (
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                t(64, 32),
            ),
            ("model.visual.blocks.0.attn.qkv.weight", t(96, 32)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.unwrap()))
        .collect();
        let shard2: HashMap<String, Tensor> = [
            (
                "model.language_model.layers.0.mlp.down_proj.weight",
                t(32, 64),
            ),
            ("model.visual.merger.linear_fc1.weight", t(32, 32)),
            ("lm_head.weight", t(8, 32)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.unwrap()))
        .collect();
        let names = [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ];
        candle_core::safetensors::save(&shard1, src.path().join(names[0])).unwrap();
        candle_core::safetensors::save(&shard2, src.path().join(names[1])).unwrap();
        std::fs::write(src.path().join("model.safetensors.index.json"), "{}").unwrap();
        for name in std::iter::once("tokenizer.json").chain(SNAPSHOT_SIDECARS) {
            std::fs::write(src.path().join(name), name).unwrap();
        }
        std::fs::create_dir_all(src.path().join("prompt/t2i")).unwrap();
        std::fs::write(src.path().join("prompt/t2i/system_prompt.txt"), "licensed").unwrap();

        let out = tempfile::tempdir().unwrap();
        let out = out.path().join("q8");
        let report = prepare(&PrepareSpec::quantized(src.path(), &out, Quantize::Q8)).unwrap();
        assert!(!report.passthrough);
        assert_eq!(report.num_tensors, 6);

        let dtype_shape = |shard: &str, key: &str| {
            let header = crate::provider::read_safetensors_header(&out.join(shard)).unwrap();
            let entry = &header[key];
            (
                entry["dtype"].as_str().unwrap().to_string(),
                serde_json::from_value::<Vec<usize>>(entry["shape"].clone()).unwrap(),
            )
        };
        let blocks = |rows: usize, blocks: usize| ("U8".to_string(), vec![rows, blocks, 34]);
        let dense = |rows: usize, cols: usize| ("BF16".to_string(), vec![rows, cols]);
        let expected = [
            (
                names[0],
                "model.language_model.embed_tokens.weight",
                dense(8, 32),
            ),
            (
                names[0],
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                blocks(64, 1),
            ),
            (
                names[0],
                "model.visual.blocks.0.attn.qkv.weight",
                dense(96, 32),
            ),
            (
                names[1],
                "model.language_model.layers.0.mlp.down_proj.weight",
                blocks(32, 2),
            ),
            (
                names[1],
                "model.visual.merger.linear_fc1.weight",
                dense(32, 32),
            ),
            (names[1], "lm_head.weight", dense(8, 32)),
        ];
        let index = read_json(&out.join("model.safetensors.index.json")).unwrap();
        let weight_map = index["weight_map"].as_object().unwrap();
        assert_eq!(weight_map.len(), expected.len());
        for (shard, key, want) in expected {
            assert_eq!(dtype_shape(shard, key), want, "{key}");
            assert_eq!(weight_map[key], shard, "{key}");
        }

        let config = read_json(&out.join("config.json")).unwrap();
        assert_eq!(persisted_ggml_blocks(&config), Some(QuantSpec::q8()));
        assert!(config.get("vision_config").is_some());
        for name in std::iter::once("tokenizer.json").chain(SNAPSHOT_SIDECARS) {
            assert_eq!(std::fs::read_to_string(out.join(name)).unwrap(), name);
        }
        assert!(!out.join("prompt").exists(), "a tier never carries prompt/");
    }

    /// SW-7201: a stored-block `quantization` block's per-tensor entries read back as each
    /// tensor's own format; a block the loader does not honour has none; a malformed entry is an
    /// error.
    #[test]
    fn persisted_ggml_overrides_read_per_tensor_bits() {
        let with = |block: Json| serde_json::json!({ "quantization": block });
        let overrides = persisted_ggml_overrides(&with(serde_json::json!({
            "bits": 4, "storage": "ggml",
            "lm_head": {"bits": 8},
            "model.language_model.embed_tokens": {"bits": 8},
        })))
        .unwrap();
        assert_eq!(overrides.len(), 2);
        assert_eq!(overrides["lm_head"], QuantSpec::q8());
        assert!(
            persisted_ggml_overrides(&with(serde_json::json!({"bits": 4, "lm_head": 8})))
                .unwrap()
                .is_empty(),
            "a bare block is not a stored tier"
        );
        for bad in [serde_json::json!(8), serde_json::json!({"bits": 3})] {
            let block = serde_json::json!({"bits": 4, "storage": "ggml", "lm_head": bad});
            assert!(persisted_ggml_overrides(&with(block)).is_err());
        }
    }

    /// PR #1485 review: a prepared SenseNova-Loop Q4 / Q8 tier's `quantization` block carries the
    /// tier-level `format` and `source_revision` the preparer stamps; they are not per-tensor
    /// overrides, so the config parses and the tier check accepts the block.
    #[test]
    fn sensenova_tier_metadata_is_not_a_per_tensor_override() {
        let release: Json = serde_json::from_str(include_str!(
            "../../../contracts/core-llm/src/sensenova_loop.json"
        ))
        .unwrap();
        for q in [QuantSpec::q4(), QuantSpec::q8()] {
            let mut config = release.clone();
            stamp_tier_config(&mut config, q, 1, &[], true);
            let mut keys: Vec<&str> = config["quantization"]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(keys, ["bits", "format", "source_revision", "storage"]);
            assert!(persisted_ggml_overrides(&config).unwrap().is_empty());
            let cfg = Qwen35Config::from_json(&config).unwrap();
            assert!(cfg.sensenova_loop.is_some());
            assert!(cfg.stored_overrides.is_empty());
            let tier = crate::sensenova_loop::tier(&config, Some(&q.into())).unwrap();
            assert_eq!(tier.map(|t| t.bits()), Some(q.bits()));
        }
    }

    #[test]
    fn stamps_quantization_block() {
        let mut cfg = serde_json::json!({ "hidden_size": 8 });
        stamp_quantization(&mut cfg, QuantSpec::q4(), 0);
        assert_eq!(cfg["quantization"], serde_json::json!({ "bits": 4 }));
        stamp_quantization(&mut cfg, QuantSpec::q8(), 3);
        assert_eq!(
            cfg["quantization"],
            serde_json::json!({ "bits": 8, "storage": "ggml" })
        );
    }

    /// SW-7410 AC1 + E7 + E9: Gemma 4 31B dense and 26B-A4B MoE snapshots prepare Q4 (8-bit
    /// embedding & untied head, 4-bit body & 3-D stacked experts, BF16 vision/router/norms) and Q8
    /// (8-bit embedding/head/body/experts, BF16 vision/router/norms) identically across Google and
    /// huihui-ai builds, and load into `LlamaProvider` without quantizing at load.
    #[test]
    fn gemma4_31b_and_26b_prepare_q4_and_q8_and_load_without_requantizing() {
        use candle_core::quantized::GgmlDType;
        use core_llm::{PrepareSpec, Quantize, ResidentQuantization};

        // 1. Exact real-checkpoint dimension selection (31B: 5376/21504; 26B-A4B: 2816/2112/704).
        // `experts.down_proj` in 26B-A4B (`moe_intermediate_size = 704`) divides 32 cleanly
        // (`Q4_0`), while `hidden_size = 2816` divides 256 (`Q4K`); `embed_tokens` stays `Q8_0`.
        assert_eq!(QuantSpec::q4().dtype_for_in_dim(5376), GgmlDType::Q4K);
        assert_eq!(QuantSpec::q4().dtype_for_in_dim(21504), GgmlDType::Q4K);
        assert_eq!(QuantSpec::q4().dtype_for_in_dim(2816), GgmlDType::Q4K);
        assert_eq!(QuantSpec::q4().dtype_for_in_dim(2112), GgmlDType::Q4_0);
        assert_eq!(QuantSpec::q4().dtype_for_in_dim(704), GgmlDType::Q4_0);
        for d in [5376, 21504, 2816, 2112, 704] {
            assert_eq!(REMAINING_MATRIX_SPEC.dtype_for_in_dim(d), GgmlDType::Q8_0);
            assert_eq!(QuantSpec::q8().dtype_for_in_dim(d), GgmlDType::Q8_0);
        }

        // 2. Build-agnostic (`google` vs `huihui-ai`) `can_prepare` acceptance across all tiers.
        for cfg_str in [
            include_str!("../../testdata/gemma4/google_31b_config.json"),
            include_str!("../../testdata/gemma4/huihui_31b_config.json"),
            include_str!("../../testdata/gemma4/google_26b_config.json"),
            include_str!("../../testdata/gemma4/huihui_26b_config.json"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("config.json"), cfg_str).unwrap();
            std::fs::write(dir.path().join("model.safetensors"), b"\x00").unwrap();
            for q in [Quantize::Q4, Quantize::Q8] {
                assert!(can_prepare(&PrepareSpec::quantized(
                    dir.path(),
                    dir.path().join("out"),
                    q
                )));
            }
            assert!(can_prepare(&PrepareSpec::dense(
                dir.path(),
                dir.path().join("dense")
            )));
        }

        let testdata = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/gemma4"));
        let tiny_31b = testdata.join("tiny_31b");
        let tiny_26b = testdata.join("tiny_26b_moe");

        // Unaligned `tiny_26b_moe` (`moe_intermediate_size = 16`, not divisible by 32) refuses cleanly
        // before writing any output directory.
        let bad_out = tempfile::tempdir().unwrap();
        let bad_tier = bad_out.path().join("unaligned");
        assert!(prepare(&PrepareSpec::quantized(&tiny_26b, &bad_tier, Quantize::Q4)).is_err());
        assert!(!bad_tier.exists());

        // Widen `tiny_26b_moe` experts to `moe_intermediate_size = 32` for GGML block alignment.
        let aligned_26b = tempfile::tempdir().unwrap();
        let mut cfg_26b = read_json(&tiny_26b.join("config.json")).unwrap();
        cfg_26b["text_config"]["moe_intermediate_size"] = Json::from(32u64);
        write_config(aligned_26b.path(), &cfg_26b);
        for file in [
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
        ] {
            copy_optional(&tiny_26b, aligned_26b.path(), file).unwrap();
        }
        let raw_26b =
            candle_core::safetensors::load(tiny_26b.join("model.safetensors"), &Device::Cpu)
                .unwrap();
        let mut widened = HashMap::new();
        for (name, tensor) in raw_26b {
            if name.ends_with(".experts.gate_up_proj") {
                let mi = tensor.dim(1).unwrap() / 2;
                let gate = tensor.narrow(1, 0, mi).unwrap();
                let up = tensor.narrow(1, mi, mi).unwrap();
                let gate_w = Tensor::cat(&[&gate, &gate], 1).unwrap();
                let up_w = Tensor::cat(&[&up, &up], 1).unwrap();
                widened.insert(name, Tensor::cat(&[&gate_w, &up_w], 1).unwrap());
            } else if name.ends_with(".experts.down_proj") {
                widened.insert(name, Tensor::cat(&[&tensor, &tensor], 2).unwrap());
            } else {
                widened.insert(name, tensor);
            }
        }
        candle_core::safetensors::save(&widened, aligned_26b.path().join("model.safetensors"))
            .unwrap();

        // Untied `tiny_31b` variant (explicit `lm_head.weight` + `tie_word_embeddings: false`).
        let untied_31b = tempfile::tempdir().unwrap();
        let mut cfg_untied = read_json(&tiny_31b.join("config.json")).unwrap();
        cfg_untied["tie_word_embeddings"] = Json::from(false);
        cfg_untied["text_config"]["tie_word_embeddings"] = Json::from(false);
        write_config(untied_31b.path(), &cfg_untied);
        for file in [
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
        ] {
            copy_optional(&tiny_31b, untied_31b.path(), file).unwrap();
        }
        let mut raw_31b =
            candle_core::safetensors::load(tiny_31b.join("model.safetensors"), &Device::Cpu)
                .unwrap();
        let emb_copy = raw_31b["model.language_model.embed_tokens.weight"].clone();
        raw_31b.insert("lm_head.weight".into(), emb_copy);
        candle_core::safetensors::save(&raw_31b, untied_31b.path().join("model.safetensors"))
            .unwrap();

        let cases: [(&Path, &str, bool, bool); 3] = [
            (&tiny_31b, "31b-tied", false, false),
            (untied_31b.path(), "31b-untied", false, true),
            (aligned_26b.path(), "26b-moe", true, false),
        ];

        for (src_dir, label, is_moe, untied) in cases {
            for quant in [Quantize::Q4, Quantize::Q8] {
                let bits = match quant {
                    Quantize::Q4 => 4u32,
                    Quantize::Q8 => 8u32,
                    _ => unreachable!(),
                };
                for use_full in [false, true] {
                    let out_root = tempfile::tempdir().unwrap();
                    let out_dir = out_root.path().join("tier");
                    let spec = PrepareSpec::quantized(src_dir, &out_dir, quant);
                    let report = if use_full {
                        prepare_fully_quantized(&spec).unwrap()
                    } else {
                        prepare(&spec).unwrap()
                    };
                    assert!(!report.passthrough, "{label} {quant:?}");

                    let header = crate::provider::read_safetensors_header(
                        &out_dir.join("model.safetensors"),
                    )
                    .unwrap();
                    let block_bytes = |key: &str| {
                        let e = &header[key];
                        assert_eq!(e["dtype"].as_str().unwrap(), "U8", "{label} {key}");
                        let shape: Vec<usize> = serde_json::from_value(e["shape"].clone()).unwrap();
                        *shape.last().unwrap()
                    };

                    // Embed tokens (and untied lm_head) must stay 8-bit (`Q8_0`, 34 bytes/block) in both Q4 and Q8.
                    assert_eq!(
                        block_bytes("model.language_model.embed_tokens.weight"),
                        34,
                        "{label} {quant:?} embed_tokens must be Q8_0"
                    );
                    if untied {
                        assert_eq!(
                            block_bytes("lm_head.weight"),
                            34,
                            "{label} {quant:?} untied lm_head must be Q8_0"
                        );
                    }

                    // Body linears (and MoE 3-D stacked experts) are Q4_0 (18 bytes) in Q4, Q8_0 (34 bytes) in Q8.
                    let expected_body_block_bytes = if bits == 4 { 18 } else { 34 };
                    assert_eq!(
                        block_bytes("model.language_model.layers.0.self_attn.q_proj.weight"),
                        expected_body_block_bytes,
                        "{label} {quant:?} q_proj"
                    );
                    if is_moe {
                        assert_eq!(
                            block_bytes("model.language_model.layers.0.experts.gate_up_proj"),
                            expected_body_block_bytes,
                            "{label} {quant:?} experts.gate_up_proj"
                        );
                        assert_eq!(
                            block_bytes("model.language_model.layers.0.experts.down_proj"),
                            expected_body_block_bytes,
                            "{label} {quant:?} experts.down_proj"
                        );
                    }

                    // Vision encoder + projector + router + norms + scalars stay dense BF16 in every tier.
                    for (k, entry) in &header {
                        if k == "__metadata__" {
                            continue;
                        }
                        if k.starts_with("model.vision_tower.")
                            || k.starts_with("model.embed_vision.")
                            || k.contains(".router.")
                            || k.contains("norm")
                            || k.ends_with("layer_scalar")
                        {
                            let dt = entry["dtype"].as_str().unwrap();
                            assert!(
                                matches!(dt, "BF16" | "F32"),
                                "{label} {quant:?}: {k} unexpectedly quantized to {dt}"
                            );
                            if k.starts_with("model.vision_tower.") && k.ends_with(".weight") {
                                assert_eq!(dt, "BF16", "{label} {quant:?} vision {k}");
                            }
                        }
                    }

                    // `config.json` records `storage: "ggml"` and 8-bit vocabulary overrides for Q4.
                    let out_cfg = read_json(&out_dir.join("config.json")).unwrap();
                    let tier_spec = if bits == 4 {
                        QuantSpec::q4()
                    } else {
                        QuantSpec::q8()
                    };
                    assert_eq!(persisted_ggml_blocks(&out_cfg), Some(tier_spec));
                    let overrides = persisted_ggml_overrides(&out_cfg).unwrap();
                    if bits == 4 {
                        assert_eq!(
                            overrides.get("model.language_model.embed_tokens"),
                            Some(&QuantSpec::q8()),
                            "{label} Q4 must record embed_tokens override"
                        );
                        if untied {
                            assert_eq!(
                                overrides.get("lm_head"),
                                Some(&QuantSpec::q8()),
                                "{label} untied Q4 must record lm_head override"
                            );
                        }
                    }

                    // Only verify full load & census once per (model, quant) without running any forward pass.
                    if !use_full {
                        use core_llm::TextLlm;
                        // Refuses re-preparing an already prepared stored-GGML Gemma 4 snapshot before writing.
                        let re_out = tempfile::tempdir().unwrap();
                        let re_dir = re_out.path().join("re");
                        assert!(prepare(&PrepareSpec::quantized(&out_dir, &re_dir, quant)).is_err());
                        assert!(!re_dir.exists());

                        let load_spec = core_llm::LoadSpec {
                            cuda_graphs: Some(false),
                            ..core_llm::LoadSpec::dense(out_dir.display().to_string())
                        };
                        let provider = crate::provider::LlamaProvider::load(&load_spec).unwrap();
                        assert!(provider.descriptor().capabilities.supports_vision);
                        assert!(provider.is_quantized());
                        assert_eq!(
                            provider.load_record().target_quantization(),
                            ResidentQuantization::Bits(bits)
                        );

                        let census = provider.load_record().census.expect("weight census");
                        assert_eq!(census.projections.dense.count, 0);
                        let expected_head_projections = 1u64;
                        let expected_body = if is_moe { 329u64 } else { 41u64 };
                        assert_eq!(
                            census.projections.ggml.count,
                            expected_body + expected_head_projections,
                            "{label} {quant:?} projection count"
                        );
                        if bits == 4 {
                            assert_eq!(census.projections.ggml_8bit, expected_head_projections);
                            assert_eq!(census.projections.ggml_4bit, expected_body);
                        } else {
                            assert_eq!(
                                census.projections.ggml_8bit,
                                expected_body + expected_head_projections
                            );
                            assert_eq!(census.projections.ggml_4bit, 0);
                        }
                    }
                }
            }
        }
    }
}
