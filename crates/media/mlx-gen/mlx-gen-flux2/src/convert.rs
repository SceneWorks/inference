//! Native (Rust/MLX) FLUX.2-klein **single-file → diffusers** converter (sc-3136).
//!
//! Community FLUX.2-klein fine-tunes such as `wikeeyang/Flux2-Klein-9B-True-V2` ship the
//! transformer ONLY, as a single flat `.safetensors` in the original (ComfyUI/BFL) key
//! convention — no diffusers subfolders, no text-encoder/VAE. The [`flux2_klein_9b`] loader
//! ([`crate::loader::load_transformer`]) consumes the **diffusers** tree (its remap is a pure
//! 1:1 rename), so the on-disk tensors must already be in diffusers convention.
//!
//! [`convert_and_assemble`] reproduces, in Rust/MLX, the exact transforms the (now-retired,
//! sc-3032) Python `apps/worker/scene_worker/mlx_flux_convert.py` (sc-2235) applied — itself a
//! mirror of diffusers' `convert_flux2_transformer_checkpoint_to_diffusers`:
//!
//!   * key renames (`img_in` → `x_embedder`, `*.lin` → `*.linear`, …),
//!   * double-block fused `qkv` `[3·d, d]` row-split into `to_q`/`to_k`/`to_v` (img stream) and
//!     `add_q_proj`/`add_k_proj`/`add_v_proj` (txt stream),
//!   * single-block `linear1`/`linear2` → `to_qkv_mlp_proj`/`to_out` (1:1 — diffusers keeps the
//!     single block fused),
//!   * `final_layer.adaLN_modulation.1` → `norm_out.linear` WITH a **scale/shift swap**: BFL
//!     packs `(shift, scale)`; diffusers/this crate expect `(scale, shift)`. This one swap is
//!     load-bearing — that tensor modulates every output patch, so getting it wrong corrupts the
//!     whole image with a periodic weave (sc-2220).
//!
//! then assembles a complete local diffusers model dir by borrowing the untouched VAE / text
//! encoder / tokenizer / scheduler from an already-installed base FLUX.2-klein-9B snapshot.
//!
//! [`flux2_klein_9b`]: crate::model::load_klein_9b

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use mlx_gen::exec_policy::{materialize, materialize_all};
use mlx_gen::quant::{is_quant_aligned, quantize_cached, quantize_map};
#[cfg(test)]
use mlx_gen::quant::{load_dir_map, save_map};
use mlx_gen::safetensors_stream::{
    mlx_affine_quant_shapes, PlannedTensor, SafetensorsStreamReader, SafetensorsStreamWriter,
    StoredDtype, StreamWriteStats, STREAM_COPY_CHUNK_BYTES,
};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_rs::ops::{concatenate_axis, split};
use mlx_rs::{Array, Dtype};

/// Borrowed-from-base subdirs: a transformer-only fine-tune does not touch these, so taking them
/// from the installed base klein-9B is correct. Symlinked (absolute) to avoid duplicating the
/// multi-GB encoder/VAE weights on disk.
const BORROWED_SUBDIRS: &[&str] = &["vae", "text_encoder", "tokenizer", "scheduler"];
/// Borrowed-from-base top-level files (copied, not symlinked — small, and must survive the
/// worker's temp→final atomic rename as real files).
const BORROWED_FILES: &[&str] = &["model_index.json"];

/// Top-level (non-block) direct renames: original → diffusers.
const TOP_RENAMES: &[(&str, &str)] = &[
    ("img_in.weight", "x_embedder.weight"),
    ("txt_in.weight", "context_embedder.weight"),
    (
        "time_in.in_layer.weight",
        "time_guidance_embed.timestep_embedder.linear_1.weight",
    ),
    (
        "time_in.out_layer.weight",
        "time_guidance_embed.timestep_embedder.linear_2.weight",
    ),
    (
        "double_stream_modulation_img.lin.weight",
        "double_stream_modulation_img.linear.weight",
    ),
    (
        "double_stream_modulation_txt.lin.weight",
        "double_stream_modulation_txt.linear.weight",
    ),
    (
        "single_stream_modulation.lin.weight",
        "single_stream_modulation.linear.weight",
    ),
    ("final_layer.linear.weight", "proj_out.weight"),
];

/// Handled separately (scale/shift swap): `final_layer.adaLN_modulation.1` → `norm_out.linear`.
const ADALN_SOURCE: &str = "final_layer.adaLN_modulation.1.weight";
const ADALN_TARGET: &str = "norm_out.linear.weight";

/// Per-double-block renames (original suffix → diffusers suffix), excluding the fused qkv tensors
/// which are row-split below.
const DOUBLE_RENAMES: &[(&str, &str)] = &[
    ("img_attn.norm.query_norm.weight", "attn.norm_q.weight"),
    ("img_attn.norm.key_norm.weight", "attn.norm_k.weight"),
    ("img_attn.proj.weight", "attn.to_out.0.weight"),
    ("img_mlp.0.weight", "ff.linear_in.weight"),
    ("img_mlp.2.weight", "ff.linear_out.weight"),
    (
        "txt_attn.norm.query_norm.weight",
        "attn.norm_added_q.weight",
    ),
    ("txt_attn.norm.key_norm.weight", "attn.norm_added_k.weight"),
    ("txt_attn.proj.weight", "attn.to_add_out.weight"),
    ("txt_mlp.0.weight", "ff_context.linear_in.weight"),
    ("txt_mlp.2.weight", "ff_context.linear_out.weight"),
];

/// Fused qkv suffix → `(q, k, v)` target suffixes, per stream.
const DOUBLE_QKV: &[(&str, [&str; 3])] = &[
    (
        "img_attn.qkv.weight",
        ["attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"],
    ),
    (
        "txt_attn.qkv.weight",
        [
            "attn.add_q_proj.weight",
            "attn.add_k_proj.weight",
            "attn.add_v_proj.weight",
        ],
    ),
];

/// Per-single-block renames (1:1; diffusers keeps the fused single block).
const SINGLE_RENAMES: &[(&str, &str)] = &[
    ("linear1.weight", "attn.to_qkv_mlp_proj.weight"),
    ("linear2.weight", "attn.to_out.weight"),
    ("norm.query_norm.weight", "attn.norm_q.weight"),
    ("norm.key_norm.weight", "attn.norm_k.weight"),
];

/// Count the blocks under `prefix` (`max(i)+1` over keys matching `^{prefix}.{i}.…`), the fork's
/// `_count_blocks` — derives the layer count from the checkpoint itself rather than the config.
fn count_blocks<'a>(keys: impl Iterator<Item = &'a str>, prefix: &str) -> usize {
    let pat = format!("{prefix}.");
    let mut max_idx: Option<usize> = None;
    for k in keys {
        let Some(rest) = k.strip_prefix(&pat) else {
            continue;
        };
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        // Require a trailing '.' after the index so `double_blocks.10.` parses as 10, not a prefix
        // collision; a key like `double_blocksX` (no match) is already filtered by `strip_prefix`.
        if digits.is_empty() || !rest[digits.len()..].starts_with('.') {
            continue;
        }
        if let Ok(i) = digits.parse::<usize>() {
            max_idx = Some(max_idx.map_or(i, |m| m.max(i)));
        }
    }
    max_idx.map_or(0, |m| m + 1)
}

/// Row-split a `[3·d, …]` tensor into three equal `[d, …]` chunks along axis 0 (`mx.split(t, 3)`).
fn chunk3(t: &Array) -> Result<[Array; 3]> {
    let mut parts = split(t, 3, 0)?;
    if parts.len() != 3 {
        return Err(Error::Msg(format!(
            "fused qkv split expected 3 parts, got {} (shape {:?})",
            parts.len(),
            t.shape()
        )));
    }
    let v = parts.pop().unwrap();
    let k = parts.pop().unwrap();
    let q = parts.pop().unwrap();
    Ok([q, k, v])
}

/// Split a `[2·d, …]` tensor at the midpoint and swap the halves: BFL `(shift, scale)` →
/// diffusers `(scale, shift)`. Load-bearing (sc-2220).
fn swap_halves(t: &Array) -> Result<Array> {
    let parts = split(t, 2, 0)?;
    if parts.len() != 2 {
        return Err(Error::Msg(format!(
            "adaLN half-swap expected 2 parts, got {} (shape {:?})",
            parts.len(),
            t.shape()
        )));
    }
    Ok(concatenate_axis(&[&parts[1], &parts[0]], 0)?)
}

/// Map an original-format FLUX.2-klein transformer tensor set (`src`) onto the diffusers key set
/// (the fork's `build_target_state_dict`). Pure remapping — renames + qkv row-split + the adaLN
/// half-swap; no I/O. The produced keys are exactly the base diffusers transformer's keys.
pub fn build_target_state_dict(src: &Weights) -> Result<HashMap<String, Array>> {
    let mut out: HashMap<String, Array> = HashMap::new();

    for (s, d) in TOP_RENAMES {
        out.insert((*d).to_string(), src.require(s)?.clone());
    }
    out.insert(
        ADALN_TARGET.to_string(),
        swap_halves(src.require(ADALN_SOURCE)?)?,
    );

    let n_double = count_blocks(src.keys(), "double_blocks");
    for i in 0..n_double {
        let (s, d) = (
            format!("double_blocks.{i}"),
            format!("transformer_blocks.{i}"),
        );
        for (src_suffix, [q, k, v]) in DOUBLE_QKV {
            let [tq, tk, tv] = chunk3(src.require(&format!("{s}.{src_suffix}"))?)?;
            out.insert(format!("{d}.{q}"), tq);
            out.insert(format!("{d}.{k}"), tk);
            out.insert(format!("{d}.{v}"), tv);
        }
        for (src_suffix, dst_suffix) in DOUBLE_RENAMES {
            out.insert(
                format!("{d}.{dst_suffix}"),
                src.require(&format!("{s}.{src_suffix}"))?.clone(),
            );
        }
    }

    let n_single = count_blocks(src.keys(), "single_blocks");
    for i in 0..n_single {
        let (s, d) = (
            format!("single_blocks.{i}"),
            format!("single_transformer_blocks.{i}"),
        );
        for (src_suffix, dst_suffix) in SINGLE_RENAMES {
            out.insert(
                format!("{d}.{dst_suffix}"),
                src.require(&format!("{s}.{src_suffix}"))?.clone(),
            );
        }
    }

    Ok(out)
}

/// Read a safetensors file's tensor names + shapes from the JSON header alone (no weights) — the
/// fork's `_safetensors_header_keys` — through
/// gen-core's shared validated header parser
/// ([`safetensors_file_tensor_locations`](mlx_gen::gen_core::weightsmeta::safetensors_file_tensor_locations)):
/// bounded header length, typed errors for a malformed dimension, and offsets checked against the
/// dtype and the file length. Never reads the (multi-GB) weight body, so validating a real
/// checkpoint costs a few KB of I/O.
fn safetensors_header_shapes(path: &Path) -> Result<HashMap<String, Vec<i64>>> {
    mlx_gen::gen_core::weightsmeta::safetensors_file_tensor_locations(path)?
        .tensors
        .into_iter()
        .map(|location| {
            let header = location.header;
            let shape = header
                .shape
                .iter()
                .map(|&d| {
                    i64::try_from(d).map_err(|_| {
                        Error::Msg(format!(
                            "{}: tensor {} dimension {d} exceeds i64",
                            path.display(),
                            header.name
                        ))
                    })
                })
                .collect::<Result<Vec<i64>>>()?;
            Ok((header.name, shape))
        })
        .collect()
}

/// Hard guard: the produced key set + shapes must exactly match the base klein diffusers
/// transformer (the ground-truth layout the loader consumes). Catches a botched remap (missing /
/// extra / wrong-shape keys) at convert time rather than as garbage at generate time.
fn validate_shapes_against_base(
    produced: &HashMap<String, Vec<i64>>,
    base_transformer_dir: &Path,
) -> Result<()> {
    let mut base: HashMap<String, Vec<i64>> = HashMap::new();
    let mut shards: Vec<PathBuf> = std::fs::read_dir(base_transformer_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .filter(|p| !mlx_gen::gen_core::weightsmeta::is_hidden_file(p))
        .collect();
    shards.sort();
    for shard in &shards {
        base.extend(safetensors_header_shapes(shard)?);
    }
    if base.is_empty() {
        return Err(Error::Msg(format!(
            "no base transformer safetensors in {}",
            base_transformer_dir.display()
        )));
    }

    let mut missing: Vec<&String> = base.keys().filter(|k| !produced.contains_key(*k)).collect();
    let mut extra: Vec<&String> = produced.keys().filter(|k| !base.contains_key(*k)).collect();
    let mut bad_shape: Vec<&String> = produced
        .iter()
        .filter(|(k, v)| base.get(*k).is_some_and(|b| b != *v))
        .map(|(k, _)| k)
        .collect();
    if missing.is_empty() && extra.is_empty() && bad_shape.is_empty() {
        return Ok(());
    }
    missing.sort();
    extra.sort();
    bad_shape.sort();
    Err(Error::Msg(format!(
        "conversion validation FAILED vs base transformer: {} missing, {} extra, {} shape mismatch. \
         missing={:?} extra={:?} shape={:?}",
        missing.len(),
        extra.len(),
        bad_shape.len(),
        &missing[..missing.len().min(5)],
        &extra[..extra.len().min(5)],
        &bad_shape[..bad_shape.len().min(5)],
    )))
}

enum Flux2StreamAction {
    /// Direct 1:1 raw byte copy of the whole source tensor.
    Full { src_key: String },
    /// One contiguous axis-0 third (`part` in `0..3`) of a fused `[3·d, …]` qkv tensor.
    Third { src_key: String, part: u64 },
    /// Axis-0 half-swap (`[half..2·half]` followed by `[0..half]`) of `final_layer.adaLN_modulation.1`.
    SwapHalves { src_key: String },
}

/// Plan the exact diffusers output layout from the source `.safetensors` header alone (zero weight
/// payload bytes read). Mirrors [`build_target_state_dict`] 1:1.
fn plan_target_state_dict(
    reader: &SafetensorsStreamReader,
) -> Result<(Vec<PlannedTensor>, BTreeMap<String, Flux2StreamAction>)> {
    let mut planned = Vec::new();
    let mut actions = BTreeMap::new();

    for (s, d) in TOP_RENAMES {
        let info = reader.require(s)?;
        planned.push(PlannedTensor::new(*d, info.dtype, info.shape.clone()));
        actions.insert(
            (*d).to_string(),
            Flux2StreamAction::Full {
                src_key: (*s).to_string(),
            },
        );
    }

    let adaln = reader.require(ADALN_SOURCE)?;
    if adaln.shape.is_empty() || adaln.shape[0] % 2 != 0 {
        return Err(Error::Msg(format!(
            "adaLN half-swap expected even axis-0 dim, got shape {:?}",
            adaln.shape
        )));
    }
    planned.push(PlannedTensor::new(
        ADALN_TARGET,
        adaln.dtype,
        adaln.shape.clone(),
    ));
    actions.insert(
        ADALN_TARGET.to_string(),
        Flux2StreamAction::SwapHalves {
            src_key: ADALN_SOURCE.to_string(),
        },
    );

    let n_double = count_blocks(reader.keys(), "double_blocks");
    for i in 0..n_double {
        let (s, d) = (
            format!("double_blocks.{i}"),
            format!("transformer_blocks.{i}"),
        );
        for (src_suffix, [q, k, v]) in DOUBLE_QKV {
            let src_key = format!("{s}.{src_suffix}");
            let info = reader.require(&src_key)?;
            if info.shape.is_empty() || info.shape[0] % 3 != 0 {
                return Err(Error::Msg(format!(
                    "fused qkv split expected axis-0 dim divisible by 3, got shape {:?}",
                    info.shape
                )));
            }
            let mut part_shape = info.shape.clone();
            part_shape[0] /= 3;
            for (part, dst_suffix) in [q, k, v].into_iter().enumerate() {
                let dst_key = format!("{d}.{dst_suffix}");
                planned.push(PlannedTensor::new(&dst_key, info.dtype, part_shape.clone()));
                actions.insert(
                    dst_key,
                    Flux2StreamAction::Third {
                        src_key: src_key.clone(),
                        part: part as u64,
                    },
                );
            }
        }
        for (src_suffix, dst_suffix) in DOUBLE_RENAMES {
            let src_key = format!("{s}.{src_suffix}");
            let info = reader.require(&src_key)?;
            let dst_key = format!("{d}.{dst_suffix}");
            planned.push(PlannedTensor::new(&dst_key, info.dtype, info.shape.clone()));
            actions.insert(dst_key, Flux2StreamAction::Full { src_key });
        }
    }

    let n_single = count_blocks(reader.keys(), "single_blocks");
    for i in 0..n_single {
        let (s, d) = (
            format!("single_blocks.{i}"),
            format!("single_transformer_blocks.{i}"),
        );
        for (src_suffix, dst_suffix) in SINGLE_RENAMES {
            let src_key = format!("{s}.{src_suffix}");
            let info = reader.require(&src_key)?;
            let dst_key = format!("{d}.{dst_suffix}");
            planned.push(PlannedTensor::new(&dst_key, info.dtype, info.shape.clone()));
            actions.insert(dst_key, Flux2StreamAction::Full { src_key });
        }
    }

    Ok((planned, actions))
}

/// Remove an existing path (file, symlink, or directory) if present, so a re-convert is idempotent.
fn remove_if_exists(path: &Path) -> Result<()> {
    // `symlink_metadata` does not follow the link, so a dangling symlink is still detected.
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => std::fs::remove_dir_all(path)?,
        Ok(_) => std::fs::remove_file(path)?,
        Err(ref e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

/// Convert `source_file` (an original single-file FLUX.2-klein transformer in BFL convention) into
/// `out_dir` as a complete diffusers model dir, borrowing the VAE / text encoder / tokenizer /
/// scheduler from `base_dir` (an installed base FLUX.2-klein-9B diffusers snapshot). Returns
/// `out_dir`. The result loads directly through [`crate::model::load_klein_9b`] (engine id
/// `flux2_klein_9b`) via the worker's `modelPath` seam.
///
/// Faithful Rust/MLX port of the retired Python `mlx_flux_convert.py::convert_and_assemble`
/// (sc-2235 / sc-3136), streaming tensor-by-tensor directly from the source `.safetensors` into
/// `transformer/diffusion_pytorch_model.safetensors` through a bounded chunk buffer (SW-7449 /
/// OPT-22) so host RAM stays O(1) instead of materializing the full ~18 GB checkpoint. The
/// borrowed subdirs are absolute symlinks (so they survive the worker's temp→final atomic rename
/// without duplicating multi-GB weights); `model_index.json` and the transformer `config.json` are
/// copied as real files.
pub fn convert_and_assemble(
    source_file: impl AsRef<Path>,
    base_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
) -> Result<PathBuf> {
    let (out, _stats) = convert_and_assemble_with_stats(source_file, base_dir, out_dir)?;
    Ok(out)
}

/// [`convert_and_assemble`] returning streaming residency telemetry (used by tests to assert O(1)
/// peak live tensor allocation).
pub(crate) fn convert_and_assemble_with_stats(
    source_file: impl AsRef<Path>,
    base_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
) -> Result<(PathBuf, StreamWriteStats)> {
    let source = source_file.as_ref();
    let base = base_dir.as_ref();
    let out = out_dir.as_ref();
    let base_transformer = base.join("transformer");
    if !source.is_file() {
        return Err(Error::Msg(format!(
            "source transformer file not found: {}",
            source.display()
        )));
    }
    if !base_transformer.is_dir() {
        return Err(Error::Msg(format!(
            "base transformer dir not found: {}",
            base_transformer.display()
        )));
    }

    // Header-only open, layout plan, and base-shape validation before reading any weight bytes.
    let mut reader = SafetensorsStreamReader::open(source)?;
    let (planned, actions) = plan_target_state_dict(&reader)?;
    let produced_shapes: HashMap<String, Vec<i64>> = planned
        .iter()
        .map(|tensor| {
            let shape = tensor
                .shape
                .iter()
                .map(|&d| {
                    i64::try_from(d).map_err(|_| {
                        Error::Msg(format!(
                            "{}: tensor {} dimension {d} exceeds i64",
                            source.display(),
                            tensor.name
                        ))
                    })
                })
                .collect::<Result<Vec<i64>>>()?;
            Ok((tensor.name.clone(), shape))
        })
        .collect::<Result<_>>()?;
    validate_shapes_against_base(&produced_shapes, &base_transformer)?;

    let out_transformer = out.join("transformer");
    std::fs::create_dir_all(&out_transformer)?;
    let mut writer = SafetensorsStreamWriter::create(
        out_transformer.join("diffusion_pytorch_model.safetensors"),
        planned,
        None,
    )?;
    let mut scratch = vec![0u8; STREAM_COPY_CHUNK_BYTES];
    while let Some(dst_key) = writer.next_name().map(str::to_owned) {
        match &actions[&dst_key] {
            Flux2StreamAction::Full { src_key } => {
                let bytes = reader.require(src_key)?.data_bytes;
                writer.write_from_reader_ranges(
                    &dst_key,
                    &mut reader,
                    &[(src_key.as_str(), 0, bytes)],
                    &mut scratch,
                )?;
            }
            Flux2StreamAction::Third { src_key, part } => {
                let third = reader.require(src_key)?.data_bytes / 3;
                writer.write_from_reader_ranges(
                    &dst_key,
                    &mut reader,
                    &[(src_key.as_str(), *part * third, third)],
                    &mut scratch,
                )?;
            }
            Flux2StreamAction::SwapHalves { src_key } => {
                let half = reader.require(src_key)?.data_bytes / 2;
                writer.write_from_reader_ranges(
                    &dst_key,
                    &mut reader,
                    &[(src_key.as_str(), half, half), (src_key.as_str(), 0, half)],
                    &mut scratch,
                )?;
            }
        }
    }
    let stats = writer.finish()?;
    std::fs::copy(
        base_transformer.join("config.json"),
        out_transformer.join("config.json"),
    )?;

    // Borrow the untouched components from the base klein snapshot.
    for name in BORROWED_FILES {
        let src_path = std::fs::canonicalize(base.join(name))?;
        let dst = out.join(name);
        remove_if_exists(&dst)?;
        std::fs::copy(&src_path, &dst)?;
    }
    for name in BORROWED_SUBDIRS {
        let src_path = base.join(name);
        if !src_path.exists() {
            return Err(Error::Msg(format!(
                "base component missing: {}",
                src_path.display()
            )));
        }
        // Absolute target so the symlink survives a temp→final rename of `out`.
        let src_path = std::fs::canonicalize(&src_path)?;
        let dst = out.join(name);
        remove_if_exists(&dst)?;
        std::os::unix::fs::symlink(&src_path, &dst)?;
    }

    Ok((out.to_path_buf(), stats))
}

// ============================================================================================
// FLUX.2-dev pre-quantization (sc-5917)
// ============================================================================================
//
// Offline one-shot: pack the dense bf16 dev DiT (~60 GB) and Mistral text encoder (~45 GB) into
// group-wise-affine Q4/Q8 weights *on disk*, plus a `quantization` manifest per component, so the
// published snapshot loads straight into packed quantized Linears.
//
// This is the low-memory-floor path. The dev `load_variant` loads all three components dense
// THEN quantizes in place, so an *in-app* quantize peaks at ~105 GB resident (DiT + TE bf16)
// before any packing — over the 128 GB ceiling and impossible on smaller Macs. Quantizing on disk
// here moves that bf16 transient to a one-off offline convert; the shipped snapshot is already
// packed, so the consume side ([`crate::loader`] → `from_weights_quant`) never builds a dense
// weight — the resident set is the Q4 packs (~17 GB DiT + ~13 GB TE).
//
// Mirrors `mlx_gen_scail2::convert::quantize_scail2_dit` (same `mlx_rs::ops::quantize`, byte-equal
// to the load-time `AdaptableLinear::quantize` / `nn.quantize(bf16)`), differing only in the
// FLUX.2 key layout and the two predicates below. Run it on a 128 GB Mac against the real dense
// snapshot — see `tests/quant_prequantize_real_weights.rs` (`#[ignore]`).

/// The four DiT tensor suffixes that are **not** Linears and so stay dense — every block's
/// self/cross qk-RMSNorm. Everything else `…​.weight` in the transformer is a bias-less Linear the
/// fork's `nn.quantize` packs (matching [`crate::transformer::Flux2Transformer::quantize`]): the
/// q/k/v/o + add_{q,k,v}_proj + to_add_out + to_out(.0) + to_qkv_mlp_proj projections, the
/// ff/ff_context linears, x/context embedders, the modulations, time + guidance embedders,
/// `norm_out.linear`, and `proj_out`. The shape guard in [`quantize_map`] is the backstop (a 1-D
/// norm is never group-quantizable), so this list is faithfulness, not safety.
const DIT_DENSE_NORM_SUFFIXES: &[&str] = &[".norm_q", ".norm_k", ".norm_added_q", ".norm_added_k"];

/// `true` iff the DiT base key (an `…​.weight` name minus `.weight`) names a quantizable Linear —
/// i.e. it is **not** one of the [`DIT_DENSE_NORM_SUFFIXES`] qk-RMSNorms.
fn is_dit_quant_target(base: &str) -> bool {
    !DIT_DENSE_NORM_SUFFIXES.iter().any(|s| base.ends_with(s))
}

/// The Mistral language-tower Linear suffixes the TE consumer
/// ([`crate::text_encoder::Qwen3TextEncoder::quantize`]) packs: the GQA q/k/v/o projections and the
/// SwiGLU gate/up/down. The token `embed_tokens` table is handled separately (it is an Embedding,
/// not suffix-matched). RMSNorms (`input_layernorm`, `post_attention_layernorm`, `model.norm`) and
/// the unused Pixtral vision tower / multimodal projector pass through dense.
const TE_LINEAR_SUFFIXES: &[&str] = &[
    ".q_proj",
    ".k_proj",
    ".v_proj",
    ".o_proj",
    ".gate_proj",
    ".up_proj",
    ".down_proj",
];

/// `true` iff the TE base key names a quantizable language-tower tensor: a [`TE_LINEAR_SUFFIXES`]
/// projection **or** the `…​.embed_tokens` table, under the `language_model.model.` prefix only.
/// A *positive* predicate (unlike the DiT's negative one) so the vision tower is left untouched.
pub(crate) fn is_te_quant_target(base: &str) -> bool {
    if !base.contains("language_model.model.") {
        return false;
    }
    base.ends_with(".embed_tokens") || TE_LINEAR_SUFFIXES.iter().any(|s| base.ends_with(s))
}

/// Pre-quantize a FLUX.2-dev **transformer** weight map (the on-disk diffusers key layout, before
/// the loader's `to_out.0`/`timestep_embedder` renames). Packs every Linear, leaves the qk-RMSNorms
/// dense. See [`quantize_map`].
pub fn quantize_flux2_transformer(
    map: HashMap<String, Array>,
    bits: i32,
    group_size: i32,
) -> Result<HashMap<String, Array>> {
    quantize_map(map, bits, group_size, is_dit_quant_target)
}

/// Pre-quantize a FLUX.2-dev **text-encoder** weight map (a `Mistral3ForConditionalGeneration`
/// tree). Packs the language tower's q/k/v/o + gate/up/down Linears and the token embedding; the
/// vision tower / projector / norms pass through dense. See [`quantize_map`].
pub fn quantize_flux2_text_encoder(
    map: HashMap<String, Array>,
    bits: i32,
    group_size: i32,
) -> Result<HashMap<String, Array>> {
    quantize_map(map, bits, group_size, is_te_quant_target)
}

/// Copy `src/config.json` to `dst/config.json` with a `"quantization": {"bits", "group_size"}`
/// block added (the manifest [`crate::loader`] reads to enable the packed loader). A missing source
/// config starts from an empty object.
fn write_quantized_config(src: &Path, dst: &Path, bits: i32, group_size: i32) -> Result<()> {
    let src_cfg = src.join("config.json");
    let mut v: serde_json::Value = if src_cfg.exists() {
        serde_json::from_str(&mlx_gen::gen_core::__model_input_choose!(
            std::fs::read_to_string(&src_cfg),
            mlx_gen::gen_core::model_input_proof::read_configuration_to_string(&src_cfg)
        )?)
        .map_err(|e| Error::Msg(format!("flux2: parse {}: {e}", src_cfg.display())))?
    } else {
        serde_json::json!({})
    };
    v["quantization"] = serde_json::json!({ "bits": bits, "group_size": group_size });
    let text = serde_json::to_string_pretty(&v)
        .map_err(|e| Error::Msg(format!("flux2: serialize config.json: {e}")))?;
    std::fs::create_dir_all(dst)?;
    std::fs::write(dst.join("config.json"), text)?;
    Ok(())
}

/// Refuse a `src` component that is **already packed**.
///
/// Quantizing packed weights is not a no-op, it is garbage: the packed tensors are `u32` code
/// words plus scales, so re-quantizing them produces shapes that survive the write and then fail
/// several layers into the forward pass — historically an `rms_norm` size exception six seconds
/// into a load, naming a subsystem that has nothing to do with the mistake.
///
/// This mirrors the load-time refusal every registry loader already gets from
/// [`mlx_gen::quant::needs_load_time_quant`], for the offline converters, which had no equivalent
/// check: a quant tier is a creative choice and must never be silently substituted (epic 11037
/// SC#5). Failing here also means nothing is written, so a caller that caches its output to a
/// stable path cannot leave a half-written garbage snapshot behind for the next run to reuse.
fn reject_packed_source(src: &Path, component: &str, requested_bits: i32) -> Result<()> {
    match mlx_gen::quant::packed_quant_bits_at(src)? {
        None => Ok(()),
        Some(packed) => Err(Error::Msg(format!(
            "flux2: {} is already a pre-quantized Q{packed} {component}, but Q{requested_bits} \
             pre-quantization was requested; quantizing packed weights produces garbage that only \
             fails later, inside the forward pass. Point at a dense snapshot, or use the Q{packed} \
             snapshot as-is.",
            src.display()
        ))),
    }
}

enum QuantDirStreamAction {
    Passthrough { src_key: String },
    Quantized { src_key: String, base: String },
}

/// Stream-quantize every shard under `src` directly into `dst_file`, keeping peak live residency
/// bounded to one weight tensor + its packed `(weight, scales, biases)` triple. Unpacked tensors
/// stream directly from their source shard without allocating MLX arrays. Mirrors
/// [`mlx_gen::quant::quantize_map`] bit-for-bit.
fn stream_quantize_dir(
    src: &Path,
    dst_file: &Path,
    bits: i32,
    group_size: i32,
    is_target: impl Fn(&str) -> bool,
) -> Result<StreamWriteStats> {
    let mut reader = SafetensorsStreamReader::open_dir(src)?;
    let mut planned = Vec::with_capacity(reader.len() * 2);
    let mut actions: BTreeMap<String, QuantDirStreamAction> = BTreeMap::new();

    for (name, info) in reader.iter() {
        let base = name.strip_suffix(".weight").filter(|b| is_target(b));
        let packable = base.is_some()
            && info.shape.len() == 2
            && i32::try_from(info.shape[1])
                .is_ok_and(|in_f| is_quant_aligned(in_f, group_size) && in_f >= group_size);
        if let (Some(base), true) = (base, packable) {
            let (wq_shape, sb_shape) = mlx_affine_quant_shapes(&info.shape, bits, group_size)?;
            let base = base.to_string();
            for (out_name, dtype, shape) in [
                (format!("{base}.weight"), StoredDtype::U32, wq_shape),
                (
                    format!("{base}.scales"),
                    StoredDtype::BF16,
                    sb_shape.clone(),
                ),
                (format!("{base}.biases"), StoredDtype::BF16, sb_shape),
            ] {
                planned.push(PlannedTensor::new(&out_name, dtype, shape));
                if actions
                    .insert(
                        out_name.clone(),
                        QuantDirStreamAction::Quantized {
                            src_key: name.to_string(),
                            base: base.clone(),
                        },
                    )
                    .is_some()
                {
                    return Err(Error::Msg(format!(
                        "flux2: duplicate quantized output key {out_name:?}"
                    )));
                }
            }
        } else {
            planned.push(PlannedTensor::new(name, info.dtype, info.shape.clone()));
            if actions
                .insert(
                    name.to_string(),
                    QuantDirStreamAction::Passthrough {
                        src_key: name.to_string(),
                    },
                )
                .is_some()
            {
                return Err(Error::Msg(format!("flux2: duplicate output key {name:?}")));
            }
        }
    }

    let mut writer = SafetensorsStreamWriter::create(dst_file, planned, None)?;
    let mut scratch = vec![0u8; STREAM_COPY_CHUNK_BYTES];
    let mut pending_quant: BTreeMap<String, Array> = BTreeMap::new();
    let mut pending_bytes: u64 = 0;

    while let Some(dst_key) = writer.next_name().map(str::to_owned) {
        match &actions[&dst_key] {
            QuantDirStreamAction::Passthrough { src_key } => {
                let bytes = reader.require(src_key)?.data_bytes;
                writer.observe_live(pending_quant.len(), pending_bytes);
                writer.write_from_reader_ranges(
                    &dst_key,
                    &mut reader,
                    &[(src_key.as_str(), 0, bytes)],
                    &mut scratch,
                )?;
            }
            QuantDirStreamAction::Quantized { src_key, base } => {
                if !pending_quant.contains_key(&dst_key) {
                    let src_arr = reader.read_array(src_key)?;
                    let wbf16 = if src_arr.dtype() == Dtype::Bfloat16 {
                        src_arr
                    } else {
                        let src_bytes = src_arr.nbytes() as u64;
                        let cast = src_arr.as_dtype(Dtype::Bfloat16)?;
                        materialize(&cast)?;
                        writer.observe_live(
                            pending_quant.len() + 2,
                            pending_bytes
                                .saturating_add(src_bytes)
                                .saturating_add(cast.nbytes() as u64),
                        );
                        drop(src_arr);
                        cast
                    };
                    let wbf16_bytes = wbf16.nbytes() as u64;
                    let (wq, scales, biases) = quantize_cached(&wbf16, group_size, bits)?;
                    materialize_all([&wq, &scales, &biases])?;
                    let packed_bytes = (wq.nbytes() + scales.nbytes() + biases.nbytes()) as u64;
                    writer.observe_live(
                        pending_quant.len() + 4,
                        pending_bytes
                            .saturating_add(wbf16_bytes)
                            .saturating_add(packed_bytes),
                    );
                    drop(wbf16);
                    pending_quant.insert(format!("{base}.weight"), wq);
                    pending_quant.insert(format!("{base}.scales"), scales);
                    pending_quant.insert(format!("{base}.biases"), biases);
                    pending_bytes = pending_bytes.saturating_add(packed_bytes);
                }
                let arr = pending_quant
                    .remove(&dst_key)
                    .expect("quantized output part present");
                let arr_bytes = arr.nbytes() as u64;
                writer.observe_live(pending_quant.len() + 1, pending_bytes);
                writer.write_array(&dst_key, &arr)?;
                pending_bytes = pending_bytes.saturating_sub(arr_bytes);
                drop(arr);
            }
        }
    }
    if !pending_quant.is_empty() {
        return Err(Error::Msg(
            "flux2: streaming pre-quantization left unwritten quantized parts".into(),
        ));
    }
    writer.finish()
}

/// Offline one-shot: read the dense bf16 `src` **transformer** dir (sharded `*.safetensors` +
/// `config.json`) and write a pre-quantized `dst` transformer dir — a single packed Q4/Q8
/// `diffusion_pytorch_model.safetensors` + `config.json` (with the `quantization` manifest). The
/// VAE / tokenizer / scheduler are unchanged; the caller copies or symlinks them alongside to
/// complete the turnkey snapshot. `group_size` is the mflux/reference default of 64.
///
/// Errors, writing nothing, when `src` is already a packed snapshot: re-quantizing packed weights
/// produces garbage that only fails later, inside the forward pass, so the converter refuses rather
/// than substituting a tier (epic 11037 SC#5).
pub fn quantize_flux2_dit(src: &Path, dst: &Path, bits: i32, group_size: i32) -> Result<()> {
    let _ = quantize_flux2_dit_with_stats(src, dst, bits, group_size)?;
    Ok(())
}

pub(crate) fn quantize_flux2_dit_with_stats(
    src: &Path,
    dst: &Path,
    bits: i32,
    group_size: i32,
) -> Result<StreamWriteStats> {
    reject_packed_source(src, "transformer", bits)?;
    std::fs::create_dir_all(dst)?;
    let stats = stream_quantize_dir(
        src,
        &dst.join("diffusion_pytorch_model.safetensors"),
        bits,
        group_size,
        is_dit_quant_target,
    )?;
    write_quantized_config(src, dst, bits, group_size)?;
    Ok(stats)
}

/// Offline one-shot: read the dense bf16 `src` **text_encoder** dir and write a pre-quantized `dst`
/// text_encoder dir — a single packed `model.safetensors` + `config.json` (with the `quantization`
/// manifest). The unused Pixtral vision tower / projector tensors pass through dense (they are
/// small relative to the language tower and reserved for the edit path, sc-5919).
///
/// Errors, writing nothing, when `src` is already a packed snapshot: re-quantizing packed weights
/// produces garbage that only fails later, inside the forward pass, so the converter refuses rather
/// than substituting a tier (epic 11037 SC#5).
pub fn quantize_flux2_text_encoder_dir(
    src: &Path,
    dst: &Path,
    bits: i32,
    group_size: i32,
) -> Result<()> {
    let _ = quantize_flux2_text_encoder_dir_with_stats(src, dst, bits, group_size)?;
    Ok(())
}

pub(crate) fn quantize_flux2_text_encoder_dir_with_stats(
    src: &Path,
    dst: &Path,
    bits: i32,
    group_size: i32,
) -> Result<StreamWriteStats> {
    reject_packed_source(src, "text_encoder", bits)?;
    std::fs::create_dir_all(dst)?;
    let stats = stream_quantize_dir(
        src,
        &dst.join("model.safetensors"),
        bits,
        group_size,
        is_te_quant_target,
    )?;
    write_quantized_config(src, dst, bits, group_size)?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::{all_close, quantize};
    use mlx_rs::Dtype;

    /// Write a component dir holding only a `config.json` — enough for the packed-source guard,
    /// which reads the marker and nothing else. No weights, no device, no GPU.
    fn component_dir(tmp: &tempfile::TempDir, name: &str, config: &str) -> PathBuf {
        let dir = tmp.path().join(format!("mlx_gen_flux2_guard_{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        dir
    }

    /// The real failure this guard closes: `flux2-dev-q8` is already Q8-packed, a harness asks for
    /// Q4 over it, and the run dies inside `rms_norm` six seconds later with a message about the
    /// wrong subsystem. Refuse it up front, naming both tiers and the fix.
    #[test]
    fn prequantizing_a_packed_source_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let src = component_dir(
            &tmp,
            "packed",
            r#"{"quantization": {"bits": 8, "group_size": 64}}"#,
        );
        let dst_tmp = tempfile::tempdir().unwrap();
        let dst = dst_tmp.path().join("dst");

        let err = quantize_flux2_dit(&src, &dst, 4, 64)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Q8"), "must name the on-disk tier: {err}");
        assert!(err.contains("Q4"), "must name the requested tier: {err}");
        assert!(
            !dst.exists(),
            "a refused conversion must write nothing, so a cached dst cannot hold garbage"
        );

        // The text-encoder converter carries the identical guard.
        assert!(quantize_flux2_text_encoder_dir(&src, &dst, 4, 64).is_err());
        assert!(!dst.exists());

        std::fs::remove_dir_all(&src).unwrap();
    }

    /// A dense source has no `quantization` marker and must pass the guard untouched — the guard
    /// only rejects, it never decides a tier. (It fails later for want of weights, which is a
    /// different error and proves the guard let it through.)
    #[test]
    fn a_dense_source_passes_the_guard() {
        let tmp = tempfile::tempdir().unwrap();
        let dense = component_dir(
            &tmp,
            "dense",
            r#"{"_class_name": "Flux2Transformer2DModel"}"#,
        );
        assert!(mlx_gen::quant::packed_quant_bits_at(&dense)
            .unwrap()
            .is_none());

        let no_config_tmp = tempfile::tempdir().unwrap();
        let no_config = no_config_tmp.path().to_path_buf();
        assert!(mlx_gen::quant::packed_quant_bits_at(&no_config)
            .unwrap()
            .is_none());

        std::fs::remove_dir_all(&dense).unwrap();
    }

    /// Exact (bit-equal) array comparison via `all_close` with zero tolerance.
    fn exact_eq(a: &Array, b: &Array) -> bool {
        a.shape() == b.shape() && all_close(a, b, 0.0, 0.0, false).unwrap().item::<bool>()
    }

    /// F-097: the header reader parses shapes from the prefix + JSON header alone, ignoring the
    /// (here, deliberately present) weight body, and rejects an out-of-range header length.
    #[test]
    fn header_shapes_reads_header_without_body() {
        use std::io::Write;
        let header =
            br#"{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"__metadata__":{"a":"b"}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
        buf.extend_from_slice(header);
        buf.extend_from_slice(&[7u8; 24]); // the "weights" body — must not be needed.
        let path_tmp = tempfile::tempdir().unwrap();
        let path = path_tmp.path().join("mlx_gen_flux2_hdr_ok.safetensors");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&buf)
            .unwrap();

        let shapes = safetensors_header_shapes(&path).unwrap();
        assert_eq!(shapes.len(), 1, "__metadata__ is skipped");
        assert_eq!(shapes.get("w"), Some(&vec![2i64, 3]));
        std::fs::remove_file(&path).ok();

        // A header length beyond the shared cap is rejected (not allocated).
        let mut bad = Vec::new();
        bad.extend_from_slice(&(1u64 << 40).to_le_bytes()); // claims a 1 TiB header
        bad.extend_from_slice(b"{}");
        let bad_path_tmp = tempfile::tempdir().unwrap();
        let bad_path = bad_path_tmp
            .path()
            .join("mlx_gen_flux2_hdr_bad.safetensors");
        std::fs::File::create(&bad_path)
            .unwrap()
            .write_all(&bad)
            .unwrap();
        let err = safetensors_header_shapes(&bad_path)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds the"), "{err}");
        std::fs::remove_file(&bad_path).ok();
    }

    /// `chunk3` row-splits `[3·d, c]` into three `[d, c]` chunks, in order.
    #[test]
    fn chunk3_splits_rows_in_order() {
        // rows 0,1 = q ; 2,3 = k ; 4,5 = v ; each row tagged by its value.
        let t = Array::from_slice(
            &[
                0.0f32, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0,
            ],
            &[6, 2],
        );
        let [q, k, v] = chunk3(&t).unwrap();
        assert!(exact_eq(
            &q,
            &Array::from_slice(&[0.0f32, 0.0, 1.0, 1.0], &[2, 2])
        ));
        assert!(exact_eq(
            &k,
            &Array::from_slice(&[2.0f32, 2.0, 3.0, 3.0], &[2, 2])
        ));
        assert!(exact_eq(
            &v,
            &Array::from_slice(&[4.0f32, 4.0, 5.0, 5.0], &[2, 2])
        ));
    }

    /// `swap_halves` swaps the top and bottom halves: `(shift, scale)` → `(scale, shift)`.
    #[test]
    fn swap_halves_swaps_top_and_bottom() {
        // top half (rows 0,1) = "shift" = 1 ; bottom half (rows 2,3) = "scale" = 9.
        let t = Array::from_slice(&[1.0f32, 1.0, 1.0, 1.0, 9.0, 9.0, 9.0, 9.0], &[4, 2]);
        let out = swap_halves(&t).unwrap();
        // After the swap, the top half must be the old bottom (scale=9), bottom the old top (shift=1).
        let expected = Array::from_slice(&[9.0f32, 9.0, 9.0, 9.0, 1.0, 1.0, 1.0, 1.0], &[4, 2]);
        assert!(exact_eq(&out, &expected));
    }

    #[test]
    fn count_blocks_handles_double_digits_and_collisions() {
        let keys = [
            "double_blocks.0.img_attn.qkv.weight",
            "double_blocks.7.img_attn.qkv.weight",
            "double_blocks.10.img_attn.qkv.weight",
            "single_blocks.0.linear1.weight",
            "single_blocks.23.linear2.weight",
            "img_in.weight",           // no block prefix
            "double_blocksX.0.weight", // prefix collision — must not match
        ];
        assert_eq!(count_blocks(keys.iter().copied(), "double_blocks"), 11);
        assert_eq!(count_blocks(keys.iter().copied(), "single_blocks"), 24);
        assert_eq!(count_blocks(keys.iter().copied(), "missing_blocks"), 0);
    }

    /// End-to-end on a synthetic single-file checkpoint shaped like the real klein transformer
    /// (tiny dims): the produced key set must match the expected diffusers layout, with the qkv
    /// split and adaLN swap applied. No real weights — exercises the pure remap.
    #[test]
    fn build_target_state_dict_synthetic_layout() {
        let tmp = tempfile::tempdir().unwrap();
        use std::collections::HashSet;

        // Minimal synthetic dims: d=4 (so qkv = 3·4 = 12 rows, adaLN = 2·4 = 8 rows), 2 double +
        // 1 single block. Shapes need only be split-compatible on axis 0.
        let d = 4i32;
        let ones = |rows: i32, cols: i32| Array::ones::<f32>(&[rows, cols]).unwrap();
        let mut src = Weights::from_file(write_tmp_weights(
            &tmp,
            &[
                ("img_in.weight", ones(d, 8)),
                ("txt_in.weight", ones(d, 8)),
                ("time_in.in_layer.weight", ones(d, 8)),
                ("time_in.out_layer.weight", ones(d, d)),
                ("double_stream_modulation_img.lin.weight", ones(d, d)),
                ("double_stream_modulation_txt.lin.weight", ones(d, d)),
                ("single_stream_modulation.lin.weight", ones(d, d)),
                ("final_layer.linear.weight", ones(d, d)),
                ("final_layer.adaLN_modulation.1.weight", ones(2 * d, d)),
            ],
        ))
        .unwrap();
        for i in 0..2 {
            for (suf, rows, cols) in [
                ("img_attn.qkv.weight", 3 * d, d),
                ("txt_attn.qkv.weight", 3 * d, d),
                ("img_attn.norm.query_norm.weight", d, 1),
                ("img_attn.norm.key_norm.weight", d, 1),
                ("img_attn.proj.weight", d, d),
                ("img_mlp.0.weight", d, d),
                ("img_mlp.2.weight", d, d),
                ("txt_attn.norm.query_norm.weight", d, 1),
                ("txt_attn.norm.key_norm.weight", d, 1),
                ("txt_attn.proj.weight", d, d),
                ("txt_mlp.0.weight", d, d),
                ("txt_mlp.2.weight", d, d),
            ] {
                src.insert(format!("double_blocks.{i}.{suf}"), ones(rows, cols));
            }
        }
        for (suf, rows, cols) in [
            ("linear1.weight", d, d),
            ("linear2.weight", d, d),
            ("norm.query_norm.weight", d, 1),
            ("norm.key_norm.weight", d, 1),
        ] {
            src.insert(format!("single_blocks.0.{suf}"), ones(rows, cols));
        }

        let out = build_target_state_dict(&src).unwrap();
        let got: HashSet<&str> = out.keys().map(String::as_str).collect();

        // Spot-check the load-bearing transforms produced the right keys.
        for expected in [
            "x_embedder.weight",
            "context_embedder.weight",
            "time_guidance_embed.timestep_embedder.linear_1.weight",
            "proj_out.weight",
            "norm_out.linear.weight",
            "transformer_blocks.0.attn.to_q.weight",
            "transformer_blocks.0.attn.to_k.weight",
            "transformer_blocks.0.attn.to_v.weight",
            "transformer_blocks.1.attn.add_q_proj.weight",
            "transformer_blocks.1.attn.add_v_proj.weight",
            "transformer_blocks.0.attn.to_out.0.weight",
            "transformer_blocks.0.ff.linear_in.weight",
            "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight",
            "single_transformer_blocks.0.attn.to_out.weight",
        ] {
            assert!(got.contains(expected), "missing produced key: {expected}");
        }
        // No original-convention keys leaked through.
        assert!(!got.iter().any(|k| k.contains("img_attn")
            || k.contains(".lin.")
            || k.starts_with("double_blocks.")
            || k.starts_with("single_blocks.")));
        // qkv split: 6 q/k/v keys per double block; the fused source key is gone.
        assert!(!got.contains("transformer_blocks.0.attn.qkv.weight"));
        // 8 top + 1 adaLN + 2·16 double + 1·4 single = 45 keys for this synthetic layout.
        assert_eq!(out.len(), 8 + 1 + 2 * 16 + 4);

        // adaLN target keeps the [2·d, d] shape (the swap is a within-tensor reorder).
        assert_eq!(out["norm_out.linear.weight"].shape(), &[2 * d, d]);
        // qkv split each [d, d].
        assert_eq!(
            out["transformer_blocks.0.attn.to_q.weight"].shape(),
            &[d, d]
        );
    }

    // ---- sc-5917 pre-quantization: predicates + packing byte-parity --------------------------

    #[test]
    fn dit_predicate_packs_every_linear_not_the_qk_norms() {
        for base in [
            "transformer_blocks.0.attn.to_q",
            "transformer_blocks.7.attn.add_k_proj",
            "transformer_blocks.7.attn.to_add_out",
            "transformer_blocks.3.attn.to_out.0", // the diffusers Sequential output proj
            "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
            "single_transformer_blocks.47.attn.to_out",
            "transformer_blocks.0.ff.linear_in",
            "transformer_blocks.0.ff_context.linear_out",
            "x_embedder",
            "context_embedder",
            "proj_out",
            "norm_out.linear",
            "double_stream_modulation_img.linear",
            "single_stream_modulation.linear",
            "time_guidance_embed.timestep_embedder.linear_1",
            "time_guidance_embed.guidance_embedder.linear_2", // dev-only, packed for sc-2365
        ] {
            assert!(is_dit_quant_target(base), "{base} should be packed");
        }
        for base in [
            "transformer_blocks.0.attn.norm_q",
            "transformer_blocks.0.attn.norm_k",
            "transformer_blocks.0.attn.norm_added_q",
            "transformer_blocks.0.attn.norm_added_k",
            "single_transformer_blocks.0.attn.norm_q",
        ] {
            assert!(!is_dit_quant_target(base), "{base} should stay dense");
        }
    }

    #[test]
    fn te_predicate_packs_language_tower_only() {
        for base in [
            "language_model.model.layers.0.self_attn.q_proj",
            "language_model.model.layers.39.self_attn.o_proj",
            "language_model.model.layers.7.mlp.gate_proj",
            "language_model.model.layers.7.mlp.down_proj",
            "language_model.model.embed_tokens",
        ] {
            assert!(is_te_quant_target(base), "{base} should be packed");
        }
        for base in [
            "language_model.model.layers.0.input_layernorm",
            "language_model.model.layers.0.post_attention_layernorm",
            "language_model.model.norm",
            // The unused Pixtral vision tower / projector pass through dense (not language_model.model).
            "vision_tower.transformer.layers.0.attention.q_proj",
            "multi_modal_projector.linear_1",
        ] {
            assert!(!is_te_quant_target(base), "{base} should stay dense");
        }
    }

    fn byte_equal(a: &Array, b: &Array) -> bool {
        a.shape() == b.shape()
            && a.dtype() == b.dtype()
            && mlx_rs::ops::eq(a, b)
                .unwrap()
                .all(None)
                .unwrap()
                .item::<bool>()
    }

    #[test]
    fn quantize_map_packs_targets_byte_identical_to_load_time_quantize() {
        // A predicate Linear (`in` divisible by the group size) + its 1-D qk-norm + an off-target
        // 2-D weight that fails the predicate.
        let w = Array::from_slice(
            &(0..64 * 128).map(|i| (i as f32).sin()).collect::<Vec<_>>(),
            &[64, 128],
        );
        let mut map: HashMap<String, Array> = HashMap::new();
        map.insert("transformer_blocks.0.attn.to_q.weight".into(), w.clone());
        map.insert(
            "transformer_blocks.0.attn.norm_q.weight".into(),
            Array::ones::<f32>(&[128]).unwrap(),
        );

        let out = quantize_flux2_transformer(map, 4, 64).unwrap();

        // The predicate weight became the packed triple…
        let wq = out
            .get("transformer_blocks.0.attn.to_q.weight")
            .expect("packed weight");
        assert_eq!(wq.dtype(), Dtype::Uint32, "Q4 codes are u32-packed");
        let scales = out.get("transformer_blocks.0.attn.to_q.scales").unwrap();
        let biases = out.get("transformer_blocks.0.attn.to_q.biases").unwrap();
        // …byte-identical to the op the load-time `AdaptableLinear::quantize` runs (bf16, group 64)
        // — this is the sc-5917 round-trip guarantee: pre-quantize-on-disk == quantize-at-load.
        let (ewq, esc, ebi) = quantize(w.as_dtype(Dtype::Bfloat16).unwrap(), 64, 4).unwrap();
        assert!(byte_equal(wq, &ewq), "packed wq != load-time quantize");
        assert!(byte_equal(scales, &esc), "scales != load-time quantize");
        assert!(byte_equal(biases, &ebi), "biases != load-time quantize");

        // The 1-D norm stayed dense (predicate-excluded *and* shape-guarded).
        let n = out
            .get("transformer_blocks.0.attn.norm_q.weight")
            .expect("dense norm");
        assert_eq!(n.dtype(), Dtype::Float32, "norm unchanged");
        assert!(!out.contains_key("transformer_blocks.0.attn.norm_q.scales"));
    }

    #[test]
    fn quantize_map_shape_guard_leaves_indivisible_weights_dense() {
        // A predicate-matching weight whose `in` (100) is not a multiple of the group size (64):
        // not group-quantizable, so it must pass through dense rather than crash `quantize`.
        let mut map: HashMap<String, Array> = HashMap::new();
        map.insert(
            "transformer_blocks.0.attn.to_q.weight".into(),
            Array::ones::<f32>(&[64, 100]).unwrap(),
        );
        let out = quantize_flux2_transformer(map, 4, 64).unwrap();
        assert_eq!(
            out.get("transformer_blocks.0.attn.to_q.weight")
                .unwrap()
                .dtype(),
            Dtype::Float32
        );
        assert!(!out.contains_key("transformer_blocks.0.attn.to_q.scales"));
    }

    /// Write tensors to a unique temp safetensors file and return its path (the test loads it back
    /// through `Weights::from_file`, the same entry the real converter uses).
    fn write_tmp_weights(tmp: &tempfile::TempDir, entries: &[(&str, Array)]) -> PathBuf {
        // A content-derived suffix keeps test cases from colliding without `Date`/`rand` (both
        // unavailable in this crate's MLX build); the pid additionally keeps two *concurrent*
        // `cargo test` processes, which share `$TMPDIR`, off each other's fixtures.
        let tag: usize = entries.iter().map(|(k, _)| k.len()).sum();
        let path = tmp
            .path()
            .join(format!("mlx_gen_flux2_convert_test_{tag}.safetensors"));
        Array::save_safetensors(
            entries.iter().map(|(k, v)| (*k, v)),
            None::<&HashMap<String, String>>,
            &path,
        )
        .unwrap();
        path
    }

    fn synth_tensor(seed: usize, shape: &[i32], dtype: Dtype) -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..n)
            .map(|i| (((i + seed * 37) as f32) * 0.173).sin() * 2.0)
            .collect();
        let a = Array::from_slice(&data, shape);
        let a = if dtype == Dtype::Float32 {
            a
        } else {
            a.as_dtype(dtype).unwrap()
        };
        a.eval().unwrap();
        a
    }

    /// Build a synthetic BFL-format single-file FLUX.2-klein checkpoint with non-trivial distinct
    /// values (so qkv 3-way splits and adaLN half-swaps verify exact row ordering) and a matching
    /// diffusers base directory.
    fn write_synthetic_flux2_klein_fixture(
        root: &Path,
        n_double: usize,
        n_single: usize,
    ) -> (PathBuf, PathBuf) {
        let d = 8i32;
        let mut src_entries: Vec<(String, Array)> = vec![
            (
                "img_in.weight".into(),
                synth_tensor(1, &[d, 16], Dtype::Bfloat16),
            ),
            (
                "txt_in.weight".into(),
                synth_tensor(2, &[d, 16], Dtype::Bfloat16),
            ),
            (
                "time_in.in_layer.weight".into(),
                synth_tensor(3, &[d, 16], Dtype::Float32),
            ),
            (
                "time_in.out_layer.weight".into(),
                synth_tensor(4, &[d, d], Dtype::Bfloat16),
            ),
            (
                "double_stream_modulation_img.lin.weight".into(),
                synth_tensor(5, &[d, d], Dtype::Bfloat16),
            ),
            (
                "double_stream_modulation_txt.lin.weight".into(),
                synth_tensor(6, &[d, d], Dtype::Bfloat16),
            ),
            (
                "single_stream_modulation.lin.weight".into(),
                synth_tensor(7, &[d, d], Dtype::Bfloat16),
            ),
            (
                "final_layer.linear.weight".into(),
                synth_tensor(8, &[d, d], Dtype::Bfloat16),
            ),
            (
                "final_layer.adaLN_modulation.1.weight".into(),
                synth_tensor(9, &[2 * d, d], Dtype::Bfloat16),
            ),
        ];

        for i in 0..n_double {
            for (j, (suf, rows, cols)) in [
                ("img_attn.qkv.weight", 3 * d, d),
                ("txt_attn.qkv.weight", 3 * d, d),
                ("img_attn.norm.query_norm.weight", d, 1),
                ("img_attn.norm.key_norm.weight", d, 1),
                ("img_attn.proj.weight", d, d),
                ("img_mlp.0.weight", d, d),
                ("img_mlp.2.weight", d, d),
                ("txt_attn.norm.query_norm.weight", d, 1),
                ("txt_attn.norm.key_norm.weight", d, 1),
                ("txt_attn.proj.weight", d, d),
                ("txt_mlp.0.weight", d, d),
                ("txt_mlp.2.weight", d, d),
            ]
            .iter()
            .enumerate()
            {
                let dtype = if i == 0 && j == 0 {
                    Dtype::Float32
                } else {
                    Dtype::Bfloat16
                };
                src_entries.push((
                    format!("double_blocks.{i}.{suf}"),
                    synth_tensor(100 + i * 20 + j, &[*rows, *cols], dtype),
                ));
            }
        }
        for i in 0..n_single {
            for (j, (suf, rows, cols)) in [
                ("linear1.weight", d, d),
                ("linear2.weight", d, d),
                ("norm.query_norm.weight", d, 1),
                ("norm.key_norm.weight", d, 1),
            ]
            .iter()
            .enumerate()
            {
                src_entries.push((
                    format!("single_blocks.{i}.{suf}"),
                    synth_tensor(500 + i * 10 + j, &[*rows, *cols], Dtype::Bfloat16),
                ));
            }
        }

        let source_file = root.join(format!("bfl_{n_double}d_{n_single}s.safetensors"));
        Array::save_safetensors(
            src_entries.iter().map(|(k, v)| (k.as_str(), v)),
            None::<&HashMap<String, String>>,
            &source_file,
        )
        .unwrap();

        // Build matching base diffusers dir using the in-memory reference layout.
        let base_dir = root.join(format!("base_{n_double}d_{n_single}s"));
        let base_tf = base_dir.join("transformer");
        std::fs::create_dir_all(&base_tf).unwrap();
        let src_weights = Weights::from_file(&source_file).unwrap();
        let ref_map = build_target_state_dict(&src_weights).unwrap();
        materialize_all(ref_map.values().collect::<Vec<_>>()).unwrap();
        Array::save_safetensors(
            ref_map.iter().map(|(k, v)| (k.as_str(), v)),
            None::<&HashMap<String, String>>,
            base_tf.join("diffusion_pytorch_model.safetensors"),
        )
        .unwrap();
        std::fs::write(
            base_tf.join("config.json"),
            r#"{"_class_name":"Flux2Transformer2DModel"}"#,
        )
        .unwrap();
        std::fs::write(
            base_dir.join("model_index.json"),
            r#"{"_class_name":"Flux2Pipeline"}"#,
        )
        .unwrap();
        for sub in BORROWED_SUBDIRS {
            std::fs::create_dir_all(base_dir.join(sub)).unwrap();
            std::fs::write(base_dir.join(sub).join("marker.txt"), sub).unwrap();
        }
        (source_file, base_dir)
    }

    fn assert_safetensors_tensors_byte_equal(a: &Path, b: &Path, label: &str) {
        let mut ra = SafetensorsStreamReader::open(a).unwrap();
        let mut rb = SafetensorsStreamReader::open(b).unwrap();
        let ka: Vec<String> = ra.keys().map(str::to_string).collect();
        let kb: Vec<String> = rb.keys().map(str::to_string).collect();
        assert_eq!(ka, kb, "{label}: tensor keyset mismatch");
        assert_eq!(
            ra.metadata_map(),
            rb.metadata_map(),
            "{label}: metadata mismatch"
        );
        for k in &ka {
            let ia = ra.require(k).unwrap();
            let ib = rb.require(k).unwrap();
            assert_eq!(ia.dtype, ib.dtype, "{label}/{k}: dtype mismatch");
            assert_eq!(ia.shape, ib.shape, "{label}/{k}: shape mismatch");
            assert_eq!(
                ra.read_bytes(k).unwrap(),
                rb.read_bytes(k).unwrap(),
                "{label}/{k}: raw tensor bytes differ"
            );
        }
    }

    /// SW-7449 (OPT-22) AC1: streaming FLUX.2-klein `convert_and_assemble` matches the in-memory
    /// `build_target_state_dict` converter byte-for-byte with zero live MLX tensor allocations
    /// (O(1) bounded chunk streaming across both small and large block counts), and rejects a
    /// mismatched base layout from headers alone before writing any output.
    #[test]
    fn streaming_convert_and_assemble_matches_in_memory_byte_for_byte_with_o1_residency() {
        let tmp = tempfile::tempdir().unwrap();
        let (src_small, base_small) = write_synthetic_flux2_klein_fixture(tmp.path(), 2, 2);
        let (src_large, base_large) = write_synthetic_flux2_klein_fixture(tmp.path(), 12, 12);

        let out_small = tmp.path().join("out_small");
        let out_small_2 = tmp.path().join("out_small_2");
        let out_large = tmp.path().join("out_large");

        let (returned, stats_small) =
            convert_and_assemble_with_stats(&src_small, &base_small, &out_small).unwrap();
        assert_eq!(returned, out_small);
        convert_and_assemble(&src_small, &base_small, &out_small_2).unwrap();
        let (_, stats_large) =
            convert_and_assemble_with_stats(&src_large, &base_large, &out_large).unwrap();

        // Exact tensor byte-for-byte parity vs the in-memory reference (which wrote base_small).
        let ref_tf = base_small.join("transformer/diffusion_pytorch_model.safetensors");
        let got_tf = out_small.join("transformer/diffusion_pytorch_model.safetensors");
        let got_tf_2 = out_small_2.join("transformer/diffusion_pytorch_model.safetensors");
        assert_safetensors_tensors_byte_equal(&ref_tf, &got_tf, "flux2_klein_small");
        assert_eq!(
            std::fs::read(&got_tf).unwrap(),
            std::fs::read(&got_tf_2).unwrap(),
            "repeated streaming conversions must be file-byte-identical"
        );
        assert_safetensors_tensors_byte_equal(
            &base_large.join("transformer/diffusion_pytorch_model.safetensors"),
            &out_large.join("transformer/diffusion_pytorch_model.safetensors"),
            "flux2_klein_large",
        );

        // O(1) peak live allocation: pure raw-range streaming allocates zero MLX tensors regardless
        // of checkpoint block count.
        assert_eq!(stats_small.peak_live_tensors, 0);
        assert_eq!(stats_small.peak_live_bytes, 0);
        assert_eq!(stats_large.peak_live_tensors, 0);
        assert_eq!(stats_large.peak_live_bytes, 0);
        assert_eq!(stats_large.transformed_tensors, 0);
        assert!(stats_large.passthrough_tensors > stats_small.passthrough_tensors * 4);

        // Borrowed layout intact: real files copied, borrowed subdirs symlinked.
        assert!(out_small.join("model_index.json").is_file());
        assert!(out_small.join("transformer/config.json").is_file());
        for sub in BORROWED_SUBDIRS {
            let link = out_small.join(sub);
            assert!(std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink());
            assert_eq!(
                std::fs::read_to_string(link.join("marker.txt")).unwrap(),
                *sub
            );
        }

        // Header-only validation rejects mismatched base layout BEFORE creating output weights.
        let bad_out = tmp.path().join("bad_out");
        let err = convert_and_assemble(&src_small, &base_large, &bad_out)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("conversion validation FAILED"),
            "expected base mismatch error, got: {err}"
        );
        assert!(
            !bad_out.exists(),
            "header-only validation failure must write nothing"
        );
    }

    /// SW-7449 (OPT-22) AC1: streaming sharded pre-quantization (`quantize_flux2_dit` and
    /// `quantize_flux2_text_encoder_dir`) reproduces `load_dir_map` + `quantize_flux2_*` +
    /// `save_map` byte-for-byte with O(1 tensor) peak live allocation across block/shard counts.
    #[test]
    fn streaming_prequantize_dit_and_te_match_in_memory_byte_for_byte_with_o1_residency() {
        let tmp = tempfile::tempdir().unwrap();

        let make_sharded_dit = |dir: &Path, num_blocks: usize| {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(
                dir.join("config.json"),
                r#"{"_class_name":"Flux2Transformer2DModel"}"#,
            )
            .unwrap();
            for b in 0..num_blocks {
                let q = synth_tensor(b * 10 + 1, &[32, 64], Dtype::Bfloat16);
                let k = synth_tensor(b * 10 + 2, &[32, 64], Dtype::Float32);
                let norm = synth_tensor(b * 10 + 3, &[64], Dtype::Float32);
                let odd = synth_tensor(b * 10 + 4, &[16, 100], Dtype::Bfloat16);
                Array::save_safetensors(
                    [
                        (format!("transformer_blocks.{b}.attn.to_q.weight"), &q),
                        (format!("transformer_blocks.{b}.attn.to_k.weight"), &k),
                        (format!("transformer_blocks.{b}.attn.norm_q.weight"), &norm),
                        (format!("transformer_blocks.{b}.odd_proj.weight"), &odd),
                    ]
                    .iter()
                    .map(|(k, v)| (k.as_str(), *v)),
                    None::<&HashMap<String, String>>,
                    dir.join(format!("shard-{b:05}.safetensors")),
                )
                .unwrap();
            }
        };

        let dit_small = tmp.path().join("dit_small");
        let dit_large = tmp.path().join("dit_large");
        make_sharded_dit(&dit_small, 2);
        make_sharded_dit(&dit_large, 16);

        for bits in [4, 8] {
            let ref_dir = tmp.path().join(format!("dit_ref_q{bits}"));
            let stream_small = tmp.path().join(format!("dit_stream_small_q{bits}"));
            let stream_large = tmp.path().join(format!("dit_stream_large_q{bits}"));

            let ref_map =
                quantize_flux2_transformer(load_dir_map(&dit_small).unwrap(), bits, 64).unwrap();
            save_map(
                &ref_dir.join("diffusion_pytorch_model.safetensors"),
                &ref_map,
            )
            .unwrap();

            let stats_small =
                quantize_flux2_dit_with_stats(&dit_small, &stream_small, bits, 64).unwrap();
            let stats_large =
                quantize_flux2_dit_with_stats(&dit_large, &stream_large, bits, 64).unwrap();

            assert_safetensors_tensors_byte_equal(
                &ref_dir.join("diffusion_pytorch_model.safetensors"),
                &stream_small.join("diffusion_pytorch_model.safetensors"),
                &format!("flux2_dit_q{bits}"),
            );
            assert_eq!(
                mlx_gen::quant::packed_quant_bits_at(&stream_small).unwrap(),
                Some(bits)
            );
            assert_eq!(stats_large.peak_live_tensors, stats_small.peak_live_tensors);
            assert!(stats_large.peak_live_tensors <= 4);
            assert_eq!(stats_large.peak_live_bytes, stats_small.peak_live_bytes);
            assert!(stats_large.peak_live_bytes * 6 < stats_large.bytes_written);
        }

        // Also verify text_encoder directory streaming matches in-memory byte-for-byte.
        let te_src = tmp.path().join("te_src");
        std::fs::create_dir_all(&te_src).unwrap();
        std::fs::write(te_src.join("config.json"), r#"{"model_type":"mistral3"}"#).unwrap();
        let te_q = synth_tensor(701, &[32, 64], Dtype::Bfloat16);
        let te_emb = synth_tensor(702, &[16, 64], Dtype::Float32);
        let te_norm = synth_tensor(703, &[64], Dtype::Bfloat16);
        let te_vis = synth_tensor(704, &[32, 64], Dtype::Bfloat16);
        Array::save_safetensors(
            [
                (
                    "language_model.model.layers.0.self_attn.q_proj.weight",
                    &te_q,
                ),
                ("language_model.model.embed_tokens.weight", &te_emb),
                ("language_model.model.norm.weight", &te_norm),
                (
                    "vision_tower.transformer.layers.0.attention.q_proj.weight",
                    &te_vis,
                ),
            ],
            None::<&HashMap<String, String>>,
            te_src.join("model-00001.safetensors"),
        )
        .unwrap();

        let te_ref_dir = tmp.path().join("te_ref");
        let te_ref = quantize_flux2_text_encoder(load_dir_map(&te_src).unwrap(), 4, 64).unwrap();
        save_map(&te_ref_dir.join("model.safetensors"), &te_ref).unwrap();

        let te_stream = tmp.path().join("te_stream");
        let te_stats =
            quantize_flux2_text_encoder_dir_with_stats(&te_src, &te_stream, 4, 64).unwrap();
        assert_safetensors_tensors_byte_equal(
            &te_ref_dir.join("model.safetensors"),
            &te_stream.join("model.safetensors"),
            "flux2_te_q4",
        );
        assert!(te_stats.peak_live_tensors <= 4);
        assert_eq!(te_stats.passthrough_tensors, 2); // norm + vision_tower
    }
}
