//! Native (Rust/MLX) LTX-2.3 **single-file → split MLX** weight converter (sc-3233 / sc-3224).
//!
//! LTX-2.3 checkpoints — the base `Lightricks/LTX-2.3` distilled/dev models and fine-tunes alike —
//! ship as a single flat `.safetensors` holding the whole stack: transformer
//! (`model.diffusion_model.*`, including the two embeddings connectors), the video VAE
//! (`vae.{encoder,decoder}.*`), the audio VAE (`audio_vae.*`), the vocoder (`vocoder.*`), and the
//! text-embedding projection (`text_embedding_projection.*`). The [`crate::model::load`] path,
//! however, consumes a **split** MLX model dir (one `.safetensors` per component, a
//! `split_model.json` manifest, `embedded_config.json`/`config.json`, and a selectively
//! **Q4/Q8-quantized** transformer).
//!
//! [`convert_and_assemble`] reproduces, in Rust/MLX, the exact transforms the (slated-for-removal,
//! sc-3242) Python `mlx_video.convert` applied:
//!
//!   * **split by prefix** into per-component weight maps;
//!   * **sanitize keys** per component (the reference `sanitize_{transformer,vae,vae_encoder,
//!     audio_vae,vocoder}_weights`): `model.diffusion_model.` prefix strip, `.to_out.0.`→`.to_out.`,
//!     `.ff.net.0.proj.`→`.ff.proj_in.`, `.ff.net.2.`→`.ff.proj_out.` (+ audio), `.linear_1/2.`→
//!     `.linear1/2.`, and the VAE `per_channel_statistics` key remaps;
//!   * **channels-last conv transposes** — Conv3d `[O,I,D,H,W]→[O,D,H,W,I]`, Conv2d `[O,I,H,W]→
//!     [O,H,W,I]`, vocoder Conv1d `[O,I,K]→[O,K,I]` and `ups` ConvTranspose1d `[I,O,K]→[O,K,I]`;
//!   * **selective Q4 quantization of the transformer** — MLX `quantize` (group 64) over the same
//!     Linear set the reference `_quantize_ltx_predicate` selects (`*.to_q/k/v/out`, `*.ff.proj_in/
//!     out`, `*.audio_ff.proj_in/out`), emitting `.weight`(u32)/`.scales`/`.biases`;
//!   * **cast every float tensor to bf16** (the reference `--dtype bfloat16` default) — load-bearing
//!     for mixed-precision checkpoints (e.g. the base `Lightricks/LTX-2.3` distilled model ships some
//!     adaLN `scale_shift_table` tensors in f32; a no-op for uniformly-bf16 checkpoints);
//!   * **merge the latent upsampler(s)** from the base `Lightricks/LTX-2.3` repo (when the source
//!     checkpoint ships none of its own) as raw component copies;
//!   * **emit** `config.json`, `embedded_config.json`, `split_model.json`, `quantize_config.json`.
//!
//! Validated byte-for-byte against the base `ltx_2_3_base_q4` / `ltx_2_3_base_q8` goldens (the base
//! distilled checkpoint at Q4 and Q8) and a fine-tuned checkpoint — generic over the LTX-2.3 family
//! and both quantization bit-widths.
//!
//! ## The one load-bearing subtlety (validated by tensor count)
//! The reference `sanitize_transformer_weights` sweeps in the connector keys too (they live under
//! `model.diffusion_model.`), but the downstream `model.load_weights(strict=False)` +
//! `tree_flatten(model.parameters())` silently **drops** them from the transformer component — which
//! is why the golden transformer carries no connector keys. We reproduce that by excluding any key
//! containing `embeddings_connector` from the transformer component. This is exact: the golden
//! transformer is `4444 (model.diffusion_model.*) − 258 (embeddings_connector) = 4186` sanitized
//! tensors, of which `1344` Linear weights quantize to `.weight`/`.scales`/`.biases` → `4186 + 2·1344
//! = 6874` tensors, matching the golden byte-for-byte.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use mlx_gen::exec_policy::materialize_all;
use mlx_gen::safetensors_stream::{
    mlx_affine_quant_shapes, PlannedTensor, SafetensorsStreamReader, SafetensorsStreamWriter,
    StoredDtype, StreamWriteStats, STREAM_COPY_CHUNK_BYTES,
};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_rs::ops::quantize;
use mlx_rs::{Array, Dtype};

/// The reference `_quantize_ltx_predicate`: a transformer Linear is Q4-quantized iff its weight key
/// (minus the `.weight` suffix) ends with one of these. Matches all attention `to_q/k/v/out` (self,
/// cross, and the cross-modal audio↔video attentions) plus the video/audio FFN in/out projections;
/// leaves `q_norm`/`k_norm`/`to_gate_logits`/adaLN/patchify/`proj_out` dense.
pub(crate) const TRANSFORMER_QUANT_SUFFIXES: &[&str] = &[
    ".to_q",
    ".to_k",
    ".to_v",
    ".to_out",
    ".ff.proj_in",
    ".ff.proj_out",
    ".audio_ff.proj_in",
    ".audio_ff.proj_out",
];

/// The embeddings-connector Linears the LTX-2.5 tiers quantize (sc-18775).
///
/// The connector component keeps the checkpoint's **raw** naming (`to_out.0`, `ff.net.0.proj`,
/// `ff.net.2`) — [`build_connector`] deliberately does not sanitize it the way the transformer is
/// sanitized — so this is a separate list from [`TRANSFORMER_QUANT_SUFFIXES`] rather than the same
/// one reused.
///
/// `to_gate_logits` is **excluded**, mirroring the reference `_quantize_ltx_predicate`'s treatment
/// of the DiT's own gate projections: it is a `[num_heads, dim]` projection feeding a sigmoid gate,
/// 4 MB across both connectors, and quantizing a multiplicative gate buys nothing measurable while
/// perturbing every attention output. Norms, biases and the learnable registers are excluded for the
/// same reason the DiT excludes them — they are not matmul weights.
/// The two `text_embedding_projection.*_aggregate_embed` Linears are included: they live in the
/// LTX-2.5 text-encoder file but the tier moves them into this component (where LTX-2.3 keeps them
/// and where [`crate::text_encoder::LtxTextEncoder`]'s feature heads read them from), and at
/// `[4096, 188160]` and `[2048, 188160]` they are 2.31 GB of the two together.
pub(crate) const CONNECTOR_QUANT_SUFFIXES: &[&str] = &[
    ".attn1.to_q",
    ".attn1.to_k",
    ".attn1.to_v",
    ".attn1.to_out.0",
    ".ff.net.0.proj",
    ".ff.net.2",
    "text_embedding_projection.video_aggregate_embed",
    "text_embedding_projection.audio_aggregate_embed",
];

/// The LTX-2.3 latent-upsampler component specs (component prefix → source filename in the base
/// `Lightricks/LTX-2.3` repo). Each is emitted only if its source file is present in `upscaler_dir`
/// (a given checkpoint/install may carry only a subset). Raw copies — no key/shape transform.
const UPSCALER_SPECS_23: &[(&str, &str)] = &[
    ("upsampler", "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"),
    (
        "spatial_upscaler_x2_v1_1",
        "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
    ),
    (
        "spatial_upscaler_x1_5_v1_0",
        "ltx-2.3-spatial-upscaler-x1.5-1.0.safetensors",
    ),
    (
        "temporal_upscaler_x2_v1_0",
        "ltx-2.3-temporal-upscaler-x2-1.0.safetensors",
    ),
];

/// Conversion knobs. Defaults: audio-inclusive, dense (no quantization); `bits`/`group_size` hold the
/// reference Q4/64 geometry, applied only when `quantize` is set.
#[derive(Clone, Copy, Debug)]
pub struct LtxConvertOpts {
    /// Include the audio VAE + vocoder components (the AudioVideo path). `false` = video-only.
    pub include_audio: bool,
    /// Q4/Q8-quantize the transformer (the reference `--quantize`).
    pub quantize: bool,
    /// Quantization bits (4 → Q4, 8 → Q8).
    pub bits: i32,
    /// Quantization group size (the affine-quant group width; reference default 64).
    pub group_size: i32,
}

impl Default for LtxConvertOpts {
    fn default() -> Self {
        LtxConvertOpts {
            include_audio: true,
            quantize: false,
            bits: 4,
            group_size: 64,
        }
    }
}

impl LtxConvertOpts {
    /// Audio-inclusive + selective transformer quantization at `bits` (group 64) — the reference
    /// `python -m mlx_video.convert --quantize --q-bits <bits>` recipe (Q4 or Q8).
    pub fn audio_quant(bits: i32) -> Self {
        LtxConvertOpts {
            include_audio: true,
            quantize: true,
            bits,
            group_size: 64,
        }
    }
}

/// Target storage dtype after [`cast_floats_bf16`]: f32 and f16 cast to bf16; bf16 and every
/// non-float (e.g. quantized u32) dtype pass through unchanged.
fn cast_target_dtype(dtype: StoredDtype) -> StoredDtype {
    match dtype {
        StoredDtype::F32 | StoredDtype::F16 => StoredDtype::BF16,
        other => other,
    }
}

/// Cast a single tensor from f32/f16 to bf16, leaving bf16 and non-float dtypes untouched.
fn cast_array_bf16(v: Array) -> Result<Array> {
    if matches!(v.dtype(), Dtype::Float32 | Dtype::Float16) {
        Ok(v.as_dtype(Dtype::Bfloat16)?)
    } else {
        Ok(v)
    }
}

/// Pure key-level transform for [`sanitize_transformer`].
fn sanitize_transformer_key(k: &str) -> Option<String> {
    let rest = k.strip_prefix("model.diffusion_model.")?;
    if k.contains("embeddings_connector") {
        return None;
    }
    Some(
        rest.replace(".to_out.0.", ".to_out.")
            .replace(".ff.net.0.proj.", ".ff.proj_in.")
            .replace(".ff.net.2.", ".ff.proj_out.")
            .replace(".audio_ff.net.0.proj.", ".audio_ff.proj_in.")
            .replace(".audio_ff.net.2.", ".audio_ff.proj_out.")
            .replace(".linear_1.", ".linear1.")
            .replace(".linear_2.", ".linear2."),
    )
}

/// Pure key-level transform for [`build_connector`].
fn build_connector_key(k: &str) -> Option<String> {
    if k.contains("embeddings_connector") {
        k.strip_prefix("model.diffusion_model.").map(str::to_string)
    } else if k.starts_with("text_embedding_projection.") {
        Some(k.to_string())
    } else {
        None
    }
}

/// Pure key-level transform for [`sanitize_vae_half`].
fn sanitize_vae_half_key(
    k: &str,
    ns: VaeNamespace,
    half: &str,
    mean_key: &str,
    std_key: &str,
) -> Option<String> {
    let prefix = ns.prefix();
    if k.contains("position_ids") || !k.starts_with(prefix) {
        return None;
    }
    let stats = format!("{prefix}per_channel_statistics.");
    if let Some(stat) = k.strip_prefix(&stats) {
        return match stat {
            "mean-of-means" => Some(mean_key.to_string()),
            "std-of-means" => Some(std_key.to_string()),
            _ => None,
        };
    }
    let half_prefix = format!("{prefix}{half}.");
    k.strip_prefix(&half_prefix).map(str::to_string)
}

/// Pure key-level transform for [`sanitize_audio_vae`].
fn sanitize_audio_vae_key(k: &str) -> Option<String> {
    if let Some(rest) = k.strip_prefix("audio_vae.decoder.") {
        Some(rest.to_string())
    } else if k.starts_with("audio_vae.per_channel_statistics.") {
        if k.contains("mean-of-means") {
            Some("per_channel_statistics._mean_of_means".to_string())
        } else if k.contains("std-of-means") {
            Some("per_channel_statistics._std_of_means".to_string())
        } else {
            None
        }
    } else {
        None
    }
}

/// Pure key-level transform for [`sanitize_vocoder`].
fn sanitize_vocoder_key(k: &str) -> Option<String> {
    if !k.starts_with("vocoder.") {
        return None;
    }
    Some(k.replace("vocoder.", ""))
}

/// Channels-last permutation axes for PyTorch conv weights, or `None` when untouched.
fn conv_transpose_axes(
    key: &str,
    ndim: usize,
    allow_3d: bool,
    allow_2d: bool,
) -> Option<&'static [i32]> {
    if !(key.to_ascii_lowercase().contains("conv") && key.contains("weight")) {
        return None;
    }
    match ndim {
        5 if allow_3d => Some(&[0, 2, 3, 4, 1]),
        4 if allow_2d => Some(&[0, 2, 3, 1]),
        _ => None,
    }
}

/// Channels-last permutation axes for vocoder Conv1d / ConvTranspose1d weights, or `None`.
fn vocoder_transpose_axes(key: &str, ndim: usize) -> Option<&'static [i32]> {
    if !(key.contains("weight") && ndim == 3) {
        return None;
    }
    if key.contains("ups") {
        Some(&[1, 2, 0])
    } else {
        Some(&[0, 2, 1])
    }
}

fn permuted_shape(shape: &[usize], axes: &[i32]) -> Vec<usize> {
    axes.iter().map(|&ax| shape[ax as usize]).collect()
}

/// Channels-last transpose of a PyTorch conv weight, gated exactly as the reference (`"conv" in
/// key.lower() and "weight" in key`): Conv3d `[O,I,D,H,W]→[O,D,H,W,I]`, Conv2d `[O,I,H,W]→[O,H,W,I]`.
/// Other tensors pass through untouched.
fn conv_channels_last(key: &str, v: &Array, allow_3d: bool, allow_2d: bool) -> Result<Array> {
    match conv_transpose_axes(key, v.ndim(), allow_3d, allow_2d) {
        Some(axes) => Ok(v.transpose_axes(axes)?),
        None => Ok(v.clone()),
    }
}

/// `sanitize_transformer_weights`: keep `model.diffusion_model.*` EXCEPT the embeddings connectors
/// (dropped downstream — see module docs), strip the prefix, apply the FFN / `to_out` / adaLN-linear
/// renames. No conv transposes (the transformer has no convs).
fn sanitize_transformer(raw: &Weights) -> HashMap<String, Array> {
    let mut out = HashMap::new();
    for k in raw.keys() {
        let Some(rest) = k.strip_prefix("model.diffusion_model.") else {
            continue;
        };
        if k.contains("embeddings_connector") {
            continue;
        }
        let new = rest
            .replace(".to_out.0.", ".to_out.")
            .replace(".ff.net.0.proj.", ".ff.proj_in.")
            .replace(".ff.net.2.", ".ff.proj_out.")
            .replace(".audio_ff.net.0.proj.", ".audio_ff.proj_in.")
            .replace(".audio_ff.net.2.", ".audio_ff.proj_out.")
            .replace(".linear_1.", ".linear1.")
            .replace(".linear_2.", ".linear2.");
        out.insert(new, raw.require(k).expect("key from keys()").clone());
    }
    out
}

/// Where the video VAE's tensors sit in the source file (sc-18765).
///
/// LTX-2.3 ships the whole stack in one checkpoint, so its VAE tensors are namespaced `vae.*`.
/// LTX-2.5 ships the video VAE as its **own component file**, so the very same tensors sit at the
/// root: `decoder.*`, `encoder.*`, `per_channel_statistics.*`. Nothing else about them changed —
/// same names, same shapes, same PyTorch layout — so the sanitizers below take the namespace as a
/// parameter instead of carrying two copies of the mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VaeNamespace {
    /// `vae.`-prefixed — an LTX-2.3-style all-in-one checkpoint.
    Bundled,
    /// Root-level — an LTX-2.5 per-component VAE checkpoint.
    Component,
}

impl VaeNamespace {
    /// The prefix the video VAE's tensors carry.
    fn prefix(self) -> &'static str {
        match self {
            Self::Bundled => "vae.",
            Self::Component => "",
        }
    }

    /// Detect the namespace from the key set. Presence of any `vae.` key is decisive: a component
    /// VAE file has none, and an all-in-one checkpoint keys every VAE tensor that way.
    fn detect(raw: &Weights) -> Self {
        Self::detect_keys(raw.keys())
    }

    fn detect_keys<'a>(keys: impl IntoIterator<Item = &'a str>) -> Self {
        if keys.into_iter().any(|k| k.starts_with("vae.")) {
            Self::Bundled
        } else {
            Self::Component
        }
    }
}

/// Shared body of the two video-VAE sanitizers: keep `{prefix}{half}.*` (prefix + half stripped) and
/// the two `per_channel_statistics` stats under the half's own naming; conv3d/2d channels-last.
/// `position_ids` and every other key are dropped.
fn sanitize_vae_half(
    raw: &Weights,
    ns: VaeNamespace,
    half: &str,
    mean_key: &str,
    std_key: &str,
) -> Result<HashMap<String, Array>> {
    let prefix = ns.prefix();
    let stats = format!("{prefix}per_channel_statistics.");
    let half_prefix = format!("{prefix}{half}.");
    let mut out = HashMap::new();
    for k in raw.keys() {
        if k.contains("position_ids") || !k.starts_with(prefix) {
            continue;
        }
        let new = if let Some(stat) = k.strip_prefix(&stats) {
            match stat {
                "mean-of-means" => mean_key.to_string(),
                "std-of-means" => std_key.to_string(),
                _ => continue,
            }
        } else if let Some(rest) = k.strip_prefix(&half_prefix) {
            rest.to_string()
        } else {
            continue;
        };
        let v = conv_channels_last(&new, raw.require(k)?, true, true)?;
        out.insert(new, v);
    }
    Ok(out)
}

/// `sanitize_vae_weights` (decoder) — `{ns}decoder.*` (prefix stripped) + the two
/// `per_channel_statistics` stats (`mean-of-means`→`mean`, `std-of-means`→`std`); conv3d/2d
/// channels-last.
fn sanitize_vae_decoder(raw: &Weights, ns: VaeNamespace) -> Result<HashMap<String, Array>> {
    sanitize_vae_half(
        raw,
        ns,
        "decoder",
        "per_channel_statistics.mean",
        "per_channel_statistics.std",
    )
}

/// `sanitize_vae_encoder_weights` — `{ns}encoder.*` (prefix stripped) + the two stats remapped to the
/// encoder's `_mean_of_means`/`_std_of_means`; conv3d/2d channels-last.
fn sanitize_vae_encoder(raw: &Weights, ns: VaeNamespace) -> Result<HashMap<String, Array>> {
    sanitize_vae_half(
        raw,
        ns,
        "encoder",
        "per_channel_statistics._mean_of_means",
        "per_channel_statistics._std_of_means",
    )
}

/// `sanitize_audio_vae_weights` — `audio_vae.decoder.*` (prefix stripped) + the two stats remapped to
/// `_mean_of_means`/`_std_of_means`; Conv2d channels-last only (the audio VAE is 2-D). Non-decoder
/// `audio_vae.*` keys (e.g. the encoder) are dropped.
fn sanitize_audio_vae(raw: &Weights) -> Result<HashMap<String, Array>> {
    let mut out = HashMap::new();
    for k in raw.keys() {
        let new = if let Some(rest) = k.strip_prefix("audio_vae.decoder.") {
            rest.to_string()
        } else if k.starts_with("audio_vae.per_channel_statistics.") {
            if k.contains("mean-of-means") {
                "per_channel_statistics._mean_of_means".to_string()
            } else if k.contains("std-of-means") {
                "per_channel_statistics._std_of_means".to_string()
            } else {
                continue;
            }
        } else {
            continue;
        };
        let v = conv_channels_last(&new, raw.require(k)?, false, true)?;
        out.insert(new, v);
    }
    Ok(out)
}

/// `sanitize_vocoder_weights` — keep every `vocoder.*` key, with **every** `vocoder.` occurrence
/// removed (the reference's `key.replace("vocoder.", "")`, NOT a single prefix strip: the core
/// generator ships double-nested as `vocoder.vocoder.*` → `*`, while `vocoder.bwe_generator.*` →
/// `bwe_generator.*`). Transpose ndim-3 weights (gated on `"weight"`, NOT `"conv"`): `ups`
/// ConvTranspose1d `[I,O,K]→[O,K,I]` via `(1,2,0)`, all other Conv1d `[O,I,K]→[O,K,I]` via `(0,2,1)`.
fn sanitize_vocoder(raw: &Weights) -> Result<HashMap<String, Array>> {
    let mut out = HashMap::new();
    for k in raw.keys() {
        if !k.starts_with("vocoder.") {
            continue;
        }
        let new = k.replace("vocoder.", "");
        let src = raw.require(k)?;
        let v = if new.contains("weight") && src.ndim() == 3 {
            if new.contains("ups") {
                src.transpose_axes(&[1, 2, 0])?
            } else {
                src.transpose_axes(&[0, 2, 1])?
            }
        } else {
            src.clone()
        };
        out.insert(new, v);
    }
    // Extracting zero `vocoder.*` keys means the source file wasn't the vocoder checkpoint; the
    // missing weights would otherwise only surface deep in inference (F-050).
    if out.is_empty() {
        return Err(Error::Msg(
            "ltx: sanitize_vocoder found no `vocoder.*` keys in the source weights".into(),
        ));
    }
    Ok(out)
}

/// The connector component (`connector.safetensors`): the two embeddings connectors
/// (`model.diffusion_model.{video,audio}_embeddings_connector.*` → prefix stripped) plus the
/// top-level `text_embedding_projection.*` (kept verbatim). No key renames, no conv transposes — a
/// straight prefix swap (matching the reference, which keeps the raw `.to_out.0`/`.ff.net.*` naming).
fn build_connector(raw: &Weights) -> HashMap<String, Array> {
    let mut out = HashMap::new();
    for k in raw.keys() {
        if k.contains("embeddings_connector") {
            if let Some(rest) = k.strip_prefix("model.diffusion_model.") {
                out.insert(
                    rest.to_string(),
                    raw.require(k).expect("key from keys()").clone(),
                );
            }
        } else if k.starts_with("text_embedding_projection.") {
            out.insert(
                k.to_string(),
                raw.require(k).expect("key from keys()").clone(),
            );
        }
    }
    out
}

/// Selectively Q4/Q8-quantize the transformer component in place: each predicate-matched Linear
/// `{base}.weight` (bf16) becomes `{base}.weight` (u32 packed) + `{base}.scales` + `{base}.biases`
/// via MLX `quantize` (same op `nn.quantize` calls — byte-identical on matched MLX). Non-matching
/// tensors (norms, gate logits, adaLN, biases) pass through.
#[cfg(test)]
fn quantize_transformer(
    m: HashMap<String, Array>,
    bits: i32,
    group_size: i32,
) -> Result<HashMap<String, Array>> {
    let mut out = HashMap::with_capacity(m.len());
    for (k, v) in m {
        let base = k.strip_suffix(".weight");
        let is_q = base.is_some_and(|b| TRANSFORMER_QUANT_SUFFIXES.iter().any(|s| b.ends_with(s)));
        if let (true, Some(base)) = (is_q, base) {
            let (wq, scales, biases) = quantize(&v, group_size, bits)?;
            out.insert(format!("{base}.weight"), wq);
            out.insert(format!("{base}.scales"), scales);
            out.insert(format!("{base}.biases"), biases);
        } else {
            out.insert(k, v);
        }
    }
    Ok(out)
}

/// Cast every float tensor (f32/f16/bf16) in `map` to bf16 in place, preserving non-float tensors
/// (e.g. quantized u32 weights). Mirrors the reference's `--dtype bfloat16` (its production / CLI
/// default): the base `Lightricks/LTX-2.3` distilled checkpoint ships some adaLN `scale_shift_table`
/// tensors in f32, which the reference casts to bf16 alongside everything else. Uniformly-bf16
/// checkpoints make this a no-op.
fn cast_floats_bf16(map: &mut HashMap<String, Array>) -> Result<()> {
    for v in map.values_mut() {
        if matches!(v.dtype(), Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16)
            && v.dtype() != Dtype::Bfloat16
        {
            *v = v.as_dtype(Dtype::Bfloat16)?;
        }
    }
    Ok(())
}

/// Materialize then write a component weight map to `dir/<name>.safetensors`.
#[cfg(test)]
fn save_component(dir: &Path, name: &str, weights: &HashMap<String, Array>) -> Result<()> {
    let arrays: Vec<&Array> = weights.values().collect();
    materialize_all(arrays)?;
    Array::save_safetensors(
        weights.iter().map(|(k, v)| (k.as_str(), v)),
        None::<&HashMap<String, String>>,
        dir.join(format!("{name}.safetensors")),
    )?;
    Ok(())
}

/// One planned non-quantized tensor copy/transform in a streamed LTX component.
struct SimpleStreamEntry {
    src_key: String,
    dst_key: String,
    transpose: Option<&'static [i32]>,
}

/// Stream a non-quantized component one tensor at a time directly from `reader` into
/// `dir/<name>.safetensors`. Unchanged tensors (already bf16 and not transposed) stream raw bytes
/// through a bounded chunk buffer without allocating any MLX `Array`; casts and conv transposes
/// materialize one tensor at a time and drop immediately.
fn stream_simple_component(
    reader: &mut SafetensorsStreamReader,
    dir: &Path,
    name: &str,
    entries: Vec<SimpleStreamEntry>,
) -> Result<StreamWriteStats> {
    let mut planned = Vec::with_capacity(entries.len());
    let mut actions: BTreeMap<String, SimpleStreamEntry> = BTreeMap::new();
    for entry in entries {
        let info = reader.require(&entry.src_key)?;
        let out_dtype = cast_target_dtype(info.dtype);
        let out_shape = match entry.transpose {
            Some(axes) => permuted_shape(&info.shape, axes),
            None => info.shape.clone(),
        };
        planned.push(PlannedTensor::new(&entry.dst_key, out_dtype, out_shape));
        if actions.insert(entry.dst_key.clone(), entry).is_some() {
            return Err(Error::Msg(format!(
                "ltx: duplicate output key in component {name}"
            )));
        }
    }

    let mut writer =
        SafetensorsStreamWriter::create(dir.join(format!("{name}.safetensors")), planned, None)?;
    let mut scratch = vec![0u8; STREAM_COPY_CHUNK_BYTES];
    while let Some(dst_key) = writer.next_name().map(str::to_owned) {
        let entry = &actions[&dst_key];
        let (src_dtype, src_bytes) = {
            let info = reader.require(&entry.src_key)?;
            (info.dtype, info.data_bytes)
        };
        let needs_cast = cast_target_dtype(src_dtype) != src_dtype;
        if entry.transpose.is_none() && !needs_cast {
            writer.write_from_reader_ranges(
                &dst_key,
                reader,
                &[(entry.src_key.as_str(), 0, src_bytes)],
                &mut scratch,
            )?;
        } else {
            let mut arr = reader.read_array(&entry.src_key)?;
            let mut live_bytes = src_bytes;
            writer.observe_live(1, live_bytes);
            if let Some(axes) = entry.transpose {
                arr = arr.transpose_axes(axes)?;
            }
            if needs_cast {
                arr = cast_array_bf16(arr)?;
            }
            live_bytes = live_bytes.max(arr.nbytes() as u64);
            writer.observe_live(1, live_bytes);
            writer.write_array(&dst_key, &arr)?;
            drop(arr);
        }
    }
    writer.finish()
}

enum TransformerStreamAction {
    Passthrough { src_key: String },
    CastBf16 { src_key: String },
    Quantized { src_key: String, base: String },
}

/// Stream the LTX-2.3 transformer component one tensor at a time from `reader` into
/// `dir/transformer.safetensors`, casting float tensors to bf16 and (when `opts.quantize` is set)
/// selectively affine-quantizing predicate-matched Linears one weight at a time.
///
/// Peak live residency is bounded to at most one source weight + its 3 quantized outputs
/// (`.weight`, `.scales`, `.biases`) — O(1 tensor) rather than the entire ~38–45 GB transformer.
fn stream_transformer_component(
    reader: &mut SafetensorsStreamReader,
    dir: &Path,
    opts: &LtxConvertOpts,
) -> Result<StreamWriteStats> {
    let mut raw_entries = Vec::new();
    for src_key in reader.keys() {
        let Some(dst_key) = sanitize_transformer_key(src_key) else {
            continue;
        };
        raw_entries.push((src_key.to_string(), dst_key));
    }

    if !opts.quantize {
        let simple = raw_entries
            .into_iter()
            .map(|(src_key, dst_key)| SimpleStreamEntry {
                src_key,
                dst_key,
                transpose: None,
            })
            .collect();
        return stream_simple_component(reader, dir, "transformer", simple);
    }

    let mut planned = Vec::with_capacity(raw_entries.len() * 2);
    let mut actions: BTreeMap<String, TransformerStreamAction> = BTreeMap::new();
    for (src_key, dst_key) in raw_entries {
        let info = reader.require(&src_key)?;
        let out_dtype = cast_target_dtype(info.dtype);
        let base = dst_key.strip_suffix(".weight").filter(|b| {
            TRANSFORMER_QUANT_SUFFIXES
                .iter()
                .any(|suffix| b.ends_with(suffix))
        });
        if let Some(base) = base {
            let (wq_shape, sb_shape) =
                mlx_affine_quant_shapes(&info.shape, opts.bits, opts.group_size)?;
            let base = base.to_string();
            for (out_name, dtype, shape) in [
                (format!("{base}.weight"), StoredDtype::U32, wq_shape),
                (format!("{base}.scales"), out_dtype, sb_shape.clone()),
                (format!("{base}.biases"), out_dtype, sb_shape),
            ] {
                planned.push(PlannedTensor::new(&out_name, dtype, shape));
                if actions
                    .insert(
                        out_name.clone(),
                        TransformerStreamAction::Quantized {
                            src_key: src_key.clone(),
                            base: base.clone(),
                        },
                    )
                    .is_some()
                {
                    return Err(Error::Msg(format!(
                        "ltx: duplicate transformer output key {out_name:?}"
                    )));
                }
            }
        } else {
            planned.push(PlannedTensor::new(&dst_key, out_dtype, info.shape.clone()));
            let action = if out_dtype == info.dtype {
                TransformerStreamAction::Passthrough { src_key }
            } else {
                TransformerStreamAction::CastBf16 { src_key }
            };
            if actions.insert(dst_key.clone(), action).is_some() {
                return Err(Error::Msg(format!(
                    "ltx: duplicate transformer output key {dst_key:?}"
                )));
            }
        }
    }

    let mut writer =
        SafetensorsStreamWriter::create(dir.join("transformer.safetensors"), planned, None)?;
    let mut scratch = vec![0u8; STREAM_COPY_CHUNK_BYTES];
    let mut pending_quant: BTreeMap<String, Array> = BTreeMap::new();
    let mut pending_bytes: u64 = 0;

    while let Some(dst_key) = writer.next_name().map(str::to_owned) {
        match &actions[&dst_key] {
            TransformerStreamAction::Passthrough { src_key } => {
                let src_bytes = reader.require(src_key)?.data_bytes;
                writer.observe_live(pending_quant.len(), pending_bytes);
                writer.write_from_reader_ranges(
                    &dst_key,
                    reader,
                    &[(src_key.as_str(), 0, src_bytes)],
                    &mut scratch,
                )?;
            }
            TransformerStreamAction::CastBf16 { src_key } => {
                let src_bytes = reader.require(src_key)?.data_bytes;
                let arr = cast_array_bf16(reader.read_array(src_key)?)?;
                let live_bytes = pending_bytes.saturating_add(src_bytes.max(arr.nbytes() as u64));
                writer.observe_live(pending_quant.len() + 1, live_bytes);
                writer.write_array(&dst_key, &arr)?;
                drop(arr);
            }
            TransformerStreamAction::Quantized { src_key, base } => {
                if !pending_quant.contains_key(&dst_key) {
                    let src_arr = reader.read_array(src_key)?;
                    let src_bytes = src_arr.nbytes() as u64;
                    let v = cast_array_bf16(src_arr)?;
                    let v_bytes = v.nbytes() as u64;
                    let (wq, scales, biases) = quantize(&v, opts.group_size, opts.bits)?;
                    materialize_all([&wq, &scales, &biases])?;
                    let packed_bytes = (wq.nbytes() + scales.nbytes() + biases.nbytes()) as u64;
                    writer.observe_live(
                        pending_quant.len() + 4,
                        pending_bytes
                            .saturating_add(src_bytes.max(v_bytes))
                            .saturating_add(packed_bytes),
                    );
                    drop(v);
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
            "ltx: streaming transformer conversion left unwritten quantized parts".into(),
        ));
    }
    writer.finish()
}

fn plan_connector_entries(reader: &SafetensorsStreamReader) -> Vec<SimpleStreamEntry> {
    reader
        .keys()
        .filter_map(|k| {
            let dst_key = build_connector_key(k)?;
            Some(SimpleStreamEntry {
                src_key: k.to_string(),
                dst_key,
                transpose: None,
            })
        })
        .collect()
}

fn plan_vae_half_entries(
    reader: &SafetensorsStreamReader,
    ns: VaeNamespace,
    half: &str,
    mean_key: &str,
    std_key: &str,
) -> Vec<SimpleStreamEntry> {
    reader
        .iter()
        .filter_map(|(k, info)| {
            let dst_key = sanitize_vae_half_key(k, ns, half, mean_key, std_key)?;
            let transpose = conv_transpose_axes(&dst_key, info.shape.len(), true, true);
            Some(SimpleStreamEntry {
                src_key: k.to_string(),
                dst_key,
                transpose,
            })
        })
        .collect()
}

fn plan_vae_decoder_entries(
    reader: &SafetensorsStreamReader,
    ns: VaeNamespace,
) -> Vec<SimpleStreamEntry> {
    plan_vae_half_entries(
        reader,
        ns,
        "decoder",
        "per_channel_statistics.mean",
        "per_channel_statistics.std",
    )
}

fn plan_vae_encoder_entries(
    reader: &SafetensorsStreamReader,
    ns: VaeNamespace,
) -> Vec<SimpleStreamEntry> {
    plan_vae_half_entries(
        reader,
        ns,
        "encoder",
        "per_channel_statistics._mean_of_means",
        "per_channel_statistics._std_of_means",
    )
}

fn plan_audio_vae_entries(reader: &SafetensorsStreamReader) -> Vec<SimpleStreamEntry> {
    reader
        .iter()
        .filter_map(|(k, info)| {
            let dst_key = sanitize_audio_vae_key(k)?;
            let transpose = conv_transpose_axes(&dst_key, info.shape.len(), false, true);
            Some(SimpleStreamEntry {
                src_key: k.to_string(),
                dst_key,
                transpose,
            })
        })
        .collect()
}

fn plan_vocoder_entries(reader: &SafetensorsStreamReader) -> Result<Vec<SimpleStreamEntry>> {
    let entries: Vec<SimpleStreamEntry> = reader
        .iter()
        .filter_map(|(k, info)| {
            let dst_key = sanitize_vocoder_key(k)?;
            let transpose = vocoder_transpose_axes(&dst_key, info.shape.len());
            Some(SimpleStreamEntry {
                src_key: k.to_string(),
                dst_key,
                transpose,
            })
        })
        .collect();
    if entries.is_empty() {
        return Err(Error::Msg(
            "ltx: sanitize_vocoder found no `vocoder.*` keys in the source weights".into(),
        ));
    }
    Ok(entries)
}

/// `build_output_config(version="2.3", include_audio)` — the runtime `config.json`. The reference
/// sets `caption_channels=3840` then overwrites it with `null` for the 2.3 family; the net value is
/// `null`, written directly here.
///
/// Every key here (including `is_v2`) exists only to mirror the reference `mlx_video.convert`
/// output format — nothing in this codebase reads the emitted `config.json`. The loader is driven
/// entirely by `embedded_config.json` ([`crate::config::LtxConfig::from_model_dir`]); in
/// particular, version/feature selection comes from the embedded config's `caption_projection_*`
/// keys, never from `is_v2`. Do not wire logic to this file's keys.
fn build_output_config(include_audio: bool) -> serde_json::Value {
    serde_json::json!({
        "model_type": if include_audio { "AudioVideo" } else { "VideoOnly" },
        "num_attention_heads": 32,
        "attention_head_dim": 128,
        "in_channels": 128,
        "out_channels": 128,
        "num_layers": 48,
        "cross_attention_dim": 4096,
        "caption_channels": serde_json::Value::Null,
        "audio_num_attention_heads": 32,
        "audio_attention_head_dim": 64,
        "audio_in_channels": 128,
        "audio_out_channels": 128,
        "audio_cross_attention_dim": 2048,
        "positional_embedding_theta": 10000.0,
        "positional_embedding_max_pos": [20, 2048, 2048],
        "audio_positional_embedding_max_pos": [20],
        "timestep_scale_multiplier": 1000,
        "av_ca_timestep_scale_multiplier": 1000,
        "norm_eps": 1e-6,
        "audio_sample_rate": 24000,
        "audio_latent_sample_rate": 16000,
        "audio_hop_length": 160,
        "audio_latent_channels": 8,
        "audio_mel_bins": 16,
        "model_version": "2.3.0",
        "is_v2": true,
        "apply_gated_attention": true,
        "cross_attention_adaln": true,
        "connector_positional_embedding_max_pos": [4096],
        "connector_rope_type": "SPLIT",
        "connector_num_attention_heads": 32,
        "connector_attention_head_dim": 128,
        "audio_connector_num_attention_heads": 32,
        "audio_connector_attention_head_dim": 64,
        "caption_projection_first_linear": false,
        "caption_projection_second_linear": false,
    })
}

/// `build_embedded_config("2.3")` — the structural `embedded_config.json` the loader reads.
fn build_embedded_config() -> serde_json::Value {
    serde_json::json!({
        "transformer": {
            "_class_name": "AVTransformer3DModel",
            "attention_head_dim": 128,
            "attention_type": "default",
            "caption_channels": 3840,
            "cross_attention_dim": 4096,
            "in_channels": 128,
            "norm_eps": 1e-6,
            "num_attention_heads": 32,
            "num_layers": 48,
            "out_channels": 128,
            "audio_num_attention_heads": 32,
            "audio_attention_head_dim": 64,
            "audio_out_channels": 128,
            "audio_cross_attention_dim": 2048,
            "audio_positional_embedding_max_pos": [20],
            "use_embeddings_connector": true,
            "connector_attention_head_dim": 128,
            "connector_num_attention_heads": 32,
            "connector_num_layers": 8,
            "connector_positional_embedding_max_pos": [4096],
            "connector_num_learnable_registers": 128,
            "use_middle_indices_grid": true,
            "apply_gated_attention": true,
            "connector_apply_gated_attention": true,
            "caption_projection_first_linear": false,
            "caption_projection_second_linear": false,
            // sc-18763: this is the legacy 2-of-4 V2-detection key shape — the SAME shape measured
            // directly off the already-hosted `SceneWorks/ltx-2.3-mlx` tier's real
            // `embedded_config.json` (every cached snapshot/quant variant, coordinator review
            // 2026-08-18). `caption_proj_before_connector`/`caption_proj_input_norm` are genuinely
            // absent on the real shipped tiers, not merely omitted here — do NOT "complete" this to
            // all 4 keys; `LtxConfig`'s detection carves this exact shape out as V2 explicitly
            // (`is_legacy_two_key_v2_shape` in config.rs), so a converted directory with just these
            // two keys loads correctly, matching production.
            "audio_connector_attention_head_dim": 64,
            "audio_connector_num_attention_heads": 32,
            "cross_attention_adaln": true,
            "text_encoder_norm_type": "per_token_rms",
            "rope_type": "split",
            "frequencies_precision": "float64",
            "positional_embedding_theta": 10000.0,
            "positional_embedding_max_pos": [20, 2048, 2048],
            "timestep_scale_multiplier": 1000,
            "av_ca_timestep_scale_multiplier": 1000.0
        },
        "vae": {
            "_class_name": "CausalVideoAutoencoder",
            "dims": 3,
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 128,
            "patch_size": 4,
            "norm_layer": "pixel_norm",
            "spatial_padding_mode": "zeros",
            "timestep_conditioning": false,
            "decoder_blocks": [
                ["res_x", {"num_layers": 4}],
                ["compress_space", {"multiplier": 2}],
                ["res_x", {"num_layers": 6}],
                ["compress_time", {"multiplier": 2}],
                ["res_x", {"num_layers": 4}],
                ["compress_all", {"multiplier": 1}],
                ["res_x", {"num_layers": 2}],
                ["compress_all", {"multiplier": 2}],
                ["res_x", {"num_layers": 2}]
            ],
            "encoder_blocks": [
                ["res_x", {"num_layers": 4}],
                ["compress_space_res", {"multiplier": 2}],
                ["res_x", {"num_layers": 6}],
                ["compress_time_res", {"multiplier": 2}],
                ["res_x", {"num_layers": 4}],
                ["compress_all_res", {"multiplier": 2}],
                ["res_x", {"num_layers": 2}],
                ["compress_all_res", {"multiplier": 1}],
                ["res_x", {"num_layers": 2}]
            ]
        },
        "audio_vae": {
            "model": {
                "params": {
                    "ddconfig": {
                        "double_z": true,
                        "mel_bins": 64,
                        "z_channels": 8,
                        "resolution": 256,
                        "in_channels": 2,
                        "out_ch": 2,
                        "ch": 128,
                        "ch_mult": [1, 2, 4],
                        "num_res_blocks": 2,
                        "dropout": 0.0,
                        "mid_block_add_attention": false,
                        "norm_type": "pixel",
                        "causality_axis": "height"
                    },
                    "sampling_rate": 16000
                }
            }
        },
        "scheduler": {
            "_class_name": "RectifiedFlowScheduler",
            "_diffusers_version": "0.25.1",
            "num_train_timesteps": 1000,
            "sampler": "LinearQuadratic"
        },
        "vocoder": {
            "vocoder": {
                "upsample_initial_channel": 1536,
                "resblock": "AMP1",
                "upsample_rates": [5, 2, 2, 2, 2, 2],
                "resblock_kernel_sizes": [3, 7, 11],
                "upsample_kernel_sizes": [11, 4, 4, 4, 4, 4],
                "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                "stereo": true,
                "use_tanh_at_final": false,
                "activation": "snakebeta",
                "use_bias_at_final": false
            },
            "bwe": {
                "upsample_initial_channel": 512,
                "resblock": "AMP1",
                "upsample_rates": [6, 5, 2, 2, 2],
                "resblock_kernel_sizes": [3, 7, 11],
                "upsample_kernel_sizes": [12, 11, 4, 4, 4],
                "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                "stereo": true,
                "use_tanh_at_final": false,
                "activation": "snakebeta",
                "use_bias_at_final": false,
                "apply_final_activation": false,
                "input_sampling_rate": 16000,
                "output_sampling_rate": 48000,
                "hop_length": 80,
                "n_fft": 512,
                "win_size": 512,
                "num_mels": 64
            }
        }
    })
}

/// Convert a single-file LTX-2.3 checkpoint (`source_file`) into a complete split MLX model dir at
/// `out_dir`, optionally Q4/Q8-quantizing the transformer and merging the latent upsampler(s) found
/// in `upscaler_dir` (the base `Lightricks/LTX-2.3` snapshot; `None` skips them). Returns `out_dir`.
///
/// Faithful Rust/MLX port of `mlx_video.convert` (sc-3233), streaming one tensor at a time from
/// the source `.safetensors` directly into each output component (SW-7449 / OPT-22) so peak host
/// RAM stays O(1 tensor) instead of materializing the full ~40–76 GB checkpoint. The result loads
/// directly through [`crate::model::load`] (engine id `ltx_2_3`) via the worker's `modelPath` seam.
pub fn convert_and_assemble(
    source_file: impl AsRef<Path>,
    upscaler_dir: Option<impl AsRef<Path>>,
    out_dir: impl AsRef<Path>,
    opts: &LtxConvertOpts,
) -> Result<PathBuf> {
    let (out, _stats) = convert_and_assemble_with_stats(source_file, upscaler_dir, out_dir, opts)?;
    Ok(out)
}

/// [`convert_and_assemble`] returning streaming residency telemetry (used by tests to assert O(1)
/// peak live tensor allocation).
pub(crate) fn convert_and_assemble_with_stats(
    source_file: impl AsRef<Path>,
    upscaler_dir: Option<impl AsRef<Path>>,
    out_dir: impl AsRef<Path>,
    opts: &LtxConvertOpts,
) -> Result<(PathBuf, StreamWriteStats)> {
    let source = source_file.as_ref();
    let out = out_dir.as_ref();
    if !source.is_file() {
        return Err(Error::Msg(format!(
            "source LTX checkpoint not found: {}",
            source.display()
        )));
    }
    std::fs::create_dir_all(out)?;

    let mut reader = SafetensorsStreamReader::open(source)?;
    let mut total_stats = StreamWriteStats::default();

    // Stream each component one tensor at a time, recording the emitted names in reference order.
    let mut components: Vec<String> = Vec::new();

    // Cast every component's float tensors to bf16 (the reference `--dtype bfloat16`), and for the
    // transformer cast BEFORE quantize so the quant operates on bf16 weights.
    let transformer_stats = stream_transformer_component(&mut reader, out, opts)?;
    total_stats.merge_sequential(&transformer_stats);
    components.push("transformer".into());

    let connector_entries = plan_connector_entries(&reader);
    if !connector_entries.is_empty() {
        let stats = stream_simple_component(&mut reader, out, "connector", connector_entries)?;
        total_stats.merge_sequential(&stats);
        components.push("connector".into());
    }

    let ns = VaeNamespace::detect_keys(reader.keys());
    let vae_decoder_entries = plan_vae_decoder_entries(&reader, ns);
    if !vae_decoder_entries.is_empty() {
        let stats = stream_simple_component(&mut reader, out, "vae_decoder", vae_decoder_entries)?;
        total_stats.merge_sequential(&stats);
        components.push("vae_decoder".into());
    }
    let vae_encoder_entries = plan_vae_encoder_entries(&reader, ns);
    if !vae_encoder_entries.is_empty() {
        let stats = stream_simple_component(&mut reader, out, "vae_encoder", vae_encoder_entries)?;
        total_stats.merge_sequential(&stats);
        components.push("vae_encoder".into());
    }

    if opts.include_audio {
        let audio_vae_entries = plan_audio_vae_entries(&reader);
        if !audio_vae_entries.is_empty() {
            let stats = stream_simple_component(&mut reader, out, "audio_vae", audio_vae_entries)?;
            total_stats.merge_sequential(&stats);
            components.push("audio_vae".into());
        }
        let vocoder_entries = plan_vocoder_entries(&reader)?;
        if !vocoder_entries.is_empty() {
            let stats = stream_simple_component(&mut reader, out, "vocoder", vocoder_entries)?;
            total_stats.merge_sequential(&stats);
            components.push("vocoder".into());
        }
    }
    drop(reader);

    // Merge the latent upsampler component(s) from the base repo (raw copies + bf16 cast).
    if let Some(updir) = upscaler_dir.as_ref().map(AsRef::as_ref) {
        for (prefix, filename) in UPSCALER_SPECS_23 {
            let path = updir.join(filename);
            if !path.is_file() {
                continue;
            }
            let mut up_reader = SafetensorsStreamReader::open(&path)?;
            let entries = up_reader
                .keys()
                .map(|k| SimpleStreamEntry {
                    src_key: k.to_string(),
                    dst_key: k.to_string(),
                    transpose: None,
                })
                .collect();
            let stats = stream_simple_component(&mut up_reader, out, prefix, entries)?;
            total_stats.merge_sequential(&stats);
            components.push((*prefix).to_string());
        }
    }

    // Emit the config + manifest sidecars.
    write_json(
        out.join("config.json"),
        &build_output_config(opts.include_audio),
    )?;
    write_json(out.join("embedded_config.json"), &build_embedded_config())?;

    let mut manifest = serde_json::json!({
        "format": "split",
        "model_version": "2.3.0",
        "components": components,
        "source": source.display().to_string(),
        "variant": "distilled",
    });
    if opts.quantize {
        manifest["quantized"] = serde_json::Value::Bool(true);
        manifest["quantization_bits"] = serde_json::Value::from(opts.bits);
        manifest["quantization_group_size"] = serde_json::Value::from(opts.group_size);
        // Reference-snapshot layout only: our loader reads the quant params from `split_model.json`
        // (above), but the reference emits a sibling `quantize_config.json` (HF convention), so we
        // mirror it for downstream-tooling compatibility and the convert-parity golden. Not read here.
        write_json(
            out.join("quantize_config.json"),
            &serde_json::json!({"quantization": {"bits": opts.bits, "group_size": opts.group_size}}),
        )?;
    }
    write_json(out.join("split_model.json"), &manifest)?;

    Ok((out.to_path_buf(), total_stats))
}

// ---------------------------------------------------------------------------------------------
// LTX-2.5 per-component VAE checkpoints (sc-18765)
// ---------------------------------------------------------------------------------------------

/// Read a checkpoint's `__metadata__.config` blob as JSON from a streaming header reader. LTX
/// stamps the config as a JSON *string* in the safetensors metadata, so this is a parse, not a
/// lookup.
fn component_config_from_reader(
    reader: &SafetensorsStreamReader,
    what: &str,
) -> Result<serde_json::Value> {
    let raw = reader.metadata("config").ok_or_else(|| {
        Error::Msg(format!(
            "ltx: {what} checkpoint carries no `__metadata__.config` (not an LTX component file?)"
        ))
    })?;
    serde_json::from_str(raw).map_err(|e| Error::Msg(format!("ltx: parse {what} config: {e}")))
}

/// Convert LTX-2.5's **per-component VAE checkpoints** into the split-MLX components the shipped
/// ports consume (sc-18765), writing them into `out_dir` alongside an `embedded_config.json`
/// assembled from the components' own configs. Returns the emitted component names.
///
/// This is the same sanitize + channels-last transform [`convert_and_assemble`] applies to an
/// LTX-2.3 all-in-one checkpoint; the only difference LTX-2.5 introduces is that the tensors sit at
/// the file root rather than under `vae.` / alongside a transformer. The
/// audio VAE and vocoder need no adaptation at all — LTX-2.5 keys them exactly as 2.3 does
/// (`audio_vae.decoder.*`, `vocoder.vocoder.*`, `vocoder.bwe_generator.*`, `vocoder.mel_stft.*`).
///
/// `video_vae` may be either LTX-2.5 video VAE:
///  - `CausalVideoAutoencoder` (the conv VAE) — encoder **and** a `vae_decoder` are emitted;
///  - `CausalDiffusionVAE` (the DiffVAE) — the same conv encoder (differing solely in the declared
///    `latent_log_var`) plus a **`vae_diffusion_decoder`** (sc-18766). The two decoders never share
///    a component name: `vae_decoder` is the conv stack [`crate::vae::LtxVideoVae`] builds, and a
///    directory where the two were interchangeable is one where a mis-selected file renders
///    garbage rather than failing to load.
///
/// Selecting *which* component files make up a bundle is the loader's job (sc-18757); this function
/// takes the paths it is given.
pub fn convert_vae_components(
    video_vae: impl AsRef<Path>,
    audio_vae: Option<impl AsRef<Path>>,
    out_dir: impl AsRef<Path>,
) -> Result<Vec<String>> {
    let out = out_dir.as_ref();
    std::fs::create_dir_all(out)?;
    let mut components: Vec<String> = Vec::new();
    let mut embedded = serde_json::Map::new();

    let video_path = video_vae.as_ref();
    let mut reader = SafetensorsStreamReader::open(video_path)?;
    let config = component_config_from_reader(&reader, "video VAE")?;
    let vae_block = config.get("vae").cloned().ok_or_else(|| {
        Error::Msg(format!(
            "ltx: {} has no `config.vae` block",
            video_path.display()
        ))
    })?;
    // Parse it through the real config reader so an unknown `latent_log_var`, a nested DiffVAE
    // encoder block, or an unsupported padding mode is an error here rather than at render time.
    let _ = crate::config::LtxVaeConfig::from_embedded_vae(&vae_block)?;
    let class = vae_block
        .get("_class_name")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("CausalVideoAutoencoder");
    let ns = VaeNamespace::detect_keys(reader.keys());

    let vae_encoder_entries = plan_vae_encoder_entries(&reader, ns);
    if vae_encoder_entries.is_empty() {
        return Err(Error::Msg(format!(
            "ltx: {} yielded no encoder tensors (expected `{}encoder.*`)",
            video_path.display(),
            ns.prefix()
        )));
    }
    stream_simple_component(&mut reader, out, "vae_encoder", vae_encoder_entries)?;
    components.push("vae_encoder".into());

    match class {
        "CausalVideoAutoencoder" => {
            let vae_decoder_entries = plan_vae_decoder_entries(&reader, ns);
            if vae_decoder_entries.is_empty() {
                return Err(Error::Msg(format!(
                    "ltx: {} declares {class} but yielded no decoder tensors",
                    video_path.display()
                )));
            }
            stream_simple_component(&mut reader, out, "vae_decoder", vae_decoder_entries)?;
            components.push("vae_decoder".into());
        }
        "CausalDiffusionVAE" => {
            // The decoder is an `NADiffusionDecoder` (sc-18766), emitted under its own component
            // name. `sanitize_vae_decoder` needs no special case: its tensors are all rank-2
            // Linears, so the conv channels-last transpose is inert on them, and the
            // `per_channel_statistics` remap is the same one the conv decoder wants.
            let vae_decoder_entries = plan_vae_decoder_entries(&reader, ns);
            // `sanitize_vae_decoder` also sweeps in the two `per_channel_statistics` tensors, so
            // "not empty" is not the same as "has a decoder": classify through `crate::diff_vae`'s
            // own predicate, the one the loader uses, rather than re-deriving it here.
            if !crate::diff_vae::keys_look_like_diffusion_decoder(
                vae_decoder_entries.iter().map(|e| e.dst_key.as_str()),
            ) {
                return Err(Error::Msg(format!(
                    "ltx: {} declares {class} but carries no `decoder.det_stages.*` / \
                     `decoder.diff_blocks.*` tensors",
                    video_path.display()
                )));
            }
            // Parse before writing: an unreadable `vae.decoder` block would otherwise produce a
            // component file no loader can build a decoder from.
            let _ = crate::diff_vae::NaDiffusionDecoderConfig::from_embedded_vae(&vae_block)?;
            stream_simple_component(
                &mut reader,
                out,
                crate::diff_vae::DIFFUSION_DECODER_COMPONENT,
                vae_decoder_entries,
            )?;
            components.push(crate::diff_vae::DIFFUSION_DECODER_COMPONENT.into());
        }
        other => {
            return Err(Error::Msg(format!(
                "ltx: unsupported video VAE class {other:?} in {} (expected \
                 CausalVideoAutoencoder or CausalDiffusionVAE)",
                video_path.display()
            )));
        }
    }
    embedded.insert("vae".into(), vae_block);
    drop(reader);

    if let Some(audio_path) = audio_vae.as_ref().map(AsRef::as_ref) {
        let mut audio_reader = SafetensorsStreamReader::open(audio_path)?;
        let config = component_config_from_reader(&audio_reader, "audio VAE")?;
        for section in ["audio_vae", "vocoder"] {
            let block = config.get(section).cloned().ok_or_else(|| {
                Error::Msg(format!(
                    "ltx: {} has no `config.{section}` block",
                    audio_path.display()
                ))
            })?;
            embedded.insert(section.into(), block);
        }
        let audio_entries = plan_audio_vae_entries(&audio_reader);
        if audio_entries.is_empty() {
            return Err(Error::Msg(format!(
                "ltx: {} yielded no `audio_vae.decoder.*` tensors",
                audio_path.display()
            )));
        }
        stream_simple_component(&mut audio_reader, out, "audio_vae", audio_entries)?;
        components.push("audio_vae".into());

        let vocoder_entries = plan_vocoder_entries(&audio_reader)?;
        stream_simple_component(&mut audio_reader, out, "vocoder", vocoder_entries)?;
        components.push("vocoder".into());
    }

    write_json(
        out.join("embedded_config.json"),
        &serde_json::Value::Object(embedded),
    )?;
    write_json(
        out.join("split_model.json"),
        &serde_json::json!({
            "format": "split",
            "components": components,
            "source": video_path.display().to_string(),
        }),
    )?;
    Ok(components)
}

// ---------------------------------------------------------------------------------------------
// The component builders, shared with the LTX-2.5 tier converter (sc-18775)
// ---------------------------------------------------------------------------------------------
//
// [`crate::tiers`] applies the *same* sanitizers to LTX-2.5's split components that this module
// applies to a 2.3 all-in-one checkpoint — that equivalence is the sc-18765 finding and the reason
// the 2.5 ports are the 2.3 ports. These wrappers are the seam: one implementation, two callers,
// with the video-VAE namespace detected rather than passed, because a 2.5 caller always has a
// component file and a 2.3 caller always has a bundled one.

/// [`sanitize_transformer`], for the tier converter.
pub(crate) fn sanitize_transformer_component(raw: &Weights) -> HashMap<String, Array> {
    sanitize_transformer(raw)
}

/// [`build_connector`], for the tier converter. On an LTX-2.5 transformer this yields the two
/// `{video,audio}_embeddings_connector.*` towers; the `text_embedding_projection.*` Linears the 2.3
/// checkpoint kept here moved into the 2.5 text-encoder file, so they simply do not appear.
pub(crate) fn build_connector_component(raw: &Weights) -> HashMap<String, Array> {
    build_connector(raw)
}

/// [`sanitize_vae_decoder`] with the namespace detected from the key set.
pub(crate) fn sanitize_vae_decoder_component(raw: &Weights) -> Result<HashMap<String, Array>> {
    sanitize_vae_decoder(raw, VaeNamespace::detect(raw))
}

/// [`sanitize_vae_encoder`] with the namespace detected from the key set.
pub(crate) fn sanitize_vae_encoder_component(raw: &Weights) -> Result<HashMap<String, Array>> {
    sanitize_vae_encoder(raw, VaeNamespace::detect(raw))
}

/// [`sanitize_audio_vae`], for the tier converter.
pub(crate) fn sanitize_audio_vae_component(raw: &Weights) -> Result<HashMap<String, Array>> {
    sanitize_audio_vae(raw)
}

/// [`sanitize_vocoder`], for the tier converter.
pub(crate) fn sanitize_vocoder_component(raw: &Weights) -> Result<HashMap<String, Array>> {
    sanitize_vocoder(raw)
}

/// [`cast_floats_bf16`], for the tier converter.
pub(crate) fn cast_component_floats_bf16(map: &mut HashMap<String, Array>) -> Result<()> {
    cast_floats_bf16(map)
}

/// Pretty-print a JSON value to `path` (matching the reference `json.dump(..., indent=2)`).
fn write_json(path: PathBuf, value: &serde_json::Value) -> Result<()> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| Error::Msg(format!("serialize {}: {e}", path.display())))?;
    std::fs::write(&path, text)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::all_close;

    /// Exact (bit-equal) array comparison.
    fn exact_eq(a: &Array, b: &Array) -> bool {
        a.shape() == b.shape() && all_close(a, b, 0.0, 0.0, false).unwrap().item::<bool>()
    }

    /// The quant predicate matches exactly the reference's selected Linears: attention q/k/v/out
    /// (self, cross, and the cross-modal audio↔video attentions) + video/audio FFN in/out.
    #[test]
    fn quant_predicate_selects_reference_linears() {
        let q = |k: &str| {
            k.strip_suffix(".weight")
                .is_some_and(|b| TRANSFORMER_QUANT_SUFFIXES.iter().any(|s| b.ends_with(s)))
        };
        // Quantized.
        for k in [
            "transformer_blocks.0.attn1.to_q.weight",
            "transformer_blocks.5.attn2.to_out.weight",
            "transformer_blocks.9.audio_attn1.to_v.weight",
            "transformer_blocks.9.audio_to_video_attn.to_k.weight",
            "transformer_blocks.9.video_to_audio_attn.to_out.weight",
            "transformer_blocks.3.ff.proj_in.weight",
            "transformer_blocks.3.audio_ff.proj_out.weight",
        ] {
            assert!(q(k), "should quantize: {k}");
        }
        // Dense (norms / gate logits / adaLN / patchify / proj_out / biases).
        for k in [
            "transformer_blocks.0.attn1.q_norm.weight",
            "transformer_blocks.0.attn1.to_gate_logits.weight",
            "transformer_blocks.0.attn1.to_q.bias",
            "adaln_single.linear.weight",
            "patchify_proj.weight",
            "proj_out.weight",
        ] {
            assert!(!q(k), "should stay dense: {k}");
        }
    }

    /// `sanitize_transformer` drops the embeddings connectors, strips the prefix, and applies the
    /// FFN / `to_out` / adaLN-linear renames.
    #[test]
    fn sanitize_transformer_renames_and_drops_connector() {
        let tmp = tempfile::tempdir().unwrap();
        let ones = |r: i32, c: i32| Array::ones::<f32>(&[r, c]).unwrap();
        let mut w = Weights::from_file(write_tmp(&tmp, &[
            ("model.diffusion_model.transformer_blocks.0.attn1.to_out.0.weight", ones(4, 4)),
            ("model.diffusion_model.transformer_blocks.0.ff.net.0.proj.weight", ones(8, 4)),
            ("model.diffusion_model.transformer_blocks.0.ff.net.2.weight", ones(4, 8)),
            ("model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1.weight", ones(4, 4)),
            ("model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight", ones(4, 4)),
            ("text_embedding_projection.video_aggregate_embed.weight", ones(4, 4)),
        ]))
        .unwrap();
        // a non-mdm key must also be ignored by the transformer sanitizer
        w.insert("vae.decoder.conv_in.weight".to_string(), ones(2, 2));

        let t = sanitize_transformer(&w);
        let mut keys: Vec<&str> = t.keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(
            keys,
            vec![
                "adaln_single.emb.timestep_embedder.linear1.weight",
                "transformer_blocks.0.attn1.to_out.weight",
                "transformer_blocks.0.ff.proj_in.weight",
                "transformer_blocks.0.ff.proj_out.weight",
            ]
        );
        // connector + text_proj + vae keys excluded from the transformer component
        assert!(!t
            .keys()
            .any(|k| k.contains("connector") || k.contains("aggregate") || k.contains("vae")));
    }

    /// `build_connector` keeps the two connectors (prefix-stripped, raw naming) + text projection.
    #[test]
    fn connector_keeps_raw_naming() {
        let tmp = tempfile::tempdir().unwrap();
        let ones = |r: i32, c: i32| Array::ones::<f32>(&[r, c]).unwrap();
        let w = Weights::from_file(write_tmp(&tmp, &[
            ("model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_out.0.weight", ones(4, 4)),
            ("model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.ff.net.0.proj.weight", ones(4, 4)),
            ("model.diffusion_model.transformer_blocks.0.attn1.to_q.weight", ones(4, 4)),
            ("text_embedding_projection.audio_aggregate_embed.weight", ones(4, 4)),
        ]))
        .unwrap();
        let c = build_connector(&w);
        let mut keys: Vec<&str> = c.keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(
            keys,
            vec![
                // raw .to_out.0 / .ff.net.* naming preserved (NOT sanitized like the transformer)
                "audio_embeddings_connector.transformer_1d_blocks.0.ff.net.0.proj.weight",
                "text_embedding_projection.audio_aggregate_embed.weight",
                "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_out.0.weight",
            ]
        );
    }

    /// Conv channels-last transpose, gated on `conv`+`weight`. Conv2d `[O,I,H,W]→[O,H,W,I]`: a
    /// `[1,2,2,1]` source (row-major 0..3 over `(O,I,H,W)`) reorders to `[1,2,1,2]` values `[0,2,1,3]`.
    #[test]
    fn conv_transpose_channels_last() {
        let v = Array::from_slice(&[0.0f32, 1.0, 2.0, 3.0], &[1, 2, 2, 1]);
        let out = conv_channels_last("decoder.conv_in.weight", &v, true, true).unwrap();
        let expected = Array::from_slice(&[0.0f32, 2.0, 1.0, 3.0], &[1, 2, 1, 2]);
        assert!(exact_eq(&out, &expected), "conv2d channels-last reorder");

        // audio path forbids ndim-5; a Conv3d weight there is left untouched (allow_3d = false).
        let v3 = Array::ones::<f32>(&[2, 3, 1, 1, 1]).unwrap();
        assert_eq!(
            conv_channels_last("decoder.conv_in.weight", &v3, false, true)
                .unwrap()
                .shape(),
            &[2, 3, 1, 1, 1]
        );
        // a non-`conv` ndim-4 weight is never transposed.
        let nonconv = Array::ones::<f32>(&[2, 3, 4, 5]).unwrap();
        assert_eq!(
            conv_channels_last("decoder.norm.weight", &nonconv, true, true)
                .unwrap()
                .shape(),
            &[2, 3, 4, 5]
        );
    }

    /// **Regression guard for the sc-18765 namespace refactor.** The video-VAE sanitizers used to
    /// hardcode the `vae.` prefix; they now take it from [`VaeNamespace`]. This pins the LTX-2.3
    /// (`Bundled`) behaviour that the byte-parity goldens cover but that needs real checkpoints to
    /// exercise: the `vae.` prefix and the half are stripped, the two statistics are renamed to each
    /// half's own spelling, `position_ids` and every non-`vae.` key are dropped, and the audio VAE's
    /// identically-suffixed statistics are NOT pulled into the video components.
    #[test]
    fn bundled_namespace_sanitizers_keep_the_2_3_mapping() {
        let tmp = tempfile::tempdir().unwrap();
        let conv = |o: i32, i: i32| Array::ones::<f32>(&[o, i, 3, 3, 3]).unwrap();
        let vec1 = |n: i32| Array::ones::<f32>(&[n]).unwrap();
        let w = Weights::from_file(write_tmp(
            &tmp,
            &[
                ("vae.decoder.conv_in.conv.weight", conv(8, 4)),
                (
                    "vae.decoder.up_blocks.0.res_blocks.0.conv1.conv.bias",
                    vec1(8),
                ),
                ("vae.encoder.conv_out.conv.weight", conv(5, 8)),
                (
                    "vae.encoder.down_blocks.0.res_blocks.0.conv2.conv.bias",
                    vec1(8),
                ),
                ("vae.per_channel_statistics.mean-of-means", vec1(4)),
                ("vae.per_channel_statistics.std-of-means", vec1(4)),
                // Dropped: not `vae.`, or explicitly excluded.
                ("vae.decoder.position_ids", vec1(2)),
                ("audio_vae.per_channel_statistics.mean-of-means", vec1(4)),
                ("vocoder.vocoder.conv_pre.bias", vec1(4)),
                (
                    "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight",
                    vec1(4),
                ),
            ],
        ))
        .unwrap();
        assert_eq!(VaeNamespace::detect(&w), VaeNamespace::Bundled);

        let mut dec: Vec<String> = sanitize_vae_decoder(&w, VaeNamespace::Bundled)
            .unwrap()
            .into_keys()
            .collect();
        dec.sort();
        assert_eq!(
            dec,
            vec![
                "conv_in.conv.weight",
                "per_channel_statistics.mean",
                "per_channel_statistics.std",
                "up_blocks.0.res_blocks.0.conv1.conv.bias",
            ]
        );

        let mut enc: Vec<String> = sanitize_vae_encoder(&w, VaeNamespace::Bundled)
            .unwrap()
            .into_keys()
            .collect();
        enc.sort();
        assert_eq!(
            enc,
            vec![
                "conv_out.conv.weight",
                "down_blocks.0.res_blocks.0.conv2.conv.bias",
                "per_channel_statistics._mean_of_means",
                "per_channel_statistics._std_of_means",
            ]
        );

        // Conv3d weights are transposed to the channels-last MLX layout on the way out.
        let out = sanitize_vae_decoder(&w, VaeNamespace::Bundled).unwrap();
        assert_eq!(out["conv_in.conv.weight"].shape(), &[8, 3, 3, 3, 4]);

        // The same file read in the WRONG namespace yields nothing — the prefix is load-bearing,
        // not incidental.
        assert!(sanitize_vae_decoder(&w, VaeNamespace::Component)
            .unwrap()
            .is_empty());
    }

    /// A `Component`-namespace file is detected as such and maps onto the same 2.3 component
    /// spellings (the LTX-2.5 shape). The full 170-key version of this runs in
    /// `tests/ltx_2_5_vae_conformance.rs`; this pins the detection + mapping without the fixture.
    #[test]
    fn component_namespace_maps_onto_the_same_2_3_spellings() {
        let tmp = tempfile::tempdir().unwrap();
        let conv = |o: i32, i: i32| Array::ones::<f32>(&[o, i, 3, 3, 3]).unwrap();
        let vec1 = |n: i32| Array::ones::<f32>(&[n]).unwrap();
        let w = Weights::from_file(write_tmp(
            &tmp,
            &[
                ("decoder.conv_in.conv.weight", conv(8, 4)),
                ("encoder.conv_out.conv.weight", conv(5, 8)),
                ("per_channel_statistics.mean-of-means", vec1(4)),
                ("per_channel_statistics.std-of-means", vec1(4)),
            ],
        ))
        .unwrap();
        assert_eq!(VaeNamespace::detect(&w), VaeNamespace::Component);

        let mut dec: Vec<String> = sanitize_vae_decoder(&w, VaeNamespace::Component)
            .unwrap()
            .into_keys()
            .collect();
        dec.sort();
        assert_eq!(
            dec,
            vec![
                "conv_in.conv.weight",
                "per_channel_statistics.mean",
                "per_channel_statistics.std",
            ]
        );
        let mut enc: Vec<String> = sanitize_vae_encoder(&w, VaeNamespace::Component)
            .unwrap()
            .into_keys()
            .collect();
        enc.sort();
        assert_eq!(
            enc,
            vec![
                "conv_out.conv.weight",
                "per_channel_statistics._mean_of_means",
                "per_channel_statistics._std_of_means",
            ]
        );
    }

    /// Write tensors to a unique temp safetensors file and return its path.
    fn write_tmp(tmp: &tempfile::TempDir, entries: &[(&str, Array)]) -> PathBuf {
        // `tag` separates the cases within a run; the pid separates two *concurrent* `cargo test`
        // processes, which share `$TMPDIR` and would otherwise rewrite each other's fixture.
        let tag: usize = entries.iter().map(|(k, _)| k.len()).sum::<usize>() + entries.len();
        let pid = std::process::id();
        let path = tmp
            .path()
            .join(format!("mlx_gen_ltx_convert_test_{tag}_{pid}.safetensors"));
        Array::save_safetensors(
            entries.iter().map(|(k, v)| (*k, v)),
            None::<&HashMap<String, String>>,
            &path,
        )
        .unwrap();
        path
    }

    /// Deterministic non-trivial tensor generator for synthetic conversion parity tests (pure
    /// tensor creation, zero inference compute).
    fn synth_tensor(seed: usize, shape: &[i32], dtype: Dtype) -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..n)
            .map(|i| (((i + seed * 31) as f32) * 0.137).sin() * 1.75)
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

    /// Build a synthetic single-file LTX-2.3 checkpoint covering every component, transform, and
    /// dtype (BF16/F16/F32, quantized + dense transformer tensors, connector, 3D/2D video VAE,
    /// 2D audio VAE, 1D/ConvTranspose1d vocoder) with `num_blocks` transformer blocks.
    fn write_synthetic_ltx23_checkpoint(path: &Path, num_blocks: usize) {
        let mut entries: Vec<(String, Array)> = Vec::new();
        for b in 0..num_blocks {
            let p = format!("model.diffusion_model.transformer_blocks.{b}");
            // Predicate-quantized Linears (`in = 64` divisible by group_size 64).
            for (i, suffix) in [
                "attn1.to_q.weight",
                "attn1.to_k.weight",
                "attn1.to_v.weight",
                "attn1.to_out.0.weight",
                "ff.net.0.proj.weight",
                "ff.net.2.weight",
                "audio_ff.net.0.proj.weight",
                "audio_ff.net.2.weight",
            ]
            .iter()
            .enumerate()
            {
                let dtype = if i == 0 && b == 0 {
                    Dtype::Float32 // mixed precision: f32 -> bf16 cast before quantize
                } else if i == 1 && b == 0 {
                    Dtype::Float16 // mixed precision: f16 -> bf16 cast before quantize
                } else {
                    Dtype::Bfloat16
                };
                entries.push((
                    format!("{p}.{suffix}"),
                    synth_tensor(b * 100 + i + 1, &[16, 64], dtype),
                ));
            }
            // Non-quantized transformer tensors (biases, norms, gates, f32 scale_shift_table).
            entries.push((
                format!("{p}.attn1.to_q.bias"),
                synth_tensor(b * 100 + 20, &[16], Dtype::Bfloat16),
            ));
            entries.push((
                format!("{p}.attn1.q_norm.weight"),
                synth_tensor(b * 100 + 21, &[64], Dtype::Bfloat16),
            ));
            entries.push((
                format!("{p}.attn1.to_gate_logits.weight"),
                synth_tensor(b * 100 + 22, &[8, 64], Dtype::Bfloat16),
            ));
            entries.push((
                format!("{p}.scale_shift_table"),
                synth_tensor(b * 100 + 23, &[6, 16], Dtype::Float32),
            ));
        }
        // Top-level transformer tensors (adaLN linear_1/2 renames + patchify/proj_out).
        entries.push((
            "model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1.weight".into(),
            synth_tensor(900, &[16, 16], Dtype::Float32),
        ));
        entries.push((
            "model.diffusion_model.adaln_single.emb.timestep_embedder.linear_2.weight".into(),
            synth_tensor(901, &[16, 16], Dtype::Bfloat16),
        ));
        entries.push((
            "model.diffusion_model.proj_out.weight".into(),
            synth_tensor(902, &[16, 16], Dtype::Bfloat16),
        ));

        // Embeddings connectors + text_embedding_projection (routed to connector, excluded from DiT).
        entries.push((
            "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_out.0.weight".into(),
            synth_tensor(910, &[8, 8], Dtype::Bfloat16),
        ));
        entries.push((
            "model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.ff.net.0.proj.weight".into(),
            synth_tensor(911, &[8, 8], Dtype::Float32),
        ));
        entries.push((
            "text_embedding_projection.video_aggregate_embed.weight".into(),
            synth_tensor(912, &[8, 16], Dtype::Bfloat16),
        ));

        // Video VAE decoder & encoder (Conv3d 5D + Conv2d 4D + bias + stats + dropped position_ids).
        entries.push((
            "vae.decoder.conv_in.conv.weight".into(),
            synth_tensor(920, &[4, 2, 3, 2, 2], Dtype::Bfloat16),
        ));
        entries.push((
            "vae.decoder.mid.conv2d.weight".into(),
            synth_tensor(921, &[4, 2, 3, 3], Dtype::Float32),
        ));
        entries.push((
            "vae.decoder.conv_in.conv.bias".into(),
            synth_tensor(922, &[4], Dtype::Bfloat16),
        ));
        entries.push((
            "vae.decoder.position_ids".into(),
            synth_tensor(923, &[4], Dtype::Float32),
        ));
        entries.push((
            "vae.encoder.conv_out.conv.weight".into(),
            synth_tensor(924, &[3, 4, 2, 2, 2], Dtype::Bfloat16),
        ));
        entries.push((
            "vae.per_channel_statistics.mean-of-means".into(),
            synth_tensor(925, &[4], Dtype::Float32),
        ));
        entries.push((
            "vae.per_channel_statistics.std-of-means".into(),
            synth_tensor(926, &[4], Dtype::Bfloat16),
        ));

        // Audio VAE (Conv2d 4D transposed, 5D untouched, encoder dropped).
        entries.push((
            "audio_vae.decoder.conv_in.weight".into(),
            synth_tensor(930, &[4, 2, 3, 3], Dtype::Bfloat16),
        ));
        entries.push((
            "audio_vae.decoder.conv_3d_untouched.weight".into(),
            synth_tensor(931, &[2, 2, 2, 2, 2], Dtype::Bfloat16),
        ));
        entries.push((
            "audio_vae.encoder.conv_in.weight".into(),
            synth_tensor(932, &[4, 2, 3, 3], Dtype::Bfloat16),
        ));
        entries.push((
            "audio_vae.per_channel_statistics.mean-of-means".into(),
            synth_tensor(933, &[4], Dtype::Float32),
        ));
        entries.push((
            "audio_vae.per_channel_statistics.std-of-means".into(),
            synth_tensor(934, &[4], Dtype::Bfloat16),
        ));

        // Vocoder (double-nested `vocoder.vocoder.`, Conv1d [0,2,1], `ups` ConvTranspose1d [1,2,0]).
        entries.push((
            "vocoder.vocoder.conv_pre.weight".into(),
            synth_tensor(940, &[4, 2, 3], Dtype::Bfloat16),
        ));
        entries.push((
            "vocoder.vocoder.ups.0.weight".into(),
            synth_tensor(941, &[4, 2, 5], Dtype::Float32),
        ));
        entries.push((
            "vocoder.bwe_generator.conv.bias".into(),
            synth_tensor(942, &[4], Dtype::Bfloat16),
        ));

        Array::save_safetensors(
            entries.iter().map(|(k, v)| (k.as_str(), v)),
            None::<&HashMap<String, String>>,
            path,
        )
        .unwrap();
    }

    /// Reference in-memory converter matching the pre-SW-7449 whole-`HashMap` implementation,
    /// used solely as the byte-for-byte parity oracle in unit tests.
    fn convert_and_assemble_in_memory_ref(
        source: &Path,
        upscaler_dir: Option<&Path>,
        out: &Path,
        opts: &LtxConvertOpts,
    ) {
        std::fs::create_dir_all(out).unwrap();
        let raw = Weights::from_file(source).unwrap();
        let mut components: Vec<String> = Vec::new();

        let mut transformer = sanitize_transformer(&raw);
        cast_floats_bf16(&mut transformer).unwrap();
        if opts.quantize {
            transformer = quantize_transformer(transformer, opts.bits, opts.group_size).unwrap();
        }
        save_component(out, "transformer", &transformer).unwrap();
        components.push("transformer".into());

        let mut connector = build_connector(&raw);
        if !connector.is_empty() {
            cast_floats_bf16(&mut connector).unwrap();
            save_component(out, "connector", &connector).unwrap();
            components.push("connector".into());
        }

        let ns = VaeNamespace::detect(&raw);
        let mut vae_decoder = sanitize_vae_decoder(&raw, ns).unwrap();
        if !vae_decoder.is_empty() {
            cast_floats_bf16(&mut vae_decoder).unwrap();
            save_component(out, "vae_decoder", &vae_decoder).unwrap();
            components.push("vae_decoder".into());
        }
        let mut vae_encoder = sanitize_vae_encoder(&raw, ns).unwrap();
        if !vae_encoder.is_empty() {
            cast_floats_bf16(&mut vae_encoder).unwrap();
            save_component(out, "vae_encoder", &vae_encoder).unwrap();
            components.push("vae_encoder".into());
        }

        if opts.include_audio {
            let mut audio_vae = sanitize_audio_vae(&raw).unwrap();
            if !audio_vae.is_empty() {
                cast_floats_bf16(&mut audio_vae).unwrap();
                save_component(out, "audio_vae", &audio_vae).unwrap();
                components.push("audio_vae".into());
            }
            let mut vocoder = sanitize_vocoder(&raw).unwrap();
            if !vocoder.is_empty() {
                cast_floats_bf16(&mut vocoder).unwrap();
                save_component(out, "vocoder", &vocoder).unwrap();
                components.push("vocoder".into());
            }
        }

        if let Some(updir) = upscaler_dir {
            for (prefix, filename) in UPSCALER_SPECS_23 {
                let path = updir.join(filename);
                if !path.is_file() {
                    continue;
                }
                let up = Weights::from_file(&path).unwrap();
                let mut map: HashMap<String, Array> = up
                    .keys()
                    .map(|k| (k.to_string(), up.require(k).unwrap().clone()))
                    .collect();
                cast_floats_bf16(&mut map).unwrap();
                save_component(out, prefix, &map).unwrap();
                components.push((*prefix).to_string());
            }
        }

        write_json(
            out.join("config.json"),
            &build_output_config(opts.include_audio),
        )
        .unwrap();
        write_json(out.join("embedded_config.json"), &build_embedded_config()).unwrap();
        let mut manifest = serde_json::json!({
            "format": "split",
            "model_version": "2.3.0",
            "components": components,
            "source": source.display().to_string(),
            "variant": "distilled",
        });
        if opts.quantize {
            manifest["quantized"] = serde_json::Value::Bool(true);
            manifest["quantization_bits"] = serde_json::Value::from(opts.bits);
            manifest["quantization_group_size"] = serde_json::Value::from(opts.group_size);
            write_json(
                out.join("quantize_config.json"),
                &serde_json::json!({"quantization": {"bits": opts.bits, "group_size": opts.group_size}}),
            )
            .unwrap();
        }
        write_json(out.join("split_model.json"), &manifest).unwrap();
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

    /// SW-7449 (OPT-22) AC1: streaming LTX-2.3 conversion reproduces the in-memory converter
    /// byte-for-byte across dense BF16, Q4, and Q8 (including upscaler merge, mixed dtypes, conv
    /// transposes, and all JSON manifests) and is byte-deterministic across repeated runs.
    #[test]
    fn streaming_convert_matches_in_memory_byte_for_byte_dense_q4_and_q8() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("ltx23_synth.safetensors");
        write_synthetic_ltx23_checkpoint(&src, 2);

        let updir = tmp.path().join("upscalers");
        std::fs::create_dir_all(&updir).unwrap();
        let up_bf16 = synth_tensor(990, &[4, 4], Dtype::Bfloat16);
        let up_f32 = synth_tensor(991, &[4], Dtype::Float32);
        Array::save_safetensors(
            [("ups.conv.weight", &up_bf16), ("ups.conv.bias", &up_f32)],
            None::<&HashMap<String, String>>,
            updir.join("ltx-2.3-spatial-upscaler-x2-1.1.safetensors"),
        )
        .unwrap();

        for (tag, opts) in [
            ("dense", LtxConvertOpts::default()),
            ("q4", LtxConvertOpts::audio_quant(4)),
            ("q8", LtxConvertOpts::audio_quant(8)),
        ] {
            let ref_out = tmp.path().join(format!("ref_{tag}"));
            let stream_out = tmp.path().join(format!("stream_{tag}"));
            let stream_out_2 = tmp.path().join(format!("stream2_{tag}"));

            convert_and_assemble_in_memory_ref(&src, Some(&updir), &ref_out, &opts);
            let (returned, _stats) =
                convert_and_assemble_with_stats(&src, Some(&updir), &stream_out, &opts).unwrap();
            assert_eq!(returned, stream_out);
            convert_and_assemble(&src, Some(&updir), &stream_out_2, &opts).unwrap();

            for comp in [
                "transformer",
                "connector",
                "vae_decoder",
                "vae_encoder",
                "audio_vae",
                "vocoder",
                "upsampler",
                "spatial_upscaler_x2_v1_1",
            ] {
                let ref_file = ref_out.join(format!("{comp}.safetensors"));
                let stream_file = stream_out.join(format!("{comp}.safetensors"));
                let stream_file_2 = stream_out_2.join(format!("{comp}.safetensors"));
                assert_safetensors_tensors_byte_equal(
                    &ref_file,
                    &stream_file,
                    &format!("{tag}/{comp}"),
                );
                assert_eq!(
                    std::fs::read(&stream_file).unwrap(),
                    std::fs::read(&stream_file_2).unwrap(),
                    "{tag}/{comp}: repeated streaming runs must be file-byte-identical"
                );
            }

            let mut json_files = vec!["config.json", "embedded_config.json", "split_model.json"];
            if opts.quantize {
                json_files.push("quantize_config.json");
            }
            for jf in json_files {
                let a: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(ref_out.join(jf)).unwrap())
                        .unwrap();
                let b: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(stream_out.join(jf)).unwrap())
                        .unwrap();
                assert_eq!(a, b, "{tag}/{jf}: JSON mismatch");
            }
        }
    }

    /// SW-7449 (OPT-22) AC1: peak live tensor count and live payload bytes stay O(1 tensor)
    /// regardless of transformer depth (2 blocks vs 16 blocks).
    #[test]
    fn streaming_convert_peak_live_allocation_is_o1_across_block_counts() {
        let tmp = tempfile::tempdir().unwrap();
        let src_small = tmp.path().join("ltx23_2b.safetensors");
        let src_large = tmp.path().join("ltx23_16b.safetensors");
        write_synthetic_ltx23_checkpoint(&src_small, 2);
        write_synthetic_ltx23_checkpoint(&src_large, 16);

        // Q4 quantized conversion: peak is 1 source weight + 3 packed outputs (= 4 tensors),
        // identical for 2 blocks and 16 blocks, and strictly far smaller than total bytes written.
        let (_, stats_2_q4) = convert_and_assemble_with_stats(
            &src_small,
            None::<&Path>,
            tmp.path().join("out_2_q4"),
            &LtxConvertOpts::audio_quant(4),
        )
        .unwrap();
        let (_, stats_16_q4) = convert_and_assemble_with_stats(
            &src_large,
            None::<&Path>,
            tmp.path().join("out_16_q4"),
            &LtxConvertOpts::audio_quant(4),
        )
        .unwrap();
        assert!(
            stats_16_q4.tensors_written > stats_2_q4.tensors_written * 4,
            "16-block checkpoint must emit many more tensors than 2-block"
        );
        assert_eq!(
            stats_16_q4.peak_live_tensors, stats_2_q4.peak_live_tensors,
            "peak live tensor count must not grow with block count"
        );
        assert!(
            stats_16_q4.peak_live_tensors <= 4,
            "expected <= 4 live tensors (1 source + 3 quantized parts), got {}",
            stats_16_q4.peak_live_tensors
        );
        assert_eq!(
            stats_16_q4.peak_live_bytes, stats_2_q4.peak_live_bytes,
            "peak live bytes must not grow with block count"
        );
        assert!(
            stats_16_q4.peak_live_bytes * 8 < stats_16_q4.bytes_written,
            "peak live bytes ({}) must be O(1) vs total written ({})",
            stats_16_q4.peak_live_bytes,
            stats_16_q4.bytes_written
        );

        // Dense conversion: already-BF16 tensors stream via zero-MLX passthrough, and cast/conv
        // tensors peak at 1 live tensor regardless of depth.
        let (_, stats_2_dense) = convert_and_assemble_with_stats(
            &src_small,
            None::<&Path>,
            tmp.path().join("out_2_dense"),
            &LtxConvertOpts::default(),
        )
        .unwrap();
        let (_, stats_16_dense) = convert_and_assemble_with_stats(
            &src_large,
            None::<&Path>,
            tmp.path().join("out_16_dense"),
            &LtxConvertOpts::default(),
        )
        .unwrap();
        assert!(stats_16_dense.peak_live_tensors <= 1);
        assert!(stats_16_dense.passthrough_tensors > 100);
        assert_eq!(
            stats_16_dense.peak_live_bytes,
            stats_2_dense.peak_live_bytes
        );
        assert!(stats_16_dense.peak_live_bytes * 16 < stats_16_dense.bytes_written);
    }
}
