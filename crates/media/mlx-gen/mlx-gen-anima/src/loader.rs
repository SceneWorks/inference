//! Assemble the Anima components from the on-disk `split_files/` layout:
//! `diffusion_models/anima-{variant}-v1.0.safetensors` (DiT + bundled `net.llm_adapter.*`
//! conditioner), `text_encoders/qwen_3_06b_base.safetensors`, `vae/qwen_image_vae.safetensors`.
//!
//! The DiT safetensors bundles BOTH the Cosmos DiT (Cosmos naming, `net.*`) and the
//! `AnimaTextConditioner` (`net.llm_adapter.*`). We load it once and build both from the same
//! `Weights` with their respective key prefixes — the `net.llm_adapter.` split is exactly the Anima
//! convert script's `split_anima_transformer_checkpoint`.

use std::path::{Path, PathBuf};

use mlx_rs::Dtype;

use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result, WeightsSource};

use crate::conditioner::AnimaTextConditioner;
use crate::config::{ConditionerConfig, DitConfig, Qwen3Config, Variant};
use crate::text_encoder::AnimaQwen3;
use crate::tokenizer::AnimaTokenizers;
use crate::transformer::CosmosDiT;
use crate::vae::{load_vae, QwenVae};

/// The conditioner-splitting marker (port of the Anima convert script's
/// `split_anima_transformer_checkpoint`, which splits on `llm_adapter.`). The DiT root prefix varies
/// by file — `net` (base) or `model.diffusion_model` (turbo/aesthetic) — so we detect it rather than
/// hardcode it.
const ADAPTER_MARKER: &str = "llm_adapter.";
/// A key that unambiguously fixes the DiT root prefix (present in every Anima DiT file).
pub(crate) const PREFIX_ANCHOR: &str = ".x_embedder.proj.1.weight";

pub(crate) const TEXT_ENCODER_FILE: &str = "text_encoders/qwen_3_06b_base.safetensors";
pub(crate) const VAE_FILE: &str = "vae/qwen_image_vae.safetensors";

/// iOS pre-load quantum labels (see [`mlx_gen::ios_quantum::before_load`]).
pub(crate) const TEXT_LOAD_QUANTUM: &str = "Anima text load";
pub(crate) const HEAVY_LOAD_QUANTUM: &str = "Anima heavy load";
pub(crate) const VAE_LOAD_QUANTUM: &str = "Anima VAE load";
pub(crate) const CONDITIONING_LOAD_QUANTUM: &str = "Anima conditioning load";

/// The model configs the loaders build: the shipped Anima configs. A CPU proof fixture
/// (`quantum_tests`) substitutes tiny ones so it can drive the production load + generate path on
/// tiny weights; nothing outside the crate's tests can.
pub(crate) fn model_configs() -> (DitConfig, ConditionerConfig, Qwen3Config) {
    #[cfg(test)]
    if let Some(configs) = FIXTURE_CONFIGS.with(std::cell::Cell::get) {
        return configs;
    }
    (
        DitConfig::anima(),
        ConditionerConfig::anima(),
        Qwen3Config::anima(),
    )
}

#[cfg(test)]
thread_local! {
    /// Test-only override of [`model_configs`] (see there).
    pub(crate) static FIXTURE_CONFIGS: std::cell::Cell<Option<(DitConfig, ConditionerConfig, Qwen3Config)>> =
        const { std::cell::Cell::new(None) };
}

/// Detect the DiT root prefix (`net` or `model.diffusion_model`) from the checkpoint keys.
fn detect_dit_prefix(w: &Weights) -> Result<String> {
    w.keys()
        .find(|k| k.ends_with(PREFIX_ANCHOR))
        .map(|k| k[..k.len() - PREFIX_ANCHOR.len()].to_string())
        .ok_or_else(|| {
            Error::Msg(format!(
                "anima: no DiT root prefix found (no key ending in {PREFIX_ANCHOR})"
            ))
        })
}

/// Split a loaded Anima DiT checkpoint's keys into `(dit_keys, adapter_keys)` — any key containing
/// `llm_adapter.` is the conditioner, everything else is the Cosmos DiT (prefix-agnostic).
pub fn split_anima_keys(w: &Weights) -> (Vec<String>, Vec<String>) {
    let mut dit = Vec::new();
    let mut adapter = Vec::new();
    for k in w.keys() {
        if k.contains(ADAPTER_MARKER) {
            adapter.push(k.to_string());
        } else {
            dit.push(k.to_string());
        }
    }
    (dit, adapter)
}

/// Resolve the `split_files/` directory holding `diffusion_models/`, `text_encoders/`, `vae/`.
///
/// - `Dir(p)`: `p` itself if it already contains `diffusion_models/`, else `p/split_files`.
/// - `File(dit)`: the DiT's grandparent (`.../split_files/diffusion_models/x.safetensors` → `split_files`).
pub(crate) fn resolve_split_files(source: &WeightsSource) -> Result<PathBuf> {
    match source {
        WeightsSource::Dir(p) => {
            if p.join("diffusion_models").is_dir() {
                Ok(p.clone())
            } else if p.join("split_files").join("diffusion_models").is_dir() {
                Ok(p.join("split_files"))
            } else {
                Err(Error::Msg(format!(
                    "anima: {} is not an Anima split_files dir (no diffusion_models/ or split_files/diffusion_models/)",
                    p.display()
                )))
            }
        }
        WeightsSource::File(dit) => dit
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .ok_or_else(|| {
                Error::Msg(format!(
                    "anima: cannot resolve split_files/ from DiT file {}",
                    dit.display()
                ))
            }),
    }
}

/// Resolve the exact DiT checkpoint named by a File source; directory sources select the variant's
/// canonical checkpoint. Sibling text and VAE files still come from `split_files`.
pub(crate) fn dit_path_for(source: &WeightsSource, root: &Path, variant: Variant) -> PathBuf {
    match source {
        WeightsSource::File(file) => file.clone(),
        WeightsSource::Dir(_) => root.join("diffusion_models").join(variant.dit_filename()),
    }
}

/// Per-component on-disk footprint (sc-10894) for the MLX fit-gate's staged-residency split. Anima nests
/// its components under a resolved `split_files/` root ([`resolve_split_files`]), NOT directly under
/// `spec.weights`: the Qwen3-0.6B text encoder in `text_encoders/`, the Cosmos DiT in
/// `diffusion_models/`, and the Qwen-Image VAE in `vae/`. A name-guessing consumer would read the
/// encoder as ZERO (`text_encoders` is not a `text_encoder*` match, and it is a level down inside
/// `split_files/`); this seam reports the real bytes. Shared by anima base/aesthetic/turbo (they differ
/// only in the DiT filename inside `diffusion_models/`).
///
/// WIRED (sc-10840): all three anima variants set `supports_sequential_offload: true` in their
/// descriptor capabilities, and the worker's fit-gate keys on that capability bit (there is no
/// allowlist) and consumes this split generically through the registered footprint seam.
pub(crate) fn component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    let root = resolve_split_files(&spec.weights)?;
    let mut footprint = mlx_gen::PerComponentBytes::from_root_subdirs(
        &root,
        &["text_encoders"],
        &["diffusion_models"],
        &["vae"],
    );
    if let WeightsSource::File(file) = &spec.weights {
        footprint.dit = mlx_gen::gen_core::safetensors_path_bytes(file);
    }
    Ok(footprint)
}

/// The assembled Anima components for one variant.
pub struct AnimaComponents {
    pub dit: CosmosDiT,
    pub conditioner: AnimaTextConditioner,
    pub text_encoder: AnimaQwen3,
    pub vae: QwenVae,
    pub tokenizers: AnimaTokenizers,
}

impl AnimaComponents {
    /// Load all components for `variant` from a weights source (a `split_files/` dir or a DiT file).
    /// Composes the same two per-phase loaders the sequential-residency seam uses
    /// ([`load_heavy_phase`] + [`load_text_phase`], sc-10840) so the resident struct-API assembly and
    /// the staged-residency generator build byte-identical components (loading is RNG-free, so the
    /// heavy-then-text order here is equivalent to the historical per-file order).
    pub fn load(source: &WeightsSource, variant: Variant) -> Result<Self> {
        let (dit, conditioner, vae) = load_heavy_phase(source, variant)?;
        let (text_encoder, tokenizers) = load_text_phase(source, variant)?;
        Ok(Self {
            dit,
            conditioner,
            text_encoder,
            vae,
            tokenizers,
        })
    }
}

/// Load the phase-A **text-encode** components (sc-10840): the Qwen3-0.6B text encoder
/// (`text_encoders/`) + the tokenizers. This is the component dropped first under
/// [`OffloadPolicy::Sequential`](mlx_gen::OffloadPolicy) — encode → **drop the Qwen3 TE** → run the
/// conditioner + DiT + VAE, bounding peak unified memory to `max(Qwen3-TE, DiT+conditioner+VAE)`. The
/// bundled `AnimaTextConditioner` is NOT here: it is `net.llm_adapter.*` inside the DiT file (part of
/// the checkpoint the adapters strict-apply over), so it rides the heavy phase with the DiT
/// ([`load_heavy_phase`]). The TE file is variant-independent; `variant` only resolves the
/// `split_files/` root uniformly with the heavy loader.
pub fn load_text_phase(
    source: &WeightsSource,
    _variant: Variant,
) -> Result<(AnimaQwen3, AnimaTokenizers)> {
    let root = resolve_split_files(source)?;
    let te_path = root.join(TEXT_ENCODER_FILE);
    // iOS: header-only pre-load floor, checked BEFORE the tower is constructed (no-op elsewhere).
    mlx_gen::ios_quantum::before_load(TEXT_LOAD_QUANTUM, std::slice::from_ref(&te_path))?;
    let te_source = WeightsSource::File(te_path.clone());
    let plan = crate::weight_plan::text_encoder_plan();
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let text_encoder = mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "text_encoder",
        &te_source,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_file(&te_path),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let text_encoder = AnimaQwen3::from_weights(&w, "model", &model_configs().2)?;
            w.materialize_accessed()?;
            Ok(text_encoder)
        },
        |_compiled, encoder| Ok(encoder),
        |encoder, _receipt| Ok(encoder),
    )?;
    let tokenizers = AnimaTokenizers::load()?;
    Ok((text_encoder, tokenizers))
}

/// Load the phase-B **heavy render** components (sc-10840): the Cosmos DiT + the bundled
/// `AnimaTextConditioner` (both from the one `diffusion_models/` file — `net.*` DiT + `net.llm_adapter.*`
/// conditioner) + the Qwen-Image VAE (`vae/`). Held after the Qwen3 TE is dropped under `Sequential`;
/// independent of the TE (separate files, RNG-free), so the `Sequential` path rebuilds a byte-identical
/// bundle. Keeping the conditioner here (not in the text phase) is what lets [`apply_anima_adapters`]
/// strict-apply the whole spec — DiT (`blocks.*`) AND conditioner (`llm_adapter.*`) — in one pass, so a
/// LoRA that spans both never loads at partial strength (sc-10274 / sc-10521).
///
/// [`apply_anima_adapters`]: crate::adapters::apply_anima_adapters
pub fn load_heavy_phase(
    source: &WeightsSource,
    variant: Variant,
) -> Result<(CosmosDiT, AnimaTextConditioner, QwenVae)> {
    load_heavy_phase_with_stream(source, variant, false)
}

/// [`load_heavy_phase`] in the component form this request selected (SC-15524).
///
/// `streamable` arms ladder rung 4 by recording the exact variant checkpoint the 28 DiT blocks can be
/// re-read from (`crate::residency`). It changes nothing about WHICH weights are loaded or how
/// they are built — the resident stack is constructed identically either way — only whether a request
/// may later rebuild blocks per window instead of reading the resident ones. That is safe because
/// `Array::load_safetensors` is lazy per tensor: an unused resident block costs handles, not bytes.
///
/// The recorded source is the resolved `diffusion_models/anima-{variant}-v1.0.safetensors`, never the
/// caller's raw `spec.weights` — which may be the `split_files/` root, or a `File` pointing at a
/// DIFFERENT variant's checkpoint used only to locate that root.
pub fn load_heavy_phase_with_stream(
    source: &WeightsSource,
    variant: Variant,
    streamable: bool,
) -> Result<(CosmosDiT, AnimaTextConditioner, QwenVae)> {
    let root = resolve_split_files(source)?;
    let dit_path = dit_path_for(source, &root, variant);
    if !dit_path.is_file() {
        return Err(Error::Msg(format!(
            "anima: DiT file not found: {}",
            dit_path.display()
        )));
    }

    // iOS: header-only pre-load floor over the DiT + bundled conditioner file, checked BEFORE either
    // is constructed (no-op elsewhere). A streamable (rung-4) load reads only the non-block DiT
    // tensors and the conditioner here; the `{prefix}.blocks.*` bodies stay lazy handles and are read
    // per window inside each block's own priced quantum, so they are not resident at load and are
    // not priced here. The VAE file is checked separately, right before it is read: its loader casts
    // every tensor to f32 (`load_vae`), so it is priced at stored + cast bytes.
    if streamable && mlx_gen::ios_quantum::enabled() {
        let headers = mlx_gen::gen_core::weightsmeta::safetensors_path_tensor_headers(&dit_path)
            .map_err(|e| Error::Msg(e.to_string()))?;
        let prefix = headers
            .iter()
            .find_map(|h| h.name.strip_suffix(PREFIX_ANCHOR))
            .ok_or_else(|| Error::Msg("anima: DiT root prefix not found in headers".into()))?;
        let blocks = format!("{prefix}.blocks.");
        mlx_gen::ios_quantum::before_load_where(
            HEAVY_LOAD_QUANTUM,
            std::slice::from_ref(&dit_path),
            |name| !name.starts_with(&blocks),
        )?;
    } else {
        mlx_gen::ios_quantum::before_load(HEAVY_LOAD_QUANTUM, std::slice::from_ref(&dit_path))?;
    }

    // The DiT file carries both the Cosmos DiT and the bundled conditioner. The root prefix is
    // `net` (base) or `model.diffusion_model` (turbo/aesthetic) — detect it.
    let dit_source = WeightsSource::File(dit_path.clone());
    let plan = crate::weight_plan::dit_plan();
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let (dit, conditioner) = mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "transformer",
        &dit_source,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_file(&dit_path),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, dit_weights| {
            let prefix = detect_dit_prefix(&dit_weights)?;
            let (dit_config, conditioner_config, _) = model_configs();
            let dit = CosmosDiT::from_weights(&dit_weights, &prefix, dit_config)?;
            let dit = if streamable {
                dit.with_block_stream(WeightsSource::File(dit_path.clone()), &prefix)
            } else {
                dit
            };
            let conditioner = AnimaTextConditioner::from_weights(
                &dit_weights,
                &format!("{prefix}.llm_adapter"),
                conditioner_config,
            )?;
            if streamable {
                let blocks = format!("{prefix}.blocks.");
                let resident: Vec<(String, mlx_rs::Array)> = dit_weights
                    .accessed_entries()
                    .into_iter()
                    .filter(|(key, _)| !key.starts_with(&blocks))
                    .collect();
                let mut named: Vec<(&str, &mlx_rs::Array)> =
                    resident.iter().map(|(k, a)| (k.as_str(), a)).collect();
                Weights::materialize_named(&mut named)?;
            } else {
                dit_weights.materialize_accessed()?;
            }
            Ok((dit, conditioner))
        },
        |_compiled, pair| Ok(pair),
        |pair, _receipt| Ok(pair),
    )?;

    check_vae_load(&root)?;
    let vae = load_vae(root.join(VAE_FILE))?;
    Ok((dit, conditioner, vae))
}

/// iOS: the VAE's pre-load floor, checked right before it is read — after the DiT + conditioner
/// are materialized, so the live headroom already carries them. [`load_vae`] casts every tensor
/// to f32, so it is priced at its stored bytes, their f32 cast copies and the largest cast tensor
/// (header-only; a no-op off device).
pub(crate) fn check_vae_load(root: &Path) -> Result<()> {
    mlx_gen::ios_quantum::before_load_cast(
        VAE_LOAD_QUANTUM,
        &[root.join(VAE_FILE)],
        mlx_gen::ios_quantum::dtype_bytes(crate::vae::VAE_DTYPE),
    )
}

/// Build a `Weights` holding an fp-cast copy of ONLY the keys containing `marker` (avoids
/// materializing the full DiT in fp32 just to reach the bundled conditioner).
fn cast_subset(w: &Weights, marker: &str, dtype: Dtype) -> Result<Weights> {
    let keys: Vec<String> = w
        .keys()
        .filter(|k| k.contains(marker))
        .map(String::from)
        .collect();
    let mut out = Weights::empty();
    for k in keys {
        out.insert(k.clone(), w.require(&k)?.as_dtype(dtype)?);
    }
    Ok(out)
}

/// Load ONLY the conditioning stack — the Qwen3 text encoder + the bundled `AnimaTextConditioner` —
/// for `variant` at a chosen **compute dtype** (sc-10577). Anima's on-disk TE + conditioner weights are
/// bf16; passing [`Dtype::Float32`] upcasts every one to fp32, mirroring the diffusers reference's
/// `.float()`, to build the **fp32-TE reference variant** used to isolate the bf16-conditioning parity
/// offset. [`Dtype::Bfloat16`] reproduces the resident production modules (the cast is a no-op).
///
/// This is a **measurement path**, not the production load: an fp32 copy ~doubles the TE + conditioner
/// memory, so [`AnimaComponents::load`] keeps them bf16 and this is only reached from the sc-10577
/// parity harness. Returns `(text_encoder, conditioner)`.
pub fn load_conditioning_at_dtype(
    source: &WeightsSource,
    variant: Variant,
    dtype: Dtype,
) -> Result<(AnimaQwen3, AnimaTextConditioner)> {
    let root = resolve_split_files(source)?;

    // Conditioner: bundled in the DiT file under `{prefix}.llm_adapter.*`. Cast only those keys.
    let dit_path = dit_path_for(source, &root, variant);
    if !dit_path.is_file() {
        return Err(Error::Msg(format!(
            "anima: DiT file not found: {}",
            dit_path.display()
        )));
    }
    // iOS: header-only pre-load floor before either module is constructed (no-op elsewhere).
    mlx_gen::ios_quantum::before_load(
        CONDITIONING_LOAD_QUANTUM,
        &[dit_path.clone(), root.join(TEXT_ENCODER_FILE)],
    )?;
    let dit_weights = Weights::from_file(&dit_path)?;
    let prefix = detect_dit_prefix(&dit_weights)?;
    let cond_weights = cast_subset(&dit_weights, ADAPTER_MARKER, dtype)?;
    let conditioner = AnimaTextConditioner::from_weights(
        &cond_weights,
        &format!("{prefix}.llm_adapter"),
        ConditionerConfig::anima(),
    )?;
    // Materialize at load (sc-24245; see `load_heavy_phase_with_stream`).
    cond_weights.materialize_accessed()?;

    // Text encoder: its own file. The whole tower runs at `dtype`, so cast every weight.
    let mut te_weights = Weights::from_file(root.join(TEXT_ENCODER_FILE))?;
    te_weights.cast_all(dtype)?;
    let text_encoder =
        AnimaQwen3::from_weights_dtype(&te_weights, "model", &Qwen3Config::anima(), dtype)?;
    te_weights.materialize_accessed()?;

    Ok((text_encoder, conditioner))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_dit_file_is_preserved() {
        let root = std::path::PathBuf::from("split_files");
        let custom = root.join("diffusion_models/custom-finetune.safetensors");
        assert_eq!(
            dit_path_for(&WeightsSource::File(custom.clone()), &root, Variant::Base),
            custom
        );
        assert_eq!(
            dit_path_for(&WeightsSource::Dir(root.clone()), &root, Variant::Base),
            root.join("diffusion_models")
                .join(Variant::Base.dit_filename())
        );
    }
}
