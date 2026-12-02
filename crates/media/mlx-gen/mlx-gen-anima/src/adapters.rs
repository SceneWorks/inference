//! Anima LoRA/LoKr adapter consumption (sc-10521). The model-specific piece is the key→module map:
//! the trained files carry BOTH the Cosmos DiT (`diffusion_model.blocks.*` + globals) AND the bundled
//! `AnimaTextConditioner` (`diffusion_model.llm_adapter.blocks.*`) under ComfyUI's `diffusion_model.`
//! prefix. Everything else — per-file LoKr/LoRA dispatch, `diffusion_model.`/`transformer.` prefix
//! detection, stacking + mixed LoRA/LoKr, and the strict no-silent-drop policy — is the shared core
//! seam ([`apply_adapters_strict`], sc-2534).
//!
//! **The verified trap (sc-10274 class):** the `anima-turbo-lora-v0.2` file is 508 target pairs =
//! 448 DiT (`blocks.*`) + **60 `llm_adapter.*`**, while `anima-greg-rutkowski-style` is 448 DiT-only,
//! zero adapter. The conditioner is therefore a first-class injectable target: this host strips the
//! leading `llm_adapter.` segment and routes into the [`AnimaTextConditioner`] host; everything else
//! routes into the [`CosmosDiT`] host. Because the install is `apply_adapters_strict`, an unrouted
//! `llm_adapter.*` target is a hard error, not a silent partial — the count is proven, not assumed.
//!
//! One nuance the count hides: for `anima-turbo-lora-v0.2` specifically, all 60 conditioner `lora_B`
//! are **zero-initialized** (untrained), so `B·A ≡ 0` and dropping them would be numerically inert for
//! *this* file. The guard is about the MECHANISM, not this one file's magnitudes: a future non-zero
//! conditioner LoRA — and the already-shipped `anima-rl-v0.1`, which also carries 60 `llm_adapter.*`
//! targets — must not silently load at partial strength. Enforcing routing by count, independent of the
//! trained delta, is what keeps the sc-10274 "loads partial, looks fine" class un-repeatable here.

use mlx_gen::adapters::loader::{apply_adapters_strict, ApplyReport};
use mlx_gen::adapters::{prefixed_paths, AdaptableHost, AdaptableLinear};
use mlx_gen::runtime::AdapterSpec;
use mlx_gen::Result;

use crate::conditioner::AnimaTextConditioner;
use crate::transformer::CosmosDiT;

/// A mutable borrow of the two injectable Anima sub-models, presented to the core adapter loader as a
/// single [`AdaptableHost`]. `llm_adapter.*` keys route into the conditioner; all others into the DiT.
pub struct AnimaAdapterHost<'a> {
    pub dit: &'a mut CosmosDiT,
    pub conditioner: &'a mut AnimaTextConditioner,
}

impl AdaptableHost for AnimaAdapterHost<'_> {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            // The bundled conditioner is addressed under `llm_adapter.` (the Cosmos checkpoint's own
            // sub-module name) — strip it and route into the conditioner host.
            ["llm_adapter", rest @ ..] => self.conditioner.adaptable_mut(rest),
            // Everything else is a Cosmos DiT target (`blocks.*` + globals).
            _ => self.dit.adaptable_mut(path),
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = self.dit.adaptable_paths();
        out.extend(prefixed_paths("llm_adapter", self.conditioner));
        out
    }
}

/// Apply every adapter in `specs` onto an Anima model (DiT + conditioner), stacked and mixed
/// LoRA/LoKr, via the core [`apply_adapters_strict`]. Errors — never silently drops — on an unmatched
/// target, so a DiT-only regression that skips the 60 `llm_adapter.*` targets surfaces as a hard
/// failure rather than a partially-loaded distillation (sc-10274). Returns the [`ApplyReport`] so a
/// caller can assert the injected-target count (508 for the turbo LoRA, 448 for the DiT-only style
/// LoRA).
pub fn apply_anima_adapters(
    dit: &mut CosmosDiT,
    conditioner: &mut AnimaTextConditioner,
    specs: &[AdapterSpec],
) -> Result<ApplyReport> {
    let mut host = AnimaAdapterHost { dit, conditioner };
    apply_adapters_strict(&mut host, specs, "anima")
}

/// Actual configured Anima-Turbo adapter graph, using only validated headers and the bounded
/// alpha-control exception. Convert-at-install packing is read from the artifact, not guessed
/// from advisory spec.quantize. No media, model, Array, factor payload or continuous value is used.
pub fn configured_overlay_semantic_facts(
    spec: &mlx_gen::gen_core::LoadSpec,
) -> Result<serde_json::Value> {
    use mlx_gen::adapters::facts::{linear_header_facts, native_header_dtype};
    use mlx_gen::gen_core::weightsmeta as wm;
    crate::model::validate_load_precision(spec, crate::config::Variant::Turbo.id())?;
    let root = crate::loader::resolve_split_files(&spec.weights)?;
    let file = root
        .join("diffusion_models")
        .join(crate::config::Variant::Turbo.dit_filename());
    let headers = wm::safetensors_path_tensor_headers(&file).map_err(mlx_gen::Error::from)?;
    for header in &headers {
        native_header_dtype(header.dtype)?;
    }
    let prefix = headers
        .iter()
        .find_map(|header| header.name.strip_suffix(crate::loader::PREFIX_ANCHOR))
        .ok_or_else(|| {
            mlx_gen::Error::Msg("Anima adapter facts: DiT root prefix not found".into())
        })?
        .to_owned();
    let headers = headers
        .into_iter()
        .map(|header| (header.name.clone(), header))
        .collect::<std::collections::BTreeMap<_, _>>();
    let (dit, conditioner, _) = crate::loader::model_configs();
    let paths = |globals| {
        let mut paths = crate::transformer::adapter_target_paths(dit.num_layers, globals);
        paths.extend(
            crate::conditioner::adapter_target_paths(conditioner.num_layers, globals)
                .into_iter()
                .map(|path| format!("llm_adapter.{path}")),
        );
        paths
    };
    let kohya = paths(false);
    let mut projections = std::collections::BTreeMap::new();
    for path in paths(true) {
        let base = format!("{prefix}.{path}");
        projections.insert(
            path,
            linear_header_facts(&headers, &base, mlx_gen::quant::DEFAULT_GROUP_SIZE, None)?,
        );
    }
    let adapters = mlx_gen::adapters::loader::configured_adapter_semantic_facts(
        &spec.adapters,
        &kohya,
        mlx_gen::adapters::DEFAULT_LYCORIS_DTYPE,
        |path| {
            let mut segments = path.split('.').map(str::to_owned).collect::<Vec<_>>();
            let index = if segments.first().is_some_and(|s| s == "blocks") {
                Some(1)
            } else if segments.first().is_some_and(|s| s == "llm_adapter")
                && segments.get(1).is_some_and(|s| s == "blocks")
            {
                Some(2)
            } else {
                None
            };
            if let Some(index) = index {
                let Some(value) = segments.get(index).and_then(|s| s.parse::<usize>().ok()) else {
                    return Ok(None);
                };
                segments[index] = value.to_string();
            }
            let canonical = segments.join(".");
            Ok(projections
                .get(&canonical)
                .cloned()
                .map(|facts| (canonical, facts)))
        },
    )?;
    Ok(serde_json::json!({"schema":"anima_configured_overlay_semantics_v1","adapters":adapters}))
}
