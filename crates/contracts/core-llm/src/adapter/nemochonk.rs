//! Exact-revision PEFT for the publisher's Nano language backbone.
//!
//! Use explicit, unwrapped publisher module paths from [`targets`], for example
//! `layers.5.attention.wq` or `layers.5.experts.17.w2`. Each module has its
//! own [rank, in] A and [out, rank] B in floating point. Individual experts
//! have independent pairs even when a provider packs the base. Never write a
//! LoRA into the publisher's BF16, block FP8 or MXFP4 buffers.
//!
//! The selected subset, overrides, base inventory, tokenizer and exact bytes
//! are sealed in the PEFT export. A consumer must recheck [`Base::ensure_unchanged`]
//! after reading the pinned factors and before publishing the adapted model.

use super::*;
use crate::nemochonk as model;
use crate::training::{
    peft_export, LoraTrainingSpec, PeftExportReceipt, PeftTensorPayload, TrainingContractError,
};
use std::sync::Arc;

mod map;
pub use map::{target, targets, GeometryMap, Projection, Storage, Target};
mod provenance;
pub(crate) use provenance::binding;

pub mod reference;
#[cfg(test)]
mod tests;

pub(super) fn origin(root: &Value) -> bool {
    root["base_model_name_or_path"]
        .as_str()
        .is_some_and(|s| normalize_model_id(s) == normalize_model_id(model::REPOSITORY))
}

pub(super) fn validate_config(root: &Value) -> Result<()> {
    const FIELDS: &[&str] = &[
        "peft_type",
        "task_type",
        "peft_version",
        "base_model_name_or_path",
        "revision",
        "r",
        "lora_alpha",
        "use_rslora",
        "bias",
        "inference_mode",
        "target_modules",
        "rank_pattern",
        "alpha_pattern",
    ];
    if root["base_model_name_or_path"] != model::REPOSITORY
        || root["revision"] != model::REVISION
        || root["peft_version"] != "0.22.0"
        || root["peft_type"] != "LORA"
        || root["task_type"] != "CAUSAL_LM"
        || root["bias"] != "none"
        || root["inference_mode"] != true
        || !root["use_rslora"].is_boolean()
        || !root["target_modules"].is_array()
        || root
            .as_object()
            .unwrap()
            .keys()
            .any(|k| !FIELDS.contains(&k.as_str()))
    {
        return Err(Error::Unsupported(
            "NemoChonk requires pinned PEFT 0.22 language LoRA".into(),
        ));
    }
    let declared: BTreeSet<_> = root["target_modules"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for key in ["rank_pattern", "alpha_pattern"] {
        if let Some(pattern) = root.get(key) {
            let map = pattern
                .as_object()
                .ok_or_else(|| Error::Load(format!("invalid {key}")))?;
            if map
                .keys()
                .any(|name| !declared.contains(name.as_str()) || !targets().contains_key(name))
            {
                return Err(Error::Unsupported(format!(
                    "expected exact Nano target paths in {key}"
                )));
            }
        }
    }
    Ok(())
}

fn valid_scale(value: f64) -> bool {
    let scale = value as f32;
    scale > 0. && scale.is_finite()
}

/// Resolve training and serving through the same per-target rank, alpha and scale rules.
pub fn resolve_targets(lora: &LoraTrainingSpec) -> Result<Vec<ResolvedLoraProjection<Projection>>> {
    if !lora.target_parameters.is_empty() {
        return Err(Error::Unsupported(
            "Nano expects individual language modules".into(),
        ));
    }
    let config = peft_export::adapter_config(
        Family::NemoChonk,
        model::REPOSITORY,
        Some(model::REVISION),
        lora,
    );
    let cfg = PeftLoraConfig::parse(&config, Some(Family::NemoChonk))?;
    let declared = GeometryMap.declared_targets(&cfg)?;
    cfg.resolve_rank_and_alpha_for_targets(Family::NemoChonk.regex(), &declared)?
        .into_iter()
        .map(|((layer, projection), (rank, alpha))| {
            let target = target(layer, projection)?;
            if !valid_scale(lora_scale(alpha, rank, cfg.use_rslora)) {
                return Err(Error::Load(
                    "Nano LoRA scale outside provider precision".into(),
                ));
            }
            let (lora_a_key, lora_b_key) = peft_export::tensor_keys(layer, projection, &declared);
            Ok(ResolvedLoraProjection {
                layer,
                projection,
                lora_a_key,
                lora_b_key,
                dtype: SafetensorsDType::F32,
                rank,
                lora_alpha: alpha,
                scale: lora_scale(alpha, rank, cfg.use_rslora),
                in_features: target.in_features,
                out_features: target.out_features,
            })
        })
        .collect()
}

/// Publish a standard, atomic two-file PEFT directory with a bound Nano tensor map.
pub fn write_peft_adapter(
    dir: &Path,
    lora: &LoraTrainingSpec,
    payloads: &[PeftTensorPayload<Projection>],
) -> std::result::Result<PeftExportReceipt, TrainingContractError> {
    resolve_targets(lora).map_err(|e| TrainingContractError::PeftExportFailed {
        reason: e.to_string(),
    })?;
    peft_export::write_adapter(
        dir,
        &GeometryMap,
        model::REPOSITORY,
        Some(model::REVISION),
        lora,
        payloads,
    )
}

/// The reusable base and the two pinned PEFT files for this load.
#[derive(Debug, Clone)]
pub struct Base {
    snapshot: Arc<model::snapshot::Snapshot>,
    adapter: [crate::SourceSeal; 2],
}

impl Base {
    pub fn snapshot(&self) -> &model::snapshot::Snapshot {
        &self.snapshot
    }

    pub fn seals(&self) -> &[crate::SourceSeal; 2] {
        &self.adapter
    }

    pub fn ensure_unchanged(&self) -> Result<()> {
        self.snapshot.ensure_unchanged()?;
        self.adapter
            .iter()
            .try_for_each(crate::SourceSeal::ensure_unchanged)
    }
}

pub type Adapter = ValidatedLlmAdapter<Base, Projection>;

fn resolve(
    spec: &LlmAdapterSpec,
    load: Option<&LoadSpec>,
) -> Result<(
    ValidatedLlmAdapter<GeometryMap, Projection>,
    [crate::SourceSeal; 2],
)> {
    let (config, weights) = resolve_adapter_paths(spec)?;
    if weights
        .file_name()
        .is_none_or(|n| n != "adapter_model.safetensors")
    {
        return Err(Error::Load("Nano requires the canonical PEFT pair".into()));
    }
    if spec
        .expected_base_model
        .as_deref()
        .is_some_and(|v| v != model::REPOSITORY)
    {
        return Err(Error::Load(
            "Nano requires the exact pinned base repository".into(),
        ));
    }
    for entry in std::fs::read_dir(
        config
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new(".")),
    )? {
        let name = entry?.file_name();
        let name = name.to_string_lossy();
        if name != "adapter_model.safetensors"
            && (name.ends_with(".safetensors")
                || name == "adapter_model.bin"
                || name.ends_with(".safetensors.index.json"))
        {
            return Err(Error::Load(format!("ambiguous Nano PEFT file {name}")));
        }
    }
    let seals = [
        verified_seal(&config, load)?,
        verified_seal(&weights, load)?,
    ];
    let adapter = validate_against_geometry(
        GeometryMap,
        model::PARAMS_SHA256.into(),
        spec,
        load,
        |_, _, _| Ok(()),
    )?;
    if adapter.projections.iter().any(|p| !valid_scale(p.scale)) {
        return Err(Error::Load(
            "Nano LoRA scale outside provider precision".into(),
        ));
    }
    if seals[0].loader_path() != std::path::absolute(&adapter.config_path)?
        || seals[1].loader_path() != std::path::absolute(&adapter.weights_path)?
        || seals[0].require_content_sha256_hex()? != adapter.identity.config_sha256
        || seals[1].require_content_sha256_hex()? != adapter.identity.weights_sha256
    {
        return Err(Error::Load(
            "NemoChonk PEFT changed during validation".into(),
        ));
    }
    seals[1].read_unchanged(load.and_then(|s| s.cancel.as_ref()), |path| {
        provenance::verify(path, &adapter.identity.config_sha256)
    })?;
    seals[0].ensure_unchanged()?;
    Ok((adapter, seals))
}

/// Structural import against the pinned inventory. Device routes must also
/// verify the actual local checkpoint through [`validate_adapter_load`].
pub fn validate_peft_adapter(
    spec: &LlmAdapterSpec,
) -> Result<ValidatedLlmAdapter<GeometryMap, Projection>> {
    Ok(resolve(spec, None)?.0)
}

fn bind(
    checked: ValidatedLlmAdapter<GeometryMap, Projection>,
    snapshot: Arc<model::snapshot::Snapshot>,
    adapter: [crate::SourceSeal; 2],
) -> Result<Adapter> {
    let base = Base { snapshot, adapter };
    base.ensure_unchanged()?;
    Ok(ValidatedLlmAdapter {
        config_path: base.adapter[0].loader_path().into(),
        weights_path: base.adapter[1].loader_path().into(),
        identity: checked.identity,
        projections: checked.projections,
        geometry: base,
    })
}

/// Self-consistency validates interchange. Device use also needs an approved
/// artifact identity external to the submitted directory.
fn require_pin(spec: &LlmAdapterSpec, identity: &AdapterIdentity) -> Result<()> {
    if spec.expected_digest.is_none() && identity.adapter_digest != reference::DIGEST {
        return Err(Error::Load(
            "Nano serving requires the expected adapter digest".into(),
        ));
    }
    Ok(())
}

/// Validate the PEFT identity first, so foreign adapters never stream the 63 GB base.
pub fn validate_adapter_load(load: &LoadSpec) -> Result<Option<Adapter>> {
    let Some(spec) = &load.adapter else {
        return Ok(None);
    };
    load.verify_source_pins()?;
    reject_quantized_adapter_load(load.quantize)?;
    let (adapter, seals) = resolve(spec, Some(load))?;
    require_pin(spec, &adapter.identity)?;
    let snapshot = model::snapshot::verify(load)?;
    bind(adapter, Arc::new(snapshot), seals).map(Some)
}

/// Resume the frozen reference against a previously verified base. For a
/// pinned training receipt use [`validate_peft_spec_for_base`].
pub fn validate_peft_dir_for_base(dir: &Path, base: &Base) -> Result<Adapter> {
    let spec = LlmAdapterSpec::from_source(
        dir.to_str()
            .ok_or_else(|| Error::Load("non-UTF8 Nano PEFT path".into()))?,
    );
    validate_peft_spec_for_base(&spec, base)
}

/// Attach an externally pinned export to the same immutable loaded checkpoint.
pub fn validate_peft_spec_for_base(spec: &LlmAdapterSpec, base: &Base) -> Result<Adapter> {
    base.ensure_unchanged()?;
    let (adapter, seals) = resolve(spec, None)?;
    require_pin(spec, &adapter.identity)?;
    bind(adapter, base.snapshot.clone(), seals)
}
