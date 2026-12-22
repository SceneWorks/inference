//! Muse Glimmer 1.5 PEFT. The adapter origin is the exact unwrapped PEFT
//! model, while the loaded variant can be an independently sealed Q8 build.
use super::*;
use crate::glimmer::{self as model, Tier};
use std::sync::LazyLock;

mod base;
pub use base::{verify_base, Base, Variant};

/// Logical language-model projections, independent of packed weight storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Projection {
    SelfAttnQProj,
    SelfAttnKProj,
    SelfAttnVProj,
    SelfAttnOProj,
    SelfAttnGateProj,
    MlpGateProj,
    MlpUpProj,
    MlpDownProj,
}

impl Projection {
    pub const ALL: [Self; 8] = [
        Self::SelfAttnQProj,
        Self::SelfAttnKProj,
        Self::SelfAttnVProj,
        Self::SelfAttnOProj,
        Self::SelfAttnGateProj,
        Self::MlpGateProj,
        Self::MlpUpProj,
        Self::MlpDownProj,
    ];

    /// The reference's internal output_gate_proj is stored under self_attn.gate_proj.
    pub const fn peft_suffix(self) -> &'static str {
        match self {
            Self::SelfAttnQProj => "self_attn.q_proj",
            Self::SelfAttnKProj => "self_attn.k_proj",
            Self::SelfAttnVProj => "self_attn.v_proj",
            Self::SelfAttnOProj => "self_attn.o_proj",
            Self::SelfAttnGateProj => "self_attn.gate_proj",
            Self::MlpGateProj => "mlp.gate_proj",
            Self::MlpUpProj => "mlp.up_proj",
            Self::MlpDownProj => "mlp.down_proj",
        }
    }

    /// (out_features, in_features) of the unfused logical projection.
    pub const fn shape(self) -> (usize, usize) {
        use model::{HIDDEN_SIZE as H, INTERMEDIATE_SIZE as I};
        const Q: usize = model::NUM_HEADS * model::HEAD_DIM;
        const KV: usize = model::KV_HEADS * model::HEAD_DIM;
        match self {
            Self::SelfAttnQProj | Self::SelfAttnGateProj => (Q, H),
            Self::SelfAttnKProj | Self::SelfAttnVProj => (KV, H),
            Self::SelfAttnOProj => (H, Q),
            Self::MlpGateProj | Self::MlpUpProj => (I, H),
            Self::MlpDownProj => (H, I),
        }
    }

    fn from_suffix(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.peft_suffix() == s)
    }
}

impl peft::Projection for Projection {
    fn peft_suffix(self) -> &'static str {
        self.peft_suffix()
    }
}

pub(super) fn origin(root: &Value) -> Option<Tier> {
    let repo = root.get("base_model_name_or_path")?.as_str()?;
    [Tier::Bf16, Tier::Int4, Tier::Nvfp4]
        .into_iter()
        .find(|tier| normalize_model_id(repo) == normalize_model_id(tier.repository()))
}

pub(super) fn validate_config(root: &Value) -> Result<Tier> {
    let tier = origin(root).ok_or_else(|| Error::Load("unknown Glimmer PEFT origin".into()))?;
    if root["base_model_name_or_path"] != tier.repository() || root["revision"] != tier.revision() {
        return Err(Error::Load(
            "Glimmer PEFT requires the exact publisher repository and revision".into(),
        ));
    }
    for key in ["rank_pattern", "alpha_pattern"] {
        if root[key]
            .as_object()
            .is_some_and(|map| map.keys().any(|s| s.trim() != s))
        {
            return Err(Error::Load(format!("invalid Glimmer {key} key")));
        }
    }
    if root["peft_type"] != "LORA"
        || !(root["task_type"].is_null() || root["task_type"] == "CAUSAL_LM")
        || !(root["bias"].is_null() || root["bias"] == "none")
        || !(root["inference_mode"].is_null() || root["inference_mode"].is_boolean())
        || !(root["lora_dropout"].is_null()
            || root["lora_dropout"]
                .as_f64()
                .is_some_and(|p| (0.0..=1.0).contains(&p)))
        || !(root["peft_version"].is_null()
            || root["peft_version"]
                .as_str()
                .is_some_and(|s| !s.trim().is_empty()))
        || !root["auto_mapping"].is_null()
        || !root["modules_to_tie"].is_null()
    {
        return Err(Error::Unsupported(
            "unsupported Glimmer PEFT metadata".into(),
        ));
    }
    Ok(tier)
}

// Use the publisher's entire module tree, including vision, norms and parents.
// A regex/list that also selects an unsupported module must fail even when
// its adapter tensors were omitted.
static MODULES: LazyLock<BTreeSet<String>> = LazyLock::new(|| {
    let cfg = model::Config::parse(
        &serde_json::from_str(include_str!("../glimmer/config.json")).unwrap(),
    )
    .unwrap();
    let mut modules = BTreeSet::new();
    for key in cfg.tensors().keys() {
        let mut current = key.as_str();
        while let Some((parent, _)) = current.rsplit_once('.') {
            if !modules.insert(parent.to_owned()) {
                break;
            }
            current = parent;
        }
    }
    modules
});

impl Geometry for Variant {
    type Target = Projection;
    fn family(&self) -> Family {
        Family::Glimmer
    }
    fn shape(&self, projection: Projection) -> Result<(usize, usize)> {
        Ok(projection.shape())
    }
    fn declared_targets(&self, cfg: &PeftLoraConfig) -> Result<BTreeSet<(usize, Projection)>> {
        let tier = self.origin();
        if cfg.base_model_name_or_path != tier.repository()
            || cfg.revision.as_deref() != Some(tier.revision())
        {
            return Err(Error::Load(format!(
                "Glimmer adapter does not match {self:?} origin"
            )));
        }
        let regex = cfg
            .target_module_regex
            .as_deref()
            .map(peft::module_regex)
            .transpose()?;
        let mut out = BTreeSet::new();
        let mut matched = BTreeSet::new();
        for module in MODULES.iter() {
            let mut selected = regex.as_ref().is_some_and(|re| re.is_match(module));
            for name in &cfg.target_modules {
                if peft::matches_name(module, name) {
                    matched.insert(name);
                    selected = true;
                }
            }
            if !selected {
                continue;
            }
            let target = module
                .strip_prefix("model.language_model.layers.")
                .and_then(|s| s.split_once('.'))
                .and_then(|(layer, suffix)| {
                    Some((layer.parse().ok()?, Projection::from_suffix(suffix)?))
                })
                .ok_or_else(|| {
                    Error::Unsupported(format!("unsupported Glimmer target module {module}"))
                })?;
            out.insert(target);
        }
        if out.is_empty() || matched.len() != cfg.target_modules.len() {
            return Err(Error::Unsupported(
                "unmatched or duplicate Glimmer target_modules".into(),
            ));
        }
        Ok(out)
    }

    fn tensor_projection(
        &self,
        key: &str,
        stem: &str,
        layer: usize,
        _targets: &BTreeSet<(usize, Projection)>,
    ) -> Result<Projection> {
        let projection = Projection::from_suffix(stem)
            .ok_or_else(|| Error::Load(format!("unknown Glimmer projection {key}")))?;
        let prefix = peft::module_path(layer, stem);
        if layer >= model::NUM_LAYERS
            || !matches!(
                key.strip_prefix(&prefix),
                Some(".lora_A.weight" | ".lora_B.weight")
            )
        {
            return Err(Error::Load(format!("noncanonical Glimmer PEFT key {key}")));
        }
        Ok(projection)
    }
}

/// The sealed base in geometry carries the exact loaded variant and its PEFT
/// origin. Keep it alive and call geometry.ensure_unchanged() after loading.
pub type Adapter = ValidatedLlmAdapter<Base, Projection>;

fn check_pairing(variant: Variant, digest: &str) -> Result<()> {
    if variant.origin() != Tier::Bf16 {
        // Reference adapters have independent QAD origins. Only the explicit
        // numerical proof can exercise a pairing before device qualification.
        if variant.build()?.reference_adapter_digest.as_deref() != Some(digest) {
            return Err(Error::Unsupported(
                "unqualified Glimmer QAD adapter digest".into(),
            ));
        }
        if !cfg!(feature = "model-inference-proof") {
            return Err(Error::Unsupported(
                "Glimmer QAD adapter requires device qualification".into(),
            ));
        }
    }
    Ok(())
}

fn resolve_adapter(
    spec: &LlmAdapterSpec,
    variant: Variant,
    config_sha256: &str,
    load: Option<&LoadSpec>,
) -> Result<ValidatedLlmAdapter<Variant, Projection>> {
    validate_against_geometry(variant, config_sha256.to_owned(), spec, load, |_, _, _| {
        Ok(())
    })
}

fn bind(
    adapter: ValidatedLlmAdapter<Variant, Projection>,
    mut base: Base,
    seals: [crate::SourceSeal; 2],
) -> Result<Adapter> {
    if base.variant() != adapter.geometry
        || base.config_sha256() != adapter.identity.base_config_sha256
        || seals[0].loader_path() != std::path::absolute(&adapter.config_path)?
        || seals[1].loader_path() != std::path::absolute(&adapter.weights_path)?
        || seals[0].require_content_sha256_hex()? != adapter.identity.config_sha256
        || seals[1].require_content_sha256_hex()? != adapter.identity.weights_sha256
    {
        return Err(Error::Load(
            "Glimmer adapter or base changed during validation".into(),
        ));
    }
    base.add_adapter(seals)?;
    Ok(ValidatedLlmAdapter {
        identity: adapter.identity,
        weights_path: adapter.weights_path,
        config_path: adapter.config_path,
        geometry: base,
        projections: adapter.projections,
    })
}

fn validate(
    spec: &LlmAdapterSpec,
    variant: Variant,
    load: Option<&LoadSpec>,
    config_sha256: &str,
    base: impl FnOnce() -> Result<Base>,
) -> Result<Adapter> {
    let (config, weights) = resolve_adapter_paths(spec)?;
    let seals = [
        verified_seal(&config, load)?,
        verified_seal(&weights, load)?,
    ];
    let adapter = resolve_adapter(spec, variant, config_sha256, load)?;
    check_pairing(variant, &adapter.identity.adapter_digest)?;
    bind(adapter, base()?, seals)
}

/// Validate before device allocation. An unprepared or unpinned build has no
/// fallback to another source or variant.
pub fn validate_adapter_load(load: &LoadSpec, variant: Variant) -> Result<Option<Adapter>> {
    let Some(spec) = load.adapter.as_ref() else {
        return Ok(None);
    };
    load.verify_source_pins()?;
    reject_quantized_adapter_load(load.quantize)?;
    validate(
        spec,
        variant,
        Some(load),
        variant.build()?.digest("config.json")?,
        || verify_base(load, variant),
    )
    .map(Some)
}

/// Resume or switch adapters against an already verified in-memory base.
pub fn validate_peft_dir_for_base(dir: &Path, base: &Base) -> Result<Adapter> {
    let source = dir
        .to_str()
        .ok_or_else(|| Error::Load("non-UTF8 PEFT path".into()))?;
    base.ensure_unchanged()?;
    validate(
        &LlmAdapterSpec::from_source(source),
        base.variant(),
        None,
        base.config_sha256(),
        || Ok(base.clone()),
    )
}

#[cfg(test)]
mod tests;
