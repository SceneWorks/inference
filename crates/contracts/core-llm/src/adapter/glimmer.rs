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
    // The frozen PEFT 0.22.0 schema has no extension mechanism for extra
    // scaling modes or tuner options. Unknown fields cannot be ignored.
    const FIELDS: &[&str] = &[
        "alora_invocation_tokens",
        "alpha_pattern",
        "arrow_config",
        "astra_config",
        "auto_mapping",
        "base_model_name_or_path",
        "bias",
        "corda_config",
        "ensure_weight_tying",
        "eva_config",
        "exclude_modules",
        "fan_in_fan_out",
        "inference_mode",
        "init_lora_weights",
        "kasa_config",
        "layer_replication",
        "layers_pattern",
        "layers_to_transform",
        "loftq_config",
        "lora_alpha",
        "lora_bias",
        "lora_dropout",
        "lora_ga_config",
        "megatron_config",
        "megatron_core",
        "modules_to_save",
        "monteclora_config",
        "peft_type",
        "peft_version",
        "qalora_group_size",
        "r",
        "rank_pattern",
        "revision",
        "target_modules",
        "target_parameters",
        "task_type",
        "trainable_token_indices",
        "use_bdlora",
        "use_dora",
        "use_qalora",
        "use_rslora",
        "velora_config",
    ];
    if let Some(key) = root
        .as_object()
        .and_then(|obj| obj.keys().find(|name| !FIELDS.contains(&name.as_str())))
    {
        return Err(Error::Unsupported(format!(
            "unknown Glimmer PEFT field {key}"
        )));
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
        || root["peft_version"] != "0.22.0"
        || !root["auto_mapping"].is_null()
        || !root["astra_config"].is_null()
        || root.get("init_lora_weights").is_some_and(|v| {
            !v.is_boolean() && !matches!(v.as_str(), Some("gaussian" | "orthogonal"))
        })
        || root.get("megatron_core").is_some_and(|v| !v.is_string())
        || root
            .get("qalora_group_size")
            .is_some_and(|v| v.as_u64().unwrap_or(0) == 0)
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

/// PEFT's orthogonal initializer rejects odd ranks after resolving
/// per-target overrides. An odd default can still be completely overridden.
pub(super) fn validate_orthogonal_ranks(cfg: &PeftLoraConfig) -> Result<()> {
    let targets = declared_targets(cfg)?;
    let actual = cfg.resolve_rank_and_alpha_for_targets(true, &targets)?;
    if actual.values().any(|(rank, _)| rank % 2 != 0) {
        return Err(Error::Unsupported(
            "Glimmer orthogonal initialization requires even LoRA ranks".into(),
        ));
    }
    Ok(())
}

fn declared_targets(cfg: &PeftLoraConfig) -> Result<BTreeSet<(usize, Projection)>> {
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
        declared_targets(cfg)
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

impl Variant {
    pub(crate) fn reference_adapter(self) -> Result<&'static str> {
        let source = match self.origin() {
            Tier::Bf16 => Variant::Bf16,
            Tier::Int4 => Variant::Int4,
            Tier::Nvfp4 => Variant::Nvfp4,
        };
        source
            .build()?
            .reference_adapter_digest
            .as_deref()
            .ok_or_else(|| Error::Load("missing Glimmer reference adapter".into()))
    }
}

/// The second adapter of the LoRA layer checks (SW-7687): 416 targets and ranks up to 16.
/// Only a proof build has this module, and even there only an explicit guard admits these bytes.
#[cfg(feature = "model-inference-proof")]
pub mod layer_check {
    use super::Variant;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// What `scripts/ci/glimmer_nvfp4_lora.py` generates.
    pub const ADAPTER_DIGEST: &str =
        "sha256:e8b3aecc0ea8f9db57f7528bbe842eb041574c968c930e302f81b4b41408490f";
    /// What `scripts/ci/glimmer_lora_layers.py` generates for an INT4 base.
    pub const INT4_ADAPTER_DIGEST: &str =
        "sha256:a4375ef9ad289da0e96b9c7e105254ae658e2823f0a2a64b71fa4f767a54f027";
    static ADMITTED: AtomicBool = AtomicBool::new(false);

    /// Admits the generated adapter of each QAD base until it is dropped.
    pub struct Admission(());

    pub fn admit() -> Admission {
        assert!(
            !ADMITTED.swap(true, Ordering::SeqCst),
            "the adapter is already admitted"
        );
        Admission(())
    }

    impl Drop for Admission {
        fn drop(&mut self) {
            ADMITTED.store(false, Ordering::SeqCst);
        }
    }

    pub(super) fn admits(variant: Variant, digest: &str) -> bool {
        let generated = match variant {
            Variant::Nvfp4 => ADAPTER_DIGEST,
            Variant::Int4 => INT4_ADAPTER_DIGEST,
            _ => return false,
        };
        digest == generated && ADMITTED.load(Ordering::SeqCst)
    }
}

/// Whether these are the adapter bytes that a QAD package may load.
fn is_reference_adapter(variant: Variant, digest: &str) -> Result<bool> {
    #[cfg(feature = "model-inference-proof")]
    if layer_check::admits(variant, digest) {
        return Ok(true);
    }
    Ok(variant.reference_adapter()? == digest)
}

/// Check PEFT routing without opening the base. Inspect the declared tensor
/// geometry even for dynamic adapters. Hash the factors only for an explicit
/// content pin or the exact small QAD reference required by the package.
pub fn probe_adapter(spec: &LlmAdapterSpec, variant: Variant) -> Result<()> {
    let base_config = variant.build()?.digest("config.json")?;
    if variant.origin() == Tier::Bf16 && spec.expected_digest.is_none() {
        let (_, path, cfg, _) = adapter_metadata(&variant, base_config, spec)?;
        let header = inspect_header(&path, true)?;
        resolve_projections(&variant, &cfg, &header)?;
    } else {
        let adapter = resolve_adapter(spec, variant, base_config, None)?;
        if variant.origin() != Tier::Bf16
            && !is_reference_adapter(variant, &adapter.identity.adapter_digest)?
        {
            return Err(Error::Unsupported(
                "unqualified Glimmer QAD adapter digest".into(),
            ));
        }
    }
    Ok(())
}

fn check_pairing(variant: Variant, digest: &str) -> Result<()> {
    if variant.origin() != Tier::Bf16 {
        // The provider checks the exact backend, arithmetic and draft. This
        // source check independently forbids any other QAD adapter bytes.
        if !is_reference_adapter(variant, digest)? {
            return Err(Error::Unsupported(
                "unqualified Glimmer QAD adapter digest".into(),
            ));
        }
        if !model::qualification::has_adapter(variant) {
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
    let [config_path, weights_path] = seals.each_ref().map(|s| s.loader_path().to_owned());
    base.add_adapter(seals)?;
    Ok(ValidatedLlmAdapter {
        identity: adapter.identity,
        weights_path,
        config_path,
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
