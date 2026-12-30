//! PEFT's shared target, tensor and rank matching rules.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    QwenDense,
    Qwen4,
    Glimmer,
    NemoChonk,
}

impl Family {
    pub(crate) fn qwen(moe: bool) -> Self {
        if moe {
            Self::Qwen4
        } else {
            Self::QwenDense
        }
    }

    pub(crate) fn regex(self) -> bool {
        matches!(self, Self::Qwen4 | Self::Glimmer)
    }
}

pub(crate) trait Projection: Copy + Ord {
    /// Exact, publisher-qualified names need no regex or suffix matching.
    const EXACT_OVERRIDES: bool = false;
    fn peft_suffix(self) -> &'static str;
    fn module_path(self, layer: usize, stem: &str) -> String {
        module_path(layer, stem)
    }
    fn short_name(self) -> &'static str {
        self.peft_suffix().rsplit('.').next().unwrap()
    }
    fn is_expert_parameter(self) -> bool {
        false
    }
    fn stem(self, _layer: usize, _targets: &BTreeSet<(usize, Self)>) -> &'static str {
        self.peft_suffix()
    }
}

pub(crate) trait Geometry {
    type Target: Projection;
    fn family(&self) -> Family;
    fn base_name(&self) -> Option<&str> {
        None
    }
    fn num_experts(&self) -> usize {
        0
    }
    fn shape(&self, projection: Self::Target) -> Result<(usize, usize)>;
    fn declared_targets(&self, cfg: &PeftLoraConfig) -> Result<BTreeSet<(usize, Self::Target)>>;
    fn tensor_projection(
        &self,
        key: &str,
        stem: &str,
        layer: usize,
        targets: &BTreeSet<(usize, Self::Target)>,
    ) -> Result<Self::Target>;
}

impl Projection for QwenLoraProjection {
    fn peft_suffix(self) -> &'static str {
        self.peft_suffix()
    }
    fn is_expert_parameter(self) -> bool {
        self.is_expert_parameter()
    }
    fn stem(self, layer: usize, targets: &BTreeSet<(usize, Self)>) -> &'static str {
        match self {
            Self::MlpExpertsDownProj => "mlp.experts",
            Self::MlpExpertsGateUpProj if targets.contains(&(layer, Self::MlpExpertsDownProj)) => {
                "mlp.experts.base_layer"
            }
            Self::MlpExpertsGateUpProj => "mlp.experts",
            _ => self.peft_suffix(),
        }
    }
}

impl Geometry for QwenAdapterGeometry {
    type Target = QwenLoraProjection;
    fn base_name(&self) -> Option<&str> {
        self.base_name_or_path.as_deref()
    }
    fn family(&self) -> Family {
        Family::qwen(self.num_experts != 0)
    }
    fn num_experts(&self) -> usize {
        self.num_experts
    }
    fn shape(&self, projection: Self::Target) -> Result<(usize, usize)> {
        projection.projection_shape(self)
    }
    fn declared_targets(&self, cfg: &PeftLoraConfig) -> Result<BTreeSet<(usize, Self::Target)>> {
        qwen4::declared_targets(self, cfg)
    }
    fn tensor_projection(
        &self,
        key: &str,
        stem: &str,
        layer: usize,
        targets: &BTreeSet<(usize, Self::Target)>,
    ) -> Result<Self::Target> {
        let projection = if self.num_experts != 0 {
            qwen4::tensor_projection(stem, layer, targets)
        } else {
            QwenLoraProjection::from_peft_suffix(stem)
        }
        .ok_or_else(|| {
            Error::Load(format!(
                "unmapped adapter target `{stem}` in tensor key `{key}`"
            ))
        })?;
        let kind = self.layer_types.get(layer).ok_or_else(|| {
            Error::Load(format!(
            "adapter tensor `{key}` references layer {layer}, outside base `num_hidden_layers` {}",
            self.num_hidden_layers
        ))
        })?;
        if !projection.applies_to(*kind) {
            return Err(Error::Load(format!(
                "adapter tensor `{key}` targets `{stem}` on layer {layer} (`{kind:?}`), which belongs to a different mixer type"
            )));
        }
        Ok(projection)
    }
}

pub(crate) fn module_path(layer: usize, stem: &str) -> String {
    format!("base_model.model.model.language_model.layers.{layer}.{stem}")
}

pub(super) fn matches_name(path: &str, name: &str) -> bool {
    path == name
        || path
            .strip_suffix(name)
            .is_some_and(|prefix| prefix.ends_with('.'))
}

pub(super) fn target_names(value: Option<&Value>, field: &str) -> Result<Vec<String>> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(names)) => names
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .ok_or_else(|| Error::Load(format!("invalid `{field}` name: {value}")))
            })
            .collect(),
        Some(value) => Err(Error::Unsupported(format!(
            "unsupported `{field}` value: {value}"
        ))),
    }
}

/// PEFT get_pattern_key matches the first configured regex against the unwrapped
/// Transformers module/parameter name. A leading ^ inside a pattern anchors it
/// at the model root; other patterns may start after a dotted path component.
pub(super) fn patterns(keys: &[String]) -> Result<Vec<(&str, regex::Regex)>> {
    keys.iter()
        .map(|key| {
            let regex = regex::Regex::new(&format!(r"\A(?:.*\.)?(?:{key})\z")).map_err(|e| {
                Error::Unsupported(format!("unsupported PEFT override regex `{key}`: {e}"))
            })?;
            Ok((key.as_str(), regex))
        })
        .collect()
}

pub(super) fn pattern_override<T: Copy>(
    rules: &[(&str, regex::Regex)],
    values: &BTreeMap<String, T>,
    module: &str,
    matched: &mut BTreeSet<String>,
) -> Option<T> {
    let unwrapped = module.strip_prefix("base_model.model.").unwrap_or(module);
    let mut first = None;
    for (key, regex) in rules {
        if regex.is_match(unwrapped) {
            matched.insert((*key).to_owned());
            if first.is_none() {
                first = values.get(*key).copied();
            }
        }
    }
    first
}

pub(super) fn module_regex(pattern: &str) -> Result<regex::Regex> {
    regex::Regex::new(&format!(r"\A(?:{pattern})\z")).map_err(|e| {
        Error::Unsupported(format!("unsupported target_modules regex `{pattern}`: {e}"))
    })
}

/// Read the repository and immutable revision carried by a Hub cache snapshot path.
pub(crate) fn hub_identity(folder: &Path) -> Option<(String, &str)> {
    folder.ancestors().find_map(|revision_dir| {
        let snapshots = revision_dir.parent()?;
        if snapshots.file_name()? != "snapshots" {
            return None;
        }
        let model_key = snapshots
            .parent()?
            .file_name()?
            .to_str()?
            .strip_prefix("models--")?;
        Some((
            model_key.replace("--", "/"),
            revision_dir.file_name()?.to_str()?,
        ))
    })
}

/// serde_json::Value silently replaces an earlier field. Visit the original
/// spelling (including escaped names) before trusting Glimmer metadata.
pub(crate) fn check_unique(raw: &str) -> Result<()> {
    use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
    #[derive(Clone, Copy)]
    struct Check;
    impl<'de> DeserializeSeed<'de> for Check {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(
            self,
            d: D,
        ) -> std::result::Result<(), D::Error> {
            d.deserialize_any(self)
        }
    }
    impl<'de> Visitor<'de> for Check {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("unique JSON keys")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<(), A::Error> {
            let mut keys = BTreeSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if !keys.insert(key) {
                    return Err(serde::de::Error::custom("duplicate JSON key"));
                }
                map.next_value_seed(self)?;
            }
            Ok(())
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<(), A::Error> {
            while seq.next_element_seed(self)?.is_some() {}
            Ok(())
        }
        fn visit_bool<E>(self, _: bool) -> std::result::Result<(), E> {
            Ok(())
        }
        fn visit_str<E>(self, _: &str) -> std::result::Result<(), E> {
            Ok(())
        }
        fn visit_i64<E>(self, _: i64) -> std::result::Result<(), E> {
            Ok(())
        }
        fn visit_u64<E>(self, _: u64) -> std::result::Result<(), E> {
            Ok(())
        }
        fn visit_f64<E>(self, _: f64) -> std::result::Result<(), E> {
            Ok(())
        }
        fn visit_unit<E>(self) -> std::result::Result<(), E> {
            Ok(())
        }
    }
    Check
        .deserialize(&mut serde_json::Deserializer::from_str(raw))
        .map_err(|e| Error::Load(format!("invalid Glimmer JSON: {e}")))
}
