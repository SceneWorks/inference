//! Qwen4 PEFT module selection, expert parameter wrappers and base provenance.

use super::*;
use std::sync::LazyLock;

pub(super) const BASE_MODEL: &str = "Qwen/Qwen4-35B-A3B";
pub(super) const BASE_REVISION: &str = "849378c8db0d4537b7c6731738147378729d8920";

impl QwenLoraProjection {
    /// Projections represented by parameters of the Qwen4 fused expert bank.
    pub const fn is_expert_parameter(self) -> bool {
        matches!(self, Self::MlpExpertsGateUpProj | Self::MlpExpertsDownProj)
    }

    /// Canonical list of Qwen4 MoE decoder projections and fused expert parameters eligible for LoRA.
    pub const QWEN4: [Self; 14] = [
        Self::SelfAttnQProj,
        Self::SelfAttnKProj,
        Self::SelfAttnVProj,
        Self::SelfAttnOProj,
        Self::LinearAttnInProjQkv,
        Self::LinearAttnInProjZ,
        Self::LinearAttnInProjA,
        Self::LinearAttnInProjB,
        Self::LinearAttnOutProj,
        Self::MlpSharedExpertGateProj,
        Self::MlpSharedExpertUpProj,
        Self::MlpSharedExpertDownProj,
        Self::MlpExpertsGateUpProj,
        Self::MlpExpertsDownProj,
    ];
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

type Targets = BTreeSet<(usize, QwenLoraProjection)>;

pub(crate) fn declared_targets(
    geometry: &QwenAdapterGeometry,
    cfg: &PeftLoraConfig,
) -> Result<Targets> {
    let mut out = Targets::new();
    if geometry.num_experts == 0 {
        for name in &cfg.target_modules {
            let proj = QwenLoraProjection::from_target_name(name)
                .ok_or_else(|| Error::Unsupported(format!("unsupported target module `{name}`")))?;
            let before = out.len();
            for (layer, &kind) in geometry.layer_types.iter().enumerate() {
                if proj.applies_to(kind) {
                    out.insert((layer, proj));
                }
            }
            if out.len() == before {
                return Err(Error::Load(format!("adapter_config.json `target_modules` entry `{name}` applies to zero layers in base decoder")));
            }
        }
        return Ok(out);
    }

    // PEFT lists match full names or dotted suffixes. A string matches the whole module name.
    let regex = cfg
        .target_module_regex
        .as_deref()
        .map(module_regex)
        .transpose()?;
    let mut matched = BTreeSet::new();
    let mut matched_regex = false;
    for (layer, &kind) in geometry.layer_types.iter().enumerate() {
        for proj in QwenLoraProjection::QWEN4
            .into_iter()
            .filter(|p| p.applies_to(kind))
        {
            let suffix = format!("layers.{layer}.{}", proj.peft_suffix());
            let paths = [
                format!("model.language_model.{suffix}"),
                format!("model.{suffix}"),
            ];
            let is_parameter = proj.is_expert_parameter();
            let names = if is_parameter {
                &cfg.target_parameters
            } else {
                &cfg.target_modules
            };
            for name in names {
                if paths.iter().any(|path| {
                    path == name
                        || path
                            .strip_suffix(name)
                            .is_some_and(|prefix| prefix.ends_with('.'))
                }) {
                    matched.insert((is_parameter, name.as_str()));
                    out.insert((layer, proj));
                }
            }
            if !is_parameter
                && regex
                    .as_ref()
                    .is_some_and(|re| paths.iter().any(|path| re.is_match(path)))
            {
                matched_regex = true;
                out.insert((layer, proj));
            }
        }
    }
    if let Some(pattern) = &cfg.target_module_regex {
        if !matched_regex {
            return Err(Error::Unsupported(format!(
                "unsupported or unmatched target_modules regex `{pattern}`"
            )));
        }
    }
    for (parameter, names) in [(false, &cfg.target_modules), (true, &cfg.target_parameters)] {
        for name in names {
            if !matched.contains(&(parameter, name.as_str())) {
                return Err(Error::Unsupported(format!(
                    "unsupported or unmatched Qwen4 {} `{name}`",
                    if parameter {
                        "target parameter"
                    } else {
                        "target module"
                    }
                )));
            }
        }
    }
    Ok(out)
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

fn module_regex(pattern: &str) -> Result<regex::Regex> {
    regex::Regex::new(&format!(r"\A(?:{pattern})\z")).map_err(|e| {
        Error::Unsupported(format!("unsupported target_modules regex `{pattern}`: {e}"))
    })
}

/// A regex may select an allowed decoder projection AND an unsupported model module.
/// Check it against the base index so omitting the unsupported module from the
/// adapter header cannot disguise a partial mapping.
fn verify_regex_scope(folder: &Path, pattern: &str) -> Result<()> {
    let path = folder.join("model.safetensors.index.json");
    let index: Value = serde_json::from_reader(BufReader::new(File::open(&path)?))
        .map_err(|e| Error::Load(format!("{}: {e}", path.display())))?;
    let weights = index["weight_map"]
        .as_object()
        .ok_or_else(|| Error::Load(format!("{} missing weight_map", path.display())))?;
    let regex = module_regex(pattern)?;
    let mut modules = BTreeSet::new();
    // The official snapshot includes standalone MTP diagnostic weights. Transformers
    // does not register them as modules of the PEFT text model.
    for key in weights.keys().filter(|key| !key.starts_with("mtp.")) {
        let mut component = key.as_str();
        while let Some((parent, _)) = component.rsplit_once('.') {
            if !modules.insert(parent) {
                break;
            }
            component = parent;
        }
    }
    for module in modules {
        let flat = module
            .strip_prefix("model.language_model.")
            .map(|name| format!("model.{name}"));
        if !regex.is_match(module) && !flat.as_deref().is_some_and(|name| regex.is_match(name)) {
            continue;
        }
        let suffix = module
            .strip_prefix("model.language_model.layers.")
            .or_else(|| module.strip_prefix("model.layers."))
            .and_then(|path| path.split_once('.'))
            .map(|(_, suffix)| suffix);
        if !QwenLoraProjection::QWEN4
            .iter()
            .any(|p| !p.is_expert_parameter() && Some(p.peft_suffix()) == suffix)
        {
            return Err(Error::Unsupported(format!(
                "target_modules regex `{pattern}` selects unsupported module `{module}`"
            )));
        }
    }
    Ok(())
}

pub(super) fn tensor_projection(
    stem: &str,
    layer: usize,
    targets: &Targets,
) -> Option<QwenLoraProjection> {
    use QwenLoraProjection as P;
    // PEFT saves a ParamWrapper under the owning module. With two parameters the wrapper
    // installed last (down_proj, registered second on Qwen4MoeExperts) is the outer layer.
    let gate_up = targets.contains(&(layer, P::MlpExpertsGateUpProj));
    let down = targets.contains(&(layer, P::MlpExpertsDownProj));
    match stem {
        "mlp.experts" if down => Some(P::MlpExpertsDownProj),
        "mlp.experts" if gate_up => Some(P::MlpExpertsGateUpProj),
        "mlp.experts.base_layer" if gate_up && down => Some(P::MlpExpertsGateUpProj),
        _ => P::QWEN4
            .into_iter()
            .find(|p| !p.is_expert_parameter() && p.peft_suffix() == stem),
    }
}

#[derive(Deserialize)]
struct Manifest {
    builds: Vec<Build>,
}
#[derive(Deserialize)]
struct Build {
    build: String,
    repository: String,
    revision: String,
    files: Vec<BuildFile>,
}
#[derive(Deserialize)]
struct BuildFile {
    size: u64,
    path: String,
    sha256: String,
}

static OFFICIAL: LazyLock<Manifest> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../../../release/qwen4-official-manifest.json"
    ))
    .expect("checked-in official Qwen4 manifest must parse")
});

impl Build {
    fn file(&self, name: &str) -> Option<&BuildFile> {
        self.files.iter().find(|f| {
            Path::new(&f.path)
                .file_name()
                .is_some_and(|leaf| leaf == name)
        })
    }
}

/// Read the repository and immutable revision carried by a Hub cache snapshot path.
fn hub_identity(folder: &Path) -> Option<(String, &str)> {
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

pub(super) fn verify_base(
    config: &Path,
    config_sha: &str,
    _spec: &LlmAdapterSpec,
    cfg: &PeftLoraConfig,
    load: Option<&LoadSpec>,
) -> Result<()> {
    #[cfg(feature = "model-inference-proof")]
    if Path::new(&cfg.base_model_name_or_path).is_absolute() {
        return proof::verify(config, config_sha, _spec, cfg);
    }
    let build = official_metadata(config, config_sha, cfg)?;
    let folder = config.parent().unwrap_or(Path::new("."));
    build.verify_weights(folder, load)?;
    if let Some(pattern) = &cfg.target_module_regex {
        verify_regex_scope(folder, pattern)?;
    }
    Ok(())
}

fn official_metadata(
    config: &Path,
    config_sha: &str,
    cfg: &PeftLoraConfig,
) -> Result<&'static Build> {
    if cfg.base_model_name_or_path != BASE_MODEL {
        return Err(Error::Load(format!(
            "Qwen4 adapter base `{}` does not match `{BASE_MODEL}`",
            cfg.base_model_name_or_path
        )));
    }
    let folder = config.parent().unwrap_or(Path::new("."));
    let provenance = folder.join("SOURCE_REVISION.json");
    let build = OFFICIAL.builds.iter().find(|b| b.file("config.json").is_some_and(|f| f.sha256 == config_sha))
        .ok_or_else(|| Error::Load(format!("Qwen4 base config.json digest `{config_sha}` differs from every official build of {BASE_MODEL}@{BASE_REVISION}")))?;
    if build.build != "bf16" || provenance.exists() {
        let bytes = std::fs::read(&provenance)
            .map_err(|e| Error::Load(format!("Qwen4 {}: {e}", provenance.display())))?;
        let record: Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Load(format!("invalid Qwen4 SOURCE_REVISION.json: {e}")))?;
        for (field, expected) in [
            ("source_repo", BASE_MODEL),
            ("source_revision", BASE_REVISION),
            ("tier", build.build.as_str()),
        ] {
            if record[field].as_str() != Some(expected) {
                return Err(Error::Load(format!(
                    "Qwen4 SOURCE_REVISION.json `{field}` is {}, expected `{expected}`",
                    record[field]
                )));
            }
        }
        if let Some(file) = build.file("SOURCE_REVISION.json") {
            if format!("{:x}", Sha256::digest(bytes)) != file.sha256 {
                return Err(Error::Load(format!(
                    "Qwen4 SOURCE_REVISION.json digest differs from official {} build",
                    build.build
                )));
            }
        }
    }
    if let Some((repo, revision)) = hub_identity(folder) {
        if repo != build.repository || revision != build.revision {
            return Err(Error::Load(format!(
                "Qwen4 base snapshot `{repo}@{revision}` differs from official `{}@{}`",
                build.repository, build.revision
            )));
        }
    }
    Ok(build)
}

impl Build {
    fn verify_weights(&self, folder: &Path, load: Option<&LoadSpec>) -> Result<()> {
        // An official Hub folder name and a producer record can both be copied onto
        // unrelated weights. Verify bytes even for symlinks in a snapshot-shaped path.
        // SourceSeal memoizes the proven digest by the file and its target identity.
        for file in self.files.iter().filter(|file| {
            file.path.ends_with(".safetensors") || file.path.ends_with(".safetensors.index.json")
        }) {
            let name = Path::new(&file.path)
                .file_name()
                .expect("manifest file name");
            let path = folder.join(name);
            let size = std::fs::metadata(&path)
                .map_err(|e| Error::Load(format!("Qwen4 base file `{}`: {e}", path.display())))?
                .len();
            if size != file.size {
                return Err(Error::Load(format!(
                    "Qwen4 base file `{}` has {size} bytes, expected {}",
                    path.display(),
                    file.size
                )));
            }
            let digest = verified_digest(&path, load)?;
            if digest != file.sha256 {
                return Err(Error::Load(format!("Qwen4 base file `{}` has sha256 {digest}, expected {} for {BASE_MODEL}@{BASE_REVISION}",path.display(),file.sha256)));
            }
        }
        Ok(())
    }
}

#[cfg(feature = "model-inference-proof")]
mod proof;
#[cfg(feature = "model-inference-proof")]
pub(super) use proof::same_local_base;
#[cfg(feature = "model-inference-proof")]
pub use proof::write_qwen4_proof_base;

#[cfg(test)]
mod tests;
