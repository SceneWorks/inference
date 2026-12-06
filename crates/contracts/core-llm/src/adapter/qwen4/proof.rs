//! Local base identity for the dedicated synthetic Qwen4 PEFT proof. Compiled only
//! with the existing model proof feature used by the native backend validation workflows.

use super::*;

const MARKER: &str = "QWEN4_PROOF_BASE.json";

#[derive(Deserialize, Serialize)]
struct Fixture {
    source: PathBuf,
    source_files: BTreeMap<String, String>,
    loaded_files: BTreeMap<String, String>,
}

fn inventory(folder: &Path) -> Result<BTreeMap<String, String>> {
    let mut files = BTreeMap::new();
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| Error::Load("invalid fixture filename".into()))?;
        if name == "config.json"
            || name.ends_with(".safetensors")
            || name.ends_with(".safetensors.index.json")
        {
            files.insert(
                name,
                crate::seal::SourceSeal::pin_content(&entry.path(), None)?
                    .require_content_sha256_hex()?,
            );
        }
    }
    if !files.contains_key("config.json") || !files.keys().any(|n| n.ends_with(".safetensors")) {
        return Err(Error::Load(format!(
            "incomplete Qwen4 proof fixture in {}",
            folder.display()
        )));
    }
    Ok(files)
}

/// Bind a proof-only prepared tier to its local synthetic bf16 source. Writes the marker
/// after the test has finished producing both snapshots.
pub fn write_qwen4_proof_base(source: &Path, loaded: &Path) -> Result<()> {
    let source = std::fs::canonicalize(source)?;
    let source_files = inventory(&source)?;
    let loaded_files = if source == std::fs::canonicalize(loaded)? {
        source_files.clone()
    } else {
        inventory(loaded)?
    };
    let fixture = Fixture {
        source,
        source_files,
        loaded_files,
    };
    std::fs::write(
        loaded.join(MARKER),
        serde_json::to_vec_pretty(&fixture)
            .map_err(|e| Error::Load(format!("serializing Qwen4 proof marker: {e}")))?,
    )?;
    Ok(())
}

pub(in crate::adapter) fn same_local_base(first: &str, second: &str) -> bool {
    Path::new(first).is_absolute()
        && Path::new(second).is_absolute()
        && std::fs::canonicalize(first)
            .ok()
            .zip(std::fs::canonicalize(second).ok())
            .is_some_and(|(a, b)| a == b)
}

pub(super) fn verify(
    config: &Path,
    config_sha: &str,
    spec: &LlmAdapterSpec,
    cfg: &PeftLoraConfig,
) -> Result<()> {
    let loaded = config.parent().unwrap_or(Path::new("."));
    if !spec
        .expected_base_model
        .as_deref()
        .is_some_and(|expected| same_local_base(expected, &cfg.base_model_name_or_path))
        || spec.expected_base_config_sha256.as_deref() != Some(config_sha)
    {
        return Err(Error::Load(
            "Qwen4 proof requires the explicit local base and loaded config SHA256".into(),
        ));
    }
    let source = std::fs::canonicalize(&cfg.base_model_name_or_path)?;
    let fixture: Fixture = serde_json::from_slice(&std::fs::read(loaded.join(MARKER))?)
        .map_err(|e| Error::Load(format!("invalid {MARKER}: {e}")))?;
    if std::fs::canonicalize(&fixture.source)? != source {
        return Err(Error::Load(format!(
            "{MARKER} source {} differs from expected {}",
            fixture.source.display(),
            source.display()
        )));
    }
    // Production-size Qwen4 snapshots always use the official validation route. The proof
    // exercises small geometry and needs only its own local fixture.
    let (geometry, _) = QwenAdapterGeometry::from_config_path(&source.join("config.json"))?;
    if geometry.num_experts == 0
        || geometry.num_experts > 8
        || geometry.hidden_size > 512
        || geometry.num_hidden_layers > 8
    {
        return Err(Error::Load(
            "Qwen4 proof base exceeds the small model fixture geometry".into(),
        ));
    }
    if std::fs::canonicalize(loaded)? != source
        && QwenAdapterGeometry::from_config_path(config)?.0 != geometry
    {
        return Err(Error::Load(
            "Qwen4 proof prepared config geometry differs from its source".into(),
        ));
    }
    let source_files = inventory(&source)?;
    if fixture.source_files != source_files {
        return Err(Error::Load(format!(
            "{MARKER} source_files do not match {}",
            source.display()
        )));
    }
    let loaded_files = if std::fs::canonicalize(loaded)? == source {
        source_files
    } else {
        inventory(loaded)?
    };
    if fixture.loaded_files != loaded_files {
        return Err(Error::Load(format!(
            "{MARKER} loaded_files do not match {}",
            loaded.display()
        )));
    }
    Ok(())
}
