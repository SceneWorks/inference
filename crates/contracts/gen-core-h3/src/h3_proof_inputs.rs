//! Authenticate the frozen Q8 inputs used by the explicit native continuity proofs.

use gen_core::{Error, LoadSpec, Quant, Result, SourceInventory, WeightsSource};
use serde_json::{json, Map, Value};
use std::fs::OpenOptions;
use std::path::Path;

const PROJECTION: &str = include_str!("h3_q8_proof_inventory.json");

fn invalid(message: impl Into<String>) -> Error {
    Error::Msg(message.into())
}

fn verify_component(
    inventory: &SourceInventory,
    component: &str,
    directory: &Path,
    expected: &str,
) -> Result<String> {
    let actual = inventory
        .source_digest(directory)?
        .ok_or_else(|| invalid(format!("H3 proof inventory lacks {component}")))?;
    let digest = actual.iter().map(|byte| format!("{byte:02x}")).collect();
    if expected != digest {
        return Err(invalid(format!(
            "H3 proof {component} membership or contents differ from the pinned Q8 revision"
        )));
    }
    Ok(digest)
}

/// Check the configured DiT partition(s) and text encoder against the frozen Hub projection.
/// Retain the very same source inventory in the spec so subsequent continuity operations
/// reuse its seals. The projection permits relocated, byte-identical staged files.
pub fn authenticate_q8(spec: &mut LoadSpec, output: &Path) -> Result<()> {
    if spec.quantize != Some(Quant::Q8) {
        return Err(invalid("H3 proof requires the published Q8 tier"));
    }
    if !spec.components.contains_key("text_encoder")
        || !(spec.components.contains_key("transformer")
            || spec.components.contains_key("transformer_ref"))
    {
        return Err(invalid(
            "H3 proof requires a DiT partition and text encoder",
        ));
    }
    let projection: Value = serde_json::from_str(PROJECTION)
        .map_err(|error| invalid(format!("invalid H3 proof projection: {error}")))?;
    let inventory = SourceInventory::capture(spec)?;
    let mut components = Map::new();
    for component in ["transformer", "transformer_ref", "text_encoder"] {
        let Some(source) = spec.components.get(component) else {
            continue;
        };
        let WeightsSource::Dir(directory) = source else {
            return Err(invalid(format!("H3 proof {component} must be a directory")));
        };
        let pinned = &projection["components"][component];
        let expected = pinned["source_inventory_sha256"]
            .as_str()
            .ok_or_else(|| invalid(format!("H3 proof projection lacks {component}")))?;
        let actual = verify_component(&inventory, component, directory, expected)?;
        components.insert(
            component.into(),
            json!({
                "source_inventory_sha256": actual,
                "files": pinned["files"],
            }),
        );
    }
    spec.bind_source_inventory(inventory)?;
    let receipt = json!({
        "repository": projection["repository"],
        "revision": projection["revision"],
        "manifest_url": projection["manifest_url"],
        "manifest_sha256": projection["manifest_sha256"],
        "components": components,
    });
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output.join("h3-q8-source.json"))?;
    serde_json::to_writer_pretty(file, &receipt)
        .map_err(|error| invalid(format!("write H3 Q8 source receipt: {error}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_projection_rejects_wrong_members_and_same_length_replacements() {
        // SourceInventory digest for the single file config.json containing b"q8".
        let expected = "43b94aa6f3b5a289f85d29c6b859af6ad91ce1fd04220800bb0f78f98889ecac";
        let temporary = tempfile::tempdir().unwrap();
        let directory = temporary.path();
        let file = directory.join("config.json");
        let spec = LoadSpec::new(WeightsSource::Dir(directory.to_owned()));
        std::fs::write(&file, b"q8").unwrap();
        let inventory = SourceInventory::capture(&spec).unwrap();
        assert_eq!(
            verify_component(&inventory, "transformer", directory, expected).unwrap(),
            expected
        );
        std::fs::write(&file, b"q4").unwrap();
        let wrong = SourceInventory::capture(&spec).unwrap();
        assert!(verify_component(&wrong, "transformer", directory, expected).is_err());
        std::fs::write(&file, b"q8").unwrap();
        std::fs::write(directory.join("other.safetensors"), b"foreign").unwrap();
        let extra = SourceInventory::capture(&spec).unwrap();
        assert!(verify_component(&extra, "transformer", directory, expected).is_err());
    }
}
