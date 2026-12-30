use super::super::config::{PARAMS_SHA256, TEKKEN_SHA256};
use super::*;

#[test]
fn manifest_agrees_with_identity_and_payload_size() {
    let pin = manifest();
    assert_eq!(pin.repository, REPOSITORY);
    assert_eq!(pin.revision, REVISION);
    assert_eq!(pin.shards.len(), 4);
    assert_eq!(pin.sidecars.len(), 4);
    for (name, hash) in [(PARAMS, PARAMS_SHA256), ("tekken.json", TEKKEN_SHA256)] {
        assert_eq!(
            pin.sidecars.iter().find(|s| s.name == name).unwrap().sha256,
            hash
        );
    }
    for f in pin.sidecars.iter().chain(&pin.shards) {
        assert_eq!(f.sha256.len(), 64);
        assert!(f.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
    }
    let bytes: u64 = pin
        .shards
        .iter()
        .map(|s| s.size - s.header_size.unwrap() - 8)
        .sum();
    assert_eq!(bytes, 63_283_851_710);
}

#[test]
fn reject_foreign_hub_origin_extra_shard_and_unlicensed_copy() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let hub = root.join(format!(
        "models--{}/snapshots/main",
        REPOSITORY.replace('/', "--")
    ));
    fs::create_dir_all(&hub).unwrap();
    assert!(check_directory(&hub, manifest())
        .unwrap_err()
        .to_string()
        .contains("Hub"));
    fs::write(root.join("extra.safetensors"), []).unwrap();
    assert!(validate(root)
        .unwrap_err()
        .to_string()
        .contains("extra.safetensors"));
    fs::remove_file(root.join("extra.safetensors")).unwrap();
    assert!(validate(root).is_err());
    let license = include_bytes!("../config/LICENSE.md");
    let pin = manifest()
        .sidecars
        .iter()
        .find(|f| f.name == "LICENSE.md")
        .unwrap();
    fs::write(root.join("LICENSE.md"), license).unwrap();
    let pinned = seal(root, pin, &LoadSpec::default()).unwrap();
    let mut altered = license.to_vec();
    altered[0] ^= 1;
    fs::write(root.join("LICENSE.md"), altered).unwrap();
    assert!(pinned.ensure_unchanged().is_err());
    assert!(seal(root, pin, &LoadSpec::default()).is_err());
}

/// Streams the full publisher snapshot, including all shard content digests.
/// The verified snapshot exposes paths and seals without loading model tensors.
#[test]
#[ignore = "requires the full pinned publisher snapshot in NEMOCHONK_SNAPSHOT"]
fn publisher_snapshot_verifies_every_byte() {
    let path = std::env::var_os("NEMOCHONK_SNAPSHOT")
        .expect("set NEMOCHONK_SNAPSHOT to the pinned snapshot directory");
    let root = Path::new(&path);
    let load = LoadSpec::from_weights_source(WeightsSource::Dir(root.to_owned()));
    let snapshot = verify(&load).unwrap();
    let pin = manifest();
    let files = pin.sidecars.iter().chain(&pin.shards);
    assert_eq!(snapshot.seals().len(), files.clone().count());
    for (seal, expected) in snapshot.seals().iter().zip(files) {
        let path = root.join(&expected.name);
        assert_eq!(seal.loader_path(), std::path::absolute(&path).unwrap());
        assert_eq!(
            seal.canonical_target_path(),
            fs::canonicalize(&path).unwrap()
        );
        assert_eq!(seal.require_content_sha256_hex().unwrap(), expected.sha256);
    }
    assert!(snapshot
        .shards()
        .eq(pin.shards.iter().map(|s| root.join(&s.name))));
    assert_eq!(snapshot.config().tensors().len(), 60_861);
    snapshot.ensure_unchanged().unwrap();
}

#[cfg(unix)]
#[test]
fn hub_symlink_keeps_its_loader_name_and_detects_retargeting() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let cache = dir
        .path()
        .join(format!("models--{}", REPOSITORY.replace('/', "--")));
    let root = cache.join("snapshots").join(REVISION);
    let blobs = cache.join("blobs");
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&blobs).unwrap();
    let spec = manifest()
        .sidecars
        .iter()
        .find(|f| f.name == PARAMS)
        .unwrap();
    let blob = blobs.join(&spec.sha256);
    fs::write(&blob, include_bytes!("../config/params.json")).unwrap();
    let link = root.join(PARAMS);
    symlink(Path::new("../../blobs").join(&spec.sha256), &link).unwrap();
    let pinned = seal(&root, spec, &LoadSpec::default()).unwrap();
    assert!(pinned.loader_path().ends_with(PARAMS));
    assert_eq!(
        pinned.canonical_target_path(),
        fs::canonicalize(blob).unwrap()
    );
    fs::copy(&link, blobs.join("replacement")).unwrap();
    fs::remove_file(&link).unwrap();
    symlink("../../blobs/replacement", &link).unwrap();
    assert!(pinned.ensure_unchanged().is_err());
}

#[test]
fn candidate_routes_the_effective_directory_without_requiring_weights() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let params = root.join(PARAMS);
    let spec = LoadSpec::from_weights_source(WeightsSource::Dir(root.to_owned()));
    assert!(!candidate(&spec));
    fs::write(&params, include_bytes!("../config/params.json")).unwrap();
    assert!(candidate(&spec));
    assert!(candidate(&LoadSpec::dense(root.to_str().unwrap())));
    assert!(!candidate(&LoadSpec::dense(params.to_str().unwrap())));
    assert!(verify(&spec).is_err());

    let other = tempfile::tempdir().unwrap();
    let overridden = LoadSpec::dense(other.path().to_str().unwrap())
        .with_weights_source(WeightsSource::Dir(root.to_owned()));
    assert!(candidate(&overridden));
    let foreign = LoadSpec::dense(root.to_str().unwrap())
        .with_weights_source(WeightsSource::Dir(other.path().to_owned()));
    assert!(!candidate(&foreign));
}

#[test]
fn candidate_recognizes_partial_family_metadata_but_ignores_foreign_params() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let params = root.join(PARAMS);
    let spec = LoadSpec::from_weights_source(WeightsSource::Dir(root.to_owned()));
    for fragment in [r#"{"gdp":{}}"#, r#"{"hybrid_layer_pattern":"M*","dsa":{}}"#] {
        fs::write(&params, fragment).unwrap();
        assert!(candidate(&spec));
        assert!(verify(&spec).is_err());
    }
    for other in ["", "{", "null", r#"{"moe":{},"dsa":{}}"#] {
        fs::write(&params, other).unwrap();
        assert!(!candidate(&spec));
    }
    let oversized = format!(r#"{{"gdp":{{}},"padding":"{}"}}"#, "a".repeat(65536));
    fs::write(&params, oversized).unwrap();
    assert!(!candidate(&spec));
}

#[test]
fn candidate_routes_incomplete_hub_snapshots_regardless_of_revision() {
    let dir = tempfile::tempdir().unwrap();
    let hub = dir
        .path()
        .join(format!("models--{}", REPOSITORY.replace('/', "--")))
        .join("snapshots");
    for revision in [REVISION, "main"] {
        let path = hub.join(revision);
        fs::create_dir_all(&path).unwrap();
        let spec = LoadSpec::from_weights_source(WeightsSource::Dir(path));
        assert!(candidate(&spec));
        assert!(verify(&spec).is_err());
    }
    let foreign = dir.path().join("models--other--Nano/snapshots/main");
    fs::create_dir_all(&foreign).unwrap();
    assert!(!candidate(&LoadSpec::from_weights_source(
        WeightsSource::Dir(foreign)
    )));
}
