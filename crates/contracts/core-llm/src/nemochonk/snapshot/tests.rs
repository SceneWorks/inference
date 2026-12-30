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
