use super::*;

#[test]
fn duplicate_json_keys_fail_before_maps_collapse_them() {
    let raw = br#"{"metadata":{"total_size":0},"weight_map":{"a":"shard","\u0061":"shard"}}"#;
    assert!(parse::<Index>(raw)
        .err()
        .unwrap()
        .to_string()
        .contains("duplicate"));
}

#[test]
fn reject_missing_and_foreign_inventory() {
    let cfg = Config::parse(include_bytes!("../../config/params.json")).unwrap();
    let invalid = |raw: &[u8]| {
        validate(
            Path::new("."),
            &cfg,
            raw,
            &super::super::manifest().shards,
            &LoadSpec::default(),
        )
        .is_err()
    };
    assert!(invalid(br#"{"metadata":{"total_size":0},"weight_map":{}}"#));
    assert!(invalid(
        br#"{"metadata":{"total_size":1},"weight_map":{"foreign":"../outside"}}"#
    ));
}

#[test]
fn reject_misplaced_duplicate_incompatible_and_overlapping_tensors() {
    let mut file = FileSpec {
        name: "part".into(),
        size: 20,
        sha256: String::new(),
        header_size: Some(8),
        header_sha256: None,
    };
    let spec = TensorSpec {
        dtype: "U8",
        shape: vec![1, 2],
        packed_mxfp4: true,
    };
    let expected = BTreeMap::from([("a".to_owned(), spec.clone()), ("b".to_owned(), spec)]);
    let index = || {
        BTreeMap::from([
            ("a".to_owned(), "part".to_owned()),
            ("b".to_owned(), "part".to_owned()),
        ])
    };
    let entry = |start| Entry {
        dtype: "U8".into(),
        shape: vec![1, 2],
        data_offsets: [start, start + 2],
    };
    let header = || BTreeMap::from([("a".to_owned(), entry(0)), ("b".to_owned(), entry(2))]);
    let mut remaining = index();
    assert_eq!(
        check_shard(&file, header(), &mut remaining, &expected).unwrap(),
        4
    );
    assert!(remaining.is_empty());
    assert!(check_shard(&file, header(), &mut remaining, &expected).is_err());
    let mut wrong = index();
    wrong.insert("a".into(), "other".into());
    assert!(check_shard(&file, header(), &mut wrong, &expected).is_err());
    for bad in [
        Entry {
            dtype: "BF16".into(),
            ..entry(2)
        },
        Entry {
            shape: vec![2, 1],
            ..entry(2)
        },
        Entry {
            data_offsets: [u64::MAX, u64::MAX],
            ..entry(2)
        },
        entry(1),
        entry(3),
    ] {
        let mut map = header();
        map.insert("b".into(), bad);
        assert!(check_shard(&file, map, &mut index(), &expected).is_err());
    }
    file.size += 1;
    assert!(check_shard(&file, header(), &mut index(), &expected).is_err());
}
