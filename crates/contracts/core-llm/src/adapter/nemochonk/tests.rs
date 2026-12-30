use super::*;
use serde_json::{json, Value};
use std::fs;

fn independent_oracle() -> Value {
    serde_json::from_slice(include_bytes!("reference.json")).unwrap()
}

#[test]
fn all_publisher_matrices_match_the_independent_header_walk() {
    let mut digest = Sha256::new();
    for (name, t) in targets() {
        let (dtype, scale_dtype) = match t.storage {
            Storage::Bf16 => ("BF16", None),
            Storage::BlockFp8 => ("BF16", Some("F32")),
            Storage::Mxfp4 => ("U8", Some("U8")),
        };
        let fields = (
            name,
            &t.weight_key,
            dtype,
            t.physical_shape,
            [t.out_features, t.in_features],
            &t.scale_key,
            scale_dtype,
            t.scale_shape,
        );
        serde_json::to_writer(&mut digest, &fields).unwrap();
        digest.update(b"\n");
        assert_eq!(target(t.layer, t.projection).unwrap(), t);
        assert_eq!(t.projection.module(t.layer), *name);
        assert_eq!(t.expert, t.projection.expert());
    }
    let oracle = independent_oracle();
    assert_eq!(model::REVISION, oracle["revision"]);
    assert_eq!(targets().len(), 29100);
    assert_eq!(
        format!("{:x}", digest.finalize()),
        oracle["inventory_sha256"]
    );

    for forbidden in [
        "layers.0.attention.k_conv1d",
        "layers.6.gate",
        "layers.5.experts.512.w1",
        "layers.5.experts.01.w1",
        "layers.5.experts.0",
        "mtp_layers.0.attention.wo",
        "vision_encoder.transformer.layers.0.attention.wq",
        "layers.0.attention_norm",
        "output",
        "tok_embeddings",
    ] {
        assert!(!targets().contains_key(forbidden));
    }
}

fn spec(dir: &Path) -> LlmAdapterSpec {
    LlmAdapterSpec::from_source(dir.to_str().unwrap())
}

#[test]
fn reference_roundtrip_matches_each_physical_row_and_rank_override() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("peft");
    let receipt = reference::write(&dir).unwrap();
    let spec = spec(&dir).with_expected_digest(&receipt.adapter_digest);
    let validated = validate_peft_adapter(&spec).unwrap();
    assert_eq!(
        validated.projections,
        resolve_targets(&reference::spec()).unwrap()
    );
    assert_eq!(validated.identity.config_sha256, receipt.config_sha256);
    assert_eq!(validated.identity.weights_sha256, receipt.weights_sha256);
    assert_eq!(validated.identity.base_config_sha256, model::PARAMS_SHA256);
    assert_eq!(receipt.adapter_digest, reference::DIGEST);
    let oracle = independent_oracle();
    let expected = oracle["witness"].as_array().unwrap();
    assert_eq!(expected.len(), validated.projections.len());
    let header = inspect_header(&validated.weights_path, true).unwrap();
    let data = fs::read(&validated.weights_path).unwrap();
    for row in expected {
        let module = row[0].as_str().unwrap();
        let p = validated
            .projections
            .iter()
            .find(|p| p.projection.module(p.layer) == module)
            .unwrap();
        assert_eq!(row[1], json!([p.out_features, p.in_features]));
        assert_eq!(row[2], p.rank);
        assert_eq!(row[3].as_f64().unwrap(), p.lora_alpha);
        assert!((row[4].as_f64().unwrap() - p.scale).abs() < 1e-12);
        for factor in row[5].as_array().unwrap() {
            let tag = factor[0].as_str().unwrap();
            let key = format!("base_model.model.{module}.lora_{tag}.weight");
            let meta = &header.tensors[&key];
            let [lo, hi] = meta
                .data_offsets
                .map(|x| (x + 8 + header.header_len) as usize);
            let bytes = &data[lo..hi];
            assert_eq!(crate::sha256_bytes_hex(bytes), factor[1], "{key}");
            for sample in factor[2].as_array().unwrap() {
                let r = sample[0].as_u64().unwrap() as usize;
                let c = sample[1].as_u64().unwrap() as usize;
                let offset = (r * meta.shape[1] + c) * 4;
                let value = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                assert_eq!(
                    value,
                    sample[2].as_i64().unwrap() as f32 / 256.,
                    "{key}[{r},{c}]"
                );
            }
        }
    }
    assert!(reference::write(&dir).is_err());
    assert_eq!(
        reference::write(&root.path().join("again"))
            .unwrap()
            .adapter_digest,
        receipt.adapter_digest
    );
}

#[test]
fn explicit_base_adapter_and_target_names_fail_closed() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("peft");
    reference::write(&dir).unwrap();
    let spec = spec(&dir);
    let path = dir.join("adapter_config.json");
    let bytes = fs::read(&path).unwrap();
    let config: Value = serde_json::from_slice(&bytes).unwrap();
    for (name, foreign) in [
        ("revision", json!("main")),
        ("base_model_name_or_path", json!("local/other")),
        ("target_modules", json!(["wq"])),
        ("target_modules", json!(["layers.5.experts.512.w1"])),
        (
            "target_modules",
            json!(["layers.5.experts.1.w1", "layers.5.experts.1.w1"]),
        ),
        ("target_modules", json!(".*attention.*")),
        ("alpha_pattern", json!({"layers.5.experts.999.w2":2})),
        ("rank_pattern", json!({"wq":2})),
        ("r", json!(0)),
        ("lora_alpha", json!(1e280)),
        ("use_dora", json!(true)),
        ("fan_in_fan_out", json!(true)),
        ("bias", json!("all")),
    ] {
        let mut changed = config.clone();
        changed[name] = foreign;
        fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(validate_peft_adapter(&spec).is_err(), "accepted {name}");
    }
    let mut duplicate = br#"{"r":2,"#.to_vec();
    duplicate.extend_from_slice(&bytes[1..]);
    fs::write(&path, duplicate).unwrap();
    assert!(validate_peft_adapter(&spec).is_err());
    fs::write(&path, &bytes).unwrap();
    assert!(validate_peft_adapter(&spec.clone().with_expected_base_model("x/y")).is_err());
    assert!(validate_peft_adapter(
        &spec
            .clone()
            .with_expected_base_config_sha256("f".repeat(64))
    )
    .is_err());
    assert!(validate_peft_adapter(&spec.clone().with_expected_digest("b".repeat(64))).is_err());
    fs::write(dir.join("other.safetensors"), []).unwrap();
    assert!(validate_peft_adapter(&spec).is_err());
}

#[test]
fn reject_missing_pairs_duplicate_keys_wrong_geometry_and_expert_relabeling() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("adapter");
    reference::write(&dir).unwrap();
    let spec = spec(&dir);
    let (checked, seals) = resolve(&spec, None).unwrap();
    let path = &checked.weights_path;
    let raw = fs::read(path).unwrap();
    let header = inspect_header(path, true).unwrap();
    let offset = 8 + header.header_len as usize;
    let mut corrupt = raw.clone();
    let key = |e| format!("base_model.model.layers.5.experts.{e}.w1.lora_A.weight");
    let first = &header.tensors[&key(0)];
    let other = &header.tensors[&key(1)];
    let start = offset + first.data_offsets[0] as usize;
    let len = first.payload_bytes() as usize;
    let second = offset + other.data_offsets[0] as usize;
    corrupt[start..start + len].copy_from_slice(&raw[second..second + len]);
    corrupt[second..second + len].copy_from_slice(&raw[start..start + len]);
    fs::write(path, &corrupt).unwrap();
    assert!(seals[1].ensure_unchanged().is_err());
    assert!(validate_peft_adapter(&spec)
        .unwrap_err()
        .to_string()
        .contains("commitment"));

    corrupt[start..start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(path, &corrupt).unwrap();
    assert!(validate_peft_adapter(&spec)
        .unwrap_err()
        .to_string()
        .contains("nonfinite"));

    let original: Value = serde_json::from_slice(&raw[8..offset]).unwrap();
    for damage in [
        "duplicate",
        "expert",
        "shape",
        "missing",
        "dtype",
        "orphan",
        "metadata",
        "overlap",
        "vision",
    ] {
        let mut object = original.clone();
        let mut json = Vec::new();
        let m = object.as_object_mut().unwrap();
        match damage {
            "duplicate" => json.extend_from_slice(format!("{{{:?}:{{}},", key(0)).as_bytes()),
            "expert" => {
                let item = m.remove(&key(1)).unwrap();
                m.insert(key(9), item);
            }
            "shape" => m.get_mut(&key(0)).unwrap()["shape"] = json!([768, 2]),
            "missing" => {
                m.remove(&key(0));
            }
            "dtype" => m.get_mut(&key(0)).unwrap()["dtype"] = json!("I32"),
            "orphan" => {
                m.remove(&key(0).replace("lora_A", "lora_B"));
            }
            "metadata" => {
                m.get_mut("__metadata__").unwrap()["nano.tekken_sha256"] = json!("foreign")
            }
            "overlap" => m.get_mut(&key(1)).unwrap()["data_offsets"] = json!(first.data_offsets),
            "vision" => {
                let value = m.remove(&key(0)).unwrap();
                m.insert(
                    "base_model.model.vision_encoder.layers.1.w1.lora_A.weight".into(),
                    value,
                );
            }
            _ => unreachable!(),
        }
        let blob = serde_json::to_vec(&object).unwrap();
        json.extend_from_slice(&blob[usize::from(damage == "duplicate")..]);
        let mut rebuilt = (json.len() as u64).to_le_bytes().to_vec();
        rebuilt.extend(json);
        rebuilt.extend_from_slice(&raw[offset..]);
        fs::write(path, rebuilt).unwrap();
        assert!(validate_peft_adapter(&spec).is_err(), "accepted {damage}");
    }
}

#[test]
fn pilot_and_exact_rank_patterns_refuse_extra_or_ambiguous_targets() {
    let mut cfg = reference::spec();
    cfg.target_modules = reference::pilot_modules();
    assert!(resolve_targets(&cfg).is_err());
    cfg.rank_pattern.clear();
    cfg.use_rslora = false;
    let pilot = resolve_targets(&cfg).unwrap();
    assert_eq!(pilot.len(), 16);
    for p in pilot {
        assert_eq!(
            p.scale,
            if p.projection.module(p.layer) == "layers.5.attention.wo" {
                3.5
            } else {
                2.0
            }
        );
    }
    cfg.target_parameters.push("experts".into());
    assert!(resolve_targets(&cfg).is_err());
    cfg.target_parameters.clear();
    cfg.alpha = 1e-200;
    assert!(resolve_targets(&cfg).is_err());
}

#[test]
fn unapproved_self_consistent_exports_are_not_serving_pins() {
    let model = reference::spec();
    let mut altered = model.clone();
    altered.alpha = 5.;
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("new");
    let factors = reference::payloads(&model).unwrap();
    let saved = write_peft_adapter(&path, &altered, &factors).unwrap();
    let spec = spec(&path);
    let adapter = validate_peft_adapter(&spec).unwrap();
    assert!(require_pin(&spec, &adapter.identity).is_err());
    let pinned = spec.with_expected_digest(&saved.adapter_digest);
    let checked = validate_peft_adapter(&pinned).unwrap();
    require_pin(&pinned, &checked.identity).unwrap();
    assert_ne!(checked.identity.adapter_digest, reference::DIGEST);
}

#[test]
fn load_rejects_cancellation_and_quantization_before_accessing_foreign_files() {
    let mut load = LoadSpec::default().with_adapter("no-such-nano-adapter");
    load.quantize = Some(Quantize::Q8);
    assert!(matches!(
        validate_adapter_load(&load),
        Err(Error::Unsupported(_))
    ));
    let flag = crate::CancelFlag::new();
    flag.cancel();
    assert!(matches!(
        validate_adapter_load(&load.with_cancel(flag)),
        Err(Error::Canceled)
    ));
}

#[test]
fn invalid_payloads_cannot_publish_a_partial_directory() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("peft");
    let mut lora = reference::spec();
    lora.target_modules = vec![
        "layers.5.experts.1.w1".into(),
        "layers.5.experts.0.w1".into(),
    ];
    lora.alpha_pattern.clear();
    lora.rank_pattern.clear();
    let factors = reference::payloads(&lora).unwrap();
    for error in [
        "missing",
        "duplicate",
        "nonfinite",
        "dtype",
        "rank",
        "transpose",
        "expert",
        "layer",
    ] {
        let mut payload = factors.clone();
        match error {
            "missing" => {
                payload.pop();
            }
            "duplicate" => payload[1] = factors[0].clone(),
            "nonfinite" => {
                payload[1].lora_a_bytes[..4].copy_from_slice(&f32::INFINITY.to_le_bytes())
            }
            "dtype" => payload[1].dtype = SafetensorsDType::F16,
            "rank" => payload[1].rank += 1,
            "transpose" => payload[1].out_features = payload[1].in_features,
            "expert" => payload[1].projection = targets()["layers.5.experts.2.w1"].projection,
            "layer" => payload[1].layer = 6,
            _ => unreachable!(),
        }
        assert!(
            write_peft_adapter(&dir, &lora, &payload).is_err(),
            "accepted {error}"
        );
        assert!(root.path().read_dir().unwrap().next().is_none());
    }
    for dtype in [SafetensorsDType::BF16, SafetensorsDType::F16] {
        let mut payload = factors.clone();
        for p in &mut payload {
            p.dtype = dtype;
            p.lora_a_bytes = vec![0; p.rank as usize * p.in_features * 2];
            p.lora_b_bytes = vec![0; p.rank as usize * p.out_features * 2];
        }
        let dir = root.path().join(dtype.as_str());
        let saved = write_peft_adapter(&dir, &lora, &payload).unwrap();
        let v =
            validate_peft_adapter(&spec(&dir).with_expected_digest(saved.adapter_digest)).unwrap();
        assert!(v.projections.iter().all(|p| p.dtype == dtype));
    }
}

#[test]
fn exact_overrides_cover_the_entire_publisher_inventory() {
    let mut cfg = reference::spec();
    cfg.target_modules = targets().keys().cloned().collect();
    cfg.rank_pattern.clear();
    cfg.alpha_pattern.clear();
    for (i, name) in cfg.target_modules.iter().enumerate() {
        cfg.rank_pattern.insert(name.clone(), (i % 16 + 1) as u32);
        cfg.alpha_pattern.insert(name.clone(), (i + 1) as f64);
    }
    let resolved = resolve_targets(&cfg).unwrap();
    assert_eq!(resolved.len(), 29_100);
    for p in resolved {
        let name = p.projection.module(p.layer);
        assert_eq!(p.rank, cfg.rank_pattern[&name]);
        assert_eq!(p.lora_alpha, cfg.alpha_pattern[&name]);
        assert_eq!(p.scale, p.lora_alpha / f64::from(p.rank).sqrt());
    }
    // Every key is valid for the base, but removing one module invalidates
    // its rank and alpha overrides independently.
    let removed = cfg.target_modules.pop().unwrap();
    let rank = cfg.rank_pattern.remove(&removed).unwrap();
    assert!(resolve_targets(&cfg).is_err());
    cfg.alpha_pattern.remove(&removed);
    cfg.rank_pattern.insert(removed, rank);
    assert!(resolve_targets(&cfg).is_err());
}
