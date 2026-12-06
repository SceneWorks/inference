use super::*;
use serde_json::json;

const OFFICIAL_CONFIG: &str = include_str!("../../../../../llm/testdata/qwen4/config.json");

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../llm/testdata/qwen4/peft")
}

fn header(layout: &str) -> SafetensorsHeader {
    let bytes = std::fs::read(fixtures().join(layout).join("header.json")).unwrap();
    let mut raw: BTreeMap<String, Value> = serde_json::from_slice(&bytes).unwrap();
    raw.remove("__metadata__");
    let tensors = raw
        .into_iter()
        .map(|(k, v)| (k, serde_json::from_value(v).unwrap()))
        .collect();
    SafetensorsHeader {
        header_len: bytes.len() as u64,
        file_len: 0,
        metadata: Default::default(),
        tensors,
    }
}

fn geometry() -> QwenAdapterGeometry {
    QwenAdapterGeometry::from_json_str(OFFICIAL_CONFIG).unwrap()
}

fn config(target_modules: Value, target_parameters: Value) -> Value {
    json!({"base_model_name_or_path":BASE_MODEL,"revision":BASE_REVISION,
        "peft_type":"LORA","r":2,"lora_alpha":4,"target_modules":target_modules,"target_parameters":target_parameters})
}

#[test]
fn published_module_and_parameter_headers_resolve_across_all_builds() {
    // Exact Hub configs and adapter safetensors headers, without their tensor payloads:
    // rockerBOO/Qwen4-35B-A3B-heretic-ara-lora@51e7425601f22b45e825a792ebc89da249a3145f/trial-14
    // OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA@9ee1c4d4a1857b24a48693361224671d3b54e30c
    let tmp = tempfile::tempdir().unwrap();
    let bf16 = tmp
        .path()
        .join("models--Qwen--Qwen4-35B-A3B/snapshots")
        .join(BASE_REVISION);
    std::fs::create_dir_all(&bf16).unwrap();
    std::fs::write(bf16.join("config.json"), OFFICIAL_CONFIG).unwrap();
    let mut bases = vec![bf16];
    bases.extend(["mlx-q4", "mlx-q8", "candle-q4", "candle-q8"].map(|name| fixtures().join(name)));
    for (layout, count) in [("module", 80), ("parameter", 78)] {
        let cfg =
            PeftLoraConfig::from_config_path(&fixtures().join(layout).join("adapter_config.json"))
                .unwrap()
                .0;
        let header = header(layout);
        for folder in &bases {
            let path = folder.join("config.json");
            let (geometry, hash) = QwenAdapterGeometry::from_config_path(&path).unwrap();
            official_metadata(&path, &hash, &cfg).unwrap();
            let (mapped, _) = resolve_projections(&geometry, &cfg, &header).unwrap();
            assert_eq!((mapped.len(), header.tensors.len()), (count, count * 2));
            let fused: Vec<_> = mapped
                .iter()
                .filter(|p| p.projection.is_expert_parameter())
                .collect();
            if layout == "parameter" {
                assert_eq!(fused.len(), 26);
                for (layer, p) in (8..34).zip(fused) {
                    assert_eq!(
                        (p.layer, p.rank, p.in_features, p.out_features),
                        (layer, 2, 512, 2048)
                    );
                    assert_eq!(p.projection, QwenLoraProjection::MlpExpertsDownProj);
                }
            } else {
                assert!(fused.is_empty());
            }
        }
    }
}

#[test]
fn named_refusals_and_complete_target_maps() {
    let geom = geometry();
    for name in [
        "mlp.gate",
        "self_attn.indexer.q_proj",
        "attn_hyper_connection",
        "model.language_model.ngram_embedding",
        "mtp.layers.0.self_attn.q_proj",
        "model.visual.blocks.0.attn.qkv",
        "layers.0.self_attn.q_proj",
        "layers.200.mlp.shared_expert.down_proj",
    ] {
        let cfg = PeftLoraConfig::from_json_value(&config(json!([name]), Value::Null)).unwrap();
        let err = declared_targets(&geom, &cfg).unwrap_err();
        assert!(err.to_string().contains(name), "{err}");
    }
    let cfg = PeftLoraConfig::from_config_path(&fixtures().join("parameter/adapter_config.json"))
        .unwrap()
        .0;
    let mut data = header("parameter");
    let key = "base_model.model.model.language_model.layers.10.mlp.experts.lora_A.weight";
    data.tensors.get_mut(key).unwrap().shape = vec![2, 512];
    assert!(resolve_projections(&geom, &cfg, &data)
        .unwrap_err()
        .to_string()
        .contains(key));
    data.tensors.remove(key);
    assert!(resolve_projections(&geom, &cfg, &data)
        .unwrap_err()
        .to_string()
        .contains("layer 10 `mlp.experts.down_proj`"));
    let mut data = header("parameter");
    let bad =
        "base_model.model.model.language_model.layers.3.self_attn.indexer.q_proj.lora_A.weight";
    data.tensors
        .insert(bad.into(), data.tensors.values().next().unwrap().clone());
    assert!(resolve_projections(&geom, &cfg, &data)
        .unwrap_err()
        .to_string()
        .contains(bad));
}

#[test]
fn regex_modules_and_nested_peft_expert_wrappers() {
    use QwenLoraProjection::*;
    let geom = geometry();
    let cfg = PeftLoraConfig::from_json_value(&config(
        json!(r".*layers\.39\.self_attn\.(q_proj|v_proj)$"),
        json!([
            "model.layers.2.mlp.experts.down_proj",
            "model.layers.2.mlp.experts.gate_up_proj"
        ]),
    ))
    .unwrap();
    let targets = declared_targets(&geom, &cfg).unwrap();
    assert_eq!(
        targets,
        [
            (39, SelfAttnQProj),
            (39, SelfAttnVProj),
            (2, MlpExpertsGateUpProj),
            (2, MlpExpertsDownProj)
        ]
        .into()
    );
    assert_eq!(
        tensor_projection("mlp.experts", 2, &targets),
        Some(MlpExpertsDownProj)
    );
    assert_eq!(
        tensor_projection("mlp.experts.base_layer", 2, &targets),
        Some(MlpExpertsGateUpProj)
    );
    assert_eq!(
        MlpExpertsGateUpProj.projection_shape(&geom).unwrap(),
        (1024, 2048)
    );

    let mut tensors = BTreeMap::new();
    for (layer, stem, rank_width, input, output) in [
        (2, "mlp.experts", 512, 512, 2048),
        (2, "mlp.experts.base_layer", 512, 2048, 1024),
        (39, "self_attn.q_proj", 2, 2048, 8192),
        (39, "self_attn.v_proj", 2, 2048, 512),
    ] {
        for (role, shape) in [
            ("A", vec![rank_width, input]),
            ("B", vec![output, rank_width]),
        ] {
            tensors.insert(
                format!("base_model.model.model.layers.{layer}.{stem}.lora_{role}.weight"),
                SafetensorsTensorMeta {
                    dtype: SafetensorsDType::BF16,
                    shape,
                    data_offsets: [0, 0],
                },
            );
        }
    }
    let header = SafetensorsHeader {
        header_len: 0,
        file_len: 0,
        metadata: Default::default(),
        tensors,
    };
    assert_eq!(
        resolve_projections(&geom, &cfg, &header).unwrap().0.len(),
        4
    );
}

#[test]
fn snapshot_identity_is_checked_before_allocation() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = PeftLoraConfig::from_json_value(&config(json!(["out_proj"]), Value::Null)).unwrap();
    let spec = LlmAdapterSpec::from_source("adapter");
    let path = tmp.path().join("config.json");
    let src = fixtures().join("candle-q4");
    std::fs::copy(src.join("config.json"), &path).unwrap();
    let sha = stream_sha256_hex(&path).unwrap();
    let marker = tmp.path().join("SOURCE_REVISION.json");
    let original: Value =
        serde_json::from_slice(&std::fs::read(src.join("SOURCE_REVISION.json")).unwrap()).unwrap();
    for (field, value) in [
        ("source_repo", "aimeri/Qwen4-35B-A3B-heretic"),
        ("source_revision", "bad-hash"),
        ("tier", "q8"),
    ] {
        let mut record = original.clone();
        record[field] = json!(value);
        std::fs::write(&marker, record.to_string()).unwrap();
        let err = verify_base(&path, &sha, &spec, &cfg, None).unwrap_err();
        assert!(
            err.to_string().contains(field) && err.to_string().contains(value),
            "{err}"
        );
    }
    let mut bad = cfg.clone();
    bad.base_model_name_or_path = "aimeri/Qwen4-35B-A3B-heretic".into();
    assert!(verify_base(&path, &sha, &spec, &bad, None)
        .unwrap_err()
        .to_string()
        .contains(&bad.base_model_name_or_path));
    let mut raw = config(json!(["out_proj"]), Value::Null);
    raw["revision"] = json!("wrong-revision");
    assert!(PeftLoraConfig::from_json_value(&raw)
        .unwrap_err()
        .to_string()
        .contains("wrong-revision"));
    let wrong_repo = tmp
        .path()
        .join("models--aimeri--Qwen4-35B-A3B-heretic/snapshots")
        .join(BASE_REVISION);
    std::fs::create_dir_all(&wrong_repo).unwrap();
    let p = wrong_repo.join("config.json");
    std::fs::write(&p, OFFICIAL_CONFIG).unwrap();
    let err = verify_base(&p, &stream_sha256_hex(&p).unwrap(), &spec, &cfg, None).unwrap_err();
    assert!(
        err.to_string().contains("aimeri/Qwen4-35B-A3B-heretic"),
        "{err}"
    );
}

/// Write one small, deterministic pair to exercise the public header/digest/load entry.
fn write_one_adapter(dir: &Path, base: &str, in_width: usize, out_width: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let mut cfg = config(
        json!(["model.language_model.layers.3.self_attn.v_proj"]),
        Value::Null,
    );
    cfg["base_model_name_or_path"] = json!(base);
    cfg["revision"] = Value::Null;
    std::fs::write(dir.join("adapter_config.json"), cfg.to_string()).unwrap();
    let stem = "base_model.model.model.language_model.layers.3.self_attn.v_proj";
    let a_bytes = 2 * 2 * in_width;
    let b_bytes = 2 * 2 * out_width;
    let raw = json!({format!("{stem}.lora_A.weight"):{"dtype":"BF16","shape":[2,in_width],"data_offsets":[0,a_bytes]},
        format!("{stem}.lora_B.weight"):{"dtype":"BF16","shape":[out_width,2],"data_offsets":[a_bytes,a_bytes+b_bytes]}});
    let raw = raw.to_string();
    let mut bytes = (raw.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(raw.as_bytes());
    bytes.resize(bytes.len() + a_bytes + b_bytes, 0);
    std::fs::write(dir.join("adapter_model.safetensors"), bytes).unwrap();
}

#[test]
fn prepared_snapshot_uses_common_load_entry_and_requires_actual_weights() {
    let temp = tempfile::tempdir().unwrap();
    write_one_adapter(temp.path(), BASE_MODEL, 2048, 512);
    let request =
        LoadSpec::from_weights_source(crate::WeightsSource::Dir(fixtures().join("mlx-q4")))
            .with_adapter_spec(LlmAdapterSpec::from_source(temp.path().to_str().unwrap()));
    let err = validate_qwen_adapter_load(&request).unwrap_err();
    assert!(err.to_string().contains("model-00001.safetensors"), "{err}");
}

#[test]
#[cfg(feature = "model-inference-proof")]
fn synthetic_proof_verifies_exact_local_source_and_prepared_files() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("base");
    let loaded = temp.path().join("tier");
    let config: Value = serde_json::from_str(include_str!(
        "../../../../../llm/testdata/qwen4/tiny/config.json"
    ))
    .unwrap();
    for (dir, bytes) in [
        (&source, b"source".as_slice()),
        (&loaded, b"tier".as_slice()),
    ] {
        std::fs::create_dir(dir).unwrap();
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }
    let source = std::fs::canonicalize(source).unwrap();
    let (geometry, sha) =
        QwenAdapterGeometry::from_config_path(&loaded.join("config.json")).unwrap();
    let (output, input) = QwenLoraProjection::SelfAttnVProj
        .projection_shape(&geometry)
        .unwrap();
    let adapter = temp.path().join("adapter");
    write_one_adapter(&adapter, source.to_str().unwrap(), input, output);
    write_qwen4_proof_base(&source, &loaded).unwrap();
    let spec = LlmAdapterSpec::from_source(adapter.to_str().unwrap())
        .with_expected_base_model(loaded.join("..").join("base").to_str().unwrap())
        .with_expected_base_config_sha256(sha);
    let request = LoadSpec::from_weights_source(crate::WeightsSource::Dir(loaded.clone()))
        .with_adapter_spec(spec);
    validate_qwen_adapter_load(&request).unwrap().unwrap();
    std::fs::write(loaded.join("model.safetensors"), b"replaced tier").unwrap();
    assert!(validate_qwen_adapter_load(&request)
        .unwrap_err()
        .to_string()
        .contains("loaded_files"));
    std::fs::write(source.join("model.safetensors"), b"replaced source").unwrap();
    assert!(validate_qwen_adapter_load(&request)
        .unwrap_err()
        .to_string()
        .contains("source_files"));
}

#[test]
fn copied_or_replaced_shards_fail_with_valid_provenance() {
    let tmp = tempfile::tempdir().unwrap();
    let folder = tmp
        .path()
        .join("models--SceneWorks--qwen4-35b-a3b-mlx/snapshots")
        .join("bad")
        .join("q4");
    std::fs::create_dir_all(&folder).unwrap();
    let shard = folder.join("model.safetensors");
    std::fs::write(&shard, b"official weights").unwrap();
    let build = Build {
        build: "q4".into(),
        repository: "test".into(),
        revision: "rev".into(),
        files: vec![BuildFile {
            path: "q4/model.safetensors".into(),
            size: 16,
            sha256: stream_sha256_hex(&shard).unwrap(),
        }],
    };
    use crate::seal::{test_full_hash_work_count, ArtifactIdentityAttestation, SourceSeal};
    let attest = || {
        let identity = ArtifactIdentityAttestation::capture(&shard).unwrap();
        let seal = SourceSeal::pin_identity_attested(&shard, &identity).unwrap();
        assert!(seal.content_sha256().is_none());
    };
    attest();
    let initial = test_full_hash_work_count();
    build.verify_weights(&folder, None).unwrap();
    build.verify_weights(&folder, None).unwrap();
    assert_eq!(test_full_hash_work_count() - initial, 1);
    std::fs::write(&shard, b"modified weights").unwrap();
    attest();
    let err = build.verify_weights(&folder, None).unwrap_err();
    assert!(
        err.to_string().contains("model.safetensors") && err.to_string().contains("sha256"),
        "{err}"
    );
}

#[test]
fn a_regex_selecting_an_allowed_projection_and_an_unsupported_module_fails_closed() {
    let temp = tempfile::tempdir().unwrap();
    let bad = "model.language_model.layers.39.self_attn.indexer.index_qk_proj";
    let index = json!({"weight_map":{
        "model.language_model.layers.39.self_attn.q_proj.weight":"model.safetensors",
        format!("{bad}.weight"):"model.safetensors",
        "model.language_model.layers.39.self_attn.o_proj.weight":"model.safetensors",
        "mtp.layers.0.self_attn.o_proj.weight":"model.safetensors",
        "model.visual.blocks.0.attn.qkv.weight":"model.safetensors"
    }});
    std::fs::write(
        temp.path().join("model.safetensors.index.json"),
        index.to_string(),
    )
    .unwrap();
    verify_regex_scope(temp.path(), r".*\.o_proj").unwrap();
    let vision_err = verify_regex_scope(
        temp.path(),
        r"(.*\.o_proj|model\.visual\.blocks\.0\.attn\.qkv)",
    )
    .unwrap_err();
    assert!(vision_err
        .to_string()
        .contains("model.visual.blocks.0.attn.qkv"));
    verify_regex_scope(temp.path(), r".*layers\.39\.self_attn\.(q_proj|v_proj)$").unwrap();
    let err = verify_regex_scope(
        temp.path(),
        r".*layers\.39\.self_attn\.(q_proj|indexer\.index_qk_proj)$",
    )
    .unwrap_err();
    assert!(err.to_string().contains(bad), "{err}");
}

#[test]
fn qwen4_rank_and_alpha_follow_first_matching_peft_regex() {
    let mut raw = config(json!(["layers.39.self_attn.v_proj"]), Value::Null);
    let root = r"^model\.language_model\.layers\.39\.self_attn\.(q_proj|v_proj)";
    // The short key sorts last in a BTreeMap, but PEFT selects it first. The
    // anchored regex in the other map must match the actual unwrapped model name.
    raw["rank_pattern"] = json!({"v_proj":3,root:11});
    raw["alpha_pattern"] = json!({root:12,"v_proj":21});
    let cfg = PeftLoraConfig::from_json_value(&raw).unwrap();
    let mut data = header("parameter");
    data.tensors.clear();
    for (role, shape) in [("A", vec![3, 2048]), ("B", vec![512, 3])] {
        data.tensors.insert(format!("base_model.model.model.language_model.layers.39.self_attn.v_proj.lora_{role}.weight"),
            SafetensorsTensorMeta{dtype:SafetensorsDType::BF16,shape,data_offsets:[0,0]});
    }
    let p = resolve_projections(&geometry(), &cfg, &data).unwrap().0;
    assert_eq!((p[0].rank, p[0].lora_alpha, p[0].scale), (3, 12.0, 4.0));
}

#[test]
fn adapter_digest_reuses_unchanged_content_and_stops_on_cancellation() {
    use crate::seal::{test_full_hash_work_count, ArtifactIdentityAttestation, SourceSeal};
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("adapter_model.safetensors");
    std::fs::write(&path, b"adapter bytes").unwrap();
    let source = ArtifactIdentityAttestation::capture(&path).unwrap();
    SourceSeal::pin_identity_attested(&path, &source).unwrap();
    let cancel = crate::CancelFlag::new();
    cancel.cancel();
    let canceled = LoadSpec::default().with_cancel(cancel);
    let initial = test_full_hash_work_count();
    assert!(matches!(
        verified_digest(&path, Some(&canceled)),
        Err(Error::Canceled)
    ));
    assert_eq!(test_full_hash_work_count(), initial);
    let expected = stream_sha256_hex(&path).unwrap();
    assert_eq!(verified_digest(&path, None).unwrap(), expected);
    assert_eq!(verified_digest(&path, None).unwrap(), expected);
    assert_eq!(test_full_hash_work_count() - initial, 1);
    let request = canceled.with_adapter_spec(LlmAdapterSpec::from_source("unopened"));
    assert!(matches!(
        validate_qwen_adapter_load(&request),
        Err(Error::Canceled)
    ));
}

#[test]
fn dense_geometry_preserves_original_wire_fields() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/reference/qwen38/config.json");
    let geom = QwenAdapterGeometry::from_config_path(&path).unwrap().0;
    let wire = serde_json::to_value(geom).unwrap();
    assert!(wire.get("num_experts").is_none() && wire.get("moe_intermediate_size").is_none());
}
