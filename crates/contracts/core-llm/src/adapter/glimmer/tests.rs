use super::*;
use crate::training::{
    peft_export::write_glimmer_peft_adapter, LoraTrainingSpec, PeftTensorPayload,
};
use serde_json::json;
use std::fs;

fn fixture(kind: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../llm/testdata/glimmer/peft")
        .join(kind)
}

fn config() -> Value {
    serde_json::from_slice(&fs::read(fixture("bf16").join("adapter_config.json")).unwrap()).unwrap()
}

fn spec(kind: &str) -> LlmAdapterSpec {
    LlmAdapterSpec::from_source(fixture(kind).to_str().unwrap())
}

fn publisher_sha(variant: Variant) -> &'static str {
    variant.build().unwrap().digest("config.json").unwrap()
}

#[test]
fn all_logical_targets_match_publisher_headers_and_peft_scope() {
    let cfg = model::Config::parse(
        &serde_json::from_str(include_str!("../../glimmer/config.json")).unwrap(),
    )
    .unwrap();
    let tensors = cfg.tensors();
    let resolve = |modules| {
        let mut c = config();
        c["target_modules"] = modules;
        Variant::Bf16.declared_targets(&PeftLoraConfig::from_json_value(&c)?)
    };
    let targets = resolve(json!(Projection::ALL.map(Projection::peft_suffix))).unwrap();
    assert_eq!(targets.len(), 416);
    for (layer, p) in targets {
        let key = format!(
            "model.language_model.layers.{layer}.{}.weight",
            p.peft_suffix()
        );
        let (out, input) = p.shape();
        assert_eq!(tensors[&key], ("BF16".into(), vec![out, input]));
    }
    assert_eq!(resolve(json!(["gate_proj"])).unwrap().len(), 104);
    assert_eq!(resolve(json!(["self_attn.gate_proj"])).unwrap().len(), 52);
    assert_eq!(
        resolve(json!(
            r"model\.language_model\.layers\.[0-9]+\.self_attn\.q_proj"
        ))
        .unwrap()
        .len(),
        52
    );
    for bad in [
        json!(["q_proj"]),
        json!(["k_proj"]),
        json!(["v_proj"]),
        json!(["self_attn.output_gate_proj"]),
        json!(["self_attn.q_proj", "lm_head"]),
        json!(["self_attn.q_proj", "foreign"]),
        json!(["o_proj", "o_proj"]),
        json!(["layers.52.self_attn.o_proj"]),
        json!(r".*\.q_proj"),
        json!(r".*\.o_proj|model\.vision_projection"),
        json!(r".*\.o_proj|model\.language_model\.layers"),
        json!("("),
    ] {
        assert!(resolve(bad.clone()).is_err(), "{bad}");
    }
}

#[test]
fn three_exact_peft_sources_and_qad_admission_are_distinct() {
    let mut digests = BTreeSet::new();
    let mut tensors = BTreeSet::new();
    for (kind, variant) in [
        ("bf16", Variant::Bf16),
        ("int4", Variant::Int4),
        ("nvfp4", Variant::Nvfp4),
    ] {
        let b = variant.build().unwrap();
        let sha = publisher_sha(variant);
        let digest = b.reference_adapter_digest.as_deref().unwrap();
        let spec = spec(kind)
            .with_expected_digest(digest)
            .with_expected_base_config_sha256(sha)
            .with_expected_base_model(variant.origin().repository());
        probe_adapter(&spec, variant).unwrap();
        let alternate = spec.clone().with_expected_digest("a".repeat(64));
        assert!(probe_adapter(&alternate, variant).is_err());
        let adapter = resolve_adapter(&spec, variant, sha, None).unwrap();
        assert!(digests.insert(adapter.identity.adapter_digest.clone()));
        assert!(tensors.insert(adapter.identity.weights_sha256.clone()));
        assert_eq!(adapter.identity.adapter_digest, digest);
        assert_eq!(adapter.identity.mapped_projection_count, 8);
        assert_eq!(adapter.identity.tensor_count, 16);
        assert_eq!(
            adapter
                .projections
                .iter()
                .map(|p| p.projection)
                .collect::<BTreeSet<_>>(),
            BTreeSet::from(Projection::ALL)
        );
        for p in adapter.projections {
            assert_eq!(p.dtype, SafetensorsDType::F32);
            let rank = if p.projection == Projection::SelfAttnGateProj {
                2
            } else {
                1
            };
            let alpha = if p.projection == Projection::MlpGateProj {
                3.0
            } else {
                2.0
            };
            assert_eq!(p.rank, rank);
            assert_eq!(p.lora_alpha, alpha);
            assert_eq!(p.scale, alpha / (rank as f64).sqrt());
        }
        let permitted = variant == Variant::Bf16 || model::qualification::has_adapter(variant);
        assert_eq!(check_pairing(variant, digest).is_ok(), permitted);
        for other in [Variant::Bf16, Variant::Int4, Variant::Nvfp4] {
            if other != variant {
                assert!(resolve_adapter(
                    &LlmAdapterSpec::from_source(&spec.source),
                    other,
                    publisher_sha(other),
                    None
                )
                .is_err());
                if other != Variant::Bf16 {
                    assert!(check_pairing(other, digest).is_err());
                }
            }
        }
        for bad in [
            spec.clone()
                .with_expected_digest(format!("sha256:{}", "0".repeat(64))),
            spec.clone()
                .with_expected_base_config_sha256("0".repeat(64)),
            spec.clone().with_expected_base_model("Qwen/Qwen4-35B-A3B"),
        ] {
            assert!(resolve_adapter(&bad, variant, sha, None).is_err());
        }
    }
}

#[test]
fn strict_config_and_tensor_validation_refuse_partial_or_foreign_inputs() {
    let c = config();
    let cfg = PeftLoraConfig::from_json_value(&c).unwrap();
    assert!(PeftLoraConfig::parse(&c, Some(Family::QwenDense)).is_err());
    assert!(PeftLoraConfig::parse(&c, Some(Family::Qwen4)).is_err());
    for (field, value) in [
        ("peft_version", json!("bogus")),
        ("peft_version", Value::Null),
        ("scaling_mode", json!("foreign")),
        ("unrecognized", Value::Null),
        ("init_lora_weights", json!("Orthogonal")),
        ("init_lora_weights", json!("orthogonal")),
        ("revision", Value::Null),
        ("revision", json!(Tier::Nvfp4.revision())),
        ("base_model_name_or_path", json!("foreign")),
        ("use_dora", json!(true)),
        ("modules_to_save", json!(["embed_tokens"])),
        ("target_parameters", json!(["gate_proj"])),
        ("task_type", json!("SEQ_CLS")),
        ("lora_dropout", json!(-0.5)),
        ("rank_pattern", json!({" gate_proj":1})),
        ("rank_pattern", json!({"gate_proj":0})),
    ] {
        let mut bad = c.clone();
        bad[field] = value;
        assert!(
            PeftLoraConfig::parse(&bad, Some(Family::Glimmer)).is_err(),
            "{field}"
        );
    }
    let raw = c.to_string().replacen('{', r#"{"revis\u0069on":"bad","#, 1);
    assert!(PeftLoraConfig::from_json_str(&raw).is_err());
    let raw = c
        .to_string()
        .replace(r#""rank_pattern":{"#, r#""rank_pattern":{"a":1,"a":2,"#);
    assert!(PeftLoraConfig::from_json_str(&raw).is_err());

    let h = inspect_header(&fixture("bf16").join("adapter_model.safetensors"), true).unwrap();
    let key = h.tensors.keys().next().unwrap().clone();
    for new_key in [
        key.replace(".layers.0.", ".layers.00."),
        key.replace(".layers.0.", ".layers.52."),
        key.replace("base_model.model.", ""),
        key.replace("language_model", "vision_tower"),
        key.replace(".weight", ".default.weight"),
        key.replace("gate_proj", "output_gate_proj"),
    ] {
        let mut bad = h.clone();
        let entry = bad.tensors.remove(&key).unwrap();
        bad.tensors.insert(new_key.clone(), entry);
        assert!(
            resolve_projections(&Variant::Bf16, &cfg, &bad).is_err(),
            "{new_key}"
        );
    }
    for mutate in 0..5 {
        let mut bad = h.clone();
        match mutate {
            0 => {
                bad.tensors.remove(&key);
            }
            1 => {
                bad.tensors
                    .retain(|name, _| !name.contains("self_attn.gate_proj"));
            }
            2 => bad.tensors.get_mut(&key).unwrap().shape.reverse(),
            3 => bad.tensors.get_mut(&key).unwrap().dtype = SafetensorsDType::F16,
            _ => {
                bad.metadata.insert("format".into(), "tf".into());
            }
        }
        assert!(resolve_projections(&Variant::Bf16, &cfg, &bad).is_err());
    }
    for field in ["alpha_pattern", "rank_pattern"] {
        let mut bad = c.clone();
        bad[field]["not_a_projection"] = json!(7);
        let parsed = PeftLoraConfig::from_json_value(&bad).unwrap();
        assert!(resolve_projections(&Variant::Bf16, &parsed, &h).is_err());
    }
}

#[test]
fn strict_header_checks_raw_duplicates_gaps_and_unreferenced_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("raw.safetensors");
    let entry = r#""key":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
    for (body, size) in [
        (format!("{entry},{entry}"), 4),
        (entry.replace(r#""shape":"#, r#""shape":[2],"shape":"#), 4),
        (entry.replace("[0,4]", "[1,5]"), 5),
        (entry.to_owned(), 5),
    ] {
        let raw = format!("{{{body}}}");
        let mut bytes = (raw.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(raw.as_bytes());
        bytes.extend(vec![0; size]);
        fs::write(&file, bytes).unwrap();
        assert!(inspect_safetensors_header(&file).is_ok());
        assert!(inspect_header(&file, true).is_err());
    }
}

// Synthetic trusted manifests exercise the real verifier with small files.
// Only this test module constructs them. The public path uses OFFICIAL.
fn snapshot(root: &Path, variant: Variant, receipt: Option<Value>) -> (base::Build, LoadSpec) {
    snapshot_with_index(
        root,
        variant,
        receipt,
        br#"{"weight_map":{"weight":"model.safetensors"}}"#,
    )
}

fn snapshot_with_index(
    root: &Path,
    variant: Variant,
    receipt: Option<Value>,
    index: &[u8],
) -> (base::Build, LoadSpec) {
    let mut files = Vec::new();
    let mut add = |path: &str, data: &[u8]| {
        fs::write(root.join(path), data).unwrap();
        files.push(
            json!({"path":path,"size":data.len(),"sha256":format!("{:x}",Sha256::digest(data))}),
        );
    };
    add("config.json", include_bytes!("../../glimmer/config.json"));
    add("model.safetensors.index.json", index);
    add("model.safetensors", b"test payload");
    if let Some(v) = receipt {
        add("SOURCE_REVISION.json", &serde_json::to_vec(&v).unwrap());
    }
    let build = serde_json::from_value(json!({
        "build":variant, "repository":variant.origin().repository(),
        "revision":variant.origin().revision(), "files":files,
    }))
    .unwrap();
    (build, LoadSpec::dense(root.to_str().unwrap()))
}

#[test]
fn glimmer_source_plan_reuses_verified_adapter_geometry_and_sealed_shard_paths() {
    use crate::glimmer::source::{Header, Kv, Mode, Plan, Weights};
    use crate::DecodeBackend::Mlx;
    let tmp = tempfile::tempdir().unwrap();
    let mut raw: Value = serde_json::from_str(include_str!("../../glimmer/config.json")).unwrap();
    let tensors = model::Config::parse(&raw).unwrap().tensors();
    let index = tensors
        .keys()
        .map(|key| (key.clone(), json!("model.safetensors")))
        .collect::<serde_json::Map<_, _>>();
    let (build, load) = snapshot_with_index(
        tmp.path(),
        Variant::Bf16,
        None,
        &serde_json::to_vec(&json!({"weight_map":index})).unwrap(),
    );
    let base = build.verify(&load).unwrap();
    let adapter = validate_peft_dir_for_base(&fixture("bf16"), &base).unwrap();
    let shard = adapter.geometry.shards().next().unwrap();
    let mut entries = tensors
        .iter()
        .map(|(name, (dtype, shape))| Header {
            shard,
            name,
            dtype,
            shape,
            bytes: 2 * shape.iter().product::<usize>() as u64,
        })
        .collect::<Vec<_>>();
    let bind = |raw: &Value, entries: &[Header<'_>]| {
        Plan::new(&adapter.geometry, raw, Mlx, None, entries, |_| {
            panic!("unexpected scalar read")
        })
    };
    let plan = bind(&raw, &entries).unwrap();
    assert_eq!(plan.mode(), Mode::Bf16);
    assert!(matches!(plan.weights(), Weights::Bf16));
    assert_eq!(plan.layout().payload_bytes(), 59_553_253_376);
    assert_eq!(plan.cache(0, 4095).unwrap(), (Kv::Bf16, 2048..4096));
    assert_eq!(plan.cache(3, 4095).unwrap(), (Kv::Bf16, 0..4096));
    assert!(plan.cache(52, 0).is_err());
    assert!(plan.cache(3, model::MAX_POSITION_EMBEDDINGS).is_err());
    let first = entries[0];
    for bad in [
        entries[1],
        Header { bytes: 0, ..first },
        Header {
            shard: Path::new("/foreign/model.safetensors"),
            ..first
        },
    ] {
        entries[0] = bad;
        assert!(bind(&raw, &entries).is_err());
    }
    entries[0] = first;
    raw["quantization"] = json!({"bits":8,"group_size":64});
    assert!(bind(&raw, &entries).is_err());
    fs::write(shard, b"changed").unwrap();
    assert!(plan.base().ensure_unchanged().is_err());
}

#[test]
fn glimmer_policy_observation_requires_unchanged_seals_and_exact_generation_date() {
    use crate::{
        glimmer::Chat, observe_glimmer_policy_base_for_chat, TemplateIdentity, TrainingBaseFamily,
    };
    let tmp = tempfile::tempdir().unwrap();
    let (build, load) = snapshot(tmp.path(), Variant::Bf16, None);
    let base = build.verify(&load).unwrap();
    assert!(crate::observe_snapshot_policy_base(
        tmp.path(),
        base.repository(),
        TrainingBaseFamily::Glimmer,
        false
    )
    .is_none());
    let chat = crate::template::with_template_clock(1_788_307_200, Chat::new);
    let observed = crate::template::with_template_clock(0, || {
        observe_glimmer_policy_base_for_chat(&base, &chat)
    })
    .unwrap();
    let template = TemplateIdentity::official_glimmer("2026-09-02").unwrap();
    let policy = observed
        .to_policy_identity(None, None, Some(&template))
        .unwrap();
    assert_eq!(policy.template.glimmer_date().unwrap(), "2026-09-02");
    assert_eq!(policy.base_family, TrainingBaseFamily::Glimmer);
    let tokenizer = crate::Tokenizer::from_json(include_str!(
        "../../../../../llm/testdata/glimmer/tokenizer_subset.json"
    ))
    .unwrap();
    let mut req = crate::TextLlmRequest::new(vec![crate::Message::user("HelloWorld 👋")], 1);
    let original = chat.encode(&req, &tokenizer).unwrap().ids;
    req.policy_trace_context = Some(crate::PolicyTraceContext {
        template: Some(template.clone()),
        ..Default::default()
    });
    crate::template::with_template_clock(1_788_393_600, || {
        assert_eq!(Chat::new().date(), "2026-09-03");
        let resumed = Chat::for_request(&req).unwrap();
        assert_eq!(resumed.encode(&req, &tokenizer).unwrap().ids, original);
        assert_eq!(
            observe_glimmer_policy_base_for_chat(&base, &resumed).unwrap(),
            observed
        );
    });
    let mut foreign = template.clone();
    foreign.renderer_id.push_str("-foreign");
    req.policy_trace_context.as_mut().unwrap().template = Some(foreign);
    assert!(Chat::for_request(&req).is_err());
    assert!(Chat::with_date("20260902").is_err());
    let stale = TemplateIdentity::official_glimmer("2026-09-01").unwrap();
    assert!(observed
        .to_policy_identity(None, None, Some(&stale))
        .is_none());
    fs::write(tmp.path().join("model.safetensors"), b"changed").unwrap();
    assert!(crate::observe_glimmer_policy_base(&base).is_none());
}

#[test]
fn q8_requires_matching_source_backend_and_sealed_receipt_and_shards() {
    let source = Variant::Bf16.build().unwrap();
    for (v, backend) in [(Variant::MlxQ8, "mlx"), (Variant::CandleQ8, "candle")] {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let receipt = json!({
            "source_repo": Tier::Bf16.repository(), "source_revision": Tier::Bf16.revision(),
            "source_config_sha256": source.digest("config.json").unwrap(),
            "source_index_sha256":source.digest("model.safetensors.index.json").unwrap(),
            "tier":"q8","backend":backend,
        });
        for field in [
            "source_repo",
            "source_revision",
            "source_config_sha256",
            "source_index_sha256",
            "tier",
            "backend",
        ] {
            let mut bad = receipt.clone();
            bad[field] = json!("wrong");
            let (build, load) = snapshot(root, v, Some(bad));
            assert!(build.verify(&load).is_err(), "{field}");
        }
        let (build, load) = snapshot(root, v, Some(receipt));
        let base = build.verify(&load).unwrap();
        // Native loading additionally requires the requested backend and
        // a sealed precision map beyond the adapter's origin checks.
        let opposite = if v == Variant::MlxQ8 {
            Variant::CandleQ8
        } else {
            Variant::MlxQ8
        };
        for (expected, field) in [(opposite, "backend"), (v, "PRECISION.json")] {
            let err = crate::glimmer::q8::Plan::new(&base, expected, []).unwrap_err();
            assert!(
                matches!(err, Error::Load(ref message) if message.contains(field)),
                "{err}"
            );
        }
        assert!(crate::observe_glimmer_policy_base(&base).is_none());
        let adapter = validate_peft_dir_for_base(&fixture("bf16"), &base).unwrap();
        assert_eq!(adapter.geometry.variant(), v);
        assert_eq!(adapter.geometry.origin(), Tier::Bf16);
        assert_eq!(adapter.geometry.shards().count(), 1);
        assert_eq!(adapter.geometry.config_sha256(), base.config_sha256());
        assert!(validate_peft_dir_for_base(&fixture("int4"), &base).is_err());
        assert!(verify_base(&load, v).is_err()); // no arbitrary local manifest admission
        fs::write(root.join("extra.safetensors"), b"extra").unwrap();
        assert!(build.verify(&load).is_err());
        fs::remove_file(root.join("extra.safetensors")).unwrap();
        for name in [
            "config.json",
            "model.safetensors.index.json",
            "model.safetensors",
            "SOURCE_REVISION.json",
        ] {
            let path = root.join(name);
            let original = fs::read(&path).unwrap();
            let mut changed = original.clone();
            changed[0] ^= 1;
            fs::write(&path, changed).unwrap();
            assert!(build.verify(&load).is_err(), "{name}");
            assert!(adapter.geometry.ensure_unchanged().is_err());
            fs::write(path, original).unwrap();
        }
    }
}

#[test]
fn public_load_refuses_fake_snapshot_quantization_and_cancellation() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp
        .path()
        .join("models--meta-models--Muse-Glimmer-1.5-30B/snapshots")
        .join(Tier::Bf16.revision());
    fs::create_dir_all(&root).unwrap();
    let (_, load) = snapshot(&root, Variant::Bf16, None);
    let mut load = load.with_adapter_spec(spec("bf16"));
    assert!(validate_adapter_load(&load, Variant::Bf16).is_err());
    load.quantize = Some(Quantize::Q8);
    assert!(matches!(
        validate_adapter_load(&load, Variant::Bf16),
        Err(Error::Unsupported(_))
    ));
    let flag = crate::CancelFlag::new();
    flag.cancel();
    assert!(matches!(
        validate_adapter_load(&load.with_cancel(flag), Variant::Bf16),
        Err(Error::Canceled)
    ));
}

fn payloads(
    dir: &Path,
    projections: &[ResolvedLoraProjection<Projection>],
) -> Vec<PeftTensorPayload<Projection>> {
    let file = dir.join("adapter_model.safetensors");
    let raw = fs::read(&file).unwrap();
    let header = inspect_header(&file, true).unwrap();
    let bytes = |key: &str| {
        let [start, end] = header.tensors[key].data_offsets;
        let offset = 8 + header.header_len;
        raw[(start + offset) as usize..(end + offset) as usize].to_vec()
    };
    projections
        .iter()
        .map(|p| PeftTensorPayload {
            layer: p.layer,
            projection: p.projection,
            dtype: p.dtype,
            rank: p.rank,
            in_features: p.in_features,
            out_features: p.out_features,
            lora_a_bytes: bytes(&p.lora_a_key),
            lora_b_bytes: bytes(&p.lora_b_key),
        })
        .collect()
}

#[test]
fn independent_peft_payloads_round_trip_native_export_and_sealed_reload() {
    let tmp = tempfile::tempdir().unwrap();
    let (build, load) = snapshot(tmp.path(), Variant::Bf16, None);
    let base = build.verify(&load).unwrap();
    let reference = validate_peft_dir_for_base(&fixture("bf16"), &base).unwrap();
    let cfg = PeftLoraConfig::from_json_value(&config()).unwrap();
    let lora = LoraTrainingSpec {
        rank: cfg.r,
        alpha: cfg.lora_alpha,
        use_rslora: cfg.use_rslora,
        init_seed: 0,
        target_modules: reference
            .projections
            .iter()
            .map(|p| {
                format!(
                    "model.language_model.layers.{}.{}",
                    p.layer,
                    p.projection.peft_suffix()
                )
            })
            .collect(),
        target_parameters: Vec::new(),
        rank_pattern: cfg.rank_pattern,
        alpha_pattern: cfg.alpha_pattern,
    };
    let targets = lora.resolve_glimmer_target_specs().unwrap();
    assert_eq!(targets.len(), reference.projections.len());
    for target in targets {
        let expected = reference
            .projections
            .iter()
            .find(|p| p.lora_a_key == target.lora_a_key)
            .unwrap();
        assert_eq!(target.lora_b_key, expected.lora_b_key);
        assert_eq!(target.projection, expected.projection);
        assert_eq!(target.layer, expected.layer);
        assert_eq!(target.rank, expected.rank);
        assert_eq!(target.alpha, expected.lora_alpha);
        assert_eq!(target.scale, expected.scale);
        assert_eq!(target.in_features, expected.in_features);
        assert_eq!(target.out_features, expected.out_features);
    }
    let data = payloads(&fixture("bf16"), &reference.projections);
    let dest = tmp.path().join("native");
    assert!(write_glimmer_peft_adapter(&dest, &lora, &data[1..]).is_err());
    assert!(!dest.exists());
    let receipt = write_glimmer_peft_adapter(&dest, &lora, &data).unwrap();
    assert_eq!(fs::read_dir(&dest).unwrap().count(), 2);
    let reloaded = validate_peft_dir_for_base(&dest, &base).unwrap();
    assert_eq!(reloaded.identity.adapter_digest, receipt.adapter_digest);
    assert_eq!(reloaded.identity.config_sha256, receipt.config_sha256);
    assert_eq!(reloaded.identity.weights_sha256, receipt.weights_sha256);
    assert_eq!(reloaded.projections, reference.projections);
    assert_eq!(payloads(&dest, &reloaded.projections), data);
    assert_eq!(reloaded.geometry.origin(), Tier::Bf16);
    assert_eq!(reloaded.geometry.shards().count(), 1);
    assert!(write_glimmer_peft_adapter(&dest, &lora, &data).is_err());
    fs::write(dest.join("adapter_config.json"), "{}").unwrap();
    assert!(reloaded.geometry.ensure_unchanged().is_err());
    assert!(validate_peft_dir_for_base(&dest, &base).is_err());
}

#[test]
fn orthogonal_checks_the_effective_rank_of_every_projection() {
    let mut c = config();
    c["init_lora_weights"] = json!("orthogonal");
    c["r"] = json!(2);
    c["rank_pattern"] = json!({"self_attn.gate_proj":3});
    assert!(PeftLoraConfig::from_json_value(&c).is_err());
    c["r"] = json!(1);
    c["rank_pattern"] = json!({".*":2});
    PeftLoraConfig::from_json_value(&c).unwrap();
}

#[test]
fn relative_adapter_returns_the_absolute_paths_of_its_seals() {
    let tmp = tempfile::tempdir().unwrap();
    let (build, load) = snapshot(tmp.path(), Variant::Bf16, None);
    let base = build.verify(&load).unwrap();
    let relative = Path::new("../../llm/testdata/glimmer/peft/bf16");
    let adapter = validate_peft_dir_for_base(relative, &base).unwrap();
    let seals = adapter.geometry.adapter.as_ref().unwrap();
    assert!(adapter.weights_path.is_absolute() && adapter.config_path.is_absolute());
    assert_eq!(adapter.config_path, seals[0].loader_path());
    assert_eq!(adapter.weights_path, seals[1].loader_path());
}

#[test]
fn glimmer_training_checkpoint_matches_python_and_resumes_only_committed_exports() {
    use crate::training::{glimmer_tests::fixture as read, *};
    let job: NativeTrainingJobSpec = read("grpo_job");
    let bundle: RolloutInterchangeBundle = read("rollout");
    let expected: Value = read("checkpoint");
    let state: ResumeState = serde_json::from_value(expected["state"].clone()).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let (build, load) = snapshot(tmp.path(), Variant::Bf16, None);
    let base = build.verify(&load).unwrap();
    job.base.validate_against_glimmer(&base).unwrap();
    let reference = validate_peft_dir_for_base(&fixture("bf16"), &base).unwrap();
    assert_eq!(
        bundle.episodes[0].policy.adapter_digest.as_ref(),
        Some(&reference.identity.adapter_digest)
    );
    let data = payloads(&fixture("bf16"), &reference.projections);
    let peft = tmp.path().join("adapter");
    let receipt = write_glimmer_peft_adapter(&peft, &job.lora, &data).unwrap();
    assert_eq!(receipt.config_sha256, state.peft_config_sha256);
    assert_eq!(receipt.weights_sha256, state.peft_weights_sha256);
    assert_eq!(receipt.adapter_digest, state.adapter_digest);
    let reloaded = validate_peft_dir_for_base(&peft, &base).unwrap();
    assert_eq!(reloaded.projections, reference.projections);
    let mut masters = std::collections::BTreeMap::new();
    let mut moments = Vec::new();
    let mut shapes = std::collections::BTreeMap::new();
    for (target, payload) in reloaded.projections.iter().zip(&data) {
        for (name, raw, shape) in [
            (
                &target.lora_a_key,
                &payload.lora_a_bytes,
                vec![target.rank as usize, target.in_features],
            ),
            (
                &target.lora_b_key,
                &payload.lora_b_bytes,
                vec![target.out_features, target.rank as usize],
            ),
        ] {
            let values: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            moments.push(AdamWMomentEntry {
                param_key: name.clone(),
                shape: shape.clone(),
                m: vec![-0.125; values.len()],
                v: vec![0.25; values.len()],
            });
            shapes.insert(name.clone(), shape);
            masters.insert(name.clone(), values);
        }
    }
    let bytes =
        encode_adamw_state_with_master_params_safetensors(1, &moments, Some(&masters)).unwrap();
    assert_eq!(sha256_bytes_hex(&bytes), expected["optimizer_sha256"]);
    let mut rng = TrainingRngCursor::new(job.seed);
    rng.next_u64();
    rng.set_step_cursor(1);
    let input = ResumeWriteInput {
        step: 1,
        optimizer_step: 1,
        rng_state: rng.state(),
        metrics: state.metrics.clone(),
        policy_state: serde_json::from_value(expected["policy_state"].clone()).unwrap(),
        optimizer_state_safetensors: bytes,
    };
    let resume = tmp.path().join("resume");
    let mut wrong = job.clone();
    wrong.lora.use_rslora = false;
    assert!(matches!(
        write_committed_resume(&resume, &wrong, &receipt, &input),
        Err(TrainingContractError::ConflictingAdapterDigest { .. })
    ));
    let checkpoint = write_committed_resume(&resume, &job, &receipt, &input).unwrap();
    assert_eq!(checkpoint.checkpoint_digest, expected["checkpoint_digest"]);
    let read_back = read_and_validate_resume_with_pins(
        &resume,
        &job,
        Some(&checkpoint.checkpoint_digest),
        Some(&receipt.adapter_digest),
    )
    .unwrap();
    assert_eq!(read_back.state, state);
    let initial = &bundle.episodes[0].policy.policy_version;
    validate_grpo_resume_invariants(&read_back, &job, initial).unwrap();
    assert!(validate_grpo_resume_invariants(&read_back, &job, "stale").is_err());
    assert_eq!(
        verify_resume_peft_binding(&peft, &read_back).unwrap(),
        receipt
    );
    assert_eq!(
        TrainingRngCursor::from_resume(&read_back.state.rng_state)
            .unwrap()
            .next_u64(),
        rng.next_u64()
    );
    let stored = fs::read(resume.join(RESUME_OPTIMIZER_FILENAME)).unwrap();
    let decoded = decode_adamw_state_safetensors(&stored, &shapes, Some(1)).unwrap();
    assert_eq!(decoded.master_params.as_ref(), Some(&masters));
    for moment in &moments {
        assert_eq!(decoded.moments[&moment.param_key], *moment);
    }
    assert!(decode_adamw_state_safetensors(&stored, &shapes, Some(2)).is_err());
    assert!(read_and_validate_resume(&resume, &wrong).is_err());
    let cancelled = tmp.path().join("cancelled");
    write_cancelled_resume(&cancelled, &job, &receipt, &input).unwrap();
    assert!(matches!(
        read_and_validate_resume(&cancelled, &job),
        Err(TrainingContractError::NonResumableCheckpointStatus { .. })
    ));
    fs::remove_file(resume.join(RESUME_COMPLETE_FILENAME)).unwrap();
    assert!(matches!(
        read_and_validate_resume(&resume, &job),
        Err(TrainingContractError::IncompleteCheckpoint { .. })
    ));
}

#[test]
fn metadata_probe_rejects_truncated_factors_and_unpinned_qad_substitution() {
    for (tier, variant) in [
        ("bf16", Variant::Bf16),
        ("int4", Variant::Int4),
        ("nvfp4", Variant::Nvfp4),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        fs::copy(
            fixture(tier).join("adapter_config.json"),
            tmp.path().join("adapter_config.json"),
        )
        .unwrap();
        let path = tmp.path().join("adapter_model.safetensors");
        let spec = LlmAdapterSpec::from_source(tmp.path().display().to_string());
        let mut bytes = fs::read(fixture(tier).join("adapter_model.safetensors")).unwrap();
        for data in [b"junk".as_slice(), &bytes[..bytes.len() - 1]] {
            fs::write(&path, data).unwrap();
            assert!(probe_adapter(&spec, variant).is_err());
        }
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert_eq!(
            probe_adapter(&spec, variant).is_ok(),
            variant == Variant::Bf16
        );
        let pinned = spec.with_expected_digest(variant.reference_adapter().unwrap());
        assert!(probe_adapter(&pinned, variant).is_err());
    }
}

/// Every rank and alpha of the generated adapter resolves as section 4 of `nvfp4_lora_layers_v1.md`
/// says. Python writes the same file (`scripts/tests/test_glimmer_nvfp4_lora_native.py`).
#[test]
fn the_layer_check_adapter_resolves_to_its_registered_ranks() {
    let raw = include_str!("nvfp4_layer_check_config.json");
    let cfg = PeftLoraConfig::from_json_value(&serde_json::from_str(raw).unwrap()).unwrap();
    let targets = Variant::Nvfp4.declared_targets(&cfg).unwrap();
    assert_eq!(targets.len(), 416);
    let resolved = cfg
        .resolve_rank_and_alpha_for_targets(true, &targets)
        .unwrap();
    let classes = [(2, 3.), (2, 5.), (4, 3.), (8, 5.), (16, 3.)];
    for target in targets {
        let (layer, projection) = target;
        let place = match projection {
            Projection::SelfAttnQProj => 0,
            Projection::SelfAttnKProj => 1,
            Projection::SelfAttnVProj => 2,
            Projection::SelfAttnGateProj => 3,
            Projection::SelfAttnOProj => 4,
            Projection::MlpGateProj | Projection::MlpUpProj | Projection::MlpDownProj => 0,
        };
        assert_eq!(
            resolved[&target],
            classes[(layer + place) % 5],
            "{target:?}"
        );
    }
}

/// The product refuses the generated adapters. A proof build admits each only under the guard, and
/// only for the base that it was generated for.
#[test]
fn the_layer_check_adapter_needs_its_guard() {
    let generated = [
        (
            Variant::Nvfp4,
            "sha256:e8b3aecc0ea8f9db57f7528bbe842eb041574c968c930e302f81b4b41408490f",
        ),
        (
            Variant::Int4,
            "sha256:a4375ef9ad289da0e96b9c7e105254ae658e2823f0a2a64b71fa4f767a54f027",
        ),
    ];
    for (variant, digest) in generated {
        assert!(check_pairing(variant, digest).is_err());
    }
    #[cfg(feature = "model-inference-proof")]
    {
        assert_eq!(
            [
                layer_check::ADAPTER_DIGEST,
                layer_check::INT4_ADAPTER_DIGEST
            ],
            generated.map(|(_, digest)| digest)
        );
        let admission = layer_check::admit();
        for (variant, digest) in generated {
            assert!(check_pairing(variant, digest).is_ok());
            assert!(check_pairing(variant, &format!("sha256:{}", "a".repeat(64))).is_err());
        }
        assert!(check_pairing(Variant::Int4, generated[0].1).is_err());
        assert!(check_pairing(Variant::Nvfp4, generated[1].1).is_err());
        drop(admission);
        for (variant, digest) in generated {
            assert!(check_pairing(variant, digest).is_err());
        }
    }
}
