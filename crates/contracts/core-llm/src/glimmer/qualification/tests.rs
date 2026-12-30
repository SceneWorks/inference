use super::*;
use serde_json::json;

fn inventory(rows: Vec<Value>) -> Value {
    let mut doc: Value = serde_json::from_str(EVIDENCE).unwrap();
    doc["qualifications"] = Value::Array(rows);
    doc
}

// Synthetic input to the private parser only. Never mutate or provision
// evidence in a release or grant serving from a caller-supplied document.
fn row(backend: &str, build: Variant, mode: &str, draft: bool, adapter: bool) -> Value {
    let coord = json!({"source_sha":"1".repeat(40),"run_id":1,"run_attempt":2,"artifact_id":3,"artifact_sha256":"2".repeat(64)});
    let mut link = coord.clone();
    link["receipt_sha256"] = json!("3".repeat(64));
    let mut proofs = json!({"native":link});
    if build != Variant::Bf16 {
        let policy = if backend == "mlx" && build == Variant::MlxQ8 {
            "glimmer-quant-native-mlx-nax-q8-staged-v3"
        } else if backend == "mlx" {
            "glimmer-quant-native-mlx-nax-staged-v1"
        } else {
            "glimmer-quant-native-gpu0-v1"
        };
        proofs["native"]["request"] = json!({"selection":"glimmer-quant-native","source_sha":coord["source_sha"],
        "backend":backend,"build":build,"mode":mode,"policy":policy,"layer_residency":"sequential","offload_policy":"sequential",
        "download_missing":true,"bf16_reference":coord,"quant_reference":coord});
    }
    let mut caps = CAPS.to_vec();
    for (k, enabled) in [("adapter", adapter), ("draft", draft)] {
        if enabled {
            caps.push(k);
            proofs[k] = link.clone();
            proofs[k]["artifact_id"] = json!(caps.len());
        }
    }
    let origin = match build {
        Variant::Int4 => "int4",
        Variant::Nvfp4 => "nvfp4",
        _ => "bf16",
    };
    json!({"backend":backend,"build":build,"mode":mode,"draft":draft.then_some(origin),
        "adapter_digest":adapter.then(||build.reference_adapter().unwrap()),"capabilities":caps,"proofs":proofs})
}

#[test]
fn training_requires_all_three_exact_backend_receipts() {
    let mut doc = inventory(vec![
        row("mlx", Variant::Bf16, "native-bf16kv", false, true),
        row("mlx", Variant::Bf16, "native-bf16kv", false, false),
    ]);
    let proof = |id| {
        // Each proof may come from another commit.
        json!({"source_sha":format!("{id:040}"),"run_id":id,"run_attempt":1,
        "artifact_id":id,"artifact_sha256":"5".repeat(64),"receipt_sha256":"6".repeat(64)})
    };
    doc["training_qualifications"] = json!([{
        "backend":"mlx", "base":crate::training::TrainingBaseSpec::official_glimmer(),
        "reference_receipt_sha256":"7".repeat(64),
        "proofs":{"numerical":proof(101),"supervised":proof(102),"grpo":proof(103)}
    }]);
    assert_eq!(
        parse_training(&doc.to_string()),
        Some(vec![DecodeBackend::Mlx])
    );
    for (pointer, value) in [
        ("/training_qualifications/0/backend", json!("candle-cuda")),
        ("/training_qualifications/0/base/proof_base", json!(true)),
        (
            "/training_qualifications/0/reference_receipt_sha256",
            json!("bad"),
        ),
        ("/training_qualifications/0/proofs/grpo", Value::Null),
        (
            "/training_qualifications/0/proofs/grpo/source_sha",
            json!("main"),
        ),
        (
            "/training_qualifications/0/proofs/supervised/artifact_id",
            json!(101),
        ),
    ] {
        let mut bad = doc.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(parse_training(&bad.to_string()).is_none());
    }
    let mut bad = doc.clone();
    bad["training_qualifications"]
        .as_array_mut()
        .unwrap()
        .push(doc["training_qualifications"][0].clone());
    assert!(parse_training(&bad.to_string()).is_none());
    for backend in [DecodeBackend::Mlx, DecodeBackend::CandleCuda] {
        // Empty checked-in evidence must deny even when the proof feature is built.
        if parse_training(EVIDENCE).unwrap().is_empty() {
            assert!(require_training(backend).is_err());
        }
    }
}

#[test]
fn candle_q8_only_admits_weight_only_evidence() {
    for draft in [false, true] {
        for adapter in [false, true] {
            let accepts = |mode| {
                let evidence = row("candle-cuda", Variant::CandleQ8, mode, draft, adapter);
                parse(&inventory(vec![evidence]).to_string()).is_some()
            };
            assert!(accepts("w8a16-bf16kv"));
            assert!(!accepts("native-bf16kv"));
            assert!(!accepts("w8a8-bf16kv"));
        }
    }
}

#[test]
fn packed_mlx_cap_only_admits_two_resident_components() {
    for route in ["nax", "nax-cv-validation"] {
        for (build, mode) in [
            (Variant::MlxQ8, "native-bf16kv"),
            (Variant::Int4, "w4a8-q4kv"),
        ] {
            let suffixes = ["packed-resident-v1", "q8-resident-v3"];
            let index = usize::from(build == Variant::MlxQ8);
            let policy = json!(format!(
                "glimmer-quant-native-mlx-{route}-{}",
                suffixes[index]
            ));
            let mut r = row("mlx", build, mode, false, false);
            let request = &mut r["proofs"]["native"]["request"];
            request["policy"] = policy.clone();
            request["layer_residency"] = json!("resident");
            request["offload_policy"] = json!("resident");
            let accepts = |r: Value| parse(&inventory(vec![r]).to_string()).is_some();
            assert!(accepts(r.clone()));
            let mut staged = row("mlx", build, mode, false, false);
            for (suffix, admitted) in [
                ("q8-staged-v3", build == Variant::MlxQ8),
                ("staged-v1", build == Variant::Int4),
                ("q8-resident-v2", false),
            ] {
                staged["proofs"]["native"]["request"]["policy"] =
                    json!(format!("glimmer-quant-native-mlx-{route}-{suffix}"));
                assert_eq!(accepts(staged.clone()), admitted);
            }
            let mut other = r.clone();
            other["proofs"]["native"]["request"]["policy"] = json!(format!(
                "glimmer-quant-native-mlx-{route}-{}",
                suffixes[1 - index]
            ));
            assert!(!accepts(other));
            for field in ["layer_residency", "offload_policy"] {
                let mut bad = r.clone();
                bad["proofs"]["native"]["request"][field] = json!("sequential");
                assert!(!accepts(bad));
            }
            let mut cuda = row("candle-cuda", Variant::Int4, "w4a8-q4kv", false, false);
            let request = &mut cuda["proofs"]["native"]["request"];
            request["layer_residency"] = json!("resident");
            request["offload_policy"] = json!("resident");
            assert!(accepts(cuda.clone()));
            cuda["proofs"]["native"]["request"]["policy"] = policy;
            assert!(!accepts(cuda));
        }
    }
}

/// The 14 generation proof requests dispatched at 68ff3626f, with only their JSON layout changed.
const NATIVE_REQUESTS: &str = include_str!("native_requests.json");

fn accepts(r: &Value) -> bool {
    parse(&inventory(vec![r.clone()]).to_string()).is_some()
}

/// A plain row whose native link carries this dispatched request, as the release gate requires it.
fn dispatched(request: &Value) -> Value {
    let packed = request.get("build").is_some();
    let build = request.get("build").unwrap_or(&json!("bf16")).clone();
    let mut r = row(
        request["backend"].as_str().unwrap(),
        serde_json::from_value(build).unwrap(),
        request["mode"].as_str().unwrap_or("native-bf16kv"),
        false,
        false,
    );
    let native = &mut r["proofs"]["native"];
    native["source_sha"] = request["source_sha"].clone();
    if packed {
        native["request"] = request.clone();
    }
    r
}

#[test]
fn every_dispatched_native_request_is_admitted() {
    let requests: Vec<Value> = serde_json::from_str(NATIVE_REQUESTS).unwrap();
    let mut rows: Vec<_> = requests.iter().map(dispatched).collect();
    for (id, r) in (1..).zip(&mut rows) {
        r["proofs"]["native"]["artifact_id"] = json!(id);
        assert!(accepts(r), "{r}");
    }
    let keys = parse(&inventory(rows).to_string()).unwrap();
    assert_eq!(keys.len(), 14);
    for (variant, _, mode) in MODES {
        for backend in [DecodeBackend::Mlx, DecodeBackend::CandleCuda] {
            assert_eq!(
                keys.iter()
                    .any(|entry| entry.key.backend == backend && entry.key.mode == *mode),
                variant.check_backend(backend).is_ok()
            );
        }
    }
    // A BF16 link has no request: the gate reads it from the receipt.
    for request in requests.iter().filter(|r| r.get("build").is_none()) {
        let mut r = dispatched(request);
        r["proofs"]["native"]["request"] = request.clone();
        assert!(!accepts(&r));
    }
}

#[test]
fn v2_limits_are_an_exact_coordinate_of_modes_without_a_step_check() {
    let requests: Vec<Value> = serde_json::from_str(NATIVE_REQUESTS).unwrap();
    let packed: Vec<_> = requests
        .iter()
        .filter(|r| r.get("build").is_some())
        .collect();
    let limits = packed
        .iter()
        .find_map(|r| r.get("limits_reference"))
        .unwrap();
    let mut with_limits = 0;
    for request in &packed {
        let link = "/proofs/native/request";
        let r = dispatched(request);
        let changed = |field: &str, value: Value| {
            let mut other = r.clone();
            other.pointer_mut(link).unwrap()[field] = value;
            accepts(&other)
        };
        assert!(!changed("extra", limits.clone()));
        assert!(!changed("prior_failure", limits.clone()));
        let step_checked = request["build"] == "int4"
            && (request["backend"] == "mlx"
                || request["mode"].as_str().unwrap().starts_with("w4a8-"));
        assert_eq!(request.get("limits_reference").is_none(), step_checked);
        assert_eq!(changed("limits_reference", limits.clone()), !step_checked);
        if step_checked {
            continue;
        }
        with_limits += 1;
        // Without the field, the plan and its replay use the v1 limits.
        let mut v1 = r.clone();
        let fields = v1.pointer_mut(link).unwrap().as_object_mut().unwrap();
        fields.remove("limits_reference");
        assert!(accepts(&v1));
        // An unknown field cannot take the place of the limits.
        let fields = v1.pointer_mut(link).unwrap().as_object_mut().unwrap();
        fields.insert("limits".into(), limits.clone());
        assert!(!accepts(&v1));
        for bad in [Value::Null, json!(true), json!({}), json!([limits])] {
            assert!(!changed("limits_reference", bad));
        }
        for (field, bad) in [
            ("run_id", json!(0)),
            ("run_attempt", json!("1")),
            ("artifact_id", Value::Null),
            ("artifact_sha256", json!("4".repeat(63))),
            ("source_sha", json!("main")),
            ("receipt_sha256", json!("4".repeat(64))),
        ] {
            let mut other = limits.clone();
            other[field] = bad;
            assert!(!changed("limits_reference", other), "{field}");
        }
        for field in [
            "run_id",
            "run_attempt",
            "artifact_id",
            "artifact_sha256",
            "source_sha",
        ] {
            let mut other = limits.clone();
            other.as_object_mut().unwrap().remove(field);
            assert!(!changed("limits_reference", other), "{field}");
        }
    }
    assert_eq!(with_limits, 6);
}

#[test]
fn local_copy_requires_explicit_resident_mlx_int4_proof() {
    let accepts = |r: Value| parse(&inventory(vec![r]).to_string()).is_some();
    let policy = "glimmer-quant-native-mlx-nax-packed-resident-v1";
    let mut r = row("mlx", Variant::Int4, "w4a16-q4kv", false, false);
    let request = &mut r["proofs"]["native"]["request"];
    request["policy"] = json!(policy);
    request["layer_residency"] = json!("resident");
    request["offload_policy"] = json!("resident");
    assert!(accepts(r.clone()));
    r["proofs"]["native"]["request"]["materialization"] = json!("verified-local-int4-v1");
    assert!(accepts(r.clone()));
    for (key, bad) in [
        ("materialization", Value::Null),
        ("materialization", json!(true)),
        ("materialization", json!("any")),
        ("extra", json!("ignored")),
        ("mode", json!("w4a8-q4kv")),
        ("layer_residency", json!("sequential")),
        ("offload_policy", json!("sequential")),
        ("policy", json!("glimmer-w4a8-rope-mlx-v1")),
        (
            "policy",
            json!("glimmer-quant-native-mlx-nax-cv-validation-packed-resident-v1"),
        ),
    ] {
        let mut other = r.clone();
        other["proofs"]["native"]["request"][key] = bad;
        assert!(!accepts(other), "{key}");
    }
    for (backend, build, mode, policy) in [
        (
            "mlx",
            Variant::MlxQ8,
            "native-bf16kv",
            "glimmer-quant-native-mlx-nax-q8-resident-v3",
        ),
        (
            "candle-cuda",
            Variant::Int4,
            "w4a16-q4kv",
            "glimmer-quant-native-gpu0-v1",
        ),
    ] {
        let mut other = row(backend, build, mode, false, false);
        let request = &mut other["proofs"]["native"]["request"];
        request["layer_residency"] = json!("resident");
        request["offload_policy"] = json!("resident");
        request["policy"] = json!(policy);
        assert!(accepts(other.clone()));
        other["proofs"]["native"]["request"]["materialization"] = json!("verified-local-int4-v1");
        assert!(!accepts(other));
    }
}

#[test]
fn release_combinations_are_exact_and_non_transitive() {
    let mut rows = Vec::new();
    for &(variant, name, mode) in MODES {
        for (label, backend) in [
            ("mlx", DecodeBackend::Mlx),
            ("candle-cuda", DecodeBackend::CandleCuda),
        ] {
            for draft in [false, true] {
                for adapter in [false, true] {
                    let r = row(label, variant, name, draft, adapter);
                    let actual = parse(&inventory(vec![r.clone()]).to_string());
                    if variant.check_backend(backend).is_ok() {
                        assert_eq!(
                            actual,
                            Some(vec![QualifiedRow {
                                key: Key {
                                    backend,
                                    mode,
                                    draft,
                                    adapter
                                },
                                fidelity: FidelityStatus::NativeFidelity,
                            }])
                        );
                        rows.push(r);
                    } else {
                        assert!(actual.is_none());
                    }
                }
            }
        }
    }
    let mut id = 100;
    for r in &mut rows {
        for link in r["proofs"].as_object_mut().unwrap().values_mut() {
            id += 1;
            link["artifact_id"] = json!(id);
        }
    }
    assert_eq!(parse(&inventory(rows).to_string()).unwrap().len(), 56);
    let draft = row("mlx", Variant::MlxQ8, "native-bf16kv", true, false);
    let adapter = row("mlx", Variant::MlxQ8, "native-bf16kv", false, true);
    let mut draft = draft;
    draft["proofs"]["draft"]["artifact_id"] = json!(40);
    let keys = parse(&inventory(vec![draft, adapter]).to_string()).unwrap();
    assert!(!keys.iter().any(|entry| entry.key
        == Key {
            backend: DecodeBackend::Mlx,
            mode: Mode::MlxQ8,
            draft: true,
            adapter: true
        }));
    assert!(!keys.iter().any(|entry| entry.key
        == Key {
            backend: DecodeBackend::Mlx,
            mode: Mode::Bf16,
            draft: false,
            adapter: true
        }));
}

#[test]
fn reject_stale_incomplete_or_malformed_receipts() {
    let r = row("mlx", Variant::Int4, "w4a8-q4kv", true, true);
    assert!(parse(&inventory(vec![r.clone(), r.clone()]).to_string()).is_none());
    let doc = inventory(vec![r]);
    let raw = doc.to_string();
    assert!(parse(&raw.replacen("\"native\":", "\"native\":null,\"native\":", 1)).is_none());
    for key in ["native", "draft", "adapter"] {
        let mut v = doc.clone();
        v["qualifications"][0]["proofs"]
            .as_object_mut()
            .unwrap()
            .remove(key);
        assert!(parse(&v.to_string()).is_none());
    }
    let mut complete = doc.clone();
    let links = &mut complete["qualifications"][0]["proofs"];
    links["memory"] = links["adapter"].clone();
    links["memory"]["artifact_id"] = json!(100);
    assert_eq!(parse(&complete.to_string()), parse(&raw));
    for (path, bad) in [
        ("/base_manifest_sha256", json!("4".repeat(64))),
        ("/draft_manifest_sha256", json!("4".repeat(64))),
        ("/supplemental_manifest_sha256", json!("4".repeat(64))),
        ("/adapters/int4/files/1/sha256", json!("4".repeat(64))),
        ("/qualifications/0/draft", json!("bf16")),
        (
            "/qualifications/0/adapter_digest",
            json!(Variant::Bf16.reference_adapter().unwrap()),
        ),
        ("/qualifications/0/backend", json!("candle-cuda")),
        ("/qualifications/0/mode", json!("w4a16-q4kv")),
        ("/qualifications/0/capabilities/0", json!("other")),
        (
            "/qualifications/0/proofs/native/request/source_sha",
            json!("4".repeat(40)),
        ),
        (
            "/qualifications/0/proofs/native/request/quant_reference/run_attempt",
            json!(0),
        ),
        ("/qualifications/0/proofs/draft/receipt_sha256", Value::Null),
        ("/qualifications/0/proofs/adapter/source_sha", json!("main")),
        ("/qualifications/0/proofs/memory/artifact_id", json!(-1)),
    ] {
        let mut v = complete.clone();
        *v.pointer_mut(path).unwrap() = bad;
        assert!(parse(&v.to_string()).is_none(), "{path}");
    }
}

#[test]
fn embedded_qualification_and_proof_build_are_distinct() {
    let actual = QUALIFIED.as_ref().expect("invalid checked-in evidence");
    for &(variant, _, mode) in MODES {
        for backend in DecodeBackend::ALL {
            for draft in [false, true] {
                for adapter in [false, true] {
                    let entry = actual.iter().find(|entry| {
                        entry.key
                            == Key {
                                backend,
                                mode,
                                draft,
                                adapter,
                            }
                    });
                    let native_approved =
                        entry.is_some_and(|row| row.fidelity == FidelityStatus::NativeFidelity);
                    let allowed = variant.check_backend(backend).is_ok()
                        && (native_approved
                            || cfg!(feature = "model-inference-proof")
                            || (mode == Mode::Bf16 && !draft && !adapter));
                    assert_eq!(require(backend, mode, draft, adapter).is_ok(), allowed);
                    let reference_allowed = variant.check_backend(backend).is_ok()
                        && (entry.is_some()
                            || cfg!(feature = "model-inference-proof")
                            || (mode == Mode::Bf16 && !draft && !adapter));
                    assert_eq!(
                        require_reference_parity(backend, mode, draft, adapter).is_ok(),
                        reference_allowed
                    );
                }
            }
        }
    }
}

#[test]
fn mlx_q8_adapter_reference_parity_is_distinct_from_native_fidelity() {
    let actual = QUALIFIED.as_ref().expect("invalid checked-in evidence");
    assert_eq!(actual.len(), 54);
    assert_eq!(
        actual
            .iter()
            .filter(|entry| entry.fidelity == FidelityStatus::NativeFidelity)
            .count(),
        52
    );
    assert_eq!(
        actual
            .iter()
            .filter(|entry| entry.fidelity == FidelityStatus::ReferenceParityOnly)
            .count(),
        2
    );
    for draft in [false, true] {
        // Plain and drafted MLX Q8 without an adapter remain native-fidelity.
        assert_eq!(
            fidelity(DecodeBackend::Mlx, Mode::MlxQ8, draft, false),
            Some(FidelityStatus::NativeFidelity)
        );
        assert!(require(DecodeBackend::Mlx, Mode::MlxQ8, draft, false).is_ok());

        // Historical MLX Q8 + LoRA rows stay visible as reference-parity-only,
        // and cannot be admitted as satisfying native BF16 fidelity.
        assert_eq!(
            fidelity(DecodeBackend::Mlx, Mode::MlxQ8, draft, true),
            Some(FidelityStatus::ReferenceParityOnly)
        );
        assert_eq!(
            require_reference_parity(DecodeBackend::Mlx, Mode::MlxQ8, draft, true).unwrap(),
            if cfg!(feature = "model-inference-proof") {
                FidelityStatus::NativeFidelity
            } else {
                FidelityStatus::ReferenceParityOnly
            }
        );
        if !cfg!(feature = "model-inference-proof") {
            let err = require(DecodeBackend::Mlx, Mode::MlxQ8, draft, true)
                .unwrap_err()
                .to_string();
            assert!(err.contains("reference-parity-only"), "{err}");
        }

        // CUDA Q8 with or without LoRA remains native-fidelity.
        for adapter in [false, true] {
            assert_eq!(
                fidelity(
                    DecodeBackend::CandleCuda,
                    Mode::CandleQ8W8A16,
                    draft,
                    adapter
                ),
                Some(FidelityStatus::NativeFidelity)
            );
            assert!(require(
                DecodeBackend::CandleCuda,
                Mode::CandleQ8W8A16,
                draft,
                adapter
            )
            .is_ok());
        }
    }

    // Synthetic parser rejects reference-parity-only on non-MLX-Q8-adapter rows or invalid values.
    let mut valid = row("mlx", Variant::MlxQ8, "native-bf16kv", false, true);
    valid["fidelity_status"] = json!("reference-parity-only");
    assert_eq!(
        parse(&inventory(vec![valid.clone()]).to_string()),
        Some(vec![QualifiedRow {
            key: Key {
                backend: DecodeBackend::Mlx,
                mode: Mode::MlxQ8,
                draft: false,
                adapter: true,
            },
            fidelity: FidelityStatus::ReferenceParityOnly,
        }])
    );
    valid["fidelity_status"] = json!("unknown-tier");
    assert!(parse(&inventory(vec![valid]).to_string()).is_none());
    for mut bad in [
        row("mlx", Variant::MlxQ8, "native-bf16kv", false, false),
        row(
            "candle-cuda",
            Variant::CandleQ8,
            "w8a16-bf16kv",
            false,
            true,
        ),
        row("mlx", Variant::Bf16, "native-bf16kv", false, true),
    ] {
        bad["fidelity_status"] = json!("reference-parity-only");
        assert!(parse(&inventory(vec![bad]).to_string()).is_none());
    }
}

#[test]
fn artifact_reuse_matches_exact_release_scope() {
    let plain = row("mlx", Variant::Bf16, "native-bf16kv", false, false);
    let other = row("candle-cuda", Variant::Bf16, "native-bf16kv", false, false);
    assert!(parse(&inventory(vec![plain.clone(), other]).to_string()).is_none());
    let mut paired = row("mlx", Variant::Bf16, "native-bf16kv", true, true);
    paired["proofs"]["draft"] = paired["proofs"]["adapter"].clone();
    let separate = row("mlx", Variant::Bf16, "native-bf16kv", false, true);
    assert!(parse(&inventory(vec![plain.clone(), paired.clone()]).to_string()).is_some());
    assert!(parse(&inventory(vec![separate, paired]).to_string()).is_none());
    let mut a = row("mlx", Variant::Int4, "w4a16-bf16kv", false, false);
    let mut b = row("mlx", Variant::Int4, "w4a8-q4kv", false, false);
    let mut memory = plain["proofs"]["native"].clone();
    memory["artifact_id"] = json!(101);
    a["proofs"]["memory"] = memory.clone();
    b["proofs"]["memory"] = memory;
    b["proofs"]["native"]["artifact_id"] = json!(102);
    assert!(parse(&inventory(vec![a.clone(), b.clone()]).to_string()).is_some());
    b["proofs"]["memory"]["receipt_sha256"] = json!("a".repeat(64));
    assert!(parse(&inventory(vec![a, b]).to_string()).is_none());
}
