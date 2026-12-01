//! Pure RefMod tests: the artifact format against real upstream headers, every validation
//! rejection, and the latent arithmetic against `testdata/test_vectors.json` (generated from the
//! upstream formulas at `Luisacaotica/ComfyUI-MiniMaxH3Mod@d0aea342`). No model compute.

use super::*;
use serde_json::{json, Value};

const VECTORS: &str = include_str!("testdata/test_vectors.json");
const ADELE: &str = include_str!("testdata/minimaxh3_adele_v1_refmod.header.json");
const AGUSIA: &str = include_str!("testdata/minimaxh3_agusia_v1_refmod.header.json");
const VANELLOPE: &str = include_str!("testdata/vanellope_example.header.json");

fn vectors() -> Value {
    serde_json::from_str(VECTORS).unwrap()
}

/// Flatten a nested `[C][T][H][W]` JSON list.
fn latent4(v: &Value) -> ([usize; 4], Vec<f32>) {
    let c = v.as_array().unwrap();
    let t = c[0].as_array().unwrap();
    let h = t[0].as_array().unwrap();
    let w = h[0].as_array().unwrap();
    let shape = [c.len(), t.len(), h.len(), w.len()];
    let mut out = Vec::new();
    for ci in c {
        for ti in ci.as_array().unwrap() {
            for hi in ti.as_array().unwrap() {
                for wi in hi.as_array().unwrap() {
                    out.push(wi.as_f64().unwrap() as f32);
                }
            }
        }
    }
    (shape, out)
}

fn close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "index {i}: got {g}, want {w}");
    }
}

/// A safetensors file from a header JSON (`__metadata__` + tensor entries with offsets), with a
/// zero payload of the size the offsets declare.
fn file_from_header(header: &Value) -> Vec<u8> {
    let end = header
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| k.as_str() != "__metadata__")
        .map(|(_, v)| v["data_offsets"][1].as_u64().unwrap())
        .max()
        .unwrap_or(0);
    let mut h = serde_json::to_vec(header).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.resize(out.len() + end as usize, 0);
    out
}

/// A one-tensor file with an explicit payload.
fn file_with(meta: Option<&str>, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    if let Some(m) = meta {
        header.insert("__metadata__".into(), json!({ "refmod_meta": m }));
    }
    let mut offset = 0usize;
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            (*name).into(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}),
        );
        offset += bytes.len();
        payload.extend_from_slice(bytes);
    }
    let mut h = serde_json::to_vec(&Value::Object(header)).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&payload);
    out
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| crate::numeric::f16_bits(v).to_le_bytes())
        .collect()
}

fn meta_json(kind: &str, t: usize, h: usize, w: usize) -> String {
    json!({"name": "probe", "kind": kind, "latent_h": h, "latent_w": w, "latent_t": t,
           "mode": "encode", "_format_version": 2})
    .to_string()
}

fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 97) as f32 - 48.0) / 17.0).collect()
}

fn read(bytes: &[u8]) -> std::result::Result<RefModArtifact, RefModError> {
    RefModArtifact::read_safetensors_bytes(bytes, None, "stem")
}

// --- format: real upstream headers ---------------------------------------------------------

#[test]
fn real_upstream_encode_headers_read_with_every_field() {
    for (text, name, t, hw, sources) in [
        (ADELE, "minimaxh3_adele_v1_refmod", 8, 64, 26),
        (AGUSIA, "minimaxh3_agusia_v1_refmod", 21, 22, 21),
    ] {
        let a = read(&file_from_header(&serde_json::from_str(text).unwrap())).unwrap();
        assert_eq!(a.meta.name, name);
        assert_eq!(a.meta.kind, RefModKind::Video);
        assert_eq!(
            (a.meta.latent_t, a.meta.latent_h, a.meta.latent_w),
            (t, hw, hw)
        );
        assert_eq!(a.latent.shape(), [24, t, hw, hw]);
        assert_eq!(a.latent.source_dtype(), RefModSourceDtype::F16);
        assert_eq!(a.meta.mode, "encode");
        assert_eq!(a.meta.source, "stack");
        assert_eq!(a.meta.concept_type, "identity");
        assert_eq!(a.meta.tags, vec![format!("{sources} img, 0 vid")]);
        assert_eq!(a.meta.source_shape.split(" +").count(), sources);
        assert_eq!(a.meta.format_version, Some(2));
        assert_eq!(a.token_count(), t * (hw / 2) * (hw / 2));
    }
}

#[test]
fn legacy_pooled_header_normalizes_mode_and_defaults_missing_keys() {
    let a = read(&file_from_header(&serde_json::from_str(VANELLOPE).unwrap())).unwrap();
    assert_eq!(
        a.meta.mode, "training",
        "pooled is the legacy alias of training"
    );
    assert_eq!(a.meta.description, "");
    assert_eq!(a.meta.concept_type, "generic");
    assert_eq!(a.meta.optimize_steps, 500);
    assert_eq!(a.latent.shape(), [24, 44, 16, 16]);
    assert_eq!(a.token_count(), 2816);
    assert_eq!(artifact::normalize_mode("full"), "encode");
}

#[test]
fn round_trip_preserves_values_unknown_keys_and_provenance() {
    let latent =
        RefModLatentTensor::new([24, 2, 4, 6], ramp(24 * 2 * 4 * 6), RefModSourceDtype::F16)
            .unwrap()
            .rounded_to(RefModSourceDtype::F16)
            .unwrap();
    let mut meta = RefModMeta::from_json_object(
        serde_json::from_str::<Value>(&meta_json("video", 2, 4, 6))
            .unwrap()
            .as_object()
            .unwrap(),
        "x",
        [2, 4, 6],
    )
    .unwrap();
    meta.extra
        .insert("future_key".into(), json!({"nested": [1, 2]}));
    meta.provenance = Some(RefModProvenance {
        source_fingerprints: vec!["ab".repeat(32)],
        recipe: Some(json!({"mode": "encode", "shortEdge": 1024})),
        vae: Some(RefModVaeIdentity {
            repo: "MiniMaxAI/MiniMax-H3".into(),
            revision: "abc".into(),
        }),
        engine_revision: Some("d2ca5c690f14".into()),
        backend: Some("mlx".into()),
        extraction: None,
        extra: [("job".to_string(), json!("j1"))].into_iter().collect(),
    });
    let a = RefModArtifact::new(latent, meta).unwrap();
    let bytes = a.to_safetensors_bytes();
    let back = read(&bytes).unwrap();
    assert_eq!(back, a, "bit-exact F16 round trip with metadata");
    // The written metadata is upstream-readable: upstream's own keys are present, in order.
    let (_, header) = safetensors::SafeTensors::read_metadata(&bytes).unwrap();
    let text = header.metadata().as_ref().unwrap()[REFMOD_META_KEY].clone();
    let order: Vec<usize> = [
        "\"name\"",
        "\"kind\"",
        "\"latent_h\"",
        "\"_format_version\"",
    ]
    .iter()
    .map(|k| text.find(k).unwrap())
    .collect();
    assert!(order.windows(2).all(|w| w[0] < w[1]), "{text}");
    assert!(text.contains("\"sceneworks\""));
}

#[test]
fn legacy_sidecar_supplies_missing_header_metadata() {
    let bytes = file_with(
        None,
        &[("latent", "F16", vec![1, 24, 1, 2, 2], f16_bytes(&[0.5; 96]))],
    );
    let sidecar = meta_json("image", 1, 2, 2);
    let a = RefModArtifact::read_safetensors_bytes(&bytes, Some(sidecar.as_bytes()), "s").unwrap();
    assert_eq!(a.meta.kind, RefModKind::Image);
    assert!(matches!(
        read(&bytes),
        Err(RefModError::MissingMetadata { .. })
    ));
    // An unparseable header value falls back to the sidecar, as upstream's reader does.
    let broken = file_with(
        Some("{not json"),
        &[("latent", "F16", vec![1, 24, 1, 2, 2], f16_bytes(&[0.5; 96]))],
    );
    assert!(RefModArtifact::read_safetensors_bytes(&broken, Some(sidecar.as_bytes()), "s").is_ok());
    let e = read(&broken).unwrap_err().to_string();
    assert!(e.contains("header JSON"), "{e}");
}

#[test]
fn read_path_uses_the_file_stem_and_the_sidecar_beside_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("my_mod.safetensors");
    let meta = json!({"kind": "image", "_format_version": 2}).to_string();
    std::fs::write(
        &path,
        file_with(
            Some(&meta),
            &[("latent", "F32", vec![1, 24, 1, 2, 2], vec![0u8; 96 * 4])],
        ),
    )
    .unwrap();
    let a = RefModArtifact::read_path(&path).unwrap();
    assert_eq!(a.meta.name, "my_mod", "name defaults to the stem");
    assert_eq!(a.latent.source_dtype(), RefModSourceDtype::F32);
    let missing = RefModArtifact::read_path(&dir.path().join("nope.safetensors")).unwrap_err();
    assert!(matches!(missing, RefModError::Io { .. }));
}

// --- validation rejections ---------------------------------------------------------------------

#[test]
fn every_untrusted_file_defect_is_a_typed_actionable_error() {
    let ok_meta = meta_json("image", 1, 2, 2);
    let good = |name: &str, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>| {
        file_with(Some(&ok_meta), &[(name, dtype, shape, bytes)])
    };
    let cases: Vec<(Vec<u8>, &str)> = vec![
        (
            good("ref_0", "F16", vec![1, 24, 1, 2, 2], vec![0; 192]),
            "RefLoRA",
        ),
        (
            file_with(
                Some(&ok_meta),
                &[
                    ("latent", "F16", vec![1, 24, 1, 2, 2], vec![0; 192]),
                    ("extra", "F16", vec![1], vec![0; 2]),
                ],
            ),
            "exactly one tensor",
        ),
        (
            good("latent", "I32", vec![1, 24, 1, 2, 2], vec![0; 384]),
            "only F16, BF16 and F32",
        ),
        (
            good("latent", "F16", vec![24, 1, 2, 2], vec![0; 192]),
            "[1, 24, T, H, W]",
        ),
        (
            good("latent", "F16", vec![1, 16, 1, 2, 2], vec![0; 128]),
            "[1, 24, T, H, W]",
        ),
        (
            good("latent", "F16", vec![1, 24, 1, 3, 2], vec![0; 288]),
            "must be even",
        ),
        (
            good("latent", "F16", vec![1, 24, 0, 2, 2], vec![]),
            "must be positive",
        ),
        (
            good(
                "latent",
                "F16",
                vec![1, 24, 1, 2, 2],
                f16_bytes(&[f32::NAN; 96]),
            ),
            "must be finite",
        ),
        (
            good(
                "latent",
                "F16",
                vec![1, 24, 17, 128, 128],
                vec![0; 24 * 17 * 128 * 128 * 2],
            ),
            "token bound",
        ),
        (
            file_with(
                Some(&meta_json("image", 1, 4, 2)),
                &[("latent", "F16", vec![1, 24, 1, 2, 2], vec![0; 192])],
            ),
            "metadata latent_h = 4",
        ),
        (
            file_with(
                Some(&meta_json("image", 1, 2, 2)),
                &[("latent", "F16", vec![1, 24, 3, 2, 2], vec![0; 576])],
            ),
            "metadata latent_t = 1",
        ),
        (
            file_with(
                Some(&meta_json("video", 1, 2, 2)),
                &[("latent", "F16", vec![1, 24, 1, 2, 2], vec![0; 192])],
            ),
            "exactly when it has one latent frame",
        ),
        (
            file_with(
                Some(&json!({"kind": "bundle", "_format_version": 5}).to_string()),
                &[("latent", "F16", vec![1, 24, 1, 2, 2], vec![0; 192])],
            ),
            "RefLoRA bundle",
        ),
        (
            file_with(
                Some(&json!({"kind": "image", "latent_h": "two"}).to_string()),
                &[("latent", "F16", vec![1, 24, 1, 2, 2], vec![0; 192])],
            ),
            "`latent_h`",
        ),
        (b"short".to_vec(), "too short"),
        (
            {
                let mut b = (REFMOD_MAX_HEADER_BYTES + 1).to_le_bytes().to_vec();
                b.extend_from_slice(&[b' '; 16]);
                b
            },
            "header declares",
        ),
        (
            vec![0u8; REFMOD_MAX_FILE_BYTES as usize + 1],
            "byte bound for a RefMod",
        ),
    ];
    for (bytes, needle) in cases {
        let e = read(&bytes).expect_err(needle).to_string();
        assert!(e.contains(needle), "expected {needle:?} in {e:?}");
        assert!(e.starts_with("refmod"), "{e}");
    }
}

#[test]
fn latent_tensor_constructor_enforces_the_same_rules() {
    assert!(RefModLatentTensor::new([24, 1, 2, 2], vec![0.0; 96], RefModSourceDtype::F32).is_ok());
    assert!(RefModLatentTensor::new([24, 1, 2, 2], vec![0.0; 95], RefModSourceDtype::F32).is_err());
    assert!(RefModLatentTensor::new([3, 1, 2, 2], vec![0.0; 12], RefModSourceDtype::F32).is_err());
    assert!(RefModLatentTensor::new([24, 1, 1, 2], vec![0.0; 48], RefModSourceDtype::F32).is_err());
    let mut v = vec![0.0; 96];
    v[7] = f32::INFINITY;
    assert!(matches!(
        RefModLatentTensor::new([24, 1, 2, 2], v, RefModSourceDtype::F32),
        Err(RefModError::NonFinite { index: 7, .. })
    ));
    let l = RefModLatentTensor::new([24, 3, 4, 6], ramp(24 * 72), RefModSourceDtype::F16).unwrap();
    assert_eq!(l.token_count(), 3 * 2 * 3);
    assert_eq!(l.kind(), RefModLatentKind::Video);
    let sel = l.select_frames(&[2, 0]).unwrap();
    assert_eq!(sel.shape(), [24, 2, 4, 6]);
    assert_eq!(sel.data()[..24], l.data()[48..72]);
    let joined = RefModLatentTensor::concat_frames(&[sel.clone(), l.clone()]).unwrap();
    assert_eq!(joined.frames(), 5);
    assert!(
        format!("{l:?}").contains("tokens"),
        "Debug prints geometry, not values"
    );
}

// --- arithmetic vs the upstream-derived vectors ----------------------------------------------------

#[test]
fn adaptive_pool_and_trilinear_match_the_vectors() {
    let v = vectors();
    for case in v["adaptive_avg_pool3d"].as_array().unwrap() {
        let (shape, data) = latent4(&case["input"]);
        let out: Vec<usize> = serde_json::from_value(case["out_size"].clone()).unwrap();
        let (_, want) = latent4(&case["output"]);
        let got = math::adaptive_avg_pool_3d(&data, shape, [out[0], out[1], out[2]]);
        close(&got, &want, 1e-5);
    }
    // Entries without an `input` document the 1-D taps only.
    for case in v["trilinear_upsample"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c.get("input").is_some())
    {
        let (shape, data) = latent4(&case["input"]);
        let out: Vec<usize> = serde_json::from_value(case["out_size"].clone()).unwrap();
        let (_, want) = latent4(&case["output"]);
        let got = math::trilinear_resize(&data, shape, [out[0], out[1], out[2]]);
        close(&got, &want, 1e-5);
    }
}

#[test]
fn blur_matches_the_vectors_including_small_dims() {
    let v = vectors();
    // C=2, T=1, H=W=16, value = (c+1)·(h·16+w)/255.
    let mut data = Vec::new();
    for c in 0..2 {
        for h in 0..16 {
            for w in 0..16 {
                data.push(((c + 1) * (h * 16 + w)) as f32 / 255.0);
            }
        }
    }
    let got = blur_latent(&data, [2, 1, 16, 16]);
    let b = &v["blur_latent"];
    let want_row: Vec<f32> = serde_json::from_value(b["output_c0_row0"].clone()).unwrap();
    close(&got[..16], &want_row, 1e-5);
    for (key, idx) in [
        ("c0[0][15][15]", 255usize),
        ("c1[0][7][7]", 256 + 7 * 16 + 7),
        ("c1[0][8][8]", 256 + 8 * 16 + 8),
    ] {
        let want = b["output_corners"][key].as_f64().unwrap() as f32;
        assert!((got[idx] - want).abs() < 1e-5, "{key}");
    }
    let s = &v["blur_small_dims"];
    let (shape, data) = latent4(&s["input"]);
    let (_, want) = latent4(&s["output"]);
    close(&blur_latent(&data, shape), &want, 1e-5);
}

#[test]
fn strength_blends_toward_the_blur_and_zero_drops_the_block() {
    let v = vectors();
    let case = &v["strength_mix_image_kind"];
    let (shape, data) = latent4(&case["input"]);
    let (_, want) = latent4(&case["output"]);
    let s = case["strength"].as_f64().unwrap() as f32;
    // The vector is 1 channel; the arithmetic is per channel, so tile it to 24 identical channels.
    let tiled: Vec<f32> = (0..24).flat_map(|_| data.iter().copied()).collect();
    let l = RefModLatentTensor::new(
        [24, shape[1], shape[2], shape[3]],
        tiled,
        RefModSourceDtype::F32,
    )
    .unwrap();
    let mixed = apply_strength(&l, s).unwrap().unwrap();
    close(&mixed.data()[..want.len()], &want, 1e-5);
    close(&mixed.data()[want.len() * 23..], &want, 1e-5);
    assert!(apply_strength(&l, 0.0).unwrap().is_none());
    assert_eq!(
        apply_strength(&l, 1.0).unwrap().unwrap(),
        l,
        "1.0 is bit-identical"
    );
    for bad in [-0.1, 1.5, f32::NAN, f32::INFINITY] {
        let e = apply_strength(&l, bad).unwrap_err().to_string();
        assert!(e.contains("outside 0..=1"), "{e}");
    }
    // Port decision: a video RefMod weakens too (upstream's curve-less `ref_block` branch).
    let video =
        RefModLatentTensor::new([24, 3, 4, 4], ramp(24 * 48), RefModSourceDtype::F32).unwrap();
    assert_ne!(apply_strength(&video, 0.5).unwrap().unwrap(), video);
}

#[test]
fn token_count_dedup_and_budget_fit_match_the_vectors() {
    let v = vectors();
    for case in v["token_count"].as_array().unwrap() {
        let g = |k: &str| case[k].as_u64().unwrap() as usize;
        assert_eq!(token_count(g("t"), g("h"), g("w")), g("tokens"));
    }
    let d = &v["dedup_frame_indices"];
    let frames: Vec<Vec<f32>> = serde_json::from_value(d["frames_flat"].clone()).unwrap();
    // `frames_flat` is all values of each frame; lay them out as C=1, H=2, W=2.
    let t = frames.len();
    let flat: Vec<f32> = frames.iter().flatten().copied().collect();
    let kept: Vec<usize> = serde_json::from_value(d["kept"].clone()).unwrap();
    assert_eq!(
        dedup_frame_indices(&flat, [1, t, 2, 2], DEDUP_THRESHOLD),
        kept
    );

    for case in v["fit_token_budget"].as_array().unwrap() {
        let h = case["h"].as_u64().unwrap() as usize;
        let w = case["w"].as_u64().unwrap() as usize;
        let budget = case["budget"].as_u64().unwrap() as usize;
        let kept: Vec<usize> = serde_json::from_value(case["kept"].clone()).unwrap();
        let (data, shape) = match case.get("t") {
            Some(t) if h <= 64 => {
                let t = t.as_u64().unwrap() as usize;
                // Distinct frames: frame i is the constant i + 1 (relative diff >= 2/51 > 0.02).
                let mut data = Vec::with_capacity(t * h * w);
                for i in 0..t {
                    data.extend(std::iter::repeat_n((i + 1) as f32, h * w));
                }
                (data, [1, t, h, w])
            }
            // The dedup frames above, at 1 token per frame.
            _ if h == 2 => (flat.clone(), [1, t, 2, 2]),
            // One frame alone over budget: three distinct frames, kept down to frame 0.
            _ => {
                let mut data = Vec::new();
                for i in 0..3 {
                    data.extend(std::iter::repeat_n((i + 1) as f32, h * w));
                }
                (data, [1, 3, h, w])
            }
        };
        assert_eq!(
            fit_token_budget_indices(&data, shape, budget),
            kept,
            "{}",
            case["desc"]
        );
        if let Some(lin) = case.get("linspace_f32") {
            let want: Vec<f32> = serde_json::from_value(lin.clone()).unwrap();
            assert_eq!(linspace_f32(0.0, (shape[1] - 1) as f32, want.len()), want);
        }
    }
    for (key, want) in v["linspace_round_half_even"].as_object().unwrap() {
        let (range, n) = key.split_once(" n=").unwrap();
        let end: f32 = range.split_once("..").unwrap().1.parse().unwrap();
        let got: Vec<usize> = linspace_f32(0.0, end, n.parse().unwrap())
            .iter()
            .map(|x| x.round_ties_even() as usize)
            .collect();
        let want: Vec<usize> = serde_json::from_value(want.clone()).unwrap();
        assert_eq!(got, want, "{key}");
    }
}

#[test]
fn resize_targets_match_the_vectors() {
    let v = vectors();
    for case in v["resize_target_short_edge_1024"].as_array().unwrap() {
        let hw: [u32; 2] = serde_json::from_value(case["src_hw"].clone()).unwrap();
        let want: [u32; 2] = serde_json::from_value(case["target_wh"].clone()).unwrap();
        let got = resize_target_short_edge(hw[1], hw[0], 1024);
        assert_eq!([got.0, got.1], want, "{hw:?}");
    }
    for case in v["ensure_min_size"].as_array().unwrap() {
        let hw: [u32; 2] = serde_json::from_value(case["hw"].clone()).unwrap();
        let want: [u32; 2] = serde_json::from_value(case["out_wh"].clone()).unwrap();
        let got = ensure_min_size(hw[1], hw[0], REFMOD_MIN_SOURCE_EDGE);
        assert_eq!([got.0, got.1], want, "{hw:?}");
    }
}

// --- extraction contract ---------------------------------------------------------------------------

#[test]
fn recipe_validation_names_what_to_fix() {
    let ok = RefModRecipe::identity("adele");
    assert_eq!(
        (
            ok.mode,
            ok.short_edge,
            ok.max_tokens,
            ok.concept_type.as_str()
        ),
        (RefModMode::Encode, 1024, 8192, "identity")
    );
    ok.validate().unwrap();
    let bad = |f: fn(&mut RefModRecipe), needle: &str| {
        let mut r = RefModRecipe::identity("x");
        f(&mut r);
        let e = r.validate().unwrap_err();
        assert!(e.to_string().contains(needle), "{e}");
        assert!(matches!(
            crate::Error::from(e),
            crate::Error::Unsupported(_)
        ));
    };
    bad(|r| r.short_edge = 1000, "multiple of 64");
    bad(|r| r.short_edge = 4096, "256..=2048");
    bad(|r| r.max_tokens = 70_000, "token RefMod bound");
    bad(|r| r.name = "   ".into(), "name");
    bad(|r| r.pool_h = 15, "poolH 15 must be an even number");
    bad(|r| r.pool_w = 66, "poolW 66");
    bad(|r| r.latent_frames = 0, "latentFrames 0");
    bad(|r| r.latent_frames = 17, "latentFrames 17");
    bad(|r| r.refine_steps = 2001, "refineSteps 2001");
    bad(|r| r.refine_lr = 0.0, "refineLr");
    bad(|r| r.refine_lr = f64::NAN, "refineLr");
    bad(|r| r.multiplier = 0, "multiplier 0");
    bad(|r| r.multiplier = 11, "multiplier 11");
    bad(|r| r.dedup_threshold = 1.5, "dedupThreshold");
    bad(|r| r.background_retention = -0.1, "backgroundRetention");
    bad(
        |r| {
            r.canvas = RefModCanvas::Fixed {
                width: 1000,
                height: 1024,
            }
        },
        "canvas width 1000",
    );
    bad(
        |r| {
            r.mode = RefModMode::Training;
            r.canvas = RefModCanvas::Fixed {
                width: 1024,
                height: 1024,
            }
        },
        "a fixed canvas applies to mode \"encode\"",
    );
    bad(|r| r.tags = vec!["t".into(); 33], "33 tags");
    bad(|r| r.tags = vec!["x".repeat(65)], "longer than 64");
    assert!("general"
        .parse::<RefModConcept>()
        .unwrap_err()
        .to_string()
        .contains("not one of"));
    // Training mode (pooled and refined) is a supported mode now.
    RefModRecipe::pooled("p").validate().unwrap();
    RefModRecipe::refined("r").validate().unwrap();
    assert_eq!("full".parse::<RefModMode>().unwrap(), RefModMode::Encode);
    assert_eq!(
        "pooled".parse::<RefModMode>().unwrap(),
        RefModMode::Training
    );
    let mut r = RefModRecipe::identity(" a/b\\c ");
    assert_eq!(r.sanitized_name().unwrap(), "a_b_c");
    r.max_tokens = 0;
    assert_eq!(
        r.token_budget(),
        REFMOD_MAX_TOKENS,
        "0 = upstream's off, bounded"
    );
}

#[test]
fn extract_request_validation_rejects_empty_and_malformed_sources() {
    let img = |w, h| crate::media::Image {
        width: w,
        height: h,
        pixels: vec![0; (w * h * 3) as usize],
    };
    let req = |images| RefModExtractRequest::from_images(images, RefModRecipe::identity("x"));
    req(vec![img(64, 32)]).validate().unwrap();
    assert!(req(vec![])
        .validate()
        .unwrap_err()
        .to_string()
        .contains("at least one"));
    let mut broken = img(4, 4);
    broken.pixels.pop();
    assert!(req(vec![broken])
        .validate()
        .unwrap_err()
        .to_string()
        .contains("source 0 (\"image 0\") frame 0"));
    assert!(req(vec![img(2, 2); REFMOD_MAX_SOURCES + 1])
        .validate()
        .is_err());
}

/// The identity preset over 26 distinct stills reproduces the community adele RefMod's geometry
/// and metadata exactly (bar its name/description): 26 x 1024 tokens fit to 8 frames.
#[test]
fn assembly_reproduces_the_adele_identity_preset_artifact() {
    let sources: Vec<RefModLatentTensor> = (0..26)
        .map(|i| {
            RefModLatentTensor::new(
                [24, 1, 64, 64],
                vec![(i + 1) as f32 * 0.25; 24 * 64 * 64],
                RefModSourceDtype::F32,
            )
            .unwrap()
        })
        .collect();
    let mut recipe = RefModRecipe::identity("minimaxh3_adele_v1_refmod");
    recipe.description = "RefMod dataset adele".into();
    let mut events = Vec::new();
    let a = assemble_encode_artifact(&recipe, &sources, &mut |p| events.push(p)).unwrap();
    assert_eq!(events, vec![crate::runtime::Progress::PostProcessing]);
    assert_eq!(a.latent.shape(), [24, 8, 64, 64]);
    assert_eq!(a.latent.source_dtype(), RefModSourceDtype::F16);
    let kept: Vec<f32> = (0..8).map(|t| a.latent.data()[t * 64 * 64]).collect();
    let want: Vec<f32> = [0, 4, 7, 11, 14, 18, 21, 25]
        .iter()
        .map(|&i| (i + 1) as f32 * 0.25)
        .collect();
    assert_eq!(kept, want);
    let header: Value = serde_json::from_str(ADELE).unwrap();
    let upstream: Value =
        serde_json::from_str(header["__metadata__"]["refmod_meta"].as_str().unwrap()).unwrap();
    let mut ours: Value = serde_json::from_str(&a.meta.to_json_string()).unwrap();
    // The extractor's record rides under the namespaced key upstream's loader ignores; every
    // upstream key is byte-for-byte the community file's.
    let record = ours
        .as_object_mut()
        .unwrap()
        .remove(SCENEWORKS_PROVENANCE_KEY)
        .unwrap();
    assert_eq!(record["extraction"]["tokens"], json!(8192));
    assert_eq!(record["extraction"]["stacked_frames"], json!(26));
    assert_eq!(
        record["extraction"]["kept_frames"],
        json!([0, 4, 7, 11, 14, 18, 21, 25])
    );
    assert_eq!(record["recipe"]["conceptType"], json!("identity"));
    assert_eq!(ours, upstream, "byte-for-byte the same metadata object");
    // And the written file reads back as the same artifact.
    assert_eq!(read(&a.to_safetensors_bytes()).unwrap(), a);
}

#[test]
fn single_source_assembly_is_an_image_kind_refmod() {
    let one =
        RefModLatentTensor::new([24, 1, 20, 34], ramp(24 * 680), RefModSourceDtype::F32).unwrap();
    let a = assemble_encode_artifact(&RefModRecipe::identity("solo"), &[one], &mut |_| {}).unwrap();
    assert_eq!(a.meta.kind, RefModKind::Image);
    assert_eq!(a.meta.source, "image");
    assert_eq!(a.meta.source_shape, "1x20x34");
    assert_eq!(a.meta.pool, "full-res 544x320px (short-edge cap 1024px)");
    assert_eq!(a.meta.tags, vec!["1 img, 0 vid".to_string()]);
}

/// Review fix: a stack whose raw token count exceeds the per-artifact bound before fitting (70
/// stills at 64x64 = 71 680 tokens > 65 536) is fitted to the identity budget, exactly as upstream
/// stacks then fits, rather than refused.
#[test]
fn a_stack_above_the_artifact_bound_is_fitted_not_refused() {
    let sources: Vec<RefModLatentTensor> = (0..70)
        .map(|i| {
            RefModLatentTensor::new(
                [24, 1, 64, 64],
                vec![(i + 1) as f32 * 0.5; 24 * 64 * 64],
                RefModSourceDtype::F32,
            )
            .unwrap()
        })
        .collect();
    const { assert!(70 * 1024 > REFMOD_MAX_TOKENS) };
    assert!(
        RefModLatentTensor::concat_frames(&sources).is_err(),
        "the bound applies to artifacts"
    );
    let a =
        assemble_encode_artifact(&RefModRecipe::identity("many"), &sources, &mut |_| {}).unwrap();
    assert_eq!(a.latent.shape(), [24, 8, 64, 64]);
    assert_eq!(a.token_count(), 8192);
    assert_eq!(a.meta.tags, vec!["70 img, 0 vid".to_string()]);
    assert_eq!(a.meta.source_shape.split(" +").count(), 70);
    // First and last stills survive the even resample.
    assert_eq!(a.latent.data()[0], 0.5);
    assert_eq!(a.latent.data()[7 * 64 * 64], 35.0);
}

/// Review fix: be as lenient as upstream's loader where upstream is lenient — integral floats for
/// integer fields, an unreadable `_format_version` it never reads, and a foreign `sceneworks` value
/// preserved as an extra key instead of failing the read.
#[test]
fn metadata_is_as_lenient_as_upstream_where_upstream_is() {
    let latent = f16_bytes(&[0.5; 96]);
    let read_meta = |meta: Value| {
        read(&file_with(
            Some(&meta.to_string()),
            &[("latent", "F16", vec![1, 24, 1, 2, 2], latent.clone())],
        ))
    };
    let a = read_meta(
        json!({"kind": "image", "latent_h": 2.0, "optimize_steps": 500.0,
                             "_format_version": "two", "sceneworks": "not-an-object"}),
    )
    .unwrap();
    assert_eq!(a.meta.optimize_steps, 500);
    assert_eq!(a.meta.format_version, None);
    assert!(a.meta.provenance.is_none());
    assert_eq!(
        a.meta.extra.get("sceneworks"),
        Some(&json!("not-an-object"))
    );
    // Preserved across a rewrite, so the foreign value is not lost.
    let back = read(&a.to_safetensors_bytes()).unwrap();
    assert_eq!(
        back.meta.extra.get("sceneworks"),
        Some(&json!("not-an-object"))
    );
    let b = read_meta(json!({"kind": "image", "sceneworks": {"backend": 7}})).unwrap();
    assert!(b.meta.provenance.is_none());
    assert_eq!(b.meta.extra.get("sceneworks"), Some(&json!({"backend": 7})));
    // Non-integral and negative numbers are still refused for integer fields.
    assert!(read_meta(json!({"kind": "image", "optimize_steps": 2.5})).is_err());
    assert!(read_meta(json!({"kind": "image", "latent_h": -2})).is_err());
}

/// SW-6062: a legacy file whose metadata has no `kind` key infers it from the latent — more than
/// one frame is a video (upstream's "image" default would refuse it) — whether the metadata is in
/// the header or a sidecar; an explicit `kind` still wins.
#[test]
fn a_legacy_file_without_kind_infers_it_from_the_latent_frames() {
    let latent = |t: usize| {
        (
            "latent",
            "F16",
            vec![1, 24, t, 2, 2],
            f16_bytes(&vec![0.25; 24 * t * 4]),
        )
    };
    let legacy = json!({"name": "old", "latent_h": 2, "latent_w": 2}).to_string();
    let video = file_with(Some(&legacy), &[latent(3)]);
    let a = read(&video).unwrap();
    assert_eq!(a.meta.kind, RefModKind::Video);
    assert_eq!(a.meta.latent_t, 3);
    let still = file_with(Some(&legacy), &[latent(1)]);
    assert_eq!(read(&still).unwrap().meta.kind, RefModKind::Image);
    let bare = file_with(None, &[latent(4)]);
    let a = RefModArtifact::read_safetensors_bytes(&bare, Some(legacy.as_bytes()), "s").unwrap();
    assert_eq!(a.meta.kind, RefModKind::Video, "a legacy sidecar too");
    let explicit = json!({"kind": "image"}).to_string();
    assert!(
        read(&file_with(Some(&explicit), &[latent(3)])).is_err(),
        "an explicit image kind with three frames still disagrees"
    );
}

/// SW-6062: an oversized legacy sidecar is named with its size and the bound, and a malformed one
/// says why it was unusable — never an empty reason.
#[test]
fn an_oversized_or_malformed_sidecar_is_reported_with_its_reason() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("old.safetensors");
    std::fs::write(
        &path,
        file_with(
            None,
            &[("latent", "F16", vec![1, 24, 1, 2, 2], f16_bytes(&[0.5; 96]))],
        ),
    )
    .unwrap();
    let sidecar = dir.path().join("old.json");
    let big = REFMOD_MAX_HEADER_BYTES + 10;
    std::fs::write(&sidecar, vec![b' '; big as usize]).unwrap();
    let e = RefModArtifact::read_path(&path).unwrap_err();
    assert!(
        matches!(e, RefModError::SidecarTooLarge { bytes, max, .. } if bytes == big && max == REFMOD_MAX_HEADER_BYTES),
        "{e:?}"
    );
    let message = e.to_string();
    assert!(
        message.contains(&format!(
            "sidecar too large ({big} bytes > {REFMOD_MAX_HEADER_BYTES})"
        )),
        "{message}"
    );
    std::fs::write(&sidecar, b"[1, 2]").unwrap();
    let e = RefModArtifact::read_path(&path).unwrap_err().to_string();
    assert!(e.contains("not a JSON object"), "{e}");
    std::fs::write(&sidecar, b"{broken").unwrap();
    let e = RefModArtifact::read_path(&path).unwrap_err().to_string();
    assert!(e.contains("sidecar JSON"), "{e}");
    std::fs::write(&sidecar, meta_json("image", 1, 2, 2)).unwrap();
    assert!(RefModArtifact::read_path(&path).is_ok());
}
