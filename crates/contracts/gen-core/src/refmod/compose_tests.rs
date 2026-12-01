//! SW-6059 composition, curve and preset tests — pure, against the upstream-derived vectors.

use serde_json::Value;

use super::compose::*;
use super::curve::*;
use super::preset::*;
use super::{RefModLatentTensor, RefModMeta, RefModSourceDtype};

const VECTORS: &str = include_str!("testdata/test_vectors.json");

fn vectors() -> Value {
    serde_json::from_str(VECTORS).unwrap()
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "index {i}: got {g}, want {w}");
    }
}

/// `"direction|shape|value"` → an envelope (legacy direction names allowed).
fn envelope(key: &str) -> Option<RefModCurveEnvelope> {
    let mut p = key.split('|');
    let direction = RefModCurveDirection::parse(p.next()?, true)?;
    let shape = RefModCurveShape::parse(p.next()?)?;
    let value = p.next()?.parse().ok()?;
    Some(RefModCurveEnvelope {
        direction,
        shape,
        value,
    })
}

/// A 1-channel `[1][T][H][W]` vector latent broadcast onto the 24 H3 channels.
fn latent24(v: &Value) -> (RefModLatentTensor, Vec<f32>) {
    let t = v[0].as_array().unwrap();
    let (tn, hn, wn) = (
        t.len(),
        t[0].as_array().unwrap().len(),
        t[0][0].as_array().unwrap().len(),
    );
    let plane: Vec<f32> = t
        .iter()
        .flat_map(|f| f.as_array().unwrap().iter())
        .flat_map(floats)
        .collect();
    let data: Vec<f32> = (0..24).flat_map(|_| plane.iter().copied()).collect();
    (
        RefModLatentTensor::new([24, tn, hn, wn], data, RefModSourceDtype::F16).unwrap(),
        plane,
    )
}

fn channel0(l: &RefModLatentTensor) -> Vec<f32> {
    let [_, t, h, w] = l.shape();
    l.data()[..t * h * w].to_vec()
}

#[test]
fn scramble_is_bit_exact_against_cpython() {
    let v = vectors();
    for (seed, want) in v["mt19937_first_u32"].as_object().unwrap() {
        let want: Vec<u32> = want
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            cpython_mt19937_first_u32(seed.parse().unwrap(), want.len()),
            want,
            "seed {seed}"
        );
    }
    let cases = v["scramble"]["cases"].as_object().unwrap();
    assert!(cases.len() >= 35);
    for (key, want) in cases {
        let (n, seed) = key.split_once(",seed=").unwrap();
        let n: usize = n.trim_start_matches("n=").parse().unwrap();
        let seed: i64 = seed.parse().unwrap();
        let want: Vec<usize> = want
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        let got = if seed < 0 {
            (0..n).collect()
        } else {
            scramble_order(n, seed as u32)
        };
        assert_eq!(got, want, "{key}");
    }
    // The documented hand anchors.
    assert_eq!(scramble_order(8, 42), vec![3, 4, 6, 7]);
    assert_eq!(scramble_order(4, 0), vec![2, 0, 1]);
    assert_eq!(
        scramble_order(1, 42),
        vec![0],
        "one entry is never scrambled"
    );
}

#[test]
fn ease_and_frame_curves_match_the_vectors() {
    let v = vectors();
    for (name, pairs) in v["ease"].as_object().unwrap() {
        let shape = RefModCurveShape::parse(name).unwrap();
        for p in pairs.as_array().unwrap() {
            let (x, y) = (p[0].as_f64().unwrap(), p[1].as_f64().unwrap());
            assert!((ease(shape, x) - y).abs() < 1e-12, "{name}({x})");
        }
    }
    let t5 = v["curve_strengths_t5"].as_object().unwrap();
    assert_eq!(t5.len(), 5 * 11 * 2, "every direction x shape x value");
    for (key, want) in t5 {
        let got = envelope(key).unwrap().frame_strengths(5);
        match want {
            Value::Null => assert_eq!(got, None, "{key}"),
            w => close(&got.expect(key), &floats(w), 1e-6),
        }
    }
    for (name, want) in v["curve_strengths_legacy_t4"].as_object().unwrap() {
        let got = RefModCurveEnvelope::from_legacy_name(name)
            .unwrap()
            .frame_strengths(4);
        match want {
            Value::Null => assert_eq!(got, None, "{name}"),
            w => close(&got.unwrap(), &floats(w), 1e-6),
        }
    }
    for (key, want) in v["curve_strengths_legacy_dirs_t4"].as_object().unwrap() {
        match (envelope(key), want) {
            // An unknown direction is no curve upstream and is unrepresentable here.
            (None, Value::Null) => assert!(key.starts_with("bogus")),
            (Some(e), w) => close(&e.frame_strengths(4).unwrap(), &floats(w), 1e-6),
            (None, _) => panic!("{key}"),
        }
    }
    let cp = &v["curve_strengths_control_points_t5"];
    let points: Vec<[f32; 2]> = cp["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| [p[0].as_f64().unwrap() as f32, p[1].as_f64().unwrap() as f32])
        .collect();
    // Unsorted input sorts by x first, exactly as upstream.
    let mut shuffled = points.clone();
    shuffled.reverse();
    let curve = RefModFrameCurve::ControlPoints { points: shuffled };
    close(
        &curve.frame_strengths(5).unwrap().unwrap(),
        &floats(&cp["output"]),
        1e-6,
    );
    assert_eq!(
        curve.frame_strengths(1).unwrap(),
        None,
        "t <= 1 is no curve"
    );
    let anchor = RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT
        .frame_strengths(5)
        .unwrap();
    close(&anchor, &[1.0, 0.84375, 0.5, 0.15625, 0.0], 1e-7);
    let per = RefModFrameCurve::PerFrame {
        values: vec![0.25, 1.5],
    };
    assert_eq!(
        per.frame_strengths(2).unwrap(),
        Some(vec![0.25, 1.5]),
        "used as-is"
    );
    assert_eq!(
        per.frame_strengths(3).unwrap_err(),
        RefModComposeError::PerFrameLength {
            values: 2,
            frames: 3
        }
    );
}

#[test]
fn step_curve_values_and_mix_match_the_vectors() {
    let v = vectors();
    for (key, pairs) in v["curve_value_at"].as_object().unwrap() {
        let e = envelope(key).unwrap();
        for p in pairs.as_array().unwrap() {
            let (x, y) = (p[0].as_f64().unwrap(), p[1].as_f64().unwrap() as f32);
            assert!((e.value_at(x) - y).abs() < 1e-6, "{key}({x})");
        }
    }
    let curve = RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT;
    for row in v["step_curve_concept_at_end_ease"].as_array().unwrap() {
        let sigma = row["sigma"].as_f64().unwrap() as f32;
        let s = row["s"].as_f64().unwrap() as f32;
        // The engine's video timestep is `t = 1 - sigma`.
        let mix = step_curve_mix(&curve, 1.0 - sigma);
        if row["uses_pristine"].as_bool().unwrap() {
            assert_eq!(mix, None, "sigma {sigma}");
        } else {
            assert!((mix.unwrap() - s).abs() < 1e-6, "sigma {sigma}");
        }
    }
    assert_eq!(step_curve_mix(&RefModCurveEnvelope::FLAT, 0.3), None);
    let half = RefModCurveEnvelope {
        value: 0.5,
        ..RefModCurveEnvelope::FLAT
    };
    assert_eq!(step_curve_mix(&half, 0.9), Some(0.5));
    let preview = preview_step_curve(&curve, 5).unwrap();
    assert_eq!(preview.len(), 5);
    assert_eq!(preview[0], RefModCurvePoint { x: 0.0, y: 1.0 });
    assert_eq!(preview[4].y, 0.0);
    let frames = preview_frame_curve(&curve.into(), 5).unwrap();
    close(
        &frames.iter().map(|p| p.y).collect::<Vec<_>>(),
        &[1.0, 0.84375, 0.5, 0.15625, 0.0],
        1e-7,
    );
    let flat = preview_frame_curve(&RefModCurveEnvelope::FLAT.into(), 3).unwrap();
    assert!(flat.iter().all(|p| p.y == 1.0));
    assert_eq!(
        preview_frame_curve(&curve.into(), 1).unwrap(),
        vec![RefModCurvePoint { x: 0.0, y: 1.0 }]
    );
}

fn opts(copies: u32) -> RefModEntryOptions {
    RefModEntryOptions {
        copies,
        ..Default::default()
    }
}

#[test]
fn block_mixes_match_the_vectors_and_the_flat_curve_decision() {
    let v = vectors();
    let only = |o: &RefModEntryOptions, l: &RefModLatentTensor, s: f32| {
        let entries = [RefModStackEntry::for_latent(l, s, o)];
        let r = resolve_composition(&entries, &RefModComposition::default()).unwrap();
        assert_eq!(r.blocks.len(), 1);
        r.blocks[0].apply(l).unwrap()
    };
    // Image kind: the curve is ignored, flat strength mix.
    let img = &v["strength_mix_image_kind"];
    let (l, _) = latent24(&img["input"]);
    let o = RefModEntryOptions {
        frame_curve: Some(RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT.into()),
        ..Default::default()
    };
    let out = only(&o, &l, img["strength"].as_f64().unwrap() as f32);
    let (_, want) = latent24(&img["output"]);
    close(&channel0(&out), &want, 1e-5);
    // Video kind under a curve: per-frame strengths clamp(strength * s_k).
    let vid = &v["strength_mix_video_kind_curve"];
    let (l, _) = latent24(&vid["input"]);
    let o = RefModEntryOptions {
        frame_curve: Some(
            RefModCurveEnvelope {
                direction: RefModCurveDirection::ConceptAtEnd,
                shape: RefModCurveShape::Linear,
                value: 1.0,
            }
            .into(),
        ),
        ..Default::default()
    };
    let entries = [RefModStackEntry::for_latent(&l, 0.8, &o)];
    let r = resolve_composition(&entries, &RefModComposition::default()).unwrap();
    match &r.blocks[0].mix {
        RefModBlockMix::PerFrame(st) => close(st, &floats(&vid["per_frame_st"]), 1e-6),
        other => panic!("{other:?}"),
    }
    let (_, want) = latent24(&vid["output"]);
    close(&channel0(&r.blocks[0].apply(&l).unwrap()), &want, 1e-5);
    // Flat curve + video kind: upstream leaves the latent unchanged (quirk); this port blends it
    // by the strength, exactly the curve-less uniform mix.
    let quirk = &v["strength_mix_video_kind_flat_curve_quirk"];
    let (l, input) = latent24(&quirk["input"]);
    let s = quirk["strength"].as_f64().unwrap() as f32;
    let o = RefModEntryOptions {
        frame_curve: Some(RefModCurveEnvelope::FLAT.into()),
        ..Default::default()
    };
    let flat = only(&o, &l, s);
    let uniform = super::apply_strength(&l, s).unwrap().unwrap();
    assert_eq!(flat, uniform, "flat curve == strength alone");
    assert_ne!(channel0(&flat), input, "the strength is not silently inert");
    // Strength 1 under a flat curve is the stored latent, bit-identical.
    assert_eq!(only(&o, &l, 1.0), l);
}

fn stack_latent(t: usize) -> RefModLatentTensor {
    RefModLatentTensor::new(
        [24, t, 4, 4],
        (0..24 * t * 16).map(|i| (i % 11) as f32 * 0.5).collect(),
        RefModSourceDtype::F16,
    )
    .unwrap()
}

#[test]
fn resolver_orders_expands_selects_and_prices_blocks() {
    let v = vectors();
    let a = stack_latent(1); // 4 tokens
    let b = stack_latent(3); // 12 tokens
    let axis = |side| RefModEntryOptions {
        axis: Some(RefModAxisMembership {
            axis: "age".into(),
            side,
        }),
        ..Default::default()
    };
    let (two, one, zero) = (opts(2), opts(1), opts(3));
    let (young, old) = (axis(RefModAxisSide::A), axis(RefModAxisSide::B));
    let entries = [
        RefModStackEntry::for_latent(&a, 1.0, &two),
        RefModStackEntry::for_latent(&b, 0.0, &zero),
        RefModStackEntry::for_latent(&b, 0.5, &one),
        RefModStackEntry::for_latent(&a, 1.0, &young),
        RefModStackEntry::for_latent(&b, 1.0, &old),
    ];
    let comp = |value: f32, retention: f32| RefModComposition {
        retention,
        axes: vec![RefModAxis {
            id: "age".into(),
            value,
        }],
        ..Default::default()
    };
    let r = resolve_composition(&entries, &comp(-0.6, 1.0)).unwrap();
    let order: Vec<(usize, u32)> = r.blocks.iter().map(|b| (b.entry, b.copy)).collect();
    assert_eq!(order, vec![(0, 0), (0, 1), (2, 0), (3, 0)]);
    assert_eq!(
        r.active_entries,
        vec![0, 2, 3],
        "zero strength and the B side drop"
    );
    close(
        &r.blocks.iter().map(|b| b.strength).collect::<Vec<_>>(),
        &[1.0, 1.0, 0.5, 0.6],
        1e-7,
    );
    assert_eq!(r.total_tokens, 4 + 4 + 12 + 4, "copies count in full");
    assert_eq!(r.expanded_entries, 4);
    assert!(!r.scrambled);
    // Positive selects B; the dead zone selects neither.
    let r = resolve_composition(&entries, &comp(0.8, 1.0)).unwrap();
    assert_eq!(r.blocks.last().unwrap().entry, 4);
    assert!((r.blocks.last().unwrap().strength - 0.8).abs() < 1e-7);
    let r = resolve_composition(&entries, &comp(1e-7, 1.0)).unwrap();
    assert!(r.blocks.iter().all(|b| b.entry < 3));
    // Upstream's axis table: side and strength per value.
    for row in v["axis_values"].as_array().unwrap() {
        let value = row["value"].as_f64().unwrap() as f32;
        let r = resolve_composition(&entries[3..], &comp(value, 1.0)).unwrap();
        match row["side"].as_str().unwrap() {
            "skip" => assert!(r.blocks.is_empty()),
            side => {
                assert_eq!(r.blocks[0].entry, if side == "a" { 0 } else { 1 });
                let want = row["strength"].as_f64().unwrap() as f32;
                assert!((r.blocks[0].strength - want).abs() < 1e-7);
            }
        }
    }
    // Retention multiplies every row and zero retention removes every block.
    for row in v["effective_strength"].as_array().unwrap() {
        let s = row["row_strength"].as_f64().unwrap() as f32;
        let ret = row["retention"].as_f64().unwrap() as f32;
        let one = opts(1);
        let e = [RefModStackEntry::for_latent(&a, s, &one)];
        let r = resolve_composition(
            &e,
            &RefModComposition {
                retention: ret,
                ..Default::default()
            },
        )
        .unwrap();
        let want = row["eff"].as_f64().unwrap() as f32;
        if want == 0.0 {
            assert!(r.blocks.is_empty() && r.total_tokens == 0);
        } else {
            assert!((r.blocks[0].strength - want).abs() < 1e-6);
        }
    }
    for (name, want) in v["retention_presets"].as_object().unwrap() {
        assert_eq!(retention_preset(name), Some(want.as_f64().unwrap() as f32));
    }
    // Scramble operates on whole expanded entries (copies included), CPython-exact.
    let eight = opts(8);
    let e = [RefModStackEntry::for_latent(&a, 1.0, &eight)];
    let r = resolve_composition(
        &e,
        &RefModComposition {
            scramble_seed: Some(42),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.scrambled);
    assert_eq!(
        r.blocks.iter().map(|b| b.copy).collect::<Vec<_>>(),
        vec![3, 4, 6, 7]
    );
    assert_eq!(r.total_tokens, 16);
    let one = opts(1);
    let single = [RefModStackEntry::for_latent(&a, 1.0, &one)];
    assert!(
        !resolve_composition(
            &single,
            &RefModComposition {
                scramble_seed: Some(42),
                ..Default::default()
            }
        )
        .unwrap()
        .scrambled
    );
}

#[test]
fn prompt_hints_follow_active_rows_and_the_vector() {
    let v = vectors();
    let rows: Vec<(String, String)> = v["prompt_hint"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| (r[0].as_str().unwrap().into(), r[1].as_str().unwrap().into()))
        .collect();
    assert_eq!(
        prompt_hint(rows.iter().map(|(c, d)| (c.as_str(), d.as_str()))),
        v["prompt_hint"]["output"].as_str().unwrap()
    );
    let meta = |c: &str, d: &str| {
        let object = serde_json::json!({"concept_type": c, "description": d});
        RefModMeta::from_json_object(object.as_object().unwrap(), "m", [1, 4, 4]).unwrap()
    };
    let metas = [
        meta("identity", "ginger woman"),
        meta("style", "watercolor"),
        meta("pose_motion", "slow twirl"),
    ];
    let a = stack_latent(1);
    let (three, one) = (opts(3), opts(1));
    let entries = [
        RefModStackEntry::for_latent(&a, 1.0, &three),
        RefModStackEntry::for_latent(&a, 0.0, &one),
        RefModStackEntry::for_latent(&a, 0.4, &one),
    ];
    let r = resolve_composition(
        &entries,
        &RefModComposition {
            scramble_seed: Some(7),
            ..Default::default()
        },
    )
    .unwrap();
    // Copies are not repeated, a dropped row says nothing, scrambling does not reorder hints.
    assert_eq!(
        r.prompt_hint(&metas.iter().collect::<Vec<_>>()),
        "identity: ginger woman; pose_motion: slow twirl"
    );
}

#[test]
fn composition_validation_is_typed_and_actionable() {
    let a = stack_latent(2);
    let one = opts(1);
    let ok = [RefModStackEntry::for_latent(&a, 1.0, &one)];
    let bad = |c: RefModComposition| resolve_composition(&ok, &c).unwrap_err();
    assert!(matches!(
        bad(RefModComposition {
            retention: 1.5,
            ..Default::default()
        }),
        RefModComposeError::Retention(_)
    ));
    let axes = |ids: &[(&str, f32)]| RefModComposition {
        axes: ids
            .iter()
            .map(|&(id, value)| RefModAxis {
                id: id.into(),
                value,
            })
            .collect(),
        ..Default::default()
    };
    assert!(matches!(
        bad(axes(&[("x", 0.1), ("x", 0.2)])),
        RefModComposeError::AxisId(_)
    ));
    assert!(matches!(
        bad(axes(&[("", 0.1)])),
        RefModComposeError::AxisId(_)
    ));
    assert!(matches!(
        bad(axes(&[("x", -1.5)])),
        RefModComposeError::AxisValue { .. }
    ));
    assert!(matches!(
        bad(RefModComposition {
            step_curve: Some(RefModCurveEnvelope {
                value: 2.0,
                ..RefModCurveEnvelope::FLAT
            }),
            ..Default::default()
        }),
        RefModComposeError::CurveValue { .. }
    ));
    let entry_err = |s: f32, o: RefModEntryOptions| {
        resolve_composition(
            &[RefModStackEntry::for_latent(&a, s, &o)],
            &RefModComposition::default(),
        )
        .unwrap_err()
    };
    assert!(matches!(
        entry_err(1.2, opts(1)),
        RefModComposeError::Strength { entry: 0, .. }
    ));
    let e = entry_err(1.0, opts(11));
    assert!(e.to_string().contains("1..=10"), "{e}");
    let e = entry_err(
        1.0,
        RefModEntryOptions {
            axis: Some(RefModAxisMembership {
                axis: "missing".into(),
                side: RefModAxisSide::B,
            }),
            ..Default::default()
        },
    );
    assert!(e.to_string().contains("add the axis"), "{e}");
    let e = entry_err(
        1.0,
        RefModEntryOptions {
            frame_curve: Some(RefModFrameCurve::PerFrame {
                values: vec![1.0; 3],
            }),
            ..Default::default()
        },
    );
    assert!(
        matches!(e, RefModComposeError::PerFrameLength { .. }),
        "{e}"
    );
    let e = entry_err(
        1.0,
        RefModEntryOptions {
            frame_curve: Some(RefModFrameCurve::ControlPoints { points: vec![] }),
            ..Default::default()
        },
    );
    assert!(matches!(e, RefModComposeError::CurvePoints { .. }), "{e}");
    let many: Vec<_> = (0..=REFMOD_MAX_ENTRIES_PER_REQUEST)
        .map(|_| RefModStackEntry::for_latent(&a, 1.0, &one))
        .collect();
    assert!(matches!(
        resolve_composition(&many, &RefModComposition::default()).unwrap_err(),
        RefModComposeError::TooManyEntries { .. }
    ));
}

#[test]
fn serde_names_are_stable_and_legacy_forms_read() {
    let comp = RefModComposition {
        retention: 0.7,
        axes: vec![RefModAxis {
            id: "age".into(),
            value: -0.5,
        }],
        scramble_seed: Some(9),
        step_curve: Some(RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT),
    };
    let json = serde_json::to_value(&comp).unwrap();
    assert_eq!(
        json,
        serde_json::json!({
            "retention": 0.699999988079071,
            "axes": [{"id": "age", "value": -0.5}],
            "scrambleSeed": 9,
            "stepCurve": {"direction": "concept_at_end", "shape": "ease", "value": 1.0}
        })
    );
    assert_eq!(
        serde_json::from_value::<RefModComposition>(json).unwrap(),
        comp
    );
    assert_eq!(
        serde_json::to_value(RefModComposition::default()).unwrap(),
        serde_json::json!({})
    );
    let legacy: RefModComposition = serde_json::from_str(
        r#"{"retention": "attribute_transfer", "scrambleSeed": -1,
            "stepCurve": {"direction": "decrease", "shape": "linear", "value": 0.5}}"#,
    )
    .unwrap();
    assert_eq!(legacy.retention, 0.4);
    assert_eq!(legacy.scramble_seed, None);
    assert_eq!(
        legacy.step_curve.unwrap().direction,
        RefModCurveDirection::ConceptAtEnd
    );
    for bad in [
        r#"{"retention": "strong"}"#,
        r#"{"scrambleSeed": 2147483648}"#,
        r#"{"retention": 1, "typo": true}"#,
    ] {
        assert!(
            serde_json::from_str::<RefModComposition>(bad).is_err(),
            "{bad}"
        );
    }
    let options = RefModEntryOptions {
        copies: 3,
        axis: Some(RefModAxisMembership {
            axis: "age".into(),
            side: RefModAxisSide::B,
        }),
        frame_curve: Some(RefModFrameCurve::ControlPoints {
            points: vec![[0.0, 1.0], [1.0, 0.0]],
        }),
    };
    let json = serde_json::to_value(&options).unwrap();
    assert_eq!(
        json,
        serde_json::json!({
            "copies": 3,
            "axis": {"axis": "age", "side": "b"},
            "frameCurve": {"type": "controlPoints", "points": [[0.0, 1.0], [1.0, 0.0]]}
        })
    );
    assert_eq!(
        serde_json::from_value::<RefModEntryOptions>(json).unwrap(),
        options
    );
    assert_eq!(
        serde_json::from_str::<RefModEntryOptions>("{}").unwrap(),
        RefModEntryOptions::default()
    );
    let e = serde_json::from_str::<RefModEntryOptions>(r#"{"copise": 2}"#)
        .unwrap_err()
        .to_string();
    assert!(e.contains("unknown field `copise`"), "{e}");
    let env: RefModFrameCurve = serde_json::from_str(
        r#"{"type": "envelope", "direction": "concept_at_middle", "shape": "bump", "value": 0.5}"#,
    )
    .unwrap();
    assert_eq!(env.envelope().unwrap().shape, RefModCurveShape::Bump);
    assert!(serde_json::from_str::<RefModFrameCurve>(
        r#"{"type": "envelope", "direction": "constant", "shape": "linear", "value": 1, "x": 1}"#
    )
    .is_err());
}

/// A minimal valid 1x1 RGB PNG.
fn tiny_png() -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
    let chunk = |out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let mut crc = 0xffff_ffffu32;
        for &b in kind.iter().chain(data) {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        out.extend_from_slice(&(!crc).to_be_bytes());
    };
    chunk(&mut out, b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0]);
    // zlib stream of one filter byte + one RGB pixel (stored block).
    chunk(
        &mut out,
        b"IDAT",
        &[
            0x78, 0x01, 0x01, 0x04, 0x00, 0xfb, 0xff, 0x00, 0xff, 0x00, 0x00, 0x03, 0x01, 0x01,
            0x00,
        ],
    );
    chunk(&mut out, b"IEND", &[]);
    out
}

#[test]
fn graph_presets_round_trip_png_json_and_legacy_forms() {
    let curve = RefModCurveEnvelope {
        direction: RefModCurveDirection::ConceptAtMiddle,
        shape: RefModCurveShape::Sigmoid,
        value: 0.75,
    };
    let json = export_graph_preset_json(&curve);
    assert_eq!(
        json,
        r#"{"direction": "concept_at_middle", "shape": "sigmoid", "value": 0.75}"#
    );
    assert_eq!(
        export_graph_preset_json(&RefModCurveEnvelope::FLAT),
        r#"{"direction": "constant", "shape": "linear", "value": 1.0}"#
    );
    assert_eq!(import_graph_preset(json.as_bytes()).unwrap(), curve);
    let tenth = RefModCurveEnvelope {
        value: 0.1,
        ..RefModCurveEnvelope::FLAT
    };
    let tenth_json = export_graph_preset_json(&tenth);
    assert!(tenth_json.ends_with("\"value\": 0.1}"), "{tenth_json}");
    assert_eq!(import_graph_preset(tenth_json.as_bytes()).unwrap(), tenth);
    let png = export_graph_preset_png(&tiny_png(), &curve).unwrap();
    assert_eq!(import_graph_preset(&png).unwrap(), curve);
    // Re-export replaces the graph chunk rather than stacking a second one.
    let again = export_graph_preset_png(&png, &RefModCurveEnvelope::FLAT).unwrap();
    assert_eq!(
        import_graph_preset(&again).unwrap(),
        RefModCurveEnvelope::FLAT
    );
    assert_eq!(
        again.len(),
        png.len() - json.len() + export_graph_preset_json(&RefModCurveEnvelope::FLAT).len()
    );
    // Legacy JSON: `value` defaults to 1.0 and takes what Python's float() takes.
    let legacy =
        import_graph_preset(br#"{"direction": "concept_at_end", "shape": "ease"}"#).unwrap();
    assert_eq!(legacy, RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT);
    let text_value =
        import_graph_preset(br#"{"direction": "constant", "shape": "dip", "value": "0.5"}"#)
            .unwrap();
    assert_eq!(text_value.value, 0.5);
    for (name, direction, shape) in [
        (
            "flat",
            RefModCurveDirection::Constant,
            RefModCurveShape::Linear,
        ),
        (
            "fade_in",
            RefModCurveDirection::ConceptAtStart,
            RefModCurveShape::Linear,
        ),
        (
            "fade_out",
            RefModCurveDirection::ConceptAtEnd,
            RefModCurveShape::Linear,
        ),
        (
            "bump",
            RefModCurveDirection::ConceptAtStart,
            RefModCurveShape::Bump,
        ),
        ("dip", RefModCurveDirection::Constant, RefModCurveShape::Dip),
    ] {
        let c = import_legacy_curve_name(name).unwrap();
        assert_eq!((c.direction, c.shape, c.value), (direction, shape, 1.0));
    }
    assert!(matches!(
        import_legacy_curve_name("wobble"),
        Err(RefModPresetError::UnknownLegacyCurve(_))
    ));
    // Upstream's preset reader refuses the pre-rename direction aliases and unknown names.
    assert!(matches!(
        import_graph_preset(br#"{"direction": "increase", "shape": "ease"}"#),
        Err(RefModPresetError::UnknownDirection(_))
    ));
    assert!(matches!(
        import_graph_preset(br#"{"direction": "constant", "shape": "wavy"}"#),
        Err(RefModPresetError::UnknownShape(_))
    ));
    assert!(matches!(
        import_graph_preset(br#"{"direction": "constant", "shape": "ease", "value": 3}"#),
        Err(RefModPresetError::BadValue(_))
    ));
    assert!(matches!(
        import_graph_preset(&tiny_png()),
        Err(RefModPresetError::MissingGraphChunk)
    ));
    assert!(matches!(
        import_graph_preset(b"hello"),
        Err(RefModPresetError::NotAPreset)
    ));
    let mut corrupt = png.clone();
    let at = corrupt.len() - 20;
    corrupt[at] ^= 0xff;
    assert!(matches!(
        import_graph_preset(&corrupt),
        Err(RefModPresetError::Png(_))
    ));
}

/// SW-6062 (E7): one shared expanded-token ceiling, derived from the H3 planner's own limits and
/// enforced by the resolver with an error naming the total and the limit.
#[test]
fn the_resolver_refuses_more_expanded_tokens_than_the_shared_ceiling() {
    assert_eq!(REFMOD_MAX_EXPANDED_TOKENS, 3 * 142 * 1008);
    assert_eq!(REFMOD_MAX_EXPANDED_TOKENS, 429_408);
    // A 65 536-token RefMod (the per-file bound): six copies fit, seven do not.
    let options = |copies| RefModEntryOptions {
        copies,
        ..Default::default()
    };
    let entry = |options| RefModStackEntry {
        frames: 16,
        height: 128,
        width: 128,
        strength: 1.0,
        options,
    };
    let six = options(6);
    let r = resolve_composition(&[entry(&six)], &RefModComposition::default()).unwrap();
    assert_eq!(r.total_tokens, 6 * 65_536);
    let seven = options(7);
    let e = resolve_composition(&[entry(&seven)], &RefModComposition::default()).unwrap_err();
    assert_eq!(
        e,
        RefModComposeError::TooManyTokens {
            total: 7 * 65_536,
            max: REFMOD_MAX_EXPANDED_TOKENS
        }
    );
    let message = e.to_string();
    assert!(
        message.contains("458752") && message.contains("429408"),
        "{message}"
    );
    // The ceiling counts what is packed: a dropped row (strength 0) costs nothing.
    let mut dropped = entry(&seven);
    dropped.strength = 0.0;
    let r = resolve_composition(&[entry(&six), dropped], &RefModComposition::default()).unwrap();
    assert_eq!(r.total_tokens, 6 * 65_536);
}
