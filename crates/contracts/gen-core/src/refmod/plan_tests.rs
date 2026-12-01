//! SW-6057 pure tests: the recipe wire format, folder expansion, the extraction plan, the pure
//! pooling/mask arithmetic against `testdata/test_vectors.json`, and plan ↔ execution agreement
//! through the shared pipeline with a **synthetic encoder** (a closure returning deterministic
//! latents of the planned shape — no VAE, no refinement optimiser). Anything that runs the VAE or
//! the refinement optimiser is a model-proof case in the H3 engine crates.

use super::*;
use crate::media::Image;
use crate::runtime::{CancelFlag, Progress};
use serde_json::{json, Value};

const VECTORS: &str = include_str!("testdata/test_vectors.json");

fn vectors() -> Value {
    serde_json::from_str(VECTORS).unwrap()
}

fn image(w: u32, h: u32) -> Image {
    Image {
        width: w,
        height: h,
        pixels: (0..w * h * 3).map(|i| (i % 251) as u8).collect(),
    }
}

fn video(label: &str, w: u32, h: u32, frames: usize, fps: f32) -> RefModSource {
    RefModSource::video(label, (0..frames).map(|_| image(w, h)).collect(), fps)
}

fn info(label: &str, kind: RefModMediaKind, w: u32, h: u32, frames: usize) -> RefModPlanInput {
    RefModPlanInput::Media(RefModSourceInfo {
        label: label.into(),
        kind,
        width: w,
        height: h,
        frames,
        fps: (kind == RefModMediaKind::Video).then_some(24.0),
    })
}

/// A deterministic, frame-distinct latent of `shape` (distinct frames survive the dedup).
fn synthetic(shape: [usize; 4], seed: usize) -> RefModRawLatent {
    let n = shape.iter().product::<usize>();
    RefModRawLatent::new(
        shape,
        (0..n)
            .map(|i| ((i as f32) * 0.37 + seed as f32 * 1.7).sin() * 2.0)
            .collect(),
    )
    .unwrap()
}

/// Run the shared pipeline with the synthetic encoder; returns the artifact, the latents the
/// encoder handed over (in order) and the progress events.
fn run_synthetic(
    req: &RefModExtractRequest,
) -> (
    crate::Result<RefModArtifact>,
    Vec<RefModRawLatent>,
    Vec<Progress>,
) {
    let mut handed = Vec::new();
    let mut events = Vec::new();
    let r = run_extraction(
        req,
        RefModEncoderGeometry::MINIMAX_H3,
        "test",
        &mut |ps, _src, _| {
            let [t, h, w] = ps.encoded_latent;
            let l = synthetic([24, t, h, w], ps.input_index);
            handed.push(l.clone());
            Ok(l)
        },
        &mut |p| events.push(p),
    );
    (r, handed, events)
}

fn request(sources: Vec<RefModSource>, recipe: RefModRecipe) -> RefModExtractRequest {
    RefModExtractRequest {
        sources,
        mask: None,
        recipe,
        cancel: CancelFlag::default(),
    }
}

fn f16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| crate::numeric::round_f16(x)).collect()
}

// --- recipe wire format ---------------------------------------------------------------------------

#[test]
fn the_identity_preset_serializes_with_stable_field_names() {
    let got = serde_json::to_value(RefModRecipe::identity("adele")).unwrap();
    assert_eq!(
        got,
        json!({
            "name": "adele", "description": "", "conceptType": "identity", "tags": [],
            "mode": "encode", "shortEdge": 1024, "canvas": {"kind": "firstSource"},
            "crop": "center", "poolH": 16, "poolW": 16, "latentFrames": 16,
            "frameSnap": "causal4k1", "refineSteps": 0, "refineLr": 0.02, "multiplier": 1,
            "maxTokens": 8192, "dedupThreshold": 0.02, "backgroundRetention": 0.0
        })
    );
    let back: RefModRecipe = serde_json::from_value(got).unwrap();
    assert_eq!(back, RefModRecipe::identity("adele"));
}

#[test]
fn every_recipe_field_round_trips_losslessly() {
    let r = RefModRecipe {
        name: "n/a".into(),
        description: "a ginger woman".into(),
        concept_type: RefModConcept::PoseMotion,
        tags: vec!["dance".into()],
        mode: RefModMode::Encode,
        short_edge: 768,
        canvas: RefModCanvas::Fixed {
            width: 1024,
            height: 576,
        },
        crop: RefModCrop::Stretch,
        pool_h: 32,
        pool_w: 8,
        latent_frames: 7,
        frame_snap: RefModFrameSnap::Clip17k5,
        refine_steps: 150,
        refine_lr: 0.013,
        multiplier: 4,
        max_tokens: 3000,
        dedup_threshold: 0.05,
        background_retention: 0.35,
    };
    let text = serde_json::to_string(&r).unwrap();
    assert_eq!(serde_json::from_str::<RefModRecipe>(&text).unwrap(), r);
    for v in [
        RefModRecipe::default(),
        RefModRecipe::pooled("p"),
        RefModRecipe::refined("r"),
    ] {
        let t = serde_json::to_string(&v).unwrap();
        assert_eq!(serde_json::from_str::<RefModRecipe>(&t).unwrap(), v);
    }
    let v = serde_json::to_value(&r).unwrap();
    assert_eq!(
        v["canvas"],
        json!({"kind": "fixed", "width": 1024, "height": 576})
    );
    assert_eq!(v["conceptType"], json!("pose_motion"));
    assert_eq!(v["frameSnap"], json!("clip17k5"));
    assert_eq!(v["crop"], json!("stretch"));
}

#[test]
fn a_partial_recipe_takes_upstream_defaults_and_unknown_fields_are_refused() {
    let r: RefModRecipe = serde_json::from_value(json!({"name": "x", "mode": "pooled"})).unwrap();
    assert_eq!(r.mode, RefModMode::Training);
    assert_eq!(
        (r.short_edge, r.pool_h, r.pool_w, r.latent_frames),
        (1024, 16, 16, 16)
    );
    assert_eq!((r.refine_steps, r.multiplier, r.max_tokens), (500, 1, 5120));
    assert_eq!(r.concept_type, RefModConcept::Generic);
    let full: RefModRecipe = serde_json::from_value(json!({"name": "x", "mode": "full"})).unwrap();
    assert_eq!(full.mode, RefModMode::Encode);
    let e = serde_json::from_value::<RefModRecipe>(json!({"name": "x", "poolSize": 8}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("unknown field `poolSize`"), "{e}");
    let e = serde_json::from_value::<RefModRecipe>(json!({"conceptType": "general"}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("unknown variant `general`"), "{e}");
}

#[test]
fn concept_types_are_upstreams_verbatim_list() {
    let names: Vec<&str> = RefModConcept::ALL.iter().map(|c| c.as_str()).collect();
    assert_eq!(names, CONCEPT_TYPES);
    for c in RefModConcept::ALL {
        assert_eq!(c.as_str().parse::<RefModConcept>().unwrap(), c);
        assert_eq!(serde_json::to_value(c).unwrap(), json!(c.as_str()));
    }
    // Verbatim `core:59-66` comments, for all six.
    let glosses: Vec<&str> = RefModConcept::ALL
        .iter()
        .map(|c| c.upstream_description())
        .collect();
    assert_eq!(
        glosses,
        vec![
            "unspecified / mixed",
            "a specific person/character — use mode=\"encode\" for this",
            "a pose, dance, gesture, camera move",
            "an outfit / garment, decoupled from who's wearing it",
            "environment / set / location plate",
            "look/grade/animation style, not a concrete subject",
        ]
    );
    assert_eq!(
        auto_tags(2, 1, 3, Some(0.25)),
        vec!["2 img, 1 vid", "x3 repeat", "masked (bg_retention=0.25)"]
    );
    assert_eq!(auto_tags(1, 0, 1, None), vec!["1 img, 0 vid"]);
}

// --- pure arithmetic vs the upstream vectors -------------------------------------------------------

#[test]
fn aspect_grid_snap_and_sampler_match_the_vectors() {
    let v = vectors();
    for case in v["aspect_grid"].as_array().unwrap() {
        let hw = case["src_hw"].as_array().unwrap();
        let (h, w) = (hw[0].as_f64().unwrap(), hw[1].as_f64().unwrap());
        let got = aspect_grid(
            case["pool_h"].as_u64().unwrap() as u32,
            case["pool_w"].as_u64().unwrap() as u32,
            h / w,
        );
        let want = case["grid"].as_array().unwrap();
        assert_eq!(
            [got.0 as u64, got.1 as u64],
            [want[0].as_u64().unwrap(), want[1].as_u64().unwrap()],
            "{case}"
        );
    }
    for (n, want) in v["snap_causal_4k1"].as_object().unwrap() {
        let n: usize = n.parse().unwrap();
        assert_eq!(snap_causal_4k1(n) as u64, want.as_u64().unwrap(), "n={n}");
    }
    for (key, want) in v["linspace_round_half_even"].as_object().unwrap() {
        // "0..N n=K"
        let (range, k) = key.split_once(" n=").unwrap();
        let last: usize = range.trim_start_matches("0..").parse().unwrap();
        let got = linspace_indices(last + 1, k.parse().unwrap());
        let want: Vec<usize> = want
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(got, want, "{key}");
    }
    assert_eq!(snap_clip_17k5(4), None);
    assert_eq!(snap_clip_17k5(5), Some(5));
    assert_eq!(snap_clip_17k5(21), Some(5));
    assert_eq!(snap_clip_17k5(22), Some(22));
}

#[test]
fn mask_pooling_and_background_retention_match_the_vectors() {
    let v = &vectors()["mask_latent"];
    let (shape, z) = latent4(&v["latent"]);
    let mask: Vec<f32> = v["mask_px_8x8_topleft_quadrant"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
        })
        .collect();
    let grid = mask_to_latent_grid(&mask, (8, 8), (8, 8), (4, 4));
    let want_grid: Vec<f32> = v["mask_latent_hw"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
        })
        .collect();
    close(&grid, &want_grid, 1e-6);
    let r = v["background_retention"].as_f64().unwrap() as f32;
    let got = mask_latent(&z, shape, &grid, r);
    close(&got, &latent4(&v["output"]).1, 1e-5);
    // Out-of-range mask values are clamped, as upstream clamps.
    let wild: Vec<f32> = mask.iter().map(|m| m * 5.0 - 2.0).collect();
    let g = mask_to_latent_grid(&wild, (8, 8), (8, 8), (4, 4));
    assert!(g.iter().all(|x| (0.0..=1.0).contains(x)));
}

#[test]
fn pooling_is_adaptive_average_pooling_and_refuses_odd_grids() {
    let (shape, z) = ([1, 2, 4, 6], (0..48).map(|i| i as f32).collect::<Vec<_>>());
    assert_eq!(
        pool_latent(&z, shape, [2, 4, 6]).unwrap(),
        z,
        "same shape is untouched"
    );
    let pooled = pool_latent(&z, shape, [1, 2, 2]).unwrap();
    // Frame mean of each 2x3 quadrant across both frames.
    assert_eq!(pooled, vec![16.0, 19.0, 28.0, 31.0]);
    assert!(pool_latent(&z, shape, [1, 3, 2]).is_err());
}

#[test]
fn encoder_geometry_counts_latent_frames_like_the_h3_vae() {
    let g = RefModEncoderGeometry::MINIMAX_H3;
    for (frames, want) in [
        (1, 1),
        (2, 2),
        (13, 2),
        (17, 2),
        (22, 7),
        (97, 27),
        (240, 72),
    ] {
        assert_eq!(g.latent_frames(frames), want, "{frames} frames");
    }
    assert!(RefModEncoderGeometry { token_drop: 5, ..g }
        .validate()
        .is_err());
}

// --- folder expansion -----------------------------------------------------------------------------

#[test]
fn folder_expansion_follows_upstream_order_and_caps() {
    let names = [
        ("b.PNG", true),
        ("a.mp4", true),
        ("notes.txt", true),
        ("sub", false),
        ("c.gif", true),
        (".png", true),
        ("A.jpg", true),
        ("z.webm", true),
        ("m.Jpeg", true),
    ];
    let entries: Vec<RefModFolderEntry> = names
        .iter()
        .map(|(n, f)| RefModFolderEntry {
            name: n.to_string(),
            is_file: *f,
        })
        .collect();
    let l = plan_folder(&entries, &RefModFolderOptions::default()).unwrap();
    let order: Vec<(&str, RefModMediaKind)> =
        l.items.iter().map(|i| (i.name.as_str(), i.kind)).collect();
    use RefModMediaKind::{Image as I, Video as V};
    assert_eq!(
        order,
        vec![
            ("A.jpg", I),
            ("b.PNG", I),
            ("c.gif", I),
            ("m.Jpeg", I),
            ("a.mp4", V),
            ("z.webm", V)
        ]
    );
    assert!(l.items[2].gif);
    let skipped: Vec<(&str, &RefModFolderSkipReason)> = l
        .skipped
        .iter()
        .map(|s| (s.name.as_str(), &s.reason))
        .collect();
    assert_eq!(
        skipped,
        vec![
            (".png", &RefModFolderSkipReason::UnsupportedExtension),
            ("notes.txt", &RefModFolderSkipReason::UnsupportedExtension),
            ("sub", &RefModFolderSkipReason::NotAFile),
        ]
    );
    let capped = plan_folder(
        &entries,
        &RefModFolderOptions {
            max_items: 5,
            gif_frames: RefModGifFrames::All,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(capped.items.len(), 5);
    assert_eq!(
        capped.items[2].kind,
        RefModMediaKind::Video,
        "a GIF decoded in full"
    );
    assert_eq!(
        capped.skipped.last().unwrap(),
        &RefModFolderSkip {
            name: "z.webm".into(),
            reason: RefModFolderSkipReason::BeyondMaxItems
        }
    );
    assert!(plan_folder(&entries[2..4], &RefModFolderOptions::default()).is_err());
    assert!(plan_folder(
        &entries,
        &RefModFolderOptions {
            max_items: 0,
            ..Default::default()
        }
    )
    .is_err());
    // Load-time caps.
    assert_eq!(folder_image_size(2048, 1024, 1024), (1024, 512));
    assert_eq!(folder_image_size(1000, 333, 500), (500, 166));
    assert_eq!(folder_image_size(800, 600, 1024), (800, 600));
    assert_eq!(folder_image_size(5000, 1, 1024), (1024, 1));
    assert_eq!(
        folder_video_frame_indices(10, 240),
        (0..10).collect::<Vec<_>>()
    );
    assert_eq!(folder_video_frame_indices(10, 4), vec![0, 3, 6, 9]);
    assert_eq!(folder_video_frame_indices(100, 3), vec![0, 50, 99]);
    assert_eq!(folder_video_frame_indices(5, 4), vec![0, 1, 3, 4]);
}

// --- the plan -------------------------------------------------------------------------------------

/// Ordered still, unreadable file, video, GIF and one-frame video in `encode` mode: per-item
/// decisions and the stack, hand-computed from upstream's rules.
#[test]
fn an_encode_plan_resolves_mixed_ordered_inputs() {
    use RefModMediaKind::{Image as I, Video as V};
    let mut recipe = RefModRecipe::identity("mix");
    recipe.max_tokens = 16_384;
    let inputs = vec![
        info("still", I, 1536, 1024, 1),
        RefModPlanInput::Unreadable {
            label: "broken.png".into(),
            reason: "truncated PNG".into(),
        },
        info("clip", V, 640, 360, 30),
        info("anim.gif", V, 200, 200, 6),
        info("one-frame", V, 800, 800, 1),
    ];
    let p = plan_extraction(
        &inputs,
        RefModMaskLayout::None,
        &recipe,
        RefModEncoderGeometry::MINIMAX_H3,
    )
    .unwrap();
    assert_eq!(
        p.excluded,
        vec![RefModExclusion {
            input_index: 1,
            label: "broken.png".into(),
            reason: "unreadable: truncated PNG".into()
        }]
    );
    assert_eq!(p.canvas, Some([1536, 1024]));
    let idx: Vec<usize> = p.sources.iter().map(|s| s.input_index).collect();
    assert_eq!(idx, vec![0, 2, 3, 4]);
    let kinds: Vec<RefModMediaKind> = p.sources.iter().map(|s| s.kind).collect();
    assert_eq!(kinds, vec![I, V, V, I], "a one-frame video is a still");
    // The still already has the canvas aspect: no crop.
    assert_eq!(p.sources[0].crop, None);
    assert_eq!(p.sources[0].fit, RefModFit::CenterCrop);
    // 640x360 is wider than 3:2: x = round((640 − 640·(1.5/1.7778))/2) = 50.
    assert_eq!(
        p.sources[1].crop,
        Some(RefModCropBox {
            x: 50,
            y: 0,
            width: 540,
            height: 360
        })
    );
    // 30 frames: 16 sampled, then the 4k+1 snap keeps the first 13 → 2 latent frames.
    assert_eq!(
        p.sources[1].frame_indices,
        vec![0, 2, 4, 6, 8, 10, 12, 14, 15, 17, 19, 21, 23]
    );
    assert_eq!(p.sources[1].encoded_latent, [2, 64, 96]);
    // The GIF's 6 frames are not sampled (6 < 16) and snap to 5; a square crop of 200 to 3:2.
    assert_eq!(p.sources[2].frame_indices, vec![0, 1, 2, 3, 4]);
    assert_eq!(
        p.sources[2].crop,
        Some(RefModCropBox {
            x: 0,
            y: 33,
            width: 200,
            height: 134
        })
    );
    assert_eq!(p.sources[3].frame_indices, vec![0]);
    for s in &p.sources {
        assert_eq!((s.pixel_width, s.pixel_height), (1536, 1024));
        assert_eq!(s.stored_latent[1..], [64, 96]);
    }
    assert_eq!(p.stacked_frames, 6);
    assert_eq!(p.tokens_per_frame, 32 * 48);
    assert!(p.exact && !p.budget_fit);
    assert_eq!(p.latent_shape, [24, 6, 64, 96]);
    assert_eq!(p.estimated_tokens, 6 * 1536);
    assert_eq!(p.kind, RefModKind::Video);
    assert_eq!(p.source, "stack");
    assert_eq!(p.source_shape, "1x64x96 +2x64x96 +2x64x96 +1x64x96");
    assert_eq!(p.tags, vec!["2 img, 2 vid"]);
    assert_eq!(
        p.pool_note(6),
        "full-res 1536x1024px (short-edge cap 1024px)"
    );
    assert!(p.warnings.iter().any(|w| w.contains("trimming 16 -> 13")));
    // The plan is a serde value SceneWorks can return verbatim.
    let back: RefModPlan = serde_json::from_value(serde_json::to_value(&p).unwrap()).unwrap();
    assert_eq!(back, p);

    // Over the budget, the frame count becomes an upper bound.
    recipe.max_tokens = 8192;
    let p = plan_extraction(
        &inputs,
        RefModMaskLayout::None,
        &recipe,
        RefModEncoderGeometry::MINIMAX_H3,
    )
    .unwrap();
    assert!(p.budget_fit && !p.exact);
    assert_eq!(p.latent_shape, [24, 5, 64, 96]);
}

#[test]
fn a_training_plan_pools_to_source_zeros_aspect_grid() {
    use RefModMediaKind::{Image as I, Video as V};
    let p = plan_extraction(
        &[
            info("portrait", I, 1024, 1536, 1),
            info("clip", V, 640, 360, 40),
        ],
        RefModMaskLayout::None,
        &RefModRecipe::pooled("p"),
        RefModEncoderGeometry::MINIMAX_H3,
    )
    .unwrap();
    assert_eq!(p.canvas, None, "training resizes each source on its own");
    assert_eq!(p.pool_grid, Some([16, 10]));
    assert_eq!(p.sources[0].encoded_latent, [1, 96, 64]);
    assert_eq!(p.sources[0].stored_latent, [1, 16, 10]);
    // 40 frames, no sampling, snap to 37 → 5·ceil(37/17) − 3 = 12 latent frames, under the 16 cap.
    assert_eq!(p.sources[1].frame_indices.len(), 37);
    assert_eq!(
        (p.sources[1].pixel_width, p.sources[1].pixel_height),
        (640, 352)
    );
    assert_eq!(p.sources[1].encoded_latent, [12, 22, 40]);
    assert_eq!(p.sources[1].stored_latent, [12, 16, 10]);
    assert_eq!(p.latent_shape, [24, 13, 16, 10]);
    assert_eq!(p.estimated_tokens, 13 * 40);
    assert_eq!(p.pool_note(13), "13x16x10");
    assert_eq!(p.source_shape, "1x96x64 +12x22x40");
    assert!(p.warnings.iter().any(|w| w.contains("16x16 -> 16x10")));
    // A long video's pooled frames are capped at latentFrames.
    let long = plan_extraction(
        &[info("long", V, 640, 360, 200)],
        RefModMaskLayout::None,
        &RefModRecipe::pooled("p"),
        RefModEncoderGeometry::MINIMAX_H3,
    )
    .unwrap();
    assert_eq!(long.sources[0].stored_latent[0], 16);
    assert_eq!(long.source, "video");
    // The identity-in-training warning.
    let mut r = RefModRecipe::pooled("p");
    r.concept_type = RefModConcept::Identity;
    r.pool_h = 8;
    r.pool_w = 8;
    let w = plan_extraction(
        &[info("x", I, 64, 64, 1)],
        RefModMaskLayout::None,
        &r,
        RefModEncoderGeometry::MINIMAX_H3,
    )
    .unwrap()
    .warnings;
    assert!(w.iter().any(|w| w.contains("concept 'identity'")), "{w:?}");
}

#[test]
fn fixed_canvas_stretch_and_frame_snaps_are_planned() {
    use RefModMediaKind::{Image as I, Video as V};
    let mut r = RefModRecipe::identity("c");
    r.canvas = RefModCanvas::Fixed {
        width: 1024,
        height: 1024,
    };
    r.crop = RefModCrop::Stretch;
    r.frame_snap = RefModFrameSnap::None;
    let p = plan_extraction(
        &[info("wide", I, 1920, 1080, 1), info("v", V, 64, 64, 10)],
        RefModMaskLayout::None,
        &r,
        RefModEncoderGeometry::MINIMAX_H3,
    )
    .unwrap();
    for s in &p.sources {
        assert_eq!((s.fit, s.crop), (RefModFit::Stretch, None));
        assert_eq!((s.pixel_width, s.pixel_height), (1024, 1024));
    }
    assert_eq!(p.sources[1].frame_indices.len(), 10, "no snap");
    r.frame_snap = RefModFrameSnap::Clip17k5;
    let p = plan_extraction(
        &[info("v", V, 64, 64, 30)],
        RefModMaskLayout::None,
        &r,
        RefModEncoderGeometry::MINIMAX_H3,
    )
    .unwrap();
    // 30 → 16 sampled → 17k+5 keeps 5.
    assert_eq!(p.sources[0].frame_indices.len(), 5);
    let e = plan_extraction(
        &[info("short", V, 64, 64, 4)],
        RefModMaskLayout::None,
        &r,
        RefModEncoderGeometry::MINIMAX_H3,
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("needs at least 5"), "{e}");
}

#[test]
fn plan_refusals_are_typed_and_actionable() {
    use RefModMediaKind::Image as I;
    let r = RefModRecipe::identity("x");
    let geo = RefModEncoderGeometry::MINIMAX_H3;
    let err =
        |inputs: &[RefModPlanInput], mask| plan_extraction(inputs, mask, &r, geo).unwrap_err();
    let e = err(
        &[info("a", I, 64, 64, 1), info("b", I, 64, 64, 1)],
        RefModMaskLayout::PerSource { count: 3 },
    );
    assert!(e.to_string().contains("3 masks for 2 sources"), "{e}");
    assert!(matches!(e, RefModError::Recipe(_)));
    let e = err(
        &[RefModPlanInput::Unreadable {
            label: "a".into(),
            reason: "eof".into(),
        }],
        RefModMaskLayout::None,
    );
    assert!(e.to_string().contains("none of the 1 sources"), "{e}");
    assert!(err(&[], RefModMaskLayout::None)
        .to_string()
        .contains("at least one"));
    let e = err(&[info("empty", I, 0, 64, 1)], RefModMaskLayout::None);
    assert!(e.to_string().contains("empty source"), "{e}");
    let mut big = RefModRecipe::identity("x");
    big.short_edge = 2048;
    // Through a 4x encoder, 2048 x 16000 keeps a 512 x 4000 latent: 256 · 2000 = 512 000 tokens
    // in one frame (the shipped 16x VAE cannot reach the bound within the 16384 px edge cap).
    let e = plan_extraction(
        &[info("a", I, 2048, 16_000, 1)],
        RefModMaskLayout::None,
        &big,
        RefModEncoderGeometry {
            spatial_factor: 4,
            ..geo
        },
    )
    .unwrap_err();
    assert!(e.to_string().contains("lower shortEdge"), "{e}");
}

// --- plan ↔ execution agreement (synthetic encoder) ------------------------------------------------

#[test]
fn encode_extraction_produces_exactly_the_planned_artifact() {
    let mut recipe = RefModRecipe::identity("mix");
    recipe.max_tokens = 16_384;
    recipe.tags = vec![" face ".into(), String::new()];
    let req = request(
        vec![
            RefModSource::image("still", image(1536, 1024)),
            video("clip", 640, 360, 30, 24.0),
            video("anim.gif", 200, 200, 6, 10.0),
            video("one-frame", 800, 800, 1, 30.0),
        ],
        recipe,
    );
    let plan = req.plan(RefModEncoderGeometry::MINIMAX_H3).unwrap();
    let (a, handed, events) = run_synthetic(&req);
    let a = a.unwrap();
    assert_eq!(a.latent.shape(), plan.latent_shape);
    assert_eq!(a.token_count(), plan.estimated_tokens);
    assert_eq!(a.meta.source_shape, plan.source_shape);
    assert_eq!(a.meta.tags, vec!["2 img, 2 vid", "face"]);
    assert_eq!(a.meta.kind, plan.kind);
    assert_eq!(a.meta.pool, plan.pool_note(6));
    assert_eq!(a.meta.optimize_steps, 0);
    assert_eq!(a.meta.concept_type, "identity");
    // Stored = every source's encode, in order, through F16.
    let want: Vec<f32> = {
        let parts: Vec<RefModRawLatent> = handed
            .iter()
            .map(|l| RefModRawLatent::new(l.shape, f16(&l.data)).unwrap())
            .collect();
        stack_frames_raw(parts.iter().map(|l| (l.shape, l.data.as_slice())))
            .unwrap()
            .1
    };
    assert_eq!(a.latent.data(), want.as_slice());
    let prov = a.meta.provenance.as_ref().unwrap();
    assert_eq!(
        prov.recipe.as_ref().unwrap(),
        &serde_json::to_value(&plan.recipe).unwrap()
    );
    assert_eq!(prov.backend.as_deref(), Some("test"));
    let rec = prov.extraction.as_ref().unwrap();
    assert_eq!(rec.latent_shape, plan.latent_shape.to_vec());
    assert_eq!(rec.tokens, plan.estimated_tokens);
    assert_eq!(rec.sources, 4);
    assert_eq!(rec.kept_frames, (0..6).collect::<Vec<_>>());
    let steps = events
        .iter()
        .filter(|e| matches!(e, Progress::Step { .. }))
        .count();
    assert_eq!(steps, 4);
    assert_eq!(events.last(), Some(&Progress::PostProcessing));
    // The record and the recipe round-trip through the written file.
    let back =
        RefModArtifact::read_safetensors_bytes(&a.to_safetensors_bytes(), None, "x").unwrap();
    assert_eq!(back, a);
    let recipe: RefModRecipe =
        serde_json::from_value(back.meta.provenance.unwrap().recipe.unwrap()).unwrap();
    assert_eq!(recipe, plan.recipe);
}

#[test]
fn pooled_extraction_produces_exactly_the_planned_artifact() {
    let req = request(
        vec![
            RefModSource::image("portrait", image(1024, 1536)),
            video("clip", 640, 360, 40, 24.0),
        ],
        RefModRecipe::pooled("p"),
    );
    let plan = req.plan(RefModEncoderGeometry::MINIMAX_H3).unwrap();
    let (a, handed, _) = run_synthetic(&req);
    let a = a.unwrap();
    assert_eq!(a.latent.shape(), plan.latent_shape);
    assert_eq!(a.latent.shape(), [24, 13, 16, 10]);
    assert_eq!(a.meta.mode, "training");
    assert_eq!(a.meta.pool, "13x16x10");
    assert_eq!(a.meta.optimize_steps, 0);
    let parts: Vec<RefModRawLatent> = handed
        .iter()
        .zip(&plan.sources)
        .map(|(l, ps)| {
            let [t, h, w] = ps.stored_latent;
            RefModRawLatent::new(
                [24, t, h, w],
                f16(&pool_latent(&l.data, l.shape, ps.stored_latent).unwrap()),
            )
            .unwrap()
        })
        .collect();
    let want = stack_frames_raw(parts.iter().map(|l| (l.shape, l.data.as_slice())))
        .unwrap()
        .1;
    assert_eq!(a.latent.data(), want.as_slice());
}

#[test]
fn masked_repeated_extraction_blends_then_tiles_the_whole_stack() {
    let mut recipe = RefModRecipe::identity("m");
    recipe.multiplier = 3;
    recipe.background_retention = 0.25;
    let mut req = request(
        vec![
            RefModSource::image("a", image(64, 64)),
            RefModSource::image("b", image(64, 64)),
        ],
        recipe,
    );
    let mask = RefModMask {
        width: 8,
        height: 8,
        values: (0..64).map(|i| f32::from(u8::from(i % 8 < 4))).collect(),
    };
    req.mask = Some(RefModMaskInput::Broadcast(mask.clone()));
    let plan = req.plan(RefModEncoderGeometry::MINIMAX_H3).unwrap();
    assert!(plan.sources.iter().all(|s| s.masked));
    assert_eq!(plan.latent_shape, [24, 6, 20, 20]);
    let (a, handed, _) = run_synthetic(&req);
    let a = a.unwrap();
    assert_eq!(a.latent.shape(), plan.latent_shape);
    assert_eq!(
        a.meta.tags,
        vec!["2 img, 0 vid", "x3 repeat", "masked (bg_retention=0.25)"]
    );
    let grid = mask_to_latent_grid(&mask.values, (8, 8), (320, 320), (20, 20));
    let masked: Vec<Vec<f32>> = handed
        .iter()
        .map(|l| f16(&mask_latent(&l.data, l.shape, &grid, 0.25)))
        .collect();
    let plane = 400;
    for c in [0, 23] {
        for t in 0..6 {
            let got = &a.latent.data()[(c * 6 + t) * plane..(c * 6 + t + 1) * plane];
            let src = &masked[t % 2][c * plane..(c + 1) * plane];
            assert_eq!(got, src, "channel {c} frame {t} is source {}", t % 2);
        }
    }
    // The mask changed something, and the kept (mask = 1) cells kept the encode.
    assert_ne!(masked[0], f16(&handed[0].data));
    assert_eq!(masked[0][0], f16(&handed[0].data)[0]);
}

#[test]
fn the_pipeline_refuses_an_encoder_that_disagrees_with_the_plan_and_stops_on_cancel() {
    let req = request(
        vec![
            RefModSource::image("a", image(64, 64)),
            RefModSource::image("b", image(64, 64)),
        ],
        RefModRecipe::identity("x"),
    );
    let e = run_extraction(
        &req,
        RefModEncoderGeometry::MINIMAX_H3,
        "test",
        &mut |_, _, _| Ok(synthetic([24, 1, 10, 10], 0)),
        &mut |_| {},
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("plan predicted [24, 1, 20, 20]"), "{e}");
    let mut steps = 0;
    let r = run_extraction(
        &req,
        RefModEncoderGeometry::MINIMAX_H3,
        "test",
        &mut |ps, _, _| {
            let [t, h, w] = ps.encoded_latent;
            Ok(synthetic([24, t, h, w], 0))
        },
        &mut |p| {
            if matches!(p, Progress::Step { .. }) {
                steps += 1;
                req.cancel.cancel();
            }
        },
    );
    assert!(matches!(r, Err(crate::Error::Canceled)), "{r:?}");
    assert_eq!(steps, 1);
    // Decoded media problems are refused before any encode.
    let mut bad = request(
        vec![video("v", 32, 32, 2, f32::NAN)],
        RefModRecipe::identity("x"),
    );
    assert!(bad.validate().unwrap_err().to_string().contains("fps"));
    bad.sources = vec![RefModSource::video("v", Vec::new(), 24.0)];
    assert!(bad
        .validate()
        .unwrap_err()
        .to_string()
        .contains("no frames"));
    bad.sources = vec![RefModSource::video(
        "v",
        vec![image(32, 32), image(64, 32)],
        24.0,
    )];
    assert!(bad
        .validate()
        .unwrap_err()
        .to_string()
        .contains("shares one size"));
    bad.sources = vec![RefModSource::image("a", image(32, 32))];
    bad.mask = Some(RefModMaskInput::PerSource(vec![RefModMask {
        width: 2,
        height: 2,
        values: vec![0.5; 3],
    }]));
    assert!(bad.validate().unwrap_err().to_string().contains("mask 0"));
}

fn close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "index {i}: got {g}, want {w}");
    }
}

fn latent4(v: &Value) -> ([usize; 4], Vec<f32>) {
    let c = v.as_array().unwrap();
    let t = c[0].as_array().unwrap();
    let h = t[0].as_array().unwrap();
    let w = h[0].as_array().unwrap();
    let shape = [c.len(), t.len(), h.len(), w.len()];
    let out = c
        .iter()
        .flat_map(|ci| ci.as_array().unwrap())
        .flat_map(|ti| ti.as_array().unwrap())
        .flat_map(|hi| hi.as_array().unwrap())
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    (shape, out)
}

#[test]
fn an_image_slot_given_several_frames_keeps_frame_zero() {
    let p = plan_extraction(
        &[info("batch", RefModMediaKind::Image, 64, 64, 5)],
        RefModMaskLayout::None,
        &RefModRecipe::identity("x"),
        RefModEncoderGeometry::MINIMAX_H3,
    )
    .unwrap();
    assert_eq!(p.sources[0].kind, RefModMediaKind::Image);
    assert_eq!(p.sources[0].frame_indices, vec![0]);
    assert_eq!(p.latent_shape, [24, 1, 20, 20]);
}

// --- review round 1 ---------------------------------------------------------------------------------

/// A small deterministic generator for property-style cases.
fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn recipe_floats_round_trip_bit_exactly_through_json() {
    let mut seed = 99u64;
    for _ in 0..2000 {
        let r = RefModRecipe {
            refine_lr: lcg(&mut seed).max(1e-12),
            dedup_threshold: lcg(&mut seed),
            background_retention: lcg(&mut seed),
            ..RefModRecipe::refined("p")
        };
        let text = serde_json::to_string(&r).unwrap();
        let back: RefModRecipe = serde_json::from_str(&text).unwrap();
        assert_eq!(
            (
                back.refine_lr.to_bits(),
                back.dedup_threshold.to_bits(),
                back.background_retention.to_bits()
            ),
            (
                r.refine_lr.to_bits(),
                r.dedup_threshold.to_bits(),
                r.background_retention.to_bits()
            ),
            "{text}"
        );
    }
}

#[test]
fn refinement_matches_upstreams_adam_vectors() {
    let v = &vectors()["optimize_latent"];
    let (fs, full) = latent4(&v["z_full"]);
    let (ss, small) = latent4(&v["z_small_pooled"]);
    let lr = v["lr"].as_f64().unwrap();
    for (steps, key) in [(1, "after_1_step"), (3, "after_3_steps")] {
        let got = refine_latent(&small, ss, &full, fs, steps, lr, &CancelFlag::default()).unwrap();
        close(&got, &latent4(&v[key]).1, 1e-5);
    }
    // Zero steps is upstream's early return: the pooled latent unchanged.
    assert_eq!(
        refine_latent(&small, ss, &full, fs, 0, lr, &CancelFlag::default()).unwrap(),
        small
    );
}

/// Explicit-operator Adam: `U` built column by column from the trilinear resize of basis vectors,
/// the gradient `(2/N)·Uᵀ(U·p − z)` formed directly — independent of the tridiagonal-Gram path.
fn brute_refine(
    small: &[f32],
    ss: [usize; 4],
    full: &[f32],
    fs: [usize; 4],
    steps: u32,
    lr: f64,
) -> Vec<f32> {
    let n = small.len();
    let cols: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            let mut e = vec![0f32; n];
            e[j] = 1.0;
            math::trilinear_resize(&e, ss, [fs[1], fs[2], fs[3]])
                .into_iter()
                .map(f64::from)
                .collect()
        })
        .collect();
    let nf = full.len() as f64;
    let (mut p, mut m, mut v) = (small.to_vec(), vec![0f32; n], vec![0f32; n]);
    for step in 1..=steps {
        let mut up = vec![0f64; full.len()];
        for (j, c) in cols.iter().enumerate() {
            for (k, &cv) in c.iter().enumerate() {
                up[k] += cv * f64::from(p[j]);
            }
        }
        let r: Vec<f64> = up
            .iter()
            .zip(full)
            .map(|(a, &b)| a - f64::from(b))
            .collect();
        let g: Vec<f32> = cols
            .iter()
            .map(|c| (2.0 / nf * c.iter().zip(&r).map(|(a, b)| a * b).sum::<f64>()) as f32)
            .collect();
        let bc1 = 1.0 - 0.9f64.powi(step as i32);
        let bc2 = 1.0 - 0.999f64.powi(step as i32);
        for i in 0..n {
            m[i] += 0.1f32 * (g[i] - m[i]);
            v[i] = v[i] * 0.999 + 0.001f32 * g[i] * g[i];
            let denom = v[i].sqrt() / (bc2.sqrt() as f32) + 1e-8;
            p[i] -= (lr / bc1) as f32 * (m[i] / denom);
        }
    }
    p
}

/// Asymmetric grids, a temporal upsample (`T` 2 → 9), a downsampling "pool" larger than the
/// encode, and channel counts above one: the Gram-factored refinement equals the explicit one.
#[test]
fn refinement_matches_an_explicit_operator_on_asymmetric_and_temporal_grids() {
    let mut seed = 7u64;
    for (ss, fs) in [
        ([2, 3, 4, 6], [2, 7, 13, 17]),
        ([3, 1, 4, 4], [3, 1, 20, 30]),
        ([2, 4, 8, 8], [2, 2, 5, 6]),
        ([1, 2, 2, 2], [1, 9, 2, 2]),
    ] {
        let small: Vec<f32> = (0..ss.iter().product::<usize>())
            .map(|_| (lcg(&mut seed) * 2.0 - 1.0) as f32)
            .collect();
        let full: Vec<f32> = (0..fs.iter().product::<usize>())
            .map(|_| (lcg(&mut seed) * 6.0 - 3.0) as f32)
            .collect();
        for steps in [1u32, 7, 40] {
            let got =
                refine_latent(&small, ss, &full, fs, steps, 0.02, &CancelFlag::default()).unwrap();
            let want = brute_refine(&small, ss, &full, fs, steps, 0.02);
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                worst < 1e-4,
                "{ss:?} -> {fs:?}, {steps} steps: max |diff| {worst:e}"
            );
        }
    }
}

fn mse_upsampled(small: &[f32], ss: [usize; 4], full: &[f32], fs: [usize; 4]) -> f64 {
    math::trilinear_resize(small, ss, [fs[1], fs[2], fs[3]])
        .iter()
        .zip(full)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        / full.len() as f64
}

#[test]
fn refinement_lowers_upstreams_loss_and_stops_on_cancel() {
    let fs = [24, 3, 20, 30];
    let full = synthetic(fs, 3).data;
    let ss = [24, 3, 8, 10];
    let pooled = pool_latent(&full, fs, [3, 8, 10]).unwrap();
    let refined = refine_latent(&pooled, ss, &full, fs, 200, 0.02, &CancelFlag::default()).unwrap();
    let (before, after) = (
        mse_upsampled(&pooled, ss, &full, fs),
        mse_upsampled(&refined, ss, &full, fs),
    );
    assert!(
        after < before * 0.95,
        "refinement must lower the loss: {after} vs {before}"
    );
    let cancelled = CancelFlag::default();
    cancelled.cancel();
    assert!(matches!(
        refine_latent(&pooled, ss, &full, fs, 5, 0.02, &cancelled),
        Err(crate::Error::Canceled)
    ));
    // Pairing errors are refused, not mis-indexed.
    assert!(refine_latent(
        &pooled,
        [23, 3, 8, 10],
        &full,
        fs,
        1,
        0.02,
        &CancelFlag::default()
    )
    .is_err());
}

/// Refined mode through the shared pipeline: each source pooled, rounded through F16, refined
/// against its own encode and rounded again — exactly the planned geometry.
#[test]
fn refined_extraction_produces_exactly_the_planned_artifact() {
    let mut recipe = RefModRecipe::refined("r");
    recipe.refine_steps = 30;
    let req = request(
        vec![
            RefModSource::image("portrait", image(1024, 1536)),
            video("clip", 640, 360, 40, 24.0),
        ],
        recipe,
    );
    let plan = req.plan(RefModEncoderGeometry::MINIMAX_H3).unwrap();
    let (a, handed, _) = run_synthetic(&req);
    let a = a.unwrap();
    assert_eq!(a.latent.shape(), plan.latent_shape);
    assert_eq!(a.meta.optimize_steps, 30);
    let parts: Vec<RefModRawLatent> = handed
        .iter()
        .zip(&plan.sources)
        .map(|(l, ps)| {
            let [t, h, w] = ps.stored_latent;
            let small = [24, t, h, w];
            let pooled = f16(&pool_latent(&l.data, l.shape, ps.stored_latent).unwrap());
            let refined = refine_latent(
                &pooled,
                small,
                &l.data,
                l.shape,
                30,
                0.02,
                &CancelFlag::default(),
            )
            .unwrap();
            RefModRawLatent::new(small, f16(&refined)).unwrap()
        })
        .collect();
    let want = stack_frames_raw(parts.iter().map(|l| (l.shape, l.data.as_slice())))
        .unwrap()
        .1;
    assert_eq!(a.latent.data(), want.as_slice());
    // And it differs from plain pooling.
    let mut pooled = req.clone();
    pooled.recipe.refine_steps = 0;
    let (p, _, _) = run_synthetic(&pooled);
    assert_ne!(p.unwrap().latent.data(), a.latent.data());
}

#[test]
fn clip_spans_reproduce_the_vae_clip_grid_and_tail_drop() {
    let g = RefModEncoderGeometry::MINIMAX_H3;
    let spans = |n| {
        g.clip_spans(n)
            .iter()
            .map(|s| (s.start, s.end, s.pad))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        spans(1),
        vec![(0, 1, 0)],
        "a still is the unpadded T == 1 path"
    );
    assert_eq!(g.tail_drop(1), 0);
    assert_eq!(spans(2), vec![(0, 2, 15)]);
    assert_eq!(spans(17), vec![(0, 17, 0)]);
    assert_eq!(spans(20), vec![(0, 17, 0), (17, 20, 14)]);
    assert_eq!(spans(34), vec![(0, 17, 0), (17, 34, 0)]);
    // On the 17n + 5 lattice the streamed latent count is the 5n + 2 the VAE produces.
    for n in 1..=12usize {
        let frames = 17 * n + 5;
        let clips = g.clip_spans(frames).len();
        assert_eq!(
            clips * 5 - g.tail_drop(frames),
            5 * n + 2,
            "{frames} frames"
        );
        assert_eq!(g.latent_frames(frames), 5 * n + 2);
    }
    assert_eq!(g.latent_frames(1), 1);
    for n in 2..=100usize {
        let clips = g.clip_spans(n);
        assert_eq!(clips.first().unwrap().start, 0);
        assert_eq!(clips.last().unwrap().end, n);
        assert!(
            clips.iter().rev().skip(1).all(|s| s.pad == 0),
            "only the last clip pads"
        );
        assert_eq!(
            clips.len() * 5 - g.tail_drop(n),
            g.latent_frames(n),
            "{n} frames"
        );
    }
    // Streamed clips reassemble, and the tail drop takes the last latent frames.
    let parts = [synthetic([24, 5, 2, 2], 0), synthetic([24, 5, 2, 2], 1)];
    let joined = RefModRawLatent::concat_frames(&parts).unwrap();
    assert_eq!(joined.shape, [24, 10, 2, 2]);
    let dropped = joined.clone().drop_tail_frames(3).unwrap();
    assert_eq!(dropped.shape, [24, 7, 2, 2]);
    assert_eq!(dropped.data[..4], joined.data[..4]);
    assert_eq!(
        dropped.data[7 * 4..7 * 4 + 4],
        joined.data[10 * 4..10 * 4 + 4]
    );
    assert!(synthetic([24, 3, 2, 2], 0).drop_tail_frames(3).is_err());
}

#[test]
fn the_budget_fit_over_a_virtual_repeat_equals_the_materialized_repeat() {
    for (t, m, budget) in [
        (3usize, 4usize, 1000usize),
        (5, 3, 400),
        (2, 10, 64 * 7),
        (4, 1, 64),
    ] {
        let shape = [24, t, 16, 16];
        let base = synthetic(shape, t).data;
        let plane = 256;
        let mut repeated = Vec::new();
        for c in 0..24 {
            for _ in 0..m {
                repeated.extend_from_slice(&base[c * t * plane..(c + 1) * t * plane]);
            }
        }
        let materialized =
            fit_token_budget_indices_with(&repeated, [24, t * m, 16, 16], budget, DEDUP_THRESHOLD);
        let virtual_ = fit_token_budget_indices_repeated(&base, shape, m, budget, DEDUP_THRESHOLD);
        assert_eq!(virtual_, materialized, "t={t} m={m} budget={budget}");
    }
}

#[test]
fn oversized_sources_and_requests_are_refused_before_decode() {
    use RefModMediaKind::{Image as I, Video as V};
    let r = RefModRecipe::pooled("x");
    let geo = RefModEncoderGeometry::MINIMAX_H3;
    let plan =
        |inputs: &[RefModPlanInput]| plan_extraction(inputs, RefModMaskLayout::None, &r, geo);
    // 4800 frames of 1824 x 1024: the reviewer's ~27 GB RGB8 case.
    let e = plan(&[info("long", V, 1824, 1024, 4800)]).unwrap_err();
    assert!(
        matches!(&e, RefModError::PixelBudget { scope, max, .. }
            if scope.contains("as decoded") && *max == REFMOD_MAX_SOURCE_PIXELS),
        "{e}"
    );
    assert!(matches!(
        crate::Error::from(e),
        crate::Error::Unsupported(_)
    ));
    // Each source under its bound, the request over its own.
    let many: Vec<RefModPlanInput> = (0..5)
        .map(|i| info(&format!("v{i}"), V, 1920, 1080, 500))
        .collect();
    let e = plan(&many).unwrap_err().to_string();
    assert!(e.contains("the request's sources as decoded"), "{e}");
    // The encoded volume is bounded too: small decoded frames upscaled past it by the floor.
    // 32 x 320 frames are floored to 320 x 3200: 49 M decoded pixel-frames, 4.9 G encoded.
    let e = plan(&[info("thin", V, 32, 320, 4800)])
        .unwrap_err()
        .to_string();
    assert!(e.contains("as encoded"), "{e}");
    // Sides past the edge cap.
    let e = plan(&[info("tall", I, 64, 20_000, 1)])
        .unwrap_err()
        .to_string();
    assert!(e.contains("16384"), "{e}");
    let bad = request(
        vec![RefModSource::image(
            "wide",
            Image {
                width: 16_385,
                height: 1,
                pixels: vec![0; 16_385 * 3],
            },
        )],
        RefModRecipe::identity("x"),
    );
    assert!(bad.validate().unwrap_err().to_string().contains("16384"));
    // The upstream default folder load (240 frames at a 1024 edge) is comfortably inside.
    plan(&[info("ok", V, 1024, 576, 240)]).unwrap();
}

#[test]
fn ineffective_settings_and_the_uncapped_budget_are_named_in_warnings() {
    use RefModMediaKind::Image as I;
    let geo = RefModEncoderGeometry::MINIMAX_H3;
    let mut r = RefModRecipe::identity("x");
    r.crop = RefModCrop::Stretch;
    let w = plan_extraction(&[info("a", I, 64, 64, 1)], RefModMaskLayout::None, &r, geo)
        .unwrap()
        .warnings;
    assert!(
        w.iter().any(|w| w.contains("crop Stretch has no effect")),
        "{w:?}"
    );
    // With a shared canvas the crop applies and nothing is said.
    let w = plan_extraction(
        &[info("a", I, 64, 64, 1), info("b", I, 64, 32, 1)],
        RefModMaskLayout::None,
        &r,
        geo,
    )
    .unwrap()
    .warnings;
    assert!(!w.iter().any(|w| w.contains("no effect")), "{w:?}");
    // maxTokens 0 names the RefMod token bound it falls back to.
    let mut r = RefModRecipe::identity("x");
    r.max_tokens = 0;
    r.short_edge = 2048;
    let inputs: Vec<RefModPlanInput> = (0..20)
        .map(|i| info(&format!("s{i}"), I, 2048, 2048, 1))
        .collect();
    let p = plan_extraction(&inputs, RefModMaskLayout::None, &r, geo).unwrap();
    assert!(p.budget_fit);
    assert!(
        p.warnings
            .iter()
            .any(|w| w.contains("the 65536-token RefMod bound (maxTokens 0 = no cap of its own)")),
        "{:?}",
        p.warnings
    );
    // Folder maxEdge follows upstream's 64-px widget step.
    let e = RefModFolderOptions {
        max_edge: 1000,
        ..Default::default()
    }
    .validate()
    .unwrap_err()
    .to_string();
    assert!(e.contains("multiple of 64"), "{e}");
}

/// SW-6062: a long video is cancelled and reported **per encoder clip**, not per source. Steps count
/// clips over the whole plan; cancelling after the video's second clip stops the encode before its
/// third; an engine that reports no clips still ends every source on a step at its cumulative count.
#[test]
fn a_long_video_reports_progress_and_honours_cancel_per_encoder_clip() {
    let mut recipe = RefModRecipe::identity("x");
    recipe.mode = RefModMode::Training;
    let req = request(
        vec![
            video("v", 64, 64, 60, 24.0),
            RefModSource::image("a", image(64, 64)),
        ],
        recipe,
    );
    let plan = req.plan(RefModEncoderGeometry::MINIMAX_H3).unwrap();
    let clips = planned_clips(&plan);
    assert!(
        clips[0] >= 3,
        "a 60-frame video spans several clips: {clips:?}"
    );
    assert_eq!(clips[1], 1, "a still is one clip");
    let total = clips[0] + clips[1];
    let spans = |ps: &RefModPlannedSource| plan.encoder.clip_spans(ps.frame_indices.len()).len();
    let latent = |ps: &RefModPlannedSource| {
        let [t, h, w] = ps.encoded_latent;
        synthetic([24, t, h, w], ps.input_index)
    };
    let steps = |events: &[Progress]| -> Vec<(u32, u32)> {
        events
            .iter()
            .filter_map(|e| match e {
                Progress::Step { current, total } => Some((*current, *total)),
                _ => None,
            })
            .collect()
    };

    let mut events = Vec::new();
    run_extraction(
        &req,
        RefModEncoderGeometry::MINIMAX_H3,
        "test",
        &mut |ps, _, p| {
            for _ in 0..spans(ps) {
                p.begin_clip()?;
                p.clip_done();
            }
            Ok(latent(ps))
        },
        &mut |e| events.push(e),
    )
    .unwrap();
    assert_eq!(
        steps(&events),
        (1..=total).map(|c| (c, total)).collect::<Vec<_>>(),
        "one step per encoder clip"
    );

    let mut encoded = 0;
    let r = run_extraction(
        &req,
        RefModEncoderGeometry::MINIMAX_H3,
        "test",
        &mut |ps, _, p| {
            for _ in 0..spans(ps) {
                p.begin_clip()?;
                encoded += 1;
                p.clip_done();
            }
            Ok(latent(ps))
        },
        &mut |e| {
            if e == (Progress::Step { current: 2, total }) {
                req.cancel.cancel();
            }
        },
    );
    assert!(matches!(r, Err(crate::Error::Canceled)), "{r:?}");
    assert_eq!(encoded, 2, "the third clip never starts once cancelled");

    let req = request(req.sources.clone(), req.recipe.clone());
    let mut events = Vec::new();
    run_extraction(
        &req,
        RefModEncoderGeometry::MINIMAX_H3,
        "test",
        &mut |ps, _, _| Ok(latent(ps)),
        &mut |e| events.push(e),
    )
    .unwrap();
    assert_eq!(steps(&events), vec![(clips[0], total), (total, total)]);
}

/// SW-6062: training-mode refinement reports progress — the bar never stalls on a long refine.
/// Steps count clips plus refinement steps, grow monotonically, report every source boundary,
/// stay near the event bound, end at the total, and a cancel during refinement stops it.
#[test]
fn refinement_reports_progress_between_source_boundaries_and_cancels() {
    let mut recipe = RefModRecipe::refined("r");
    recipe.refine_steps = 600;
    let req = request(
        vec![
            RefModSource::image("a", image(64, 64)),
            RefModSource::image("b", image(64, 64)),
        ],
        recipe,
    );
    let plan = req.plan(RefModEncoderGeometry::MINIMAX_H3).unwrap();
    assert_eq!(planned_work(&plan), vec![(1, 600), (1, 600)]);
    let total = 1202;
    let latent = |ps: &RefModPlannedSource| {
        let [t, h, w] = ps.encoded_latent;
        synthetic([24, t, h, w], ps.input_index)
    };
    let mut steps = Vec::new();
    run_extraction(
        &req,
        RefModEncoderGeometry::MINIMAX_H3,
        "test",
        &mut |ps, _, p| {
            p.begin_clip()?;
            p.clip_done();
            Ok(latent(ps))
        },
        &mut |e| {
            if let Progress::Step { current, total } = e {
                steps.push((current, total));
            }
        },
    )
    .unwrap();
    assert!(steps.iter().all(|&(_, t)| t == total));
    let currents: Vec<u32> = steps.iter().map(|&(c, _)| c).collect();
    assert!(currents.windows(2).all(|w| w[0] < w[1]), "{currents:?}");
    for boundary in [1, 601, 602, total] {
        assert!(
            currents.contains(&boundary),
            "boundary {boundary}: {currents:?}"
        );
    }
    let inside_refine = currents.iter().filter(|&&c| c > 1 && c < 601).count();
    assert!(
        inside_refine > 100,
        "refinement reports progress: {inside_refine}"
    );
    assert!(
        steps.len() <= REFMOD_PROGRESS_MAX_STEPS as usize + 4,
        "bounded: {} events",
        steps.len()
    );

    let r = run_extraction(
        &req,
        RefModEncoderGeometry::MINIMAX_H3,
        "test",
        &mut |ps, _, _| Ok(latent(ps)),
        &mut |e| {
            if matches!(e, Progress::Step { current, .. } if current > 100) {
                req.cancel.cancel();
            }
        },
    );
    assert!(matches!(r, Err(crate::Error::Canceled)), "{r:?}");
}
