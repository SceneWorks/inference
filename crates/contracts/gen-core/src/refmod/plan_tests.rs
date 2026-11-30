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
        &mut |ps, _src| {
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
    assert_eq!(
        RefModConcept::Identity.upstream_description(),
        Some("a specific person/character")
    );
    assert_eq!(
        RefModConcept::PoseMotion.upstream_description(),
        Some("a pose/dance/gesture/camera move")
    );
    assert_eq!(RefModConcept::Style.upstream_description(), None);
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
    // 2048 x 40000 keeps a 128 x 2500 latent: 64 · 1250 = 80 000 tokens in one frame.
    let e = plan_extraction(
        &[info("a", I, 2048, 40_000, 1)],
        RefModMaskLayout::None,
        &big,
        geo,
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
        &mut |_, _| Ok(synthetic([24, 1, 10, 10], 0)),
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
        &mut |ps, _| {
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
