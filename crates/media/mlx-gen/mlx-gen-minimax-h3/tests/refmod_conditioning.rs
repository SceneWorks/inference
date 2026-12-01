//! SW-6056: **MiniMax-H3 RefMods on the MLX engine** — stored-latent consumption and VAE-only
//! extraction, at fixture scale.
//!
//! | claim | gated by |
//! |---|---|
//! | a RefMod becomes reference rows at its own geometry, packed after native references | `refmod_rows_follow_native_references_in_the_layout` |
//! | strength 1 is the stored latent's rows; a fractional strength measurably blends | `strength_one_is_the_stored_latent_and_fractional_strength_blends` |
//! | a RefMod-only list is valid; RefMods never stand in for the visual reference audio needs | `refmod_only_lists_are_valid_and_audio_still_needs_a_visual_reference` |
//! | the model is handed native rows then RefMod rows, and never denoises them | `the_model_sees_refmod_rows_after_native_references_and_never_denoises_them` |
//! | extraction stores the VAE posterior **mean**, normalized, matching the reference encode | `refmod_extraction_encodes_the_reference_posterior_mean` |
//! | extraction runs end to end with progress and stops on cancellation | `refmod_extraction_reports_progress_and_honors_cancellation` |
//! | SW-6057: ordered stills, videos, GIFs and one-frame videos extract in encode, pooled, refined and masked modes exactly as planned; refinement lowers the reconstruction error against the real encode; clip-by-clip encoding equals one whole-clip encode bit for bit | `refmod_extraction_runs_every_mode_over_mixed_media_exactly_as_planned` |
//!
//! The first three drive only raw noise/patchify/layout operations. The rest execute the committed
//! tiny VAE encoder, the refinement optimiser or the denoise loop, so they are model-proof cases.

use crate::common;

use common::{encode_fixture_config, rel, ENCODE_FIXTURE};

use mlx_rs::{Array, Dtype};

use mlx_gen::gen_core::refmod::{
    math::trilinear_resize, RefModArtifact, RefModExtractRequest, RefModLatentTensor, RefModMask,
    RefModMaskInput, RefModRecipe, RefModSource, RefModSourceDtype,
};
use mlx_gen::gen_core::Progress;
use mlx_gen::media::Image;
use mlx_gen::weights::Weights;
use mlx_gen::CancelFlag;
use mlx_gen_minimax_h3::conditioning::{
    encode_reference_condition, keyframe_condition_rows, reference_clip_to_vae_pixels,
    refmod_condition_rows, KeyframeNoise,
};
use mlx_gen_minimax_h3::dit::positions::ReferenceLatentGeometry;
use mlx_gen_minimax_h3::pipeline::{prepend_condition_audio_rows, prepend_condition_rows};
use mlx_gen_minimax_h3::reference::{
    AudioReference, Ref2VaReference, Ref2VaReferences, RefModReference, ReferenceKind,
};
use mlx_gen_minimax_h3::{
    denoise_av, JointGeometry, JointSchedule, JointStep, JointVelocity, MiniMaxH3VideoVae,
    PackedLayout, SMALLEST_LEGAL_FRAMES, TEXT_TAG,
};

const MUTATION_FLOOR: f32 = 1e-2;
const DETERMINISM_CEILING: f32 = 1e-6;
/// Peak-relative tolerance for the encode parity (the mlx-gen house value).
const TOL: f32 = 1e-2;
const PATCH: [i32; 3] = [1, 2, 2];
const AUDIO_CHANNELS: i32 = 2;

fn vae() -> MiniMaxH3VideoVae {
    let mut w = Weights::from_file(ENCODE_FIXTURE).unwrap();
    for prefix in ["src.", "in.", "out.", "const."] {
        w.remove_prefix(prefix);
    }
    MiniMaxH3VideoVae::from_weights(&mut w, &encode_fixture_config(3), Dtype::Float32).unwrap()
}

/// A non-constant stored latent, distinct per `seed` (a constant latent equals its own blur).
fn stored(frames: usize, seed: u32) -> RefModLatentTensor {
    let n = 24 * frames * 6 * 6;
    let data = (0..n)
        .map(|i| ((i as f32) * 0.037 + seed as f32 * 1.3).sin() * 1.5)
        .collect();
    RefModLatentTensor::new([24, frames, 6, 6], data, RefModSourceDtype::F16).unwrap()
}

fn block(frames: usize, seed: u32, strength: f32) -> RefModReference {
    RefModReference {
        latent: stored(frames, seed),
        strength,
    }
}

fn as_array(l: &RefModLatentTensor) -> Array {
    let [c, t, h, w] = l.shape();
    Array::from_slice(l.data(), &[1, c as i32, t as i32, h as i32, w as i32])
}

fn probe_image(edge: u32, seed: u32) -> Image {
    let mut pixels = Vec::with_capacity((edge * edge * 3) as usize);
    for y in 0..edge {
        for x in 0..edge {
            let v = match seed % 3 {
                0 => ((x / 3 + y / 3) % 2) as u8 * 255,
                1 => (x * 255 / edge.max(1)) as u8,
                _ => (((x * y) % 251) as u8).wrapping_mul(3),
            };
            pixels.extend_from_slice(&[v, 255u8.wrapping_sub(v), v / 2 + (seed as u8)]);
        }
    }
    Image {
        width: edge,
        height: edge,
        pixels,
    }
}

fn image_geometry() -> ReferenceLatentGeometry {
    ReferenceLatentGeometry {
        kind: ReferenceKind::Image,
        num_latent_frames: 1,
        latent_height: 6,
        latent_width: 6,
        num_audio_latents: 0,
    }
}

fn layout(refs: &[ReferenceLatentGeometry]) -> PackedLayout {
    PackedLayout::build_ref2va(
        JointGeometry::new(SMALLEST_LEGAL_FRAMES, 6, 6).unwrap(),
        PATCH,
        &[TEXT_TAG; 5],
        AUDIO_CHANNELS,
        refs,
    )
    .unwrap()
}

fn cat(rows: &[Array]) -> Array {
    mlx_rs::ops::concatenate_axis(rows, 1).unwrap()
}

fn slice(x: &Array, start: i32, end: i32) -> Array {
    mlx_gen_minimax_h3::tensor::slice_axis(x, 1, start, end).unwrap()
}

#[test]
fn refmod_rows_follow_native_references_in_the_layout() {
    let blocks = [block(1, 0, 1.0), block(2, 1, 1.0)];
    let (rows, geometries) =
        refmod_condition_rows(&blocks, PATCH, Dtype::Float32, &KeyframeNoise::Seeded, 1).unwrap();
    assert_eq!(
        geometries[0].kind,
        ReferenceKind::Image,
        "T == 1 is an image slot"
    );
    assert_eq!(
        geometries[1].kind,
        ReferenceKind::Video,
        "T > 1 is a video run"
    );
    assert_eq!(
        (
            geometries[1].num_latent_frames,
            geometries[1].num_audio_latents
        ),
        (2, 0)
    );
    // Rows are exactly the RefMod's token count: T · (H/2) · (W/2), 96 features each.
    assert_eq!(rows[0].shape(), &[1, 9, 96]);
    assert_eq!(rows[1].shape(), &[1, 18, 96]);
    // Packed after one native image reference, the layout reserves every row of all three.
    let mut refs = vec![image_geometry()];
    refs.extend(geometries.iter().copied());
    let l = layout(&refs);
    assert_eq!(l.num_condition_video_rows(), 9 + 9 + 18);
    assert_eq!(l.num_condition_audio_rows(), 0);
    let native = layout(&[image_geometry()]);
    assert!(l.seq_len() > native.seq_len());
}

#[test]
fn strength_one_is_the_stored_latent_and_fractional_strength_blends() {
    let full = [block(2, 3, 1.0)];
    let (rows, _) =
        refmod_condition_rows(&full, PATCH, Dtype::Float32, &KeyframeNoise::Seeded, 4).unwrap();
    // Strength 1 rides the exact path an encoded reference's latent takes, at the same index.
    let direct =
        keyframe_condition_rows(&as_array(&full[0].latent), PATCH, &KeyframeNoise::Seeded, 4)
            .unwrap();
    let (peak, _) = rel(&rows[0], &direct);
    assert!(
        peak < DETERMINISM_CEILING,
        "strength 1 must be the stored latent: {peak:e}"
    );
    // Deterministic per index, distinct across indices (its own augmentation stream).
    let (again, _) =
        refmod_condition_rows(&full, PATCH, Dtype::Float32, &KeyframeNoise::Seeded, 4).unwrap();
    assert!(rel(&rows[0], &again[0]).0 < DETERMINISM_CEILING);
    let (shifted, _) =
        refmod_condition_rows(&full, PATCH, Dtype::Float32, &KeyframeNoise::Seeded, 5).unwrap();
    assert!(rel(&rows[0], &shifted[0]).0 > 0.0);
    // A fractional strength blends toward the blur: measurably different rows.
    let half = [block(2, 3, 0.5)];
    let (blended, _) =
        refmod_condition_rows(&half, PATCH, Dtype::Float32, &KeyframeNoise::Seeded, 4).unwrap();
    let (peak, _) = rel(&blended[0], &rows[0]);
    assert!(
        peak > MUTATION_FLOOR,
        "strength 0.5 must move the rows: {peak:e}"
    );
}

#[test]
fn refmod_only_lists_are_valid_and_audio_still_needs_a_visual_reference() {
    let refs = Ref2VaReferences::with_refmods(Vec::new(), vec![block(1, 0, 1.0)]).unwrap();
    assert!(
        refs.is_empty(),
        "no native reference: the prompt presents as plain text"
    );
    assert_eq!(refs.refmods().len(), 1);
    let audio = Ref2VaReference::Audio(AudioReference {
        audio: mlx_gen::media::AudioTrack {
            samples: vec![0.1; 64],
            sample_rate: mlx_gen_minimax_h3::audio_config::AUDIO_SAMPLE_RATE,
            channels: 1,
            ..Default::default()
        },
    });
    let e = Ref2VaReferences::with_refmods(vec![audio], vec![block(1, 0, 1.0)])
        .unwrap_err()
        .to_string();
    assert!(e.contains("RefMods do not count"), "{e}");
    assert!(Ref2VaReferences::with_refmods(Vec::new(), Vec::new()).is_err());
    assert!(Ref2VaReferences::with_refmods(Vec::new(), vec![block(1, 0, 0.0)]).is_err());
}

/// A `JointVelocity` that records what the model is handed (`0.5·rows + 1`, never inert).
struct Recorder {
    seen_video: Vec<Array>,
}

impl JointVelocity for Recorder {
    fn forward(&mut self, step: &JointStep<'_>) -> mlx_gen::Result<(Array, Array)> {
        self.seen_video.push(step.video_rows.clone());
        let velocity = |x: &Array| -> mlx_gen::Result<Array> {
            Ok(x.multiply(Array::from_f32(0.5))?
                .add(Array::from_f32(1.0))?)
        };
        Ok((velocity(step.video_rows)?, velocity(step.audio_rows)?))
    }
}

fn generated(rows: i32, features: i32, k: f32) -> Array {
    let v: Vec<f32> = (0..rows * features)
        .map(|i| ((i as f32) * k).cos())
        .collect();
    Array::from_slice(&v, &[1, rows, features])
}

#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn the_model_sees_refmod_rows_after_native_references_and_never_denoises_them() {
    // One native image reference through the real VAE encode, then two RefMods.
    let v = vae();
    let pixels = reference_clip_to_vae_pixels(&[probe_image(24, 0)]).unwrap();
    let condition = encode_reference_condition(&v, &pixels, &KeyframeNoise::Seeded, 0).unwrap();
    let native = keyframe_condition_rows(&condition, PATCH, &KeyframeNoise::Seeded, 0).unwrap();
    let blocks = [block(1, 1, 1.0), block(2, 2, 0.75)];
    let (refmod_rows, geometries) =
        refmod_condition_rows(&blocks, PATCH, Dtype::Float32, &KeyframeNoise::Seeded, 1).unwrap();
    let mut refs = vec![image_geometry()];
    refs.extend(geometries);
    let l = layout(&refs);
    let mut all = vec![native];
    all.extend(refmod_rows);
    let cond = cat(&all);
    let g = l.geometry();
    let video = prepend_condition_rows(
        &l,
        Some(&cond),
        &generated(g.num_latent_frames * l.rows_per_frame(), 96, 0.011),
    )
    .unwrap();
    let audio = prepend_condition_audio_rows(
        &l,
        None,
        &generated(g.num_audio_latents * AUDIO_CHANNELS, 32, 0.013),
    )
    .unwrap();

    let schedule = JointSchedule::new(3).unwrap();
    let adaln = mlx_gen_minimax_h3::adaln_schedule(&schedule).unwrap();
    let mut rec = Recorder {
        seen_video: Vec::new(),
    };
    let (final_v, _) = denoise_av(
        &mut rec,
        &l,
        &schedule,
        &adaln,
        &video,
        &audio,
        &CancelFlag::default(),
        &mut |_| {},
    )
    .unwrap();
    let n = l.num_condition_video_rows();
    assert_eq!(n, 9 + 9 + 18);
    // The model's leading rows ARE native-then-RefMod, in that order.
    let (peak, _) = rel(&slice(&rec.seen_video[0], 0, n), &cond);
    assert!(
        peak < DETERMINISM_CEILING,
        "leading rows must be the condition block: {peak:e}"
    );
    let (peak, _) = rel(&slice(&rec.seen_video[0], 9, 18), &all[1]);
    assert!(
        peak < DETERMINISM_CEILING,
        "the first RefMod follows the native reference"
    );
    // …and they survive the loop unchanged while the generated tail moves.
    let (peak, _) = rel(&slice(&final_v, 0, n), &cond);
    assert!(
        peak < DETERMINISM_CEILING,
        "RefMod rows must never be denoised: {peak:e}"
    );
    let tail = video.shape()[1];
    let (peak, _) = rel(&slice(&final_v, n, tail), &slice(&video, n, tail));
    assert!(
        peak > MUTATION_FLOOR,
        "the generated tail must move: {peak:e}"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED refmod_conditioning::the_model_sees_refmod_rows_after_native_references_and_never_denoises_them");
}

#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn refmod_extraction_encodes_the_reference_posterior_mean() {
    let f = Weights::from_file(ENCODE_FIXTURE).unwrap();
    let v = vae();
    let pixels = f.require("in.encode_single.pixels").unwrap().clone();
    let mean = f.require("out.encode_single.mean").unwrap().clone();
    let want = v.normalize(&mean).unwrap();
    let mut steps = Vec::new();
    let latents = mlx_gen_minimax_h3::refmod::encode_sources(
        &v,
        std::slice::from_ref(&pixels),
        &CancelFlag::default(),
        &mut |p| steps.push(p),
    )
    .unwrap();
    assert_eq!(
        steps,
        vec![Progress::Step {
            current: 1,
            total: 1
        }]
    );
    assert_eq!(latents[0].shape(), [24, 1, 6, 6]);
    let got = as_array(&latents[0]);
    let (peak, mean_rel) = rel(&got, &want);
    println!(
        "refmod encode vs reference normalized mean: peak-rel {peak:.3e} mean-rel {mean_rel:.3e}"
    );
    assert!(
        peak < TOL,
        "the stored latent must be the normalized posterior mean: {peak:e}"
    );
    // Discrimination: a posterior SAMPLE (here mean + 1·std, the unit-noise draw) is a different
    // latent by far more than the tolerance, so this parity can only pass on the mean.
    let std = f.require("out.encode_single.std").unwrap().clone();
    let sample = v.normalize(&mean.add(&std).unwrap()).unwrap();
    let (sample_peak, _) = rel(&got, &sample);
    println!("refmod encode vs a posterior sample: peak-rel {sample_peak:.3e}");
    assert!(
        sample_peak > TOL && sample_peak > 10.0 * peak,
        "mean and sample must be distinguishable at this tolerance: {sample_peak:e} vs {peak:e}"
    );

    // Assembled and written, it reads back bit-exactly as an upstream-format F16 RefMod.
    let artifact = mlx_gen::gen_core::refmod::assemble_encode_artifact(
        &RefModRecipe::identity("fixture"),
        &latents,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(artifact.latent.source_dtype(), RefModSourceDtype::F16);
    let back = RefModArtifact::read_safetensors_bytes(&artifact.to_safetensors_bytes(), None, "x")
        .unwrap();
    assert_eq!(back, artifact);
    assert_eq!(back.token_count(), 9);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED refmod_conditioning::refmod_extraction_encodes_the_reference_posterior_mean");
}

#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn refmod_extraction_reports_progress_and_honors_cancellation() {
    let v = vae();
    let req = RefModExtractRequest::from_images(
        vec![probe_image(48, 0), probe_image(64, 1)],
        RefModRecipe::identity("two"),
    );
    let mut events = Vec::new();
    let a =
        mlx_gen_minimax_h3::refmod::extract_with_vae(&v, &req, &mut |p| events.push(p)).unwrap();
    assert_eq!(
        events,
        vec![
            Progress::Step {
                current: 1,
                total: 2
            },
            Progress::Step {
                current: 2,
                total: 2
            },
            Progress::PostProcessing,
        ]
    );
    // Both sources share source 0's canvas (48 px floored to 320 px; the fixture VAE is 4x).
    assert_eq!(a.latent.shape(), [24, 2, 80, 80]);
    assert_eq!(a.meta.source, "stack");
    assert_eq!(a.meta.kind, mlx_gen::gen_core::refmod::RefModKind::Video);
    assert_ne!(
        a.latent.data()[..6400],
        a.latent.data()[6400..12800],
        "two different sources encode to two different frames"
    );

    // Cancelling after the first source stops before the second is encoded.
    let cancel = CancelFlag::default();
    let req = RefModExtractRequest {
        cancel: cancel.clone(),
        ..req
    };
    let mut steps = 0;
    let r = mlx_gen_minimax_h3::refmod::extract_with_vae(&v, &req, &mut |p| {
        if matches!(p, Progress::Step { .. }) {
            steps += 1;
            cancel.cancel();
        }
    });
    assert!(matches!(r, Err(mlx_gen::Error::Canceled)), "{r:?}");
    assert_eq!(steps, 1);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED refmod_conditioning::refmod_extraction_reports_progress_and_honors_cancellation");
}

fn video(label: &str, frames: u32, edge: u32, fps: f32) -> RefModSource {
    RefModSource::video(
        label,
        (0..frames).map(|i| probe_image(edge, i)).collect(),
        fps,
    )
}

/// Latent frame 0 of an artifact as `([24, 1, H, W], data)` — the first source's stored latent.
fn first_frame(a: &RefModArtifact) -> ([usize; 4], Vec<f32>) {
    let [c, t, h, w] = a.latent.shape();
    let plane = h * w;
    let data = (0..c)
        .flat_map(|ci| a.latent.data()[ci * t * plane..ci * t * plane + plane].to_vec())
        .collect();
    ([c, 1, h, w], data)
}

/// `mean((trilinear(small → full) − full)²)` — upstream's refinement loss.
fn reconstruction_mse(small: &([usize; 4], Vec<f32>), full: &[f32], full_shape: [usize; 4]) -> f64 {
    let up = trilinear_resize(
        &small.1,
        small.0,
        [full_shape[1], full_shape[2], full_shape[3]],
    );
    up.iter()
        .zip(full)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        / full.len() as f64
}

#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn refmod_extraction_runs_every_mode_over_mixed_media_exactly_as_planned() {
    let v = vae();
    let geometry = mlx_gen_minimax_h3::refmod::encoder_geometry(&v);
    let extract = |req: &RefModExtractRequest| {
        let plan = req.plan(geometry).unwrap();
        let mut steps = 0;
        let a = mlx_gen_minimax_h3::refmod::extract_with_vae(&v, req, &mut |p| {
            if matches!(p, Progress::Step { .. }) {
                steps += 1;
            }
        })
        .unwrap();
        assert_eq!(steps, plan.sources.len());
        // The plan is the artifact: geometry, tokens and metadata agree exactly.
        assert!(plan.exact, "{plan:?}");
        assert_eq!(a.latent.shape(), plan.latent_shape);
        assert_eq!(a.token_count(), plan.estimated_tokens);
        assert_eq!(a.meta.source_shape, plan.source_shape);
        assert_eq!(a.meta.tags, plan.tags);
        assert_eq!(a.meta.kind, plan.kind);
        assert_eq!(a.meta.pool, plan.pool_note(plan.latent_shape[1]));
        let record = a.meta.provenance.as_ref().unwrap();
        assert_eq!(record.backend.as_deref(), Some("mlx"));
        assert_eq!(
            record.recipe.as_ref().unwrap(),
            &serde_json::to_value(&plan.recipe).unwrap()
        );
        assert_eq!(
            record.extraction.as_ref().unwrap().latent_shape,
            plan.latent_shape.to_vec()
        );
        let back =
            RefModArtifact::read_safetensors_bytes(&a.to_safetensors_bytes(), None, "x").unwrap();
        assert_eq!(back, a);
        (plan, a)
    };

    // 2. encode: a still, a 20-frame video (16 sampled, snapped to 13), a 6-frame GIF (snapped to
    //    5) and a one-frame video (a still), all on source 0's canvas.
    let mut recipe = RefModRecipe::identity("mixed");
    recipe.max_tokens = 0;
    let mixed = RefModExtractRequest {
        sources: vec![
            RefModSource::image("still", probe_image(48, 0)),
            video("clip", 20, 40, 24.0),
            video("anim.gif", 6, 32, 10.0),
            video("one-frame", 1, 56, 30.0),
        ],
        mask: None,
        recipe,
        cancel: CancelFlag::default(),
    };
    let (plan, encoded) = extract(&mixed);
    assert_eq!(plan.sources[1].frame_indices.len(), 13);
    assert_eq!(plan.sources[2].frame_indices.len(), 5);
    assert_eq!(plan.image_count, 2);
    assert_eq!(plan.video_count, 2);
    assert_eq!(encoded.meta.source, "stack");
    let t0 = plan.sources[0].encoded_latent[0];
    let plane = 80 * 80;
    assert_ne!(
        encoded.latent.data()[..plane],
        encoded.latent.data()[t0 * plane..(t0 + 1) * plane],
        "the still and the video's first frame are different latents"
    );

    // 3. masked encode: everything right of centre blurs toward its low-pass copy.
    let still = || RefModSource::image("still", probe_image(48, 0));
    let mut masked = RefModExtractRequest::from_images(vec![], RefModRecipe::identity("masked"));
    masked.sources = vec![still()];
    let (_, plain) = extract(&masked);
    masked.recipe.background_retention = 0.0;
    masked.mask = Some(RefModMaskInput::Broadcast(RefModMask {
        width: 4,
        height: 1,
        values: vec![1.0, 1.0, 0.0, 0.0],
    }));
    let (_, mk) = extract(&masked);
    assert_eq!(mk.meta.tags[1], "masked (bg_retention=0.0)");
    assert_eq!(
        mk.latent.data()[0],
        plain.latent.data()[0],
        "the kept corner is the encode"
    );
    assert_ne!(mk.latent.data(), plain.latent.data());

    // 4. pooled and refined over a still and a GIF: one aspect grid, refinement moves the pooled
    //    latent toward the full encode.
    let pair = |recipe: RefModRecipe| RefModExtractRequest {
        sources: vec![still(), video("anim.gif", 6, 32, 10.0)],
        mask: None,
        recipe,
        cancel: CancelFlag::default(),
    };
    let (pplan, pooled) = extract(&pair(RefModRecipe::pooled("pooled")));
    let mut refined_recipe = RefModRecipe::refined("refined");
    refined_recipe.refine_steps = 100;
    let (_, refined) = extract(&pair(refined_recipe));
    assert_eq!(pooled.latent.shape()[2..], [16, 16]);
    assert_eq!(pooled.meta.optimize_steps, 0);
    assert_eq!(refined.meta.optimize_steps, 100);
    assert_ne!(pooled.latent.data(), refined.latent.data());
    let source = pair(RefModRecipe::pooled("x"));
    let full = mlx_gen_minimax_h3::refmod::encode_planned_source(
        &v,
        &pplan.sources[0],
        &source.sources[0],
    )
    .unwrap();
    let (mse_pooled, mse_refined) = (
        reconstruction_mse(&first_frame(&pooled), &full.data, full.shape),
        reconstruction_mse(&first_frame(&refined), &full.data, full.shape),
    );
    println!("refmod still reconstruction mse: pooled {mse_pooled:.4e} refined {mse_refined:.4e}");
    assert!(
        mse_refined < mse_pooled,
        "refinement must lower upstream's loss: {mse_refined} vs {mse_pooled}"
    );

    // 5. Clip-by-clip encoding is the whole-clip encode, bit for bit: one frame (the unpadded
    //    single-frame path), 20 frames (a full clip plus a padded one, then the tail drop) and 34
    //    frames (two exact clips), each against one `encode` call over all its prepared frames.
    for frames in [1u32, 20, 34] {
        let mut recipe = RefModRecipe::pooled("stream");
        recipe.frame_snap = mlx_gen::gen_core::refmod::RefModFrameSnap::None;
        let req = RefModExtractRequest {
            sources: vec![video("clip", frames, 40, 24.0)],
            mask: None,
            recipe,
            cancel: CancelFlag::default(),
        };
        let plan = req.plan(geometry).unwrap();
        let ps = &plan.sources[0];
        assert_eq!(ps.frame_indices.len(), frames as usize);
        let streamed =
            mlx_gen_minimax_h3::refmod::encode_planned_source(&v, ps, &req.sources[0]).unwrap();
        let all = gen_core_h3::h3_refmod::prepare_planned_frames(
            &req.sources[0],
            ps,
            0..ps.frame_indices.len(),
        )
        .unwrap();
        let pixels = mlx_gen_minimax_h3::conditioning::reference_clip_to_vae_pixels(&all).unwrap();
        let whole = mlx_gen_minimax_h3::refmod::encode_pixels(&v, &pixels).unwrap();
        assert_eq!(streamed.shape, whole.shape, "{frames} frames");
        assert_eq!(
            [streamed.shape[1], streamed.shape[2], streamed.shape[3]],
            ps.encoded_latent,
            "{frames} frames: the planned geometry"
        );
        assert!(
            streamed.data == whole.data,
            "{frames} frames: clip-by-clip encoding must equal one whole-clip encode bit for bit"
        );
    }

    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED refmod_conditioning::refmod_extraction_runs_every_mode_over_mixed_media_exactly_as_planned");
}
