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
//! | SW-6059: the step curve re-mixes every condition row (native + RefMod) per evaluation at `1 − σ`, matching upstream's latent mix | `step_curve_remixes_every_condition_row_per_denoise_step` |
//! | SW-6059: the fl2va keyframe rows are built blurred and re-mixed per step through the render wiring | `step_curve_remixes_fl2va_keyframe_rows_through_the_render_wiring` |
//!
//! The first three drive only raw noise/patchify/layout operations. The rest execute the
//! committed tiny VAE encoder or the denoise loop, so they are model-proof cases.

use crate::common;

use common::{encode_fixture_config, rel, ENCODE_FIXTURE};

use mlx_rs::{Array, Dtype};

use mlx_gen::gen_core::refmod::{
    RefModArtifact, RefModExtractRequest, RefModLatentTensor, RefModRecipe, RefModSourceDtype,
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
    RefModReference::uniform(stored(frames, seed), strength)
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
    let req = RefModExtractRequest {
        images: vec![probe_image(48, 0), probe_image(64, 1)],
        recipe: RefModRecipe::identity("two"),
        cancel: CancelFlag::default(),
    };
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

/// SW-6059: one native reference (real VAE encode) and two RefMods, as pristine and blurred
/// condition rows plus their layout, the two generated blocks, and the pristine native condition
/// latent (for the linearity check).
struct StepCurveFixture {
    layout: PackedLayout,
    pristine: Array,
    blurred: Array,
    video: Array,
    audio: Array,
    native_condition: Array,
}

fn step_curve_fixture(seed: u32, refmod_strength: f32) -> StepCurveFixture {
    use mlx_gen_minimax_h3::step_curve::{blurred_condition_rows, refmod_blurred_condition_rows};
    let v = vae();
    let pixels = reference_clip_to_vae_pixels(&[probe_image(24, seed)]).unwrap();
    let condition = encode_reference_condition(&v, &pixels, &KeyframeNoise::Seeded, 0).unwrap();
    let native = keyframe_condition_rows(&condition, PATCH, &KeyframeNoise::Seeded, 0).unwrap();
    let native_blur = blurred_condition_rows(&condition, PATCH, &KeyframeNoise::Seeded, 0).unwrap();
    let blocks = [block(1, seed + 1, 1.0), block(2, seed + 2, refmod_strength)];
    let (refmod_rows, geometries) =
        refmod_condition_rows(&blocks, PATCH, Dtype::Float32, &KeyframeNoise::Seeded, 1).unwrap();
    let refmod_blur =
        refmod_blurred_condition_rows(&blocks, PATCH, Dtype::Float32, &KeyframeNoise::Seeded, 1)
            .unwrap();
    let mut refs = vec![image_geometry()];
    refs.extend(geometries);
    let l = layout(&refs);
    let mut all = vec![native];
    all.extend(refmod_rows);
    let mut all_blur = vec![native_blur];
    all_blur.extend(refmod_blur);
    let pristine = cat(&all);
    let blurred = cat(&all_blur);
    let g = l.geometry();
    let video = prepend_condition_rows(
        &l,
        Some(&pristine),
        &generated(g.num_latent_frames * l.rows_per_frame(), 96, 0.011),
    )
    .unwrap();
    let audio = prepend_condition_audio_rows(
        &l,
        None,
        &generated(g.num_audio_latents * AUDIO_CHANNELS, 32, 0.013),
    )
    .unwrap();
    StepCurveFixture {
        layout: l,
        pristine,
        blurred,
        video,
        audio,
        native_condition: condition,
    }
}

/// Denoise `f` through a fresh step-curve wrapper around `rec` (the warm DiT stand-in).
fn denoise_with_curve(
    rec: &mut Recorder,
    f: &StepCurveFixture,
    curve: Option<mlx_gen::gen_core::refmod::RefModCurveEnvelope>,
    schedule: &JointSchedule,
) -> Array {
    use mlx_gen_minimax_h3::step_curve::{StepCurveRows, StepCurveVelocity};
    let rows = curve.map(|c| StepCurveRows::new(f.pristine.clone(), f.blurred.clone(), c).unwrap());
    let mut curved = StepCurveVelocity::new(rec, rows);
    let adaln = mlx_gen_minimax_h3::adaln_schedule(schedule).unwrap();
    denoise_av(
        &mut curved,
        &f.layout,
        schedule,
        &adaln,
        &f.video,
        &f.audio,
        &CancelFlag::default(),
        &mut |_| {},
    )
    .unwrap()
    .0
}

/// The condition prefix each evaluation should see under `curve`.
fn expected_prefix(
    f: &StepCurveFixture,
    curve: Option<mlx_gen::gen_core::refmod::RefModCurveEnvelope>,
    t: f32,
) -> Array {
    match curve.and_then(|c| mlx_gen::gen_core::refmod::step_curve_mix(&c, t)) {
        None => f.pristine.clone(),
        Some(s) => f
            .pristine
            .multiply(Array::from_f32(s))
            .unwrap()
            .add(f.blurred.multiply(Array::from_f32(1.0 - s)).unwrap())
            .unwrap(),
    }
}

#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn step_curve_remixes_every_condition_row_per_denoise_step() {
    use mlx_gen::gen_core::refmod::{blur_latent, step_curve_mix, RefModCurveEnvelope};
    let f = step_curve_fixture(0, 0.75);
    let curve = RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT;
    let schedule = JointSchedule::new(6).unwrap();
    let mut rec = Recorder {
        seen_video: Vec::new(),
    };
    let final_v = denoise_with_curve(&mut rec, &f, Some(curve), &schedule);
    let n = f.layout.num_condition_video_rows();
    assert_eq!(
        n,
        9 + 9 + 18,
        "native reference and both RefMods are re-mixed"
    );
    let timesteps = schedule.video().timesteps();
    assert_eq!(rec.seen_video.len(), timesteps.len());
    let mut mixes = Vec::new();
    for (i, seen) in rec.seen_video.iter().enumerate() {
        let want = expected_prefix(&f, Some(curve), timesteps[i]);
        let (peak, _) = rel(&slice(seen, 0, n), &want);
        assert!(peak < DETERMINISM_CEILING, "step {i}: {peak:e}");
        mixes.push(step_curve_mix(&curve, timesteps[i]));
    }
    assert_eq!(mixes[0], None, "the first step (sigma 1) is pristine");
    let later: Vec<f32> = mixes.iter().flatten().copied().collect();
    assert_eq!(
        later.len(),
        mixes.len() - 1,
        "every later step re-mixes: {mixes:?}"
    );
    assert!(
        later.windows(2).all(|w| w[1] < w[0]) && later[0] < 1.0,
        "concept_at_end releases the references as sigma falls: {mixes:?}"
    );
    // The scheduler state keeps the pristine rows; only the model input is re-mixed.
    let (peak, _) = rel(&slice(&final_v, 0, n), &f.pristine);
    assert!(peak < DETERMINISM_CEILING, "{peak:e}");
    let tail = f.video.shape()[1];
    let (peak, _) = rel(&slice(&final_v, n, tail), &slice(&f.video, n, tail));
    assert!(
        peak > MUTATION_FLOOR,
        "the generated tail must move: {peak:e}"
    );
    // Upstream mixes the LATENT, the engine mixes ROWS: they agree because augmentation and
    // patchify are linear with the augmentation noise fixed per condition index.
    let s = 0.3f32;
    let c = f.native_condition.as_dtype(Dtype::Float32).unwrap();
    c.eval().unwrap();
    let dims: Vec<usize> = c.shape().iter().map(|&d| d as usize).collect();
    let host = c.as_slice::<f32>().to_vec();
    let blurred = blur_latent(&host, [dims[1], dims[2], dims[3], dims[4]]);
    let mixed: Vec<f32> = host
        .iter()
        .zip(&blurred)
        .map(|(p, b)| s * p + (1.0 - s) * b)
        .collect();
    let mixed = Array::from_slice(&mixed, c.shape());
    let latent_mix = keyframe_condition_rows(&mixed, PATCH, &KeyframeNoise::Seeded, 0).unwrap();
    let rows_mix = slice(&f.pristine, 0, 9)
        .multiply(Array::from_f32(s))
        .unwrap()
        .add(
            slice(&f.blurred, 0, 9)
                .multiply(Array::from_f32(1.0 - s))
                .unwrap(),
        )
        .unwrap();
    let (peak, _) = rel(&rows_mix, &latent_mix);
    assert!(peak < 1e-5, "row mix == latent mix: {peak:e}");
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED refmod_conditioning::step_curve_remixes_every_condition_row_per_denoise_step");
}

/// SW-6059: the fl2va wiring — `build_condition_rows_with_blur` (the function the fl2va render
/// calls with `step_curve.is_some()`) encodes the keyframe once through the real VAE and returns
/// pristine and blurred anchor rows; the step-curve wrapper then re-mixes the anchor prefix of
/// every evaluation of the fl2va layout, as upstream re-mixes keyframe latents with every other
/// condition latent.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn step_curve_remixes_fl2va_keyframe_rows_through_the_render_wiring() {
    use mlx_gen::gen_core::refmod::{blur_latent, step_curve_mix, RefModCurveEnvelope};
    use mlx_gen_minimax_h3::conditioning::{
        build_condition_rows, build_condition_rows_with_blur, encode_keyframe_condition,
    };
    use mlx_gen_minimax_h3::dit::positions::KeyframeAnchor;
    use mlx_gen_minimax_h3::step_curve::{StepCurveRows, StepCurveVelocity};
    let v = vae();
    let pixels =
        [mlx_gen_minimax_h3::keyframe::keyframe_to_vae_pixels(&probe_image(24, 1)).unwrap()];
    let anchors = [KeyframeAnchor::First];
    let (pristine, blurred) =
        build_condition_rows_with_blur(&v, &pixels, &anchors, PATCH, &KeyframeNoise::Seeded, true)
            .unwrap()
            .unwrap();
    let blurred = blurred.expect("a step curve builds the blurred anchor rows");
    // Without a step curve the same call is exactly the plain builder.
    let (plain, none) =
        build_condition_rows_with_blur(&v, &pixels, &anchors, PATCH, &KeyframeNoise::Seeded, false)
            .unwrap()
            .unwrap();
    assert!(none.is_none());
    let reference = build_condition_rows(&v, &pixels, &anchors, PATCH, &KeyframeNoise::Seeded)
        .unwrap()
        .unwrap();
    let (peak, _) = rel(&plain, &reference);
    assert!(peak < DETERMINISM_CEILING, "{peak:e}");
    // The blurred rows are the rows of blur(encoded keyframe latent), same seeded noise.
    let condition = encode_keyframe_condition(&v, &pixels[0], &KeyframeNoise::Seeded, 0)
        .unwrap()
        .as_dtype(Dtype::Float32)
        .unwrap();
    condition.eval().unwrap();
    let s: Vec<usize> = condition.shape().iter().map(|&d| d as usize).collect();
    let blur = blur_latent(condition.as_slice::<f32>(), [s[1], s[2], s[3], s[4]]);
    let want = keyframe_condition_rows(
        &Array::from_slice(&blur, condition.shape()),
        PATCH,
        &KeyframeNoise::Seeded,
        0,
    )
    .unwrap();
    let (peak, _) = rel(&blurred, &want);
    assert!(peak < 1e-5, "blurred anchor rows: {peak:e}");

    let l = PackedLayout::build(
        JointGeometry::new(SMALLEST_LEGAL_FRAMES, 6, 6).unwrap(),
        PATCH,
        &[TEXT_TAG; 5],
        AUDIO_CHANNELS,
        &anchors,
    )
    .unwrap();
    let n = l.num_condition_video_rows();
    assert_eq!(n, pristine.shape()[1]);
    let g = l.geometry();
    let video = prepend_condition_rows(
        &l,
        Some(&pristine),
        &generated(g.num_latent_frames * l.rows_per_frame(), 96, 0.017),
    )
    .unwrap();
    let audio = generated(g.num_audio_latents * AUDIO_CHANNELS, 32, 0.019);
    let curve = RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT;
    let schedule = JointSchedule::new(6).unwrap();
    let adaln = mlx_gen_minimax_h3::adaln_schedule(&schedule).unwrap();
    let mut rec = Recorder {
        seen_video: Vec::new(),
    };
    let rows = StepCurveRows::new(pristine.clone(), blurred.clone(), curve).unwrap();
    let mut curved = StepCurveVelocity::new(&mut rec, Some(rows));
    let (final_v, _) = denoise_av(
        &mut curved,
        &l,
        &schedule,
        &adaln,
        &video,
        &audio,
        &CancelFlag::default(),
        &mut |_| {},
    )
    .unwrap();
    drop(curved);
    let timesteps = schedule.video().timesteps();
    assert_eq!(rec.seen_video.len(), timesteps.len());
    for (i, seen) in rec.seen_video.iter().enumerate() {
        let want = match step_curve_mix(&curve, timesteps[i]) {
            None => pristine.clone(),
            Some(s) => pristine
                .multiply(Array::from_f32(s))
                .unwrap()
                .add(blurred.multiply(Array::from_f32(1.0 - s)).unwrap())
                .unwrap(),
        };
        let (peak, _) = rel(&slice(seen, 0, n), &want);
        assert!(peak < DETERMINISM_CEILING, "step {i}: {peak:e}");
    }
    let (peak, _) = rel(&slice(&final_v, 0, n), &pristine);
    assert!(
        peak < DETERMINISM_CEILING,
        "anchors are never denoised: {peak:e}"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED refmod_conditioning::step_curve_remixes_fl2va_keyframe_rows_through_the_render_wiring");
}
