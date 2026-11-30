//! SW-6056: **MiniMax-H3 RefMods on the Candle engine** — stored-latent consumption and VAE-only
//! extraction, at fixture scale. The sibling of `mlx-gen-minimax-h3/tests/refmod_conditioning.rs`.
//!
//! | claim | gated by |
//! |---|---|
//! | a RefMod becomes reference rows at its own geometry, packed after native references | `refmod_rows_follow_native_references_in_the_layout` |
//! | strength 1 is the stored latent's rows; a fractional strength measurably blends | `strength_one_is_the_stored_latent_and_fractional_strength_blends` |
//! | a RefMod-only list is valid; RefMods never stand in for the visual reference audio needs | `refmod_only_lists_are_valid_and_audio_still_needs_a_visual_reference` |
//! | the model is handed native rows then RefMod rows, and never denoises them | `the_model_sees_refmod_rows_after_native_references_and_never_denoises_them` |
//! | extraction stores the VAE posterior **mean**, normalized, matching the reference encode | `refmod_extraction_encodes_the_reference_posterior_mean` |
//! | extraction runs end to end with progress and stops on cancellation | `refmod_extraction_reports_progress_and_honors_cancellation` |
//!
//! The first three drive only raw noise/patchify/layout operations. The last three execute the
//! committed tiny VAE encoder or the denoise loop, so they are model-proof cases.

use crate::common;

use common::{encode_fixture_config, rel, weights, Golden, ENCODE_FIXTURE};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::refmod::{
    RefModArtifact, RefModExtractRequest, RefModLatentTensor, RefModRecipe, RefModSourceDtype,
};
use candle_gen::gen_core::{AudioTrack, CancelFlag, Image, Progress};
use candle_gen_minimax_h3::conditioning::{
    encode_reference_condition, keyframe_condition_rows, reference_clip_to_vae_pixels,
    refmod_condition_rows, KeyframeNoise,
};
use candle_gen_minimax_h3::denoise::TEXT_TAG;
use candle_gen_minimax_h3::dit::positions::ReferenceLatentGeometry;
use candle_gen_minimax_h3::pipeline::{prepend_condition_audio_rows, prepend_condition_rows};
use candle_gen_minimax_h3::reference::{
    AudioReference, Ref2VaReference, Ref2VaReferences, RefModReference, ReferenceKind,
};
use candle_gen_minimax_h3::{
    denoise_av, JointGeometry, JointSchedule, JointStep, JointVelocity, MiniMaxH3VideoVae,
    PackedLayout, SMALLEST_LEGAL_FRAMES,
};

const MUTATION_FLOOR: f32 = 1e-2;
const DETERMINISM_CEILING: f32 = 1e-6;
/// Peak-relative tolerance for the encode parity (the candle-gen house value).
const TOL: f32 = 1e-2;
const PATCH: [usize; 3] = [1, 2, 2];
const AUDIO_CHANNELS: usize = 2;

fn dev() -> Device {
    Device::Cpu
}

fn vae() -> MiniMaxH3VideoVae {
    let g = Golden::load(ENCODE_FIXTURE);
    MiniMaxH3VideoVae::from_weights(
        &weights(g.model_map(&["src.", "in.", "out.", "const."])),
        &encode_fixture_config(0),
        &dev(),
        DType::F32,
    )
    .unwrap()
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

fn as_tensor(l: &RefModLatentTensor) -> Tensor {
    let [c, t, h, w] = l.shape();
    Tensor::from_slice(l.data(), (1, c, t, h, w), &dev()).unwrap()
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
        &dev(),
    )
    .unwrap()
}

fn slice(x: &Tensor, start: usize, end: usize) -> Tensor {
    x.narrow(1, start, end - start).unwrap()
}

#[test]
fn refmod_rows_follow_native_references_in_the_layout() {
    let blocks = [block(1, 0, 1.0), block(2, 1, 1.0)];
    let (rows, geometries) = refmod_condition_rows(
        &blocks,
        PATCH,
        DType::F32,
        &KeyframeNoise::Seeded,
        1,
        &dev(),
    )
    .unwrap();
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
    assert_eq!(rows[0].dims(), &[1, 9, 96]);
    assert_eq!(rows[1].dims(), &[1, 18, 96]);
    let mut refs = vec![image_geometry()];
    refs.extend(geometries.iter().copied());
    let l = layout(&refs);
    assert_eq!(l.num_condition_video_rows(), 9 + 9 + 18);
    assert_eq!(l.num_condition_audio_rows(), 0);
    assert!(l.seq_len() > layout(&[image_geometry()]).seq_len());
}

#[test]
fn strength_one_is_the_stored_latent_and_fractional_strength_blends() {
    let rows_at = |b: &[RefModReference], index: usize| {
        refmod_condition_rows(b, PATCH, DType::F32, &KeyframeNoise::Seeded, index, &dev())
            .unwrap()
            .0
    };
    let full = [block(2, 3, 1.0)];
    let rows = rows_at(&full, 4);
    let direct = keyframe_condition_rows(
        &as_tensor(&full[0].latent),
        PATCH,
        &KeyframeNoise::Seeded,
        4,
        &dev(),
    )
    .unwrap();
    let (peak, _) = rel(&rows[0], &direct);
    assert!(
        peak < DETERMINISM_CEILING,
        "strength 1 must be the stored latent: {peak:e}"
    );
    assert!(rel(&rows[0], &rows_at(&full, 4)[0]).0 < DETERMINISM_CEILING);
    assert!(rel(&rows[0], &rows_at(&full, 5)[0]).0 > 0.0);
    let (peak, _) = rel(&rows_at(&[block(2, 3, 0.5)], 4)[0], &rows[0]);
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
        audio: AudioTrack {
            samples: vec![0.1; 64],
            sample_rate: candle_gen_minimax_h3::audio_config::AUDIO_SAMPLE_RATE,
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
    seen_video: Vec<Tensor>,
}

impl JointVelocity for Recorder {
    fn forward(&mut self, step: &JointStep<'_>) -> candle_gen::Result<(Tensor, Tensor)> {
        self.seen_video.push(step.video_rows.clone());
        let velocity = |x: &Tensor| -> candle_gen::Result<Tensor> { Ok(((x * 0.5)? + 1.0)?) };
        Ok((velocity(step.video_rows)?, velocity(step.audio_rows)?))
    }
}

fn generated(rows: usize, features: usize, k: f32) -> Tensor {
    let v: Vec<f32> = (0..rows * features)
        .map(|i| ((i as f32) * k).cos())
        .collect();
    Tensor::from_vec(v, (1, rows, features), &dev()).unwrap()
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn the_model_sees_refmod_rows_after_native_references_and_never_denoises_them() {
    // One native image reference through the real VAE encode, then two RefMods.
    let v = vae();
    let pixels = reference_clip_to_vae_pixels(&[probe_image(24, 0)], &dev()).unwrap();
    let condition =
        encode_reference_condition(&v, &pixels, &KeyframeNoise::Seeded, 0, &dev()).unwrap();
    let native =
        keyframe_condition_rows(&condition, PATCH, &KeyframeNoise::Seeded, 0, &dev()).unwrap();
    let blocks = [block(1, 1, 1.0), block(2, 2, 0.75)];
    let (refmod_rows, geometries) = refmod_condition_rows(
        &blocks,
        PATCH,
        DType::F32,
        &KeyframeNoise::Seeded,
        1,
        &dev(),
    )
    .unwrap();
    let mut refs = vec![image_geometry()];
    refs.extend(geometries);
    let l = layout(&refs);
    let mut all = vec![native];
    all.extend(refmod_rows);
    let cond = Tensor::cat(&all, 1).unwrap();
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
    let adaln = candle_gen_minimax_h3::adaln_schedule(&schedule).unwrap();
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
        &dev(),
        &CancelFlag::default(),
        &mut |_| {},
    )
    .unwrap();
    let n = l.num_condition_video_rows();
    assert_eq!(n, 9 + 9 + 18);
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
    let (peak, _) = rel(&slice(&final_v, 0, n), &cond);
    assert!(
        peak < DETERMINISM_CEILING,
        "RefMod rows must never be denoised: {peak:e}"
    );
    let tail = video.dims()[1];
    let (peak, _) = rel(&slice(&final_v, n, tail), &slice(&video, n, tail));
    assert!(
        peak > MUTATION_FLOOR,
        "the generated tail must move: {peak:e}"
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED refmod_conditioning::the_model_sees_refmod_rows_after_native_references_and_never_denoises_them");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn refmod_extraction_encodes_the_reference_posterior_mean() {
    let g = Golden::load(ENCODE_FIXTURE);
    let v = vae();
    let pixels = g.tensor("in.encode_single.pixels");
    let want = v.normalize(&g.tensor("out.encode_single.mean")).unwrap();
    let mut steps = Vec::new();
    let latents = candle_gen_minimax_h3::refmod::encode_sources(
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
    let (peak, mean_rel) = rel(&as_tensor(&latents[0]), &want);
    println!(
        "refmod encode vs reference normalized mean: peak-rel {peak:.3e} mean-rel {mean_rel:.3e}"
    );
    assert!(
        peak < TOL,
        "the stored latent must be the normalized posterior mean: {peak:e}"
    );
    // Discrimination: a posterior SAMPLE (here mean + 1·std, the unit-noise draw) is a different
    // latent by far more than the tolerance, so this parity can only pass on the mean.
    let mean_plus_std =
        (g.tensor("out.encode_single.mean") + g.tensor("out.encode_single.std")).unwrap();
    let sample = v.normalize(&mean_plus_std).unwrap();
    let (sample_peak, _) = rel(&as_tensor(&latents[0]), &sample);
    println!("refmod encode vs a posterior sample: peak-rel {sample_peak:.3e}");
    assert!(
        sample_peak > TOL && sample_peak > 10.0 * peak,
        "mean and sample must be distinguishable at this tolerance: {sample_peak:e} vs {peak:e}"
    );

    let artifact = candle_gen::gen_core::refmod::assemble_encode_artifact(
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

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED refmod_conditioning::refmod_extraction_encodes_the_reference_posterior_mean");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn refmod_extraction_reports_progress_and_honors_cancellation() {
    let v = vae();
    let req = RefModExtractRequest {
        images: vec![probe_image(48, 0), probe_image(64, 1)],
        recipe: RefModRecipe::identity("two"),
        cancel: CancelFlag::default(),
    };
    let mut events = Vec::new();
    let a =
        candle_gen_minimax_h3::refmod::extract_with_vae(&v, &req, &dev(), &mut |p| events.push(p))
            .unwrap();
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
    assert_eq!(a.meta.kind, candle_gen::gen_core::refmod::RefModKind::Video);
    assert_ne!(
        a.latent.data()[..6400],
        a.latent.data()[6400..12800],
        "two different sources encode to two different frames"
    );

    let cancel = CancelFlag::default();
    let req = RefModExtractRequest {
        cancel: cancel.clone(),
        ..req
    };
    let mut steps = 0;
    let r = candle_gen_minimax_h3::refmod::extract_with_vae(&v, &req, &dev(), &mut |p| {
        if matches!(p, Progress::Step { .. }) {
            steps += 1;
            cancel.cancel();
        }
    });
    assert!(matches!(r, Err(candle_gen::CandleError::Canceled)), "{r:?}");
    assert_eq!(steps, 1);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED refmod_conditioning::refmod_extraction_reports_progress_and_honors_cancellation");
}
