//! Normalized Attention Guidance (NAG) on a synthetic MiniMax-H3 audio+video DiT (SW-7522), the
//! MLX twin of the Candle crate's `dit::model::video_nag_tests`.
//!
//! The ordinary test declares the packed-row roles from the engine's own layouts without a forward.
//! The learned proof is gated from ordinary CI, registered in
//! `scripts/ci/model-inference-proofs.json`, and run only by the explicit model-proof workflow.

use super::*;
use crate::denoise::{JointGeometry, TEXT_TAG, VIDEO_TAG};
use crate::dit::positions::{KeyframeAnchor, ReferenceLatentGeometry};
use crate::h3_image::dit::NegativeText;
use crate::reference::ReferenceKind;
use gen_core_h3::h3_image_nag::{video_negative_rows, vision_prefix_rows};
use mlx_gen::gen_core::nag::{NagBranch, NagOutput};
use std::ops::Range;

/// The three packings a video request takes: text only, first and last keyframe anchors, and
/// native references (an image, a clip with its soundtrack and a standalone audio track).
#[derive(Clone, Copy, Debug)]
enum Route {
    T2va,
    Fl2va,
    Ref2va,
}

const ROUTES: [Route; 3] = [Route::T2va, Route::Fl2va, Route::Ref2va];

fn layout(route: Route, tags: &[i32]) -> PackedLayout {
    let geometry = JointGeometry::new(5, 2, 2).unwrap();
    match route {
        Route::T2va => PackedLayout::build(geometry, [1, 2, 2], tags, 2, &[]),
        Route::Fl2va => PackedLayout::build(
            geometry,
            [1, 2, 2],
            tags,
            2,
            &[KeyframeAnchor::First, KeyframeAnchor::Last],
        ),
        Route::Ref2va => PackedLayout::build_ref2va(
            geometry,
            [1, 2, 2],
            tags,
            2,
            &[
                ReferenceLatentGeometry {
                    kind: ReferenceKind::Image,
                    num_latent_frames: 1,
                    latent_height: 2,
                    latent_width: 2,
                    num_audio_latents: 0,
                },
                ReferenceLatentGeometry {
                    kind: ReferenceKind::Video,
                    num_latent_frames: 7,
                    latent_height: 2,
                    latent_width: 2,
                    num_audio_latents: 37,
                },
                ReferenceLatentGeometry {
                    kind: ReferenceKind::Audio,
                    num_latent_frames: 0,
                    latent_height: 0,
                    latent_width: 0,
                    num_audio_latents: 3,
                },
            ],
        ),
    }
    .unwrap()
}

fn covered(ranges: &[Range<usize>], row: usize) -> bool {
    ranges.iter().any(|range| range.contains(&row))
}

/// AC2, declared: on every route only the generated video rows are guided. The caption's vision
/// prefix, every anchor, reference and RefMod row, every soundtrack and the generated audio are
/// context of both branches and keep the positive result; the prompt is the positive branch's
/// alone, the negative caption the negative branch's alone. No forward runs.
#[test]
fn only_the_generated_video_is_guided_on_every_route() {
    // A text caption, and a grounded one whose two vision rows lead it.
    let captions = [
        vec![TEXT_TAG; 5],
        vec![TEXT_TAG, VIDEO_TAG, VIDEO_TAG, TEXT_TAG, TEXT_TAG, TEXT_TAG],
    ];
    for route in ROUTES {
        for tags in &captions {
            let case = format!("{route:?} {tags:?}");
            let packed = layout(route, tags);
            let shared = vision_prefix_rows(tags);
            let own = 3;
            let text = packed.num_text_tokens() as usize;
            let seq = packed.seq_len() as usize;
            let (positions, nag) = video_negative_rows(
                text,
                shared + own,
                shared,
                seq,
                packed.generated_video_rows(),
            )
            .unwrap();
            assert_eq!(positions.len(), own, "{case}");
            let guided: Vec<_> = nag
                .outputs()
                .into_iter()
                .filter(|(output, _)| *output == NagOutput::Guided)
                .map(|(_, rows)| rows)
                .collect();
            let generated = packed.generated_video_rows();
            let first = generated[0] as usize;
            assert_eq!(
                guided.as_slice(),
                std::slice::from_ref(&(first..first + generated.len())),
                "{case}"
            );
            assert_eq!(first + generated.len(), seq, "{case}");
            assert_eq!(nag.target_rows(), generated.len(), "{case}");

            let positive_keys = nag.key_ranges(NagBranch::Positive);
            let negative_keys = nag.key_ranges(NagBranch::Negative);
            let negative_queries = nag.query_ranges(NagBranch::Negative);
            let video = packed.video_indices();
            let conditions = &video[..packed.num_condition_video_rows() as usize];
            let shared_rows = (0..shared).chain(text..first).collect::<Vec<_>>();
            for &row in conditions.iter().chain(packed.audio_indices()) {
                assert!(
                    shared_rows.contains(&(row as usize)),
                    "{case}: row {row} is context, not prompt or target"
                );
            }
            match route {
                Route::T2va => assert!(conditions.is_empty(), "{case}"),
                Route::Fl2va | Route::Ref2va => assert!(!conditions.is_empty(), "{case}"),
            }
            if matches!(route, Route::Ref2va) {
                assert!(packed.num_condition_audio_rows() > 0, "{case}");
            }
            for row in shared_rows {
                assert!(covered(&positive_keys, row), "{case}: shared row {row}");
                assert!(covered(&negative_keys, row), "{case}: shared row {row}");
                assert!(!covered(&negative_queries, row), "{case}: shared row {row}");
            }
            for row in shared..text {
                assert!(covered(&positive_keys, row), "{case}: prompt row {row}");
                assert!(!covered(&negative_keys, row), "{case}: prompt row {row}");
            }
            for row in seq..seq + own {
                assert!(!covered(&positive_keys, row), "{case}: negative row {row}");
                assert!(covered(&negative_keys, row), "{case}: negative row {row}");
            }
            assert_eq!(
                negative_queries,
                std::slice::from_ref(&(first..seq + own)),
                "{case}: the negative branch runs the generated video and its caption alone"
            );
        }
    }
}

fn wave(rows: usize, width: usize, step: f32) -> Array {
    let values: Vec<f32> = (0..rows * width)
        .map(|i| (i as f32 * step).sin() * 0.4)
        .collect();
    Array::from_slice(&values, &[1, rows as i32, width as i32])
}

fn part(x: &Array, start: usize, rows: usize) -> Array {
    crate::tensor::slice_axis(x, 1, start as i32, (start + rows) as i32).unwrap()
}

fn close(got: &Array, expected: &Array, what: &str) {
    assert_eq!(got.shape(), expected.shape(), "{what}");
    let diff = mlx_gen::testing::max_abs_diff_f32(got, expected);
    assert!(diff < 1e-4, "{what}: {diff}");
}

const STEP: usize = 1;

/// One step through [`JointDit::forward_traced`]: the velocities and the residual stream after
/// the first layer.
fn first_layer(
    model: &mut JointDit,
    adaln: &TimestepSchedule,
    schedule: &crate::denoise::JointSchedule,
    video: &Array,
    audio: &Array,
) -> ((Array, Array), Array) {
    let layout = model.layout().clone();
    let adaln_indices = adaln
        .adaln_indices(STEP, layout.row_classes(), layout.token_tags())
        .unwrap();
    let step = JointStep {
        index: STEP,
        layout: &layout,
        video_rows: video,
        audio_rows: audio,
        adaln_indices: &adaln_indices,
        row_timesteps: PackedLayout::row_timesteps(
            schedule.video().timesteps()[STEP],
            schedule.audio().timesteps()[STEP],
        ),
    };
    let mut trace = Vec::new();
    let velocity = model.forward_traced(&step, Some(&mut trace)).unwrap();
    let (layer, first) = trace.into_iter().next().expect("the first layer ran");
    assert_eq!(layer, 0);
    (velocity, first)
}

/// AC2, executed: one guided step of the audio+video DiT against two separate ordinary requests —
/// the positive caption's, and the negative caption's alone over the same media rows. With
/// `alpha = 1`, a `tau` that never clips and the feed-forward output at zero, the first layer's
/// residual stream is affine in the two branches' attention:
///
/// * every row before the generated video (the prompt, every anchor, reference and soundtrack row
///   and the generated audio) is the positive request's,
/// * the negative caption's rows are the negative request's,
/// * the generated video rows are `(1 + phi) * positive - phi * negative`.
///
/// On text-only, first/last-keyframe and native-reference packings, with the precomputed and the
/// resident AdaLN modulation. An inactive config binds nothing, a second bind is refused, a request
/// without a bound caption is the ordinary forward bit for bit, and NAG beside Veda sparse attention
/// is refused, typed.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn joint_dit_nag_guides_only_the_generated_video_against_a_two_branch_oracle() {
    let linear = NagConfig {
        negative_prompt: "blur".into(),
        phi: 0.5,
        tau: 20.0,
        alpha: 1.0,
    };
    let schedule = crate::denoise::JointSchedule::with_shifts(3, 12.0, 3.0).unwrap();
    let adaln = crate::denoise::adaln_schedule(&schedule).unwrap();
    let dit = || crate::veda_fixture::dit_without_feed_forward_output().unwrap();
    let (text, own) = (5, 3);
    let tags = vec![TEXT_TAG; text];
    let context = wave(text, 40, 0.19);
    let negative = NegativeText {
        context: wave(own, 40, 0.43),
        tags: vec![TEXT_TAG; own],
        shared_rows: 0,
    };
    for residency in [AdaLnResidency::PrecomputeAndEvict, AdaLnResidency::Resident] {
        for route in ROUTES {
            let case = format!("{route:?} {residency:?}");
            let ordinary = layout(route, &tags);
            let alone_layout = layout(route, &vec![TEXT_TAG; own]);
            let new = |layout: &PackedLayout, context: &Array| {
                JointDit::new(dit(), layout.clone(), context, adaln.clone(), residency).unwrap()
            };
            let video = wave(ordinary.video_indices().len(), 96, 0.31);
            let audio = wave(ordinary.audio_indices().len(), 32, 0.27);
            assert_eq!(
                alone_layout.video_indices().len(),
                ordinary.video_indices().len()
            );
            assert_eq!(
                alone_layout.audio_indices().len(),
                ordinary.audio_indices().len()
            );

            let mut positive = new(&ordinary, &context);
            let mut alone = new(&alone_layout, &negative.context);
            let mut guided = new(&ordinary, &context);
            let inactive = NagConfig {
                phi: 0.0,
                ..linear.clone()
            };
            assert!(
                guided.bind_negative(&negative, &inactive).is_err(),
                "{case}"
            );
            // NAG off binds nothing: the forward is the ordinary one, bit for bit.
            let (off, _) = first_layer(&mut guided, &adaln, &schedule, &video, &audio);
            guided.bind_negative(&negative, &linear).unwrap();
            assert!(guided.bind_negative(&negative, &linear).is_err(), "{case}");

            let (before, pos) = first_layer(&mut positive, &adaln, &schedule, &video, &audio);
            let (_, neg) = first_layer(&mut alone, &adaln, &schedule, &video, &audio);
            let (velocity, got) = first_layer(&mut guided, &adaln, &schedule, &video, &audio);
            for (a, b) in [(&off.0, &before.0), (&off.1, &before.1)] {
                assert_eq!(
                    mlx_gen::testing::max_abs_diff_f32(a, b),
                    0.0,
                    "{case}: NAG off"
                );
            }

            let seq = ordinary.seq_len() as usize;
            let target = ordinary.generated_video_rows().len();
            let kept = seq - target;
            assert_eq!(got.shape()[1] as usize, seq + own, "{case}");
            close(
                &part(&got, 0, kept),
                &part(&pos, 0, kept),
                &format!("{case}: prompt, anchor, reference and audio rows"),
            );
            close(
                &part(&got, seq, own),
                &part(&neg, 0, own),
                &format!("{case}: negative rows"),
            );
            let end = neg.shape()[1] as usize - target;
            let phi = Array::from_f32(linear.phi);
            let push =
                mlx_rs::ops::subtract(part(&pos, kept, target), part(&neg, end, target)).unwrap();
            let expected = mlx_rs::ops::add(
                part(&pos, kept, target),
                mlx_rs::ops::multiply(&push, &phi).unwrap(),
            )
            .unwrap();
            close(
                &part(&got, kept, target),
                &expected,
                &format!("{case}: generated video rows"),
            );
            assert!(
                mlx_gen::testing::max_abs_diff_f32(&expected, &part(&pos, kept, target)) > 1e-3,
                "{case}: the negative prompt must move the generated video"
            );
            assert_eq!(velocity.0.shape(), before.0.shape(), "{case}");
            assert_eq!(velocity.1.shape(), before.1.shape(), "{case}");
            assert!(
                mlx_gen::testing::max_abs_diff_f32(&velocity.0, &before.0) > 0.0,
                "{case}: NAG on must move the video velocity"
            );

            // Veda's sparse kernels have no NAG branch.
            let mut sparse = new(&ordinary, &context);
            sparse.prepare_veda_fixture(
                &mlx_gen::gen_core::VedaRequest {
                    enabled: true,
                    generated: mlx_gen::gen_core::VedaBudget::KeyTiles(2),
                    reference: mlx_gen::gen_core::VedaBudget::KeyTiles(1),
                    full_attention_layers: vec![1],
                    full_attention_steps: vec![0, 2],
                },
                crate::veda::ReportSink::default(),
                false,
            );
            assert!(sparse.veda.is_some(), "{case}");
            assert!(matches!(
                sparse.bind_negative(&negative, &linear),
                Err(Error::Unsupported(_))
            ));
        }
    }

    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::model::video_nag_tests::joint_dit_nag_guides_only_the_generated_video_against_a_two_branch_oracle");
}
