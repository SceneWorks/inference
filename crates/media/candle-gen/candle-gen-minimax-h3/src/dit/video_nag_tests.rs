//! Normalized Attention Guidance (NAG) on a synthetic MiniMax-H3 audio+video DiT (SW-7522).
//!
//! The ordinary tests declare the packed-row roles from the engine's own layouts without a forward.
//! The learned proof is gated from ordinary CI, registered in
//! `scripts/ci/model-inference-proofs.json`, and run only by the explicit model-proof workflow.

use super::*;
use crate::denoise::{adaln_schedule, JointGeometry, JointSchedule, TEXT_TAG, VIDEO_TAG};
use crate::dit::positions::{KeyframeAnchor, ReferenceLatentGeometry};
use crate::reference::ReferenceKind;
use candle_gen::gen_core::nag::{NagBranch, NagOutput};
use gen_core_h3::h3_image_nag::{video_negative_rows, vision_prefix_rows};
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

fn layout(route: Route, tags: &[u32], device: &Device) -> PackedLayout {
    let geometry = JointGeometry::new(5, 2, 2).unwrap();
    match route {
        Route::T2va => PackedLayout::build(geometry, [1, 2, 2], tags, 2, &[], device),
        Route::Fl2va => PackedLayout::build(
            geometry,
            [1, 2, 2],
            tags,
            2,
            &[KeyframeAnchor::First, KeyframeAnchor::Last],
            device,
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
            device,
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
    let device = Device::Cpu;
    // A text caption, and a grounded one whose two vision rows lead it.
    let captions = [
        vec![TEXT_TAG; 5],
        vec![TEXT_TAG, VIDEO_TAG, VIDEO_TAG, TEXT_TAG, TEXT_TAG, TEXT_TAG],
    ];
    for route in ROUTES {
        for tags in &captions {
            let case = format!("{route:?} {tags:?}");
            let packed = layout(route, tags, &device);
            let shared = vision_prefix_rows(tags);
            let own = 3;
            let (positions, nag) = video_negative_rows(
                packed.num_text_tokens(),
                shared + own,
                shared,
                packed.seq_len(),
                packed.generated_video_rows(),
            )
            .unwrap();
            assert_eq!(positions.len(), own, "{case}");
            let seq = packed.seq_len();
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
            let conditions = &video[..packed.num_condition_video_rows()];
            let shared_rows = (0..shared)
                .chain(packed.num_text_tokens()..first)
                .collect::<Vec<_>>();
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
            for row in shared..packed.num_text_tokens() {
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

fn wave(rows: usize, width: usize, step: f32) -> Tensor {
    let values: Vec<f32> = (0..rows * width)
        .map(|i| (i as f32 * step).sin() * 0.4)
        .collect();
    Tensor::from_vec(values, (1, rows, width), &Device::Cpu).unwrap()
}

fn values(x: &Tensor) -> Vec<f32> {
    x.flatten_all().unwrap().to_vec1().unwrap()
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    let diff = (a - b).unwrap().abs().unwrap().max_all().unwrap();
    diff.to_scalar().unwrap()
}

fn close(got: &Tensor, expected: &Tensor, what: &str) {
    assert_eq!(got.dims(), expected.dims(), "{what}");
    let diff = max_diff(got, expected);
    assert!(diff < 1e-5, "{what}: {diff}");
}

fn config() -> MiniMaxH3DitConfig {
    MiniMaxH3DitConfig {
        num_attention_heads: 4,
        attention_head_dim: 24,
        hidden_size: 64,
        num_layers: 2,
        num_refiner_layers: 2,
        ffn_dim: 32,
        text_dim: 40,
        freq_dim: 16,
        time_embed_hidden_dim: 64,
        time_embed_dim: 48,
        rope_freq_dim: 2,
        ..Default::default()
    }
}

/// The committed tiny DiT with every block's feed-forward output projection at zero, so a block's
/// residual is affine in its attention output and the two-branch oracle is exact.
fn weights(device: &Device) -> Weights {
    let mut map = candle_gen::candle_core::safetensors::load(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/dit_block.safetensors"
        ),
        device,
    )
    .unwrap();
    for layer in 0..config().num_layers {
        let name = format!("transformer_blocks.{layer}.ff.net.2.weight");
        let zero = map[&name].zeros_like().unwrap();
        map.insert(name, zero);
    }
    Weights::from_map(map)
}

const STEP: usize = 1;

/// One step through [`JointDit::forward_observed`]: the velocities and the residual stream after
/// the first layer.
fn first_layer(
    model: &mut JointDit,
    adaln: &TimestepSchedule,
    schedule: &JointSchedule,
    video: &Tensor,
    audio: &Tensor,
) -> ((Tensor, Tensor), Tensor) {
    let layout = model.layout().clone();
    let adaln_indices = adaln
        .adaln_indices(
            STEP,
            layout.row_classes(),
            layout.token_tags(),
            video.device(),
        )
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
    let mut first = None;
    let velocity = {
        let mut observe = |layer: usize, x: &Tensor| -> Result<()> {
            if layer == 0 {
                first = Some(x.clone());
            }
            Ok(())
        };
        __model_proof_output!(model.forward_observed(&step, Some(&mut observe)), pair).unwrap()
    };
    (velocity, first.expect("the first layer ran"))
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
/// resident AdaLN modulation. A NAG request leaves nothing on the warm DiT, an inactive config
/// binds nothing, and NAG beside Veda sparse attention is refused, typed.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn joint_dit_nag_guides_only_the_generated_video_against_a_two_branch_oracle() {
    let linear = NagConfig {
        negative_prompt: "blur".into(),
        phi: 0.5,
        tau: 20.0,
        alpha: 1.0,
    };
    let device = Device::Cpu;
    let w = weights(&device);
    let schedule = JointSchedule::with_shifts(3, 12.0, 3.0).unwrap();
    let adaln = adaln_schedule(&schedule).unwrap();
    let dit = || MiniMaxH3Dit::from_weights(&w, &config(), &device, DType::F32).unwrap();
    let (text, own) = (5, 3);
    let tags = vec![TEXT_TAG; text];
    let context = wave(text, 40, 0.19);
    let negative = NegativeText::after_shared(
        (&context, &tags),
        0,
        wave(own, 40, 0.43),
        &vec![TEXT_TAG; own],
    )
    .unwrap();
    for residency in [AdaLnResidency::PrecomputeAndEvict, AdaLnResidency::Resident] {
        for route in ROUTES {
            let case = format!("{route:?} {residency:?}");
            let ordinary = layout(route, &tags, &device);
            let alone_layout = layout(route, &vec![TEXT_TAG; own], &device);
            let new = |layout: &PackedLayout, context: &Tensor| {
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
            guided.bind_negative(&negative, &linear).unwrap();
            assert!(guided.bind_negative(&negative, &linear).is_err(), "{case}");

            let (before, pos) = first_layer(&mut positive, &adaln, &schedule, &video, &audio);
            let (_, neg) = first_layer(&mut alone, &adaln, &schedule, &video, &audio);
            let (velocity, got) = first_layer(&mut guided, &adaln, &schedule, &video, &audio);

            let seq = ordinary.seq_len();
            let target = ordinary.generated_video_rows().len();
            let kept = seq - target;
            let part = |x: &Tensor, start: usize, rows: usize| x.narrow(1, start, rows).unwrap();
            assert_eq!(got.dim(1).unwrap(), seq + own, "{case}");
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
            let end = neg.dim(1).unwrap() - target;
            let phi = f64::from(linear.phi);
            let expected = ((part(&pos, kept, target) * (1.0 + phi)).unwrap()
                - (part(&neg, end, target) * phi).unwrap())
            .unwrap();
            close(
                &part(&got, kept, target),
                &expected,
                &format!("{case}: generated video rows"),
            );
            assert!(
                max_diff(&expected, &part(&pos, kept, target)) > 1e-3,
                "{case}: the negative prompt must move the generated video"
            );
            assert_eq!(velocity.0.dims(), before.0.dims(), "{case}");
            assert_eq!(velocity.1.dims(), before.1.dims(), "{case}");
            assert_ne!(values(&velocity.0), values(&before.0), "{case}");

            // The NAG request leaves nothing on the warm DiT.
            if let Some(prepared) = guided.into_prepared() {
                let mut after =
                    JointDit::from_prepared(prepared, ordinary.clone(), &context).unwrap();
                let (after, _) = first_layer(&mut after, &adaln, &schedule, &video, &audio);
                assert_eq!(values(&after.0), values(&before.0), "{case}");
                assert_eq!(values(&after.1), values(&before.1), "{case}");
            } else {
                assert!(matches!(residency, AdaLnResidency::Resident), "{case}");
            }

            // Veda's sparse kernels have no NAG branch.
            let mut sparse = new(&ordinary, &context);
            sparse.prepare_veda(
                &candle_gen::gen_core::VedaRequest {
                    enabled: true,
                    ..Default::default()
                },
                Some(std::path::Path::new("/managed/predictor.safetensors")),
                crate::veda::ReportSink::default(),
            );
            assert!(sparse.veda.is_some(), "{case}");
            assert!(matches!(
                sparse.bind_negative(&negative, &linear),
                Err(CandleError::Unsupported(_))
            ));
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::model::video_nag_tests::joint_dit_nag_guides_only_the_generated_video_against_a_two_branch_oracle");
}
