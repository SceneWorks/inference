//! Real-weight CUDA proof of H3 continuity through two native provider renders.

use std::path::Path;
use std::sync::{Arc, Mutex};

use gen_core::h3_continuity::{
    H3CarryCapture, H3CarryInput, H3CarrySink, H3CarryState, H3Continuity, H3EndAnchor,
};
use gen_core::{
    AudioTrack, Conditioning, GenerationMemory, H3Checkpoint, LoadShape, TransformerComponent,
};

use super::*;

const WIDTH: u32 = 576;
const HEIGHT: u32 = 320;
const FRAMES: usize = 124;
const STEPS: u32 = 3;
const PARENT_SEED: u64 = 7530;
const CHILD_SEED: u64 = 7531;
const OVERLAP: usize = 39;
const REDRAW: usize = 17;
const END_ANCHOR: usize = 5;
const AUDIO_HOLD: usize = 12;
const HELD: usize = OVERLAP - REDRAW;
const PARENT_START: usize = FRAMES - OVERLAP;

fn proof_path(key: &str) -> PathBuf {
    std::env::var_os(key)
        .unwrap_or_else(|| panic!("{key} is required"))
        .into()
}

fn request(seed: u64, prompt: &str) -> GenerationRequest {
    let mut request = GenerationRequest {
        prompt: prompt.into(),
        width: WIDTH,
        height: HEIGHT,
        frames: Some(FRAMES as u32),
        steps: Some(STEPS),
        seed: Some(seed),
        memory: Some(GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            transformer_window_size: Some(1),
            transformer_window_component: Some(TransformerComponent::Both),
            ..Default::default()
        }),
        ..Default::default()
    };
    request.extensions.h3_mut().checkpoint = Some(H3Checkpoint::Base);
    request
}

fn capture(
    tail_frames: usize,
    head_frames: usize,
    cancel_after_publication: Option<gen_core::CancelFlag>,
) -> (H3CarryCapture, Arc<Mutex<Option<H3CarryState>>>) {
    let saved = Arc::new(Mutex::new(None));
    let output = Arc::clone(&saved);
    let capture = H3CarryCapture {
        tail_frames,
        head_frames: Some(head_frames),
        sink: H3CarrySink::new(move |state| {
            assert!(
                output.lock().unwrap().replace(state).is_none(),
                "duplicate continuity publication"
            );
            if let Some(cancel) = &cancel_after_publication {
                cancel.cancel();
            }
        }),
    };
    (capture, saved)
}

fn render(
    generator: &MiniMaxH3,
    request: &GenerationRequest,
    expected_pcm: usize,
) -> (Vec<Image>, AudioTrack) {
    let mut steps = 0;
    let output = generator
        .generate_with_execution_report(request, &mut |progress| {
            if let Progress::Step { current, total } = progress {
                assert_eq!(total, STEPS);
                steps += 1;
                assert_eq!(current, steps);
            }
        })
        .expect("native H3 render");
    assert_eq!(steps, STEPS);
    let Some(GenerationOutput::Video {
        frames,
        fps,
        audio: Some(audio),
    }) = output.generation.output
    else {
        panic!("H3 must return untrimmed video and generated audio");
    };
    assert_eq!(frames.len(), FRAMES);
    assert_eq!(fps, 24);
    assert_eq!(audio.channels, 2);
    assert_eq!(audio.sample_rate, 32_000);
    assert_eq!(audio.samples.len(), 2 * expected_pcm);
    assert!(audio.samples.iter().all(|x| x.is_finite()));
    (frames, audio)
}

fn assert_bits_equal(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    assert!(!actual.is_empty());
    assert!(actual
        .iter()
        .zip(expected)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

fn write_frame(path: &Path, frame: &Image) {
    image::save_buffer(
        path,
        &frame.pixels,
        frame.width,
        frame.height,
        image::ColorType::Rgb8,
    )
    .unwrap();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_candle_paired_latent_continuity_real() {
    let output = proof_path("MODEL_PROOF_OUTPUT_DIR");
    std::fs::create_dir_all(&output).expect("create proof artifact directory");
    let mut spec = LoadSpec::new(WeightsSource::Dir(proof_path("MINIMAX_H3_SNAPSHOT")))
        .with_component(
            crate::tier::DIT_COMPONENT,
            WeightsSource::Dir(proof_path("MINIMAX_H3_REFMOD_DIT")),
        )
        .with_component(
            crate::tier::TEXT_ENCODER_COMPONENT,
            WeightsSource::Dir(proof_path("MINIMAX_H3_REFMOD_TE")),
        )
        .with_quant(Quant::Q8);
    spec.precision = Precision::Bf16;
    spec.load_shape = LoadShape::DeferredMaterialization;
    #[cfg(feature = "model-inference-proof")]
    gen_core_h3::h3_proof_inputs::authenticate_q8(&mut spec, &output)
        .expect("authenticate the pinned Q8 fixture");
    let generator = MiniMaxH3::load(&spec).expect("load exact Q8 base component sources");
    assert!(matches!(
        generator.device().location(),
        candle_gen::candle_core::DeviceLocation::Cuda { gpu_id: 0 }
    ));

    let mut parent = request(
        PARENT_SEED,
        "A sailboat crosses a quiet lake at dawn. The camera follows it along the water.",
    );
    let (parent_capture, parent_output) = capture(OVERLAP, END_ANCHOR, None);
    parent.extensions.h3_mut().continuity = Some(H3Continuity {
        capture: Some(parent_capture),
        ..Default::default()
    });
    assert!(!generator
        .resolve_task_with_resolution(&parent)
        .unwrap()
        .2
        .is_composed());
    let (parent_frames, parent_audio) = render(&generator, &parent, 165_333);
    let parent_state = parent_output
        .lock()
        .unwrap()
        .take()
        .expect("successful parent capture");
    let mut bytes = Vec::new();
    parent_state.write_to(&mut bytes).unwrap();
    let restored = H3CarryState::read_from(bytes.as_slice()).unwrap();
    assert_eq!(restored.digest(), parent_state.digest());
    *bytes.last_mut().unwrap() ^= 1;
    assert!(
        H3CarryState::read_from(bytes.as_slice()).is_err(),
        "corrupted state must be rejected"
    );

    let mut child = request(
        CHILD_SEED,
        "The sailboat turns across the lake while the camera continues to follow it.",
    );
    let guide_start =
        gen_core::h3_continuity::clock_boundary(PARENT_START as u64, AUDIO_SAMPLE_RATE).unwrap()
            as usize;
    let guide_end =
        gen_core::h3_continuity::clock_boundary((PARENT_START + HELD) as u64, AUDIO_SAMPLE_RATE)
            .unwrap() as usize;
    child.conditioning.push(Conditioning::GuideClip {
        frames: parent_frames[PARENT_START..PARENT_START + HELD].to_vec(),
        audio: Some(AudioTrack {
            samples: parent_audio.samples[2 * guide_start..2 * guide_end].to_vec(),
            channels: parent_audio.channels,
            sample_rate: parent_audio.sample_rate,
            stems: Vec::new(),
        }),
        frame_idx: 0,
        trim_overlap: false,
    });
    let (child_capture, child_output) = capture(END_ANCHOR, OVERLAP, Some(child.cancel.clone()));
    child.extensions.h3_mut().continuity = Some(H3Continuity {
        input: Some(H3CarryInput {
            state: restored.clone(),
            overlap_frames: OVERLAP,
            regenerate_frames: REDRAW,
            audio_hold_frames: AUDIO_HOLD,
        }),
        end: Some(H3EndAnchor {
            state: restored.clone(),
            frames: END_ANCHOR,
            audio_hold_frames: 0,
        }),
        capture: Some(child_capture),
    });
    assert!(generator
        .resolve_task_with_resolution(&child)
        .unwrap()
        .2
        .is_composed());

    let mut malformed = child.clone();
    malformed
        .extensions
        .h3_mut()
        .continuity
        .as_mut()
        .unwrap()
        .input
        .as_mut()
        .unwrap()
        .overlap_frames -= 1;
    let invalid_overlap = generator
        .generate(&malformed, &mut |_| {
            panic!("malformed request started execution")
        })
        .unwrap_err();
    assert!(
        invalid_overlap
            .to_string()
            .contains("overlap must be 17n + 5"),
        "{invalid_overlap}"
    );
    let mut incompatible = child.clone();
    incompatible.width += SPATIAL_STRIDE;
    let invalid_geometry = generator
        .generate(&incompatible, &mut |_| {
            panic!("incompatible request started execution")
        })
        .unwrap_err();
    assert!(
        invalid_geometry
            .to_string()
            .contains("packed latent geometry is incompatible"),
        "{invalid_geometry}"
    );
    assert!(
        child_output.lock().unwrap().is_none(),
        "refusals must publish no state"
    );
    drop((malformed, incompatible, bytes));

    let carry = generator.validate_video_request(&child).unwrap().unwrap();
    let plan = &carry.plan;
    let join = plan.join().expect("continuation join");
    assert_eq!(join.start_frame, PARENT_START as u64);
    assert_eq!(join.drop_previous_frames, REDRAW);
    assert_eq!(join.drop_incoming_frames, HELD);
    assert_eq!(join.video_join_frame, (FRAMES - REDRAW) as u64);
    assert_eq!(join.audio_join_frame, (PARENT_START + AUDIO_HOLD) as u64);
    let audio_hold = plan.audio_hold().expect("independent audio carry");
    assert_eq!(audio_hold.target, 0..20);
    assert!(plan.end_audio_hold().is_none());
    let previous_audio = join.previous_audio_samples(32_000).unwrap();
    let incoming_audio = join.incoming_audio_samples(32_000).unwrap();
    assert_eq!(previous_audio, 0..129_333);
    assert_eq!(incoming_audio, 16_000..165_334);
    assert_eq!(
        previous_audio.end + incoming_audio.end - incoming_audio.start,
        278_667
    );

    let (child_frames, child_audio) = render(&generator, &child, 165_334);
    assert!(
        child.cancel.is_cancelled(),
        "the committed sink canceled the request after success"
    );
    let child_state = child_output
        .lock()
        .unwrap()
        .take()
        .expect("successful child capture");
    let overlap = &plan.video_holds()[0];
    assert_eq!(plan.video_holds().len(), 1);
    assert_eq!(overlap.target, 0..7);
    let geometry = child_state.metadata().geometry;
    let stride = geometry.video_rows_per_latent * geometry.video_features;
    let rows = |r: std::ops::Range<usize>| r.start * stride..r.end * stride;
    let child_head = child_state.video_head().unwrap();
    assert_bits_equal(
        &child_head[rows(overlap.target.clone())],
        &restored.video_tail()[rows(overlap.source.clone())],
    );
    let redrawn = &child_head[overlap.target.end * stride..];
    let previous = &restored.video_tail()[overlap.source.end * stride..];
    assert_eq!(redrawn.len(), REDRAW / 17 * 5 * stride);
    assert_eq!(redrawn.len(), previous.len());
    assert!(
        redrawn
            .iter()
            .zip(previous)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "regenerated overlap must differ from the previous take"
    );
    let end = plan.end_video_hold().unwrap();
    assert_eq!(end.target.len(), 2);
    assert_bits_equal(
        child_state.video_tail(),
        &restored.video_head().unwrap()[rows(end.source.clone())],
    );
    assert_bits_equal(child_state.scene_origin(), restored.scene_origin());
    assert_eq!(child_state.metadata().parent, Some(restored.digest()));
    assert_eq!(child_state.metadata().end_anchor, Some(restored.digest()));
    assert_eq!(child_state.metadata().sampling.seed, CHILD_SEED);
    assert_eq!(child_state.metadata().sampling.steps, STEPS as usize);
    let audio_features = geometry.audio_features;
    let parent_audio_rows = restored.audio_tail().unwrap();
    let child_audio_rows = child_state.audio_head().unwrap();
    for channel in 0..geometry.audio_channels {
        let parent_offset = channel * restored.audio_tail_latents();
        let child_offset = channel * child_state.audio_head_latents();
        let span = |offset, range: &std::ops::Range<usize>| {
            (offset + range.start) * audio_features..(offset + range.end) * audio_features
        };
        assert_bits_equal(
            &child_audio_rows[span(child_offset, &audio_hold.target)],
            &parent_audio_rows[span(parent_offset, &audio_hold.source)],
        );
    }
    let parent_pcm = parent_audio.samples.len() / usize::from(parent_audio.channels);
    let child_pcm = child_audio.samples.len() / usize::from(child_audio.channels);
    let selected_parent =
        &parent_audio.samples[2 * previous_audio.start as usize..2 * previous_audio.end as usize];
    let selected_child =
        &child_audio.samples[2 * incoming_audio.start as usize..2 * incoming_audio.end as usize];
    assert_eq!((selected_parent.len() + selected_child.len()) / 2, 278_667);

    write_frame(
        &output.join("parent_tail.png"),
        &parent_frames[PARENT_START],
    );
    write_frame(&output.join("child_head.png"), &child_frames[0]);
    let receipt = serde_json::json!({
        "backend": "candle-cuda",
        "tier": "q8",
        "transformer_window": 1,
        "width": WIDTH, "height": HEIGHT, "frames": FRAMES, "steps_per_render": STEPS,
        "parent_seed": PARENT_SEED, "child_seed": CHILD_SEED,
        "parent_state": restored.digest(), "child_state": child_state.digest(),
        "weights": child_state.metadata().weights,
        "overlap_frames": OVERLAP, "regenerated_frames": REDRAW,
        "held_video_latents": overlap.target.len(), "held_end_latents": end.target.len(),
        "maximum_held_row_ulps": 0,
        "guide_audio": true, "audio_hold_frames": AUDIO_HOLD, "end_audio_hold_frames": 0,
        "held_audio_latents_per_channel": audio_hold.target.len(),
        "audio_channels_checked_bitwise": geometry.audio_channels,
        "sink_cancel_after_success": true,
        "audio_sample_rate": [parent_audio.sample_rate, child_audio.sample_rate],
        "audio_channels": [parent_audio.channels, child_audio.channels],
        "native_pcm_finite": true,
        "parent_samples_per_channel": parent_pcm, "child_samples_per_channel": child_pcm,
        "previous_audio_join_range": [previous_audio.start, previous_audio.end],
        "incoming_audio_join_range": [incoming_audio.start, incoming_audio.end],
        "assembled_samples_per_channel": (selected_parent.len() + selected_child.len()) / 2,
        "corrupt_state_rejected": true, "malformed_overlap_rejected": true,
        "incompatible_geometry_rejected": true,
    });
    std::fs::write(
        output.join("continuity_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();

    #[cfg(feature = "model-inference-proof")]
    spec.source_inventory()
        .expect("pinned Q8 proof inputs")
        .verify_unchanged()
        .expect("Q8 fixture must stay unchanged across both renders");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED model::continuity_model_proof::h3_candle_paired_latent_continuity_real");
}
