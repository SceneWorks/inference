use std::io::Cursor;
use std::sync::{Arc, Mutex};

use gen_core::ltx_continuity::{
    audio_boundary, pcm_boundary, LtxCarryCapture, LtxCarryEnd, LtxCarryGeometry, LtxCarryInput,
    LtxCarryMetadata, LtxCarrySampling, LtxCarrySink, LtxCarryStage, LtxCarryStageBuffers,
    LtxCarryState, LtxContinuity, LtxScene, LtxSceneSource,
};
use gen_core::multistream::{PerTokenTimePolicy, StreamGeometry, StreamId};
use gen_core::{AudioTrack, Conditioning, GenerationRequest, Image};
use gen_core_ltx::ltx_continuity::{seal_weights, seal_weights_with_cancel, LtxCarryPlan};
use gen_core_ltx::{LtxModelFamily, LtxRenderPlan, LtxVariant, MemoryBudgetDomainKey};

const GEOMETRY: LtxCarryGeometry = LtxCarryGeometry {
    width: 64,
    height: 64,
    frames: 65,
    fps: 24,
};
const WEIGHTS: [u8; 32] = [1; 32];

fn metadata(start_frame: u64, audio_enabled: bool) -> LtxCarryMetadata {
    LtxCarryMetadata {
        geometry: GEOMETRY,
        weights: WEIGHTS,
        start_frame,
        tail_frames: 25,
        head_frames: Some(25),
        audio_enabled,
        parent: None,
        end_anchor: None,
        scene_source: None,
        sampling: LtxCarrySampling {
            seed: 7,
            stage1_steps: 8,
            stage2_steps: 3,
            invocation: [17; 32],
            scene_strength: 0.0,
            solver: "euler".into(),
            overlap: None,
            end: None,
            scene_anchor_row: None,
            scene_reset: false,
            scene_reference: None,
        },
    }
}

fn stage_buffers(metadata: &LtxCarryMetadata) -> [LtxCarryStageBuffers; 2] {
    let mut value = 0.0;
    metadata
        .value_counts()
        .unwrap()
        .map(|[vt, vh, at, ah, scene]| {
            let mut rows = |n| {
                value += 1.0;
                vec![value; n]
            };
            LtxCarryStageBuffers {
                video_tail: rows(vt),
                video_head: rows(vh),
                audio_tail: rows(at),
                audio_head: rows(ah),
                scene: Arc::new(rows(scene)),
            }
        })
}

fn state(metadata: LtxCarryMetadata) -> LtxCarryState {
    let buffers = stage_buffers(&metadata);
    LtxCarryState::new(metadata, buffers).unwrap()
}

fn linked(parent: LtxCarryState) -> LtxContinuity {
    LtxContinuity {
        input: Some(LtxCarryInput {
            state: parent,
            overlap_frames: 25,
            regenerate_frames: 8,
            audio_hold_frames: 12,
        }),
        ..Default::default()
    }
}

fn request(options: LtxContinuity) -> GenerationRequest {
    let mut request = GenerationRequest {
        prompt: "Keep speaking while walking across the gallery.".into(),
        width: GEOMETRY.width,
        height: GEOMETRY.height,
        frames: Some(GEOMETRY.frames as u32),
        fps: Some(GEOMETRY.fps),
        ..Default::default()
    };
    request.extensions.ltx_mut().continuity = Some(options);
    request
}

fn resolve(request: &GenerationRequest) -> gen_core::Result<LtxCarryPlan> {
    LtxCarryPlan::build(
        request,
        LtxModelFamily::Ltx23,
        LtxVariant::Distilled,
        GEOMETRY,
    )
    .map(|plan| plan.expect("carry plan"))
}

#[test]
fn native_positions_and_independent_holds_use_the_absolute_clock() {
    let parent = state(metadata(0, true));
    let mut options = linked(parent);
    options.scene.strength = 0.25;
    let plan = resolve(&request(options)).unwrap();

    assert_eq!(
        plan.geometry().video_plane_shape(LtxCarryStage::Stage1),
        [128, 1, 1]
    );
    assert_eq!(
        plan.geometry().video_plane_shape(LtxCarryStage::Stage2),
        [128, 2, 2]
    );
    assert_eq!(plan.start_frame(), 40);
    let video = plan.video_hold().unwrap();
    assert_eq!(video.source, 0..3);
    assert_eq!(video.source_clip, 5..8);
    assert_eq!(video.target, 0..3);
    assert_eq!(plan.video_interval_frames(0), [33, 41]);
    assert_eq!(plan.video_interval_frames(1), [41, 49]);
    assert_eq!(plan.video_interval_frames(3), [57, 65]);
    assert_eq!(plan.video_interval_frames(4), [65, 73]);
    assert_eq!(plan.scene_anchor(), Some((4, 0.25)));

    let audio = plan.audio_hold().unwrap();
    assert_eq!(audio.source, 0..12);
    assert_eq!(audio.source_clip, 42..54);
    assert_eq!(audio.target, 0..12);
    assert_eq!(plan.audio_start_latent(), 42);
    assert_eq!(plan.audio_frames(), 67);
    // The rotary grid uses sample coordinates on the generated timeline.
    fn check_rope_interval(actual: [f32; 2], expected: [f32; 2]) {
        assert_eq!(actual, expected);
    }
    check_rope_interval(plan.video_position_seconds(0), [33.0 / 24.0, 41.0 / 24.0]);
    check_rope_interval(plan.audio_position_seconds(0), [1.65, 1.69]);

    let join = plan.join().unwrap();
    assert_eq!((join.video_join_frame, join.audio_join_frame), (57, 52));
    assert_eq!(
        (join.drop_previous_frames, join.drop_incoming_frames),
        (8, 17)
    );
    assert_eq!(join.previous_audio_samples(48_000).unwrap(), 0..104_000);
    assert_eq!(
        join.incoming_audio_samples(48_000).unwrap(),
        24_000..130_000
    );
    assert_eq!(plan.output_audio_samples(48_000).unwrap(), 130_000);
}

#[test]
fn end_relocates_saved_head_to_target_geometry_and_keeps_audio_independent() {
    let parent = state(metadata(0, true));
    let mut options = linked(parent.clone());
    options.end = Some(LtxCarryEnd {
        state: parent,
        frames: 9,
        audio_hold_frames: 5,
    });
    let plan = resolve(&request(options.clone())).unwrap();
    let video = plan.end_video_hold().unwrap();
    assert_eq!(video.source, 0..2);
    assert_eq!(video.target, 7..9);
    let audio = plan.end_audio_hold().unwrap();
    assert_eq!(audio.source, 0..5);
    assert_eq!(audio.target, 58..63);

    options.end.as_mut().unwrap().frames = 49;
    assert!(resolve(&request(options)).is_err());
}

#[test]
fn ties_to_even_and_clip_relative_sample_spans_do_not_accumulate_drift() {
    assert_eq!(audio_boundary(1, 50).unwrap(), 0);
    assert_eq!(audio_boundary(3, 50).unwrap(), 2);
    assert_eq!(pcm_boundary(1, 50, 25).unwrap(), 1);
    let mut planned_pcm = 0;
    let mut start = 0;
    let mut video_rows = 0;
    for _ in 0..37 {
        let options = linked(state(metadata(start, true)));
        let plan = resolve(&request(options)).unwrap();
        let join = plan.join().unwrap();
        let next = join.start_frame + 65;
        let previous = start + 65;
        planned_pcm +=
            pcm_boundary(next, 24, 44_100).unwrap() - pcm_boundary(previous, 24, 44_100).unwrap();
        video_rows += 40;
        start = join.start_frame;
    }
    assert_eq!(
        planned_pcm + pcm_boundary(65, 24, 44_100).unwrap(),
        pcm_boundary(video_rows + 65, 24, 44_100).unwrap()
    );
}

#[test]
fn muted_sources_do_not_claim_audio_holds() {
    let parent = state(metadata(0, false));
    let mut options = linked(parent);
    assert!(resolve(&request(options.clone())).is_err());
    options.input.as_mut().unwrap().audio_hold_frames = 0;
    let mut child = request(options);
    let plan = resolve(&child).unwrap();
    let join = plan.join().unwrap();
    assert_eq!(join.previous_silence_samples(48_000).unwrap(), 80_000);
    assert_eq!(join.previous_audio_samples(48_000).unwrap(), 0..0);
    assert_eq!(join.incoming_audio_samples(48_000).unwrap(), 0..130_000);
    child.video_mode = Some(gen_core::VideoMode::from_name("no_audio"));
    let silent = resolve(&child).unwrap();
    assert!(!silent.audio_enabled());
    assert_eq!(silent.audio_frames(), plan.audio_frames());
    assert_eq!(
        silent
            .join()
            .unwrap()
            .incoming_silence_samples(48_000)
            .unwrap(),
        130_000
    );
}

#[test]
fn persistence_keeps_native_stages_distinct_and_rejects_corruption_and_foreign_magic() {
    let description = metadata(0, true);
    let mut buffers = stage_buffers(&description);
    buffers[0].video_tail[0] = -0.0;
    let original = LtxCarryState::new(description, buffers).unwrap();
    let mut bytes = Vec::new();
    original.write_to(&mut bytes).unwrap();
    let reloaded = LtxCarryState::read_from(Cursor::new(&bytes)).unwrap();
    assert_eq!(reloaded.digest(), original.digest());
    assert_eq!(
        reloaded.video_tail(LtxCarryStage::Stage1)[0].to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(reloaded.video_tail(LtxCarryStage::Stage2)[0], 6.0);
    assert_eq!(reloaded.scene(LtxCarryStage::Stage1)[0], 5.0);
    assert_eq!(reloaded.scene(LtxCarryStage::Stage2)[0], 10.0);
    let mut corrupt = bytes.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 1;
    assert!(LtxCarryState::read_from(Cursor::new(&corrupt)).is_err());
    let mut appended = bytes.clone();
    appended.push(0);
    assert!(LtxCarryState::read_from(Cursor::new(&appended)).is_err());
    assert!(LtxCarryState::read_from(Cursor::new(&bytes[..last])).is_err());
    bytes[..8].copy_from_slice(b"H3CARRY\x02");
    assert!(LtxCarryState::read_from(Cursor::new(&bytes)).is_err());

    let description = metadata(0, true);
    let mut buffers = stage_buffers(&description);
    buffers[1].audio_head[0] = f32::NAN;
    assert!(LtxCarryState::new(description, buffers).is_err());
}

#[test]
fn publication_inherits_scene_independently_or_establishes_a_new_one() {
    let source = state(metadata(0, true));
    let capture_state = Arc::new(Mutex::new(None));
    let captured = Arc::clone(&capture_state);
    let mut options = linked(source.clone());
    options.capture = Some(LtxCarryCapture {
        tail_frames: 25,
        head_frames: Some(25),
        sink: LtxCarrySink::new(move |state| {
            *captured.lock().unwrap() = Some(state);
        }),
    });
    let plan = resolve(&request(options.clone())).unwrap();
    assert_eq!(plan.capture_layout().unwrap().scene_row, None);
    let mut expected = metadata(40, true);
    expected.parent = Some(source.digest());
    let staged = stage_buffers(&expected);
    let publication = plan.prepare_capture(WEIGHTS, 7537, staged).unwrap();
    assert!(capture_state.lock().unwrap().is_none());
    publication.commit();
    let saved = capture_state.lock().unwrap().take().unwrap();
    assert_eq!(saved.metadata().parent, Some(source.digest()));
    assert_eq!(saved.metadata().scene_source, Some(source.digest()));
    assert_eq!(saved.metadata().sampling.seed, 7537);
    assert_eq!(
        saved.metadata().sampling.overlap.unwrap().regenerate_frames,
        8
    );
    assert_eq!(
        saved.metadata().sampling.scene_reference,
        Some(source.digest())
    );
    for stage in LtxCarryStage::ALL {
        assert!(Arc::ptr_eq(
            &source.stage(stage).scene,
            &saved.stage(stage).scene
        ));
    }

    options.scene = LtxScene {
        source: LtxSceneSource::Reset,
        strength: 0.0,
    };
    let resetting = resolve(&request(options)).unwrap();
    assert_eq!(resetting.capture_layout().unwrap().scene_row, Some(3));
    let mut staged = stage_buffers(&expected);
    Arc::make_mut(&mut staged[1].scene).fill(14.0);
    resetting
        .prepare_capture(WEIGHTS, 7538, staged)
        .unwrap()
        .commit();
    let reset = capture_state.lock().unwrap().take().unwrap();
    assert_eq!(reset.metadata().parent, Some(source.digest()));
    assert_eq!(reset.metadata().scene_source, None);
    assert_eq!(reset.scene(LtxCarryStage::Stage2)[0], 14.0);
}

#[test]
fn invalid_model_weight_geometry_sampler_and_conditioning_fail_early() {
    let parent = state(metadata(0, true));
    let mut options = linked(parent.clone());
    options.scene.strength = 0.25;
    let mut child = request(options.clone());
    assert!(LtxCarryPlan::build(
        &child,
        LtxModelFamily::Ltx25,
        LtxVariant::Distilled,
        GEOMETRY
    )
    .is_err());
    assert!(LtxCarryPlan::build(&child, LtxModelFamily::Ltx23, LtxVariant::Dev, GEOMETRY).is_err());
    assert!(resolve(&child).unwrap().verify_weights([0; 32]).is_err());

    options.input.as_mut().unwrap().overlap_frames = 24;
    assert!(resolve(&request(options)).is_err());
    let mut wrong_geometry = metadata(0, true);
    wrong_geometry.geometry.width = 128;
    assert!(resolve(&request(linked(state(wrong_geometry)))).is_err());

    child.conditioning.push(Conditioning::Reference {
        image: Image::default(),
        strength: Some(0.75),
    });
    assert!(resolve(&child).is_err());
    child.conditioning = vec![Conditioning::Keyframe {
        image: Image::default(),
        frame_idx: -1,
        strength: 0.75,
    }];
    assert!(resolve(&child).is_ok());
    child.sampler = Some(gen_core::SolverId::from_name("heun"));
    assert!(resolve(&child).is_err());
}

#[test]
fn carry_admission_prices_state_in_each_domain_and_native_audio_rows() {
    let mut child = request(linked(state(metadata(0, true))));
    let domains = [
        MemoryBudgetDomainKey::DeviceVram,
        MemoryBudgetDomainKey::UnifiedMemory,
    ];
    for domain in domains {
        let render = |request: &GenerationRequest| {
            LtxRenderPlan::from_generation_request(
                LtxModelFamily::Ltx23,
                LtxVariant::Distilled,
                domain,
                request,
                65,
                24.0,
                false,
            )
            .unwrap()
        };
        let with_carry = render(&child);
        let mut normal = child.clone();
        normal.extensions.ltx_mut().continuity = None;
        let baseline = render(&normal);
        let allowance = with_carry.carry_memory.unwrap();
        assert!(allowance.host_bytes > 0 && allowance.device_bytes > 0);
        assert!(
            with_carry.memory.primary_request_peak_bytes
                > baseline.memory.primary_request_peak_bytes
        );
        assert!(with_carry.memory.host_ram_peak_bytes > baseline.memory.host_ram_peak_bytes);
        for stage in &with_carry.stages {
            let audio = stage
                .bundle
                .streams
                .iter()
                .find(|s| s.id == StreamId::Audio)
                .unwrap();
            assert_eq!(audio.token_time_policy, PerTokenTimePolicy::PerTokenMask);
            assert!(matches!(
                audio.geometry,
                StreamGeometry::AudioGrid {
                    audio_frames: 67,
                    ..
                }
            ));
        }
        let deserialized = LtxRenderPlan::from_json(&with_carry.to_json().unwrap()).unwrap();
        assert_eq!(deserialized.carry_memory, Some(allowance));
        assert_eq!(
            deserialized.live_set_plan().unwrap(),
            with_carry.live_set_plan().unwrap()
        );
    }
    child
        .extensions
        .ltx_mut()
        .continuity
        .as_mut()
        .unwrap()
        .input
        .as_mut()
        .unwrap()
        .audio_hold_frames = 0;
    assert!(resolve(&child).unwrap().audio_hold().is_none());
}

#[test]
fn pcm_fit_reconciles_causal_codec_endpoint_and_rejects_larger_errors() {
    let plan = resolve(&request(linked(state(metadata(0, true))))).unwrap();
    let mut track = AudioTrack {
        sample_rate: 48_000,
        channels: 2,
        samples: vec![0.5; 127_200 * 2],
        ..Default::default()
    };
    assert_eq!(plan.fit_output_audio(&mut track).unwrap(), 2800);
    assert_eq!(track.samples.len(), 130_000 * 2);
    assert!(track.samples[..640 * 2].iter().all(|&value| value == 0.0));
    assert_eq!(track.samples[640 * 2], 0.5);
    let decoded_end = 640 + 127_200;
    assert_eq!(track.samples[(decoded_end - 48) * 2], 0.5);
    assert_eq!(track.samples[decoded_end * 2 - 1], 0.0);
    assert!(track.samples[decoded_end * 2..]
        .iter()
        .all(|&value| value == 0.0));
    track.samples.truncate(120_000 * 2);
    assert!(plan.fit_output_audio(&mut track).is_err());
}

// Give each absolute sample and channel a unique value, including the first
// sample, so a misplaced or silent frame cannot match accidentally.
fn indexed_audio(origin: u64, frames: usize, rate: u32) -> AudioTrack {
    AudioTrack {
        sample_rate: rate,
        channels: 2,
        samples: (origin..origin + frames as u64)
            .flat_map(|sample| {
                let marker = (sample + 1) as f32;
                [marker, -marker]
            })
            .collect(),
        ..Default::default()
    }
}

#[test]
fn linked_pcm_aligns_absolute_stereo_samples_at_every_stride_phase_and_join() {
    for (parent_start, frame_origin, latent_origin, cut) in [
        (0, 80_000, 80_640, 104_000),
        (40, 160_000, 159_360, 184_000),
        (80, 240_000, 240_000, 264_000),
    ] {
        let plan = resolve(&request(linked(state(metadata(parent_start, true))))).unwrap();
        let raw_count = plan.audio_frames() * 1920 - 1440;
        let mut track = indexed_audio(latent_origin, raw_count, 48_000);
        assert_eq!(
            plan.fit_output_audio(&mut track).unwrap(),
            130_000 - raw_count as i64
        );
        assert_eq!(track.samples.len(), 130_000 * 2);

        let first = frame_origin.max(latent_origin);
        let fade_start = latent_origin + raw_count as u64 - 48;
        for absolute in frame_origin..fade_start {
            let local = ((absolute - frame_origin) * 2) as usize;
            let marker = if absolute < first {
                0.0
            } else {
                (absolute + 1) as f32
            };
            assert_eq!(track.samples[local..local + 2], [marker, -marker]);
        }
        let joined = plan.join().unwrap().incoming_audio_samples(48_000).unwrap();
        assert_eq!(frame_origin + joined.start, cut);
        assert_eq!(joined.end, 130_000);
        for absolute in [cut - 1, cut, cut + 1] {
            let local = ((absolute - frame_origin) * 2) as usize;
            assert_eq!(
                track.samples[local..local + 2],
                [(absolute + 1) as f32, -((absolute + 1) as f32)]
            );
        }
        let fade = ((fade_start - frame_origin) * 2) as usize;
        assert_eq!(track.samples[fade], (fade_start + 1) as f32);
        let decoded_end = ((latent_origin + raw_count as u64 - frame_origin) * 2) as usize;
        assert!(track.samples[decoded_end - 2..]
            .iter()
            .all(|&value| value == 0.0));
    }
}

#[test]
fn ordinary_and_capture_only_requests_keep_their_zero_origin_behavior() {
    for mut req in [
        request(LtxContinuity::default()),
        GenerationRequest {
            width: GEOMETRY.width,
            height: GEOMETRY.height,
            frames: Some(GEOMETRY.frames as u32),
            fps: Some(GEOMETRY.fps),
            ..Default::default()
        },
    ] {
        assert!(
            LtxCarryPlan::build(&req, LtxModelFamily::Ltx23, LtxVariant::Distilled, GEOMETRY)
                .unwrap()
                .is_none()
        );
        req.extensions.ltx_mut().continuity = Some(LtxContinuity {
            capture: Some(LtxCarryCapture {
                tail_frames: 25,
                head_frames: None,
                sink: LtxCarrySink::new(|_| {}),
            }),
            ..Default::default()
        });
        let plan = resolve(&req).unwrap();
        assert!(plan.join().is_none());
        assert_eq!((plan.start_frame(), plan.audio_start_latent()), (0, 0));
        let mut track = indexed_audio(0, 129_120, 48_000);
        assert_eq!(plan.fit_output_audio(&mut track).unwrap(), 880);
        assert_eq!(track.samples.len(), 130_000 * 2);
        assert_eq!(track.samples[..4], [1.0, -1.0, 2.0, -2.0]);
        assert!(track.samples[(129_120 - 1) * 2..]
            .iter()
            .all(|&value| value == 0.0));
    }
}

#[test]
fn pcm_alignment_uses_rational_sample_boundaries_for_fractional_clocks() {
    let geometry = LtxCarryGeometry {
        fps: 29,
        ..GEOMETRY
    };
    for (parent_start, frame_origin, latent_origin, cut, end) in [
        (0, 60_851, 59_999, 79_106, 159_734),
        (40, 121_702, 121_763, 139_957, 220_585),
    ] {
        let mut parent = metadata(parent_start, true);
        parent.geometry = geometry;
        let mut req = request(linked(state(parent)));
        req.fps = Some(geometry.fps);
        let plan =
            LtxCarryPlan::build(&req, LtxModelFamily::Ltx23, LtxVariant::Distilled, geometry)
                .unwrap()
                .unwrap();
        // Neither 29 video fps nor the 25 Hz latent clock divides this PCM rate.
        let count = (end - latent_origin + 100) as usize;
        let mut track = indexed_audio(latent_origin, count, 44_117);
        let expected = end - frame_origin;
        assert_eq!(
            plan.fit_output_audio(&mut track).unwrap(),
            expected as i64 - count as i64
        );
        assert_eq!(track.samples.len(), expected as usize * 2);
        for absolute in frame_origin..end {
            let local = ((absolute - frame_origin) * 2) as usize;
            let marker = if absolute < latent_origin {
                0.0
            } else {
                (absolute + 1) as f32
            };
            assert_eq!(track.samples[local..local + 2], [marker, -marker]);
        }
        assert_eq!(
            plan.join().unwrap().incoming_audio_samples(44_117).unwrap(),
            cut - frame_origin..expected
        );
    }
}

#[test]
fn pcm_alignment_preserves_codec_tolerance_and_rejects_invalid_tracks() {
    let plan = resolve(&request(linked(state(metadata(0, true))))).unwrap();
    // The tail starts at 80640 and must reach frame 105 at sample 210000.
    let expected = 129_360;
    let allowance = 3361;
    for raw_count in [expected - allowance, expected + allowance] {
        let mut track = indexed_audio(80_640, raw_count, 48_000);
        assert_eq!(
            plan.fit_output_audio(&mut track).unwrap(),
            130_000 - raw_count as i64
        );
    }
    for raw_count in [expected - allowance - 1, expected + allowance + 1] {
        let mut track = indexed_audio(80_640, raw_count, 48_000);
        let original = track.clone();
        assert!(plan.fit_output_audio(&mut track).is_err());
        assert_eq!(track, original);
    }
    let valid = indexed_audio(80_640, expected, 48_000);
    let invalid = [
        AudioTrack {
            channels: 1,
            ..valid.clone()
        },
        AudioTrack {
            channels: 0,
            ..valid.clone()
        },
        AudioTrack {
            sample_rate: 0,
            ..valid.clone()
        },
        AudioTrack {
            samples: vec![],
            ..valid.clone()
        },
        AudioTrack {
            samples: vec![0.0; 3],
            ..valid.clone()
        },
        AudioTrack {
            stems: vec![gen_core::AudioStem::default()],
            ..valid
        },
    ];
    for mut track in invalid {
        let original = track.clone();
        assert!(plan.fit_output_audio(&mut track).is_err());
        assert_eq!(track, original);
    }
}

#[test]
fn weight_seal_includes_resolved_codec_sources() {
    let directory = tempfile::tempdir().unwrap();
    let weights = directory.path().join("transformer.safetensors");
    let codec = directory.path().join("codec.safetensors");
    std::fs::write(&weights, b"transformer bytes").unwrap();
    std::fs::write(&codec, b"codec bytes").unwrap();
    let spec = gen_core::LoadSpec::new(gen_core::WeightsSource::File(weights));
    let base = seal_weights(&spec, &[]).unwrap();
    let cancel = gen_core::CancelFlag::default();
    let seal = seal_weights_with_cancel(&spec, &[("codec", &codec)], &cancel).unwrap();
    assert_ne!(base.digest(), seal.digest());
    seal.verify_unchanged().unwrap();
    std::fs::write(&codec, b"different codec bytes").unwrap();
    assert!(seal.verify_unchanged().is_err());
    cancel.cancel();
    assert!(matches!(
        seal_weights_with_cancel(&spec, &[("codec", &codec)], &cancel),
        Err(gen_core::Error::Canceled)
    ));
}

#[test]
fn selected_scene_checks_weight_identity_separately_from_motion_parent() {
    let parent = state(metadata(0, true));
    let mut reference = metadata(0, true);
    reference.sampling.seed = 42;
    let replacement = state(reference.clone());
    let mut options = linked(parent);
    options.scene = LtxScene {
        source: LtxSceneSource::Replace(replacement.clone()),
        strength: 0.25,
    };
    let plan = resolve(&request(options.clone())).unwrap();
    assert_eq!(plan.scene_state().unwrap().digest(), replacement.digest());
    assert_ne!(
        plan.scene_state().unwrap().digest(),
        plan.input_state().unwrap().digest()
    );
    plan.verify_weights(WEIGHTS).unwrap();

    reference.weights = [19; 32];
    options.scene.source = LtxSceneSource::Replace(state(reference));
    assert!(resolve(&request(options))
        .unwrap()
        .verify_weights(WEIGHTS)
        .is_err());
}

#[test]
fn price_independent_reloads_even_when_they_have_the_same_digest() {
    let parent = state(metadata(0, true));
    let mut bytes = Vec::new();
    parent.write_to(&mut bytes).unwrap();
    let reloaded = LtxCarryState::read_from(Cursor::new(bytes)).unwrap();
    assert_eq!(reloaded.digest(), parent.digest());
    assert!(!reloaded.shares_storage(&parent));
    let mut options = linked(parent.clone());
    options.end = Some(LtxCarryEnd {
        state: parent.clone(),
        frames: 9,
        audio_hold_frames: 0,
    });
    let shared_bytes = resolve(&request(options.clone()))
        .unwrap()
        .memory()
        .unwrap()
        .host_bytes;
    options.end.as_mut().unwrap().state = reloaded;
    let reloaded_bytes = resolve(&request(options))
        .unwrap()
        .memory()
        .unwrap()
        .host_bytes;
    assert_eq!(
        reloaded_bytes - shared_bytes,
        parent.metadata().max_state_bytes().unwrap()
    );
}

#[test]
fn carry_requires_an_explicit_provider_capability() {
    let mut capability = gen_core::Capabilities {
        max_count: 1,
        min_size: 64,
        max_size: 512,
        supported_family_extensions: vec![gen_core::FamilyExtensionKind::Ltx],
        ..Default::default()
    };
    let mut child = request(linked(state(metadata(0, true))));
    assert!(matches!(
        capability.validate_request("another-video-route", &child),
        Err(gen_core::Error::Unsupported(message)) if message.contains("LTX-2.3 video provider")
    ));
    capability
        .supported_family_extensions
        .push(gen_core::FamilyExtensionKind::LtxContinuity);
    capability
        .validate_request("native-video-route", &child)
        .unwrap();

    child
        .extensions
        .ltx_mut()
        .continuity
        .as_mut()
        .unwrap()
        .scene
        .strength = f32::NAN;
    assert!(child.first_nonfinite_float().is_some());
}

#[test]
fn state_constructor_and_reader_reject_off_lattice_start() {
    use sha2::{Digest, Sha256};

    let aligned = metadata(0, false);
    let mut off_lattice = aligned.clone();
    off_lattice.start_frame = 1;
    let is_lattice_error = |error: gen_core::Error| {
        error
            .to_string()
            .contains("carry start must be a multiple of 8 video frames")
    };
    assert!(is_lattice_error(off_lattice.rows().unwrap_err()));
    assert!(is_lattice_error(off_lattice.value_counts().unwrap_err()));
    assert!(is_lattice_error(
        LtxCarryState::new(off_lattice.clone(), stage_buffers(&aligned)).unwrap_err()
    ));

    // Keep payload shape and checksum valid so the read tests the metadata gate.
    let mut encoded = Vec::new();
    state(aligned).write_to(&mut encoded).unwrap();
    let header = serde_json::to_vec(&off_lattice).unwrap();
    let header_len = u32::from_le_bytes(encoded[8..12].try_into().unwrap()) as usize;
    assert_eq!(header.len(), header_len);
    encoded[12..12 + header_len].copy_from_slice(&header);
    let checksum_start = encoded.len() - 32;
    let checksum = Sha256::digest(&encoded[..checksum_start]);
    encoded[checksum_start..].copy_from_slice(&checksum);
    assert!(is_lattice_error(
        LtxCarryState::read_from(Cursor::new(encoded)).unwrap_err()
    ));
}

#[test]
fn captured_invocation_binds_all_typed_step_cache_controls() {
    let base = gen_core::StepCacheConfig::first_block_cache(0.05);
    let digests = [
        None,
        Some(base),
        Some(gen_core::StepCacheConfig {
            strategy: gen_core::StepCacheStrategy::TeaCache,
            ..base
        }),
        Some(gen_core::StepCacheConfig {
            threshold: 0.06,
            ..base
        }),
        Some(gen_core::StepCacheConfig {
            first_steps_to_keep: 2,
            ..base
        }),
        Some(gen_core::StepCacheConfig {
            last_steps_to_keep: 2,
            ..base
        }),
        Some(gen_core::StepCacheConfig {
            max_consecutive_skips: 3,
            ..base
        }),
    ]
    .map(|step_cache| {
        let captured = Arc::new(Mutex::new(None));
        let sink = Arc::clone(&captured);
        let mut request = request(LtxContinuity {
            capture: Some(LtxCarryCapture {
                tail_frames: 25,
                head_frames: Some(25),
                sink: LtxCarrySink::new(move |state| {
                    *sink.lock().unwrap() = Some(state.metadata().sampling.invocation);
                }),
            }),
            ..Default::default()
        });
        request.step_cache = step_cache;
        resolve(&request)
            .unwrap()
            .prepare_capture(WEIGHTS, 7536, stage_buffers(&metadata(0, true)))
            .unwrap()
            .commit();
        let digest = *captured.lock().unwrap();
        digest.expect("capture published its invocation digest")
    });
    assert_eq!(
        digests
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        digests.len()
    );
}
