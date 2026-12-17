//! Real-weight comparison through Candle's normal LTX-2.3 generation entry point.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::gen_core::{
    self, AudioTrack, Conditioning, GenerationOutput, GenerationRequest, Generator, Image,
    LoadSpec, OffloadPolicy, Progress, Quant, WeightsSource,
};
use gen_core::ltx_continuity::{
    pcm_boundary, LtxCarryCapture, LtxCarryGeometry, LtxCarryInput, LtxCarrySink, LtxCarryStage,
    LtxCarryState, LtxContinuity, LtxScene, LtxSceneSource,
};
use gen_core_ltx::ltx_continuity::{LtxCarryJoin, LtxCarryPlan};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const WIDTH: u32 = 384;
const HEIGHT: u32 = 256;
const FRAMES: usize = 65;
const FPS: u32 = 24;
const RATE: u32 = 48_000;
const OVERLAP: usize = 25;
const REDRAW: usize = 8;
const AUDIO_HOLD: usize = 12;

const PARENT: &str = "A yellow toy robot with a blue visor walks left to right across a red workbench. Its metal footsteps make a clear rhythmic clank.";
const FIRST: &str = "The same yellow toy robot with a blue visor keeps walking to the right across the red workbench, its metal feet clanking rhythmically.";
const SECOND: &str = "The yellow robot with the blue visor turns toward the camera and climbs onto a raised wooden block. The camera moves down for a low angle. Its metal feet clank rhythmically.";
const RESET: &str = SECOND;

const GEOMETRY: LtxCarryGeometry = LtxCarryGeometry {
    width: WIDTH,
    height: HEIGHT,
    frames: FRAMES,
    fps: FPS,
};

fn fixture_path(key: &str) -> PathBuf {
    std::env::var_os(key)
        .unwrap_or_else(|| panic!("missing proof asset {key}"))
        .into()
}

fn request(seed: u64, prompt: &str) -> GenerationRequest {
    GenerationRequest {
        width: WIDTH,
        height: HEIGHT,
        frames: Some(FRAMES as u32),
        fps: Some(FPS),
        steps: Some(candle_gen_ltx::config::NATIVE_STEPS),
        seed: Some(seed),
        prompt: prompt.into(),
        ..Default::default()
    }
}

fn plan(request: &GenerationRequest) -> LtxCarryPlan {
    LtxCarryPlan::build(
        request,
        gen_core_ltx::LtxModelFamily::Ltx23,
        gen_core_ltx::LtxVariant::Distilled,
        GEOMETRY,
    )
    .expect("valid native request")
    .expect("continuity enabled")
}

fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn assert_bits_equal(left: &[f32], right: &[f32]) {
    assert!(!left.is_empty());
    assert_eq!(left.len(), right.len());
    assert!(left
        .iter()
        .zip(right)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

fn luma_histogram(frames: &[Image]) -> [f64; 32] {
    let mut hist = [0.0; 32];
    for frame in frames {
        for px in frame.pixels.chunks_exact(3) {
            let y =
                (54 * usize::from(px[0]) + 183 * usize::from(px[1]) + 19 * usize::from(px[2])) >> 8;
            hist[y / 8] += 1.0;
        }
    }
    let samples = (frames.len() as u64 * u64::from(WIDTH) * u64::from(HEIGHT)) as f64;
    hist.map(|count| count / samples)
}

fn luma_motion(frames: &[Image]) -> f64 {
    fn luma(px: &[u8]) -> i32 {
        54 * i32::from(px[0]) + 183 * i32::from(px[1]) + 19 * i32::from(px[2])
    }
    let motion: u64 = frames
        .windows(2)
        .flat_map(|pair| {
            pair[0]
                .pixels
                .chunks_exact(3)
                .zip(pair[1].pixels.chunks_exact(3))
                .map(|(a, b)| u64::from(luma(a).abs_diff(luma(b))))
        })
        .sum();
    motion as f64
        / ((frames.len() - 1) as f64 * f64::from(WIDTH) * f64::from(HEIGHT) * 256.0 * 255.0)
}

struct Take {
    id: &'static str,
    parent_id: Option<&'static str>,
    path: PathBuf,
    state: LtxCarryState,
    frames: Vec<Image>,
    audio: AudioTrack,
    join: Option<LtxCarryJoin>,
    receipt: Value,
}

#[allow(clippy::too_many_arguments)]
fn render(
    generator: &dyn Generator,
    out: &Path,
    id: &'static str,
    parent: Option<&Take>,
    seed: u64,
    prompt: &str,
    strength: f32,
    reset: bool,
    origin: Option<[f64; 32]>,
) -> Take {
    let loaded = parent.map(|parent| {
        let state = LtxCarryState::read_from(std::io::BufReader::new(
            std::fs::File::open(&parent.path).unwrap(),
        ))
        .expect("reload persisted parent");
        assert_eq!(state.digest(), parent.state.digest());
        state
    });
    let captured = Arc::new(Mutex::new(None));
    let sink = Arc::clone(&captured);
    let mut req = request(seed, prompt);
    req.extensions.ltx_mut().continuity = Some(LtxContinuity {
        input: loaded.clone().map(|state| LtxCarryInput {
            state,
            overlap_frames: OVERLAP,
            regenerate_frames: REDRAW,
            audio_hold_frames: AUDIO_HOLD,
        }),
        capture: Some(LtxCarryCapture {
            tail_frames: OVERLAP,
            head_frames: Some(OVERLAP),
            sink: LtxCarrySink::new(move |state| {
                assert!(sink.lock().unwrap().replace(state).is_none())
            }),
        }),
        scene: LtxScene {
            source: if reset {
                LtxSceneSource::Reset
            } else {
                LtxSceneSource::Inherit
            },
            strength,
        },
        ..Default::default()
    });
    let plan = plan(&req);
    let mut steps = 0;
    let attempt = candle_gen::execution::Attempt::begin();
    let output = generator
        .generate(&req, &mut |progress| {
            if let Progress::Step { current, total } = progress {
                steps += 1;
                assert_eq!(current, steps);
                assert_eq!(total, 11);
            }
        })
        .expect("native Candle LTX-2.3 render");
    let policies = attempt.finish_probe_policies();
    assert_eq!(steps, 11);
    let GenerationOutput::Video {
        frames,
        fps,
        audio: Some(audio),
    } = output
    else {
        panic!("native continuity must decode video and the synchronized soundtrack");
    };
    assert_eq!(fps, FPS);
    assert_eq!(frames.len(), FRAMES);
    assert!(frames.iter().all(|f| (f.width, f.height) == (WIDTH, HEIGHT)
        && f.pixels.len() == (WIDTH * HEIGHT * 3) as usize));
    assert_eq!((audio.sample_rate, audio.channels), (RATE, 2));
    assert_eq!(
        audio.samples.len() as u64,
        2 * plan.output_audio_samples(RATE).unwrap()
    );
    assert!(audio.samples.iter().all(|sample| sample.is_finite()));
    assert!(audio.samples.iter().any(|sample| sample.abs() > 0.001));
    let state = captured
        .lock()
        .unwrap()
        .take()
        .expect("successful two-stage capture");
    let path = out.join(format!("{id}.ltx-carry"));
    state
        .write_to(std::io::BufWriter::new(
            std::fs::File::create(&path).unwrap(),
        ))
        .unwrap();
    let mut stages = policies["ltx_carry_native_stage"]
        .as_array()
        .expect("both native stage observations")
        .iter()
        .map(|row| row["value"].clone())
        .collect::<Vec<_>>();
    assert_eq!(stages.len(), 2);
    let mut scene_hasher = Sha256::new();
    for (row, stage) in stages.iter_mut().zip(LtxCarryStage::ALL) {
        assert_eq!(row["stage"], json!((stage as usize) + 1));
        assert_eq!(
            row["steps"],
            json!(if stage == LtxCarryStage::Stage1 { 8 } else { 3 })
        );
        assert_eq!(
            row["video_first_interval_frames"],
            json!(plan.video_interval_frames(0))
        );
        assert_eq!(row["audio_start_latent"], json!(plan.audio_start_latent()));
        assert_eq!(
            row["scene_anchor_row"],
            json!(plan.scene_anchor().map(|(row, _)| row))
        );
        if let Some(source) = loaded.as_ref() {
            let v = plan.video_hold().expect("video overlap");
            let a = plan.audio_hold().expect("audio overlap");
            let plane = GEOMETRY.video_plane_values(stage).unwrap();
            let range = |rows: &std::ops::Range<usize>, size| rows.start * size..rows.end * size;
            assert_bits_equal(
                &state.video_head(stage)[range(&v.target, plane)],
                &source.video_tail(stage)[range(&v.source, plane)],
            );
            assert_bits_equal(
                &state.audio_head(stage)[range(&a.target, 8 * 16)],
                &source.audio_tail(stage)[range(&a.source, 8 * 16)],
            );
            row["video_hold_exact"] = json!(true);
            row["audio_hold_exact"] = json!(true);
        } else {
            row["video_hold_exact"] = Value::Null;
            row["audio_hold_exact"] = Value::Null;
        }
        for value in state.scene(stage) {
            scene_hasher.update(value.to_le_bytes());
        }
    }
    let origin = origin.unwrap_or_else(|| luma_histogram(&frames));
    let net_new = &frames[if parent.is_some() { OVERLAP } else { 0 }..];
    let mean_origin_distance: f64 = luma_histogram(net_new)
        .iter()
        .zip(origin)
        .map(|(value, origin)| (value - origin).abs())
        .sum::<f64>()
        * 0.5;
    let mean_luma_motion = luma_motion(net_new);
    assert!(mean_luma_motion > 0.0);
    let metadata = state.metadata();
    let receipt = json!({
        "id": id, "parent_id": parent.map(|parent| parent.id),
        "seed": metadata.sampling.seed, "prompt": req.prompt, "start_frame": metadata.start_frame,
        "state_sha256": hex(state.digest()),
        "reloaded_parent_sha256": loaded.as_ref().map(|source| hex(source.digest())),
        "scene_sha256": format!("{:x}", scene_hasher.finalize()),
        "scene_strength": metadata.sampling.scene_strength,
        "decoded_video_frames": frames.len(), "audio_sample_rate": audio.sample_rate,
        "audio_channels": audio.channels, "audio_sample_frames": audio.samples.len() / 2,
        "pcm_adjustment_samples": policies["ltx_carry_pcm_adjustment"][0]["value"].as_i64().expect("observed PCM adjustment"),
        "mean_origin_histogram_distance": mean_origin_distance,
        "mean_adjacent_luma_delta": mean_luma_motion,
        "stages": stages,
    });
    Take {
        id,
        parent_id: parent.map(|parent| parent.id),
        path,
        state,
        frames,
        audio,
        join: plan.join(),
        receipt,
    }
}

fn write_wav(path: &Path, takes: [&Take; 3]) {
    use std::io::Write;
    let mut pcm = takes[0].audio.samples.clone();
    let mut cuts = vec![0];
    for pair in takes.windows(2) {
        let join = pair[1].join.expect("the child has a join");
        let previous_audio = join.previous_audio_samples(RATE).unwrap();
        let previous_start = pcm_boundary(pair[0].state.metadata().start_frame, FPS, RATE).unwrap();
        let cut = 2 * (previous_start + previous_audio.end) as usize;
        pcm.truncate(cut);
        cuts.push(cut);
        let incoming = join.incoming_audio_samples(RATE).unwrap();
        pcm.extend_from_slice(
            &pair[1].audio.samples[2 * incoming.start as usize..2 * incoming.end as usize],
        );
    }
    assert_eq!(pcm.len(), 2 * 290_000);
    cuts.push(pcm.len());
    for boundaries in cuts.windows(2) {
        let segment = &pcm[boundaries[0]..boundaries[1]];
        let rms = (segment
            .iter()
            .map(|sample| f64::from(*sample).powi(2))
            .sum::<f64>()
            / segment.len() as f64)
            .sqrt();
        assert!(rms >= 0.0001, "each retained take contributes audible PCM");
    }
    let data = (pcm.len() * 4) as u32;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(data + 36).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&16u32.to_le_bytes()).unwrap();
    file.write_all(&3u16.to_le_bytes()).unwrap(); // IEEE float32
    file.write_all(&2u16.to_le_bytes()).unwrap();
    file.write_all(&RATE.to_le_bytes()).unwrap();
    file.write_all(&(8 * RATE).to_le_bytes()).unwrap();
    file.write_all(&8u16.to_le_bytes()).unwrap();
    file.write_all(&32u16.to_le_bytes()).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&data.to_le_bytes()).unwrap();
    for sample in pcm {
        file.write_all(&sample.to_le_bytes()).unwrap();
    }
    file.flush().unwrap();
}

fn paint_preview(sheet: &mut image::RgbImage, row: usize, col: usize, frame: &Image) {
    let image = image::RgbImage::from_raw(WIDTH, HEIGHT, frame.pixels.clone()).unwrap();
    let resized = image::imageops::resize(&image, 192, 112, image::imageops::FilterType::Triangle);
    image::imageops::replace(sheet, &resized, (192 * col) as i64, (112 * row) as i64);
}

fn contact_sheet(path: &Path, takes: [&Take; 6]) {
    let mut sheet = image::RgbImage::new(768, 672);
    for (row, take) in takes.iter().enumerate() {
        let previews = if let Some(parent_id) = take.parent_id {
            let parent = takes.iter().find(|parent| parent.id == parent_id).unwrap();
            let join = take.join.expect("a linked take has a visual cut");
            [
                &parent.frames[FRAMES - join.drop_previous_frames - 1],
                &take.frames[join.drop_incoming_frames],
                &take.frames[32],
                &take.frames[57],
            ]
        } else {
            [0, 16, 32, 57].map(|frame| &take.frames[frame])
        };
        for (col, frame) in previews.into_iter().enumerate() {
            paint_preview(&mut sheet, row, col, frame);
        }
        // Names are burned into the first cell of each row.
        let y = row as u32 * 112;
        for py in y..y + 13 {
            for x in 0..(8 * take.id.len() as u32 + 8) {
                sheet.put_pixel(x, py, image::Rgb([24, 24, 24]));
            }
        }
        for (col, letter) in take.id.bytes().enumerate() {
            let glyph: u16 = match letter {
                b'a' => 0o25755,
                b'c' => 0o74447,
                b'd' => 0o65556,
                b'e' => 0o74647,
                b'l' => 0o44447,
                b'n' => 0o75555,
                b'o' => 0o75557,
                b'p' => 0o75644,
                b'r' => 0o65655,
                b's' => 0o74617,
                b't' => 0o72222,
                b'_' => 0o00007,
                _ => unreachable!("contact sheet label {letter}"),
            };
            for yy in 0..5 {
                for xx in 0..3 {
                    if glyph & (1 << (14 - (yy * 3 + xx))) != 0 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                sheet.put_pixel(
                                    4 + 8 * col as u32 + 2 * xx + dx,
                                    y + 2 + 2 * yy + dy,
                                    image::Rgb([255; 3]),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    sheet.save(path).unwrap();
}

fn expect_admission_refusal(
    req: &GenerationRequest,
    id: &str,
    capabilities: &gen_core::Capabilities,
) {
    let error = capabilities
        .validate_request(id, req)
        .expect_err("other families must refuse continuity");
    assert!(
        matches!(error, gen_core::Error::Unsupported(ref message)
        if message.contains("native LTX continuity requires an LTX-2.3 video provider")),
        "{error:?}"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn ltx23_native_carry_real() {
    let scope = std::env::var("MODEL_INFERENCE_CASE_FQN").ok();
    assert_eq!(
        scope
            .as_deref()
            .filter(|_| cfg!(all(feature = "cuda", feature = "model-inference-proof"))),
        Some("ltx23_carry_real::ltx23_native_carry_real"),
        "requires the registered CUDA model proof"
    );
    let out = fixture_path("MODEL_PROOF_OUTPUT_DIR");
    std::fs::create_dir_all(&out).unwrap();

    let mut probe = request(7536, PARENT);
    probe.extensions.ltx_mut().continuity = Some(LtxContinuity {
        capture: Some(LtxCarryCapture {
            tail_frames: OVERLAP,
            head_frames: None,
            sink: LtxCarrySink::new(|_| panic!("refusal cannot emit")),
        }),
        ..Default::default()
    });
    let ltx25 = candle_gen_ltx::descriptor_25();
    expect_admission_refusal(&probe, ltx25.id, &ltx25.capabilities);

    let mut spec = LoadSpec::new(WeightsSource::Dir(fixture_path("LTX_CARRY_MODEL_DIR")))
        .with_text_encoder(WeightsSource::Dir(fixture_path("LTX_CARRY_GEMMA_DIR")))
        .with_quant(Quant::Q4)
        .with_offload_policy(OffloadPolicy::Sequential);
    spec.precision = gen_core::Precision::Bf16;
    let generator = candle_gen_ltx::load(&spec).expect("pinned Candle Q4 and dense Gemma");
    let parent = render(
        generator.as_ref(),
        &out,
        "parent",
        None,
        7536,
        PARENT,
        0.0,
        false,
        None,
    );
    let origin = Some(luma_histogram(&parent.frames));
    let control = render(
        generator.as_ref(),
        &out,
        "control",
        Some(&parent),
        7537,
        FIRST,
        0.0,
        false,
        origin,
    );
    let protected = render(
        generator.as_ref(),
        &out,
        "protected",
        Some(&parent),
        7537,
        FIRST,
        0.25,
        false,
        origin,
    );
    let control_repeat = render(
        generator.as_ref(),
        &out,
        "control_repeat",
        Some(&control),
        7538,
        SECOND,
        0.0,
        false,
        origin,
    );
    let protected_repeat = render(
        generator.as_ref(),
        &out,
        "protected_repeat",
        Some(&protected),
        7538,
        SECOND,
        0.25,
        false,
        origin,
    );
    let reset = render(
        generator.as_ref(),
        &out,
        "reset",
        Some(&protected),
        7539,
        RESET,
        0.0,
        true,
        origin,
    );
    for take in [&control, &protected, &control_repeat, &protected_repeat] {
        assert_eq!(take.receipt["scene_sha256"], parent.receipt["scene_sha256"]);
    }
    assert_ne!(
        reset.receipt["scene_sha256"],
        parent.receipt["scene_sha256"]
    );
    for (control, protected) in [(&control, &protected), (&control_repeat, &protected_repeat)] {
        for stage in 0..2 {
            assert_ne!(
                control.receipt["stages"][stage]["unheld_video_sha256"],
                protected.receipt["stages"][stage]["unheld_video_sha256"]
            );
        }
    }

    let mut guide = request(7540, FIRST);
    guide.conditioning.push(Conditioning::VideoClip {
        frames: parent.frames[..9].to_vec(),
        frame_idx: 0,
        strength: 1.0,
    });
    let error = generator
        .generate(&guide, &mut |_| {})
        .expect_err("decoded source clip without its IC-LoRA");
    assert!(
        matches!(error, gen_core::Error::Unsupported(ref message) if message.contains("requires a compatible IC-LoRA")),
        "{error:?}"
    );
    drop(generator);
    let guide_spec = spec.with_adapters(vec![gen_core::AdapterSpec::new(
        fixture_path("LTX_CARRY_IC_LORA"),
        0.8,
        gen_core::AdapterKind::Lora,
    )]);
    let attempt = candle_gen::execution::Attempt::begin();
    let output = candle_gen_ltx::load(&guide_spec)
        .expect("configured IC-LoRA generator")
        .generate(&guide, &mut |_| {})
        .expect("decoded guide with compatible IC-LoRA");
    let policies = attempt.finish_probe_policies();
    let applied = &policies["ltx_decoded_guide"][0]["value"];
    assert_eq!(applied["appended_video_tokens"], json!(48));
    assert!(applied["ic_lora_applied_projections"].as_u64().unwrap() > 0);
    let strength = applied["ic_lora_applied_strength"].as_f64().unwrap();
    assert!(strength.is_finite() && strength > 0.0);
    let GenerationOutput::Video {
        frames: guide_video,
        fps,
        ..
    } = output
    else {
        panic!("guide produced no video")
    };
    assert_eq!((guide_video.len(), fps), (FRAMES, FPS));
    assert!(luma_motion(&guide_video) > 0.0);
    let mut guide_preview = image::RgbImage::new(768, 112);
    for (col, frame) in [0, 16, 32, 57].into_iter().enumerate() {
        paint_preview(&mut guide_preview, 0, col, &guide_video[frame]);
    }
    guide_preview
        .save(out.join("ltx23_decoded_guide.png"))
        .unwrap();
    let takes = [
        &parent,
        &control,
        &protected,
        &control_repeat,
        &protected_repeat,
        &reset,
    ];
    contact_sheet(&out.join("ltx23_carry_contact_sheet.png"), takes);
    write_wav(
        &out.join("control.wav"),
        [&parent, &control, &control_repeat],
    );
    write_wav(
        &out.join("protected.wav"),
        [&parent, &protected, &protected_repeat],
    );
    let receipt = json!({
        "schema_version": 1, "family": "ltx_2_3", "backend": "candle-cuda",
        "width": WIDTH, "height": HEIGHT, "frames": FRAMES, "fps": FPS,
        "overlap_frames": OVERLAP, "regenerate_frames": REDRAW, "audio_hold_frames": AUDIO_HOLD,
        "takes": takes.map(|take| &take.receipt),
        "clip_conditioning": {
            "without_adapter_rejected": true, "with_adapter_rendered": true,
            "decoded_video_frames": guide_video.len(), "ltx25_rejected": true,
            "appended_video_tokens": applied["appended_video_tokens"],
            "ic_lora_applied_projections": applied["ic_lora_applied_projections"],
            "ic_lora_applied_strength": applied["ic_lora_applied_strength"],
        },
    });
    std::fs::write(
        out.join("ltx23_carry_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ltx23_carry_real::ltx23_native_carry_real");
}
