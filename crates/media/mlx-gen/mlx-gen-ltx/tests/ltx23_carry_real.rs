//! Dedicated MLX real-weight proof for two-stage LTX-2.3 latent carry.

use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use gen_core_ltx::{
    ltx_continuity::{LtxCarryJoin, LtxCarryPlan},
    LtxModelFamily, LtxVariant,
};
use image::{Rgb, RgbImage};
use mlx_gen::gen_core::{
    generator::{ExecutionFact, ExecutionIdentity},
    ltx_continuity::{
        audio_boundary, LtxCarryCapture, LtxCarryGeometry, LtxCarryInput, LtxCarrySink,
        LtxCarryStage, LtxCarryState, LtxContinuity, LtxScene, LtxSceneSource,
    },
    AdapterKind, AdapterSpec, AudioTrack, Error, SourceInventory,
};
use mlx_gen::{
    Conditioning, GenerationOutput, GenerationRequest, Generator, Image, LoadSpec, Quant,
    WeightsSource,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const GEOMETRY: LtxCarryGeometry = LtxCarryGeometry {
    width: 384,
    height: 256,
    frames: 65,
    fps: 24,
};
const OVERLAP: usize = 25;
const REDRAW: usize = 8;
const AUDIO_HOLD: usize = 12;
const RATE: u32 = 48_000;
const GUIDE_TOKENS: usize = 48;

const PARENT_PROMPT: &str = "A yellow toy robot with a blue visor walks left to right across a red workbench. Its metal footsteps make a clear rhythmic clank.";
const WALK_PROMPT: &str = "The same yellow toy robot with a blue visor keeps walking to the right across the red workbench, its metal feet clanking rhythmically.";
const TURN_PROMPT: &str = "The yellow robot with the blue visor turns toward the camera and climbs onto a raised wooden block. The camera moves down for a low angle. Its metal feet clank rhythmically.";

struct Take {
    id: String,
    state_path: PathBuf,
    audio: AudioTrack,
    preview: [Image; 4],
    retained_tail: Image,
    guide: Option<Vec<Image>>,
    overlap_guide: Option<Vec<Image>>,
    join: Option<LtxCarryJoin>,
    receipt: Value,
    #[cfg(feature = "model-inference-proof")]
    elapsed: f64,
    #[cfg(feature = "model-inference-proof")]
    long_metrics: Value,
    #[cfg(feature = "model-inference-proof")]
    metric_origin_digest: String,
}

fn env_path(name: &str) -> PathBuf {
    std::env::var_os(name)
        .unwrap_or_else(|| panic!("set {name}"))
        .into()
}

fn assert_metal() {
    assert!(
        matches!(
            mlx_rs::Stream::task_local_or_default()
                .get_device()
                .unwrap()
                .get_type()
                .unwrap(),
            mlx_rs::DeviceType::Gpu,
        ),
        "the real-weight MLX proof requires Metal"
    );
}

fn request(prompt: &str, seed: u64) -> GenerationRequest {
    GenerationRequest {
        prompt: prompt.into(),
        seed: Some(seed),
        width: GEOMETRY.width,
        height: GEOMETRY.height,
        frames: Some(GEOMETRY.frames as u32),
        fps: Some(GEOMETRY.fps),
        steps: Some(8),
        ..Default::default()
    }
}

fn digest(digest: [u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn hash_f32(values: impl IntoIterator<Item = f32>) -> String {
    let mut hash = Sha256::new();
    for value in values {
        hash.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.iter()
        .map(|x| x.to_bits())
        .eq(b.iter().map(|x| x.to_bits()))
}

fn reload(path: &Path) -> LtxCarryState {
    LtxCarryState::read_from(BufReader::new(File::open(path).unwrap())).unwrap()
}

fn fact_value(fact: &ExecutionFact) -> &Value {
    match fact {
        ExecutionFact::Resolved { value } => value,
        other => panic!("expected resolved execution fact, got {other:?}"),
    }
}

fn policies<'a>(events: &'a Value, name: &str) -> Vec<&'a Value> {
    events
        .as_array()
        .expect("provider policy events")
        .iter()
        .filter(|entry| entry["stage"] == name)
        .map(|entry| &entry["value"])
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn take(
    model: &dyn Generator,
    out: &Path,
    id: &str,
    prompt: &str,
    seed: u64,
    parent: Option<&Take>,
    scene: LtxScene,
    origin: Option<&Image>,
) -> Take {
    take_with_metric_origin(
        model,
        out,
        id,
        prompt,
        seed,
        parent,
        scene,
        origin.into(),
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn take_with_metric_origin(
    model: &dyn Generator,
    out: &Path,
    id: &str,
    prompt: &str,
    seed: u64,
    parent: Option<&Take>,
    scene: LtxScene,
    origin: gen_core_testkit::long_chain::MetricOrigin<'_>,
    stage1_only_scene: bool,
) -> Take {
    let saved = parent.map(|parent| reload(&parent.state_path));
    let publication = Arc::new(Mutex::new(None));
    let capture = Arc::clone(&publication);
    let mut req = request(prompt, seed);
    req.extensions.ltx_mut().continuity = Some(LtxContinuity {
        input: saved.clone().map(|state| LtxCarryInput {
            state,
            overlap_frames: OVERLAP,
            regenerate_frames: REDRAW,
            audio_hold_frames: AUDIO_HOLD,
        }),
        capture: Some(LtxCarryCapture {
            tail_frames: OVERLAP,
            head_frames: Some(GEOMETRY.frames),
            sink: LtxCarrySink::new(move |state| {
                assert!(
                    capture.lock().unwrap().replace(state).is_none(),
                    "duplicate native capture"
                );
            }),
        }),
        scene,
        ..Default::default()
    });
    let plan = LtxCarryPlan::build(&req, LtxModelFamily::Ltx23, LtxVariant::Distilled, GEOMETRY)
        .unwrap()
        .expect("carry admitted");
    assert_metal();
    #[cfg(feature = "model-inference-proof")]
    let started = std::time::Instant::now();
    let render = || model.generate_with_execution_report(&req, &mut |_| {});
    #[cfg(feature = "model-inference-proof")]
    let completed = if stage1_only_scene {
        mlx_gen_ltx::carry_proof::with_stage1_only_scene(render)
    } else {
        render()
    };
    #[cfg(not(feature = "model-inference-proof"))]
    let completed = {
        assert!(!stage1_only_scene);
        render()
    };
    let completed = completed.unwrap();
    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    let elapsed = started.elapsed().as_secs_f64();
    let ExecutionIdentity::Resolved { identity } = completed.execution else {
        panic!("native carry execution report unavailable");
    };
    let policy = fact_value(&identity.quality_policy);
    let schedules = fact_value(&identity.schedule).as_array().unwrap();
    let shapes = policies(policy, "ltx_carry_stage");
    let video_pos = policies(policy, "ltx_carry_video_positions");
    let audio_pos = policies(policy, "ltx_carry_audio_positions");
    let scene_anchor = policies(policy, "ltx_carry_scene_anchor");
    assert_eq!(
        (
            shapes.len(),
            schedules.len(),
            video_pos.len(),
            audio_pos.len()
        ),
        (2, 2, 2, 1)
    );
    assert_eq!(
        scene_anchor.len(),
        usize::from(plan.scene_anchor().is_some()) * if stage1_only_scene { 1 } else { 2 }
    );
    for observed in &scene_anchor {
        assert_eq!(observed["strength"], json!(plan.scene_anchor().unwrap().1));
    }
    let adjustment = policies(policy, "ltx_carry_pcm")[0]["adjustment_samples"]
        .as_i64()
        .unwrap();
    let GenerationOutput::Video {
        frames,
        fps,
        audio: Some(audio),
    } = completed.generation.output.unwrap()
    else {
        panic!("expected untrimmed video and stereo sound");
    };
    assert_eq!(
        (frames.len(), fps, audio.sample_rate, audio.channels),
        (GEOMETRY.frames, GEOMETRY.fps, RATE, 2)
    );
    assert_eq!(
        audio.samples.len() as u64,
        plan.output_audio_samples(RATE).unwrap() * 2
    );
    assert!(audio.samples.iter().all(|sample| sample.is_finite()));

    let state = publication
        .lock()
        .unwrap()
        .take()
        .expect("native capture delivered");
    let metadata = state.metadata();
    assert_eq!(metadata.geometry, GEOMETRY);
    assert_eq!(metadata.sampling.seed, seed);
    assert_eq!(metadata.start_frame, plan.start_frame());
    assert_eq!(metadata.parent, saved.as_ref().map(LtxCarryState::digest));
    assert_eq!(
        metadata.sampling.scene_strength,
        req.extensions
            .ltx
            .as_ref()
            .unwrap()
            .continuity
            .as_ref()
            .unwrap()
            .scene
            .strength
    );
    let state_path = out.join(format!("{id}.ltx-carry"));
    let mut state_file = BufWriter::new(File::create(&state_path).unwrap());
    state.write_to(&mut state_file).unwrap();
    state_file.flush().unwrap();

    // These are positions passed to audio RoPE, derived from the model's causal mel lattice.
    let observed = std::array::from_fn::<_, 2, _>(|i| {
        audio_pos[0]["first_rope_interval"][i].as_f64().unwrap()
    });
    let audio_start_latent = (((observed[1] * 100.0 + 3.0) / 4.0).round() as u64)
        .checked_sub(1)
        .expect("audio RoPE interval ends at a positive latent index");
    let expected_start = audio_boundary(metadata.start_frame, GEOMETRY.fps).unwrap();
    assert_eq!(audio_start_latent, expected_start);
    let expected = [expected_start, expected_start + 1]
        .map(|latent| (latent * 4).saturating_sub(3) as f64 / 100.0);
    for (actual, want) in observed.into_iter().zip(expected) {
        assert!((actual - want).abs() < 1e-6, "unexpected audio RoPE bound");
    }
    let stages: Vec<_> = LtxCarryStage::ALL.into_iter().enumerate().map(|(i, stage)| {
        let video_plane = GEOMETRY.video_plane_values(stage).unwrap();
        let audio_plane = LtxCarryGeometry::AUDIO_ROW_VALUES;
        let video = state.video_head(stage);
        let audio_latent = state.audio_head(stage);
        assert_eq!(video.len(), shapes[i]["video_shape"][0].as_u64().unwrap() as usize * video_plane);
        assert_eq!(audio_latent.len(), shapes[i]["audio_shape"][0].as_u64().unwrap() as usize * audio_plane);
        let video_held = plan.video_hold().map_or(0, |hold| hold.target.len());
        let audio_held = plan.audio_hold().map_or(0, |hold| hold.target.len());
        let video_exact = saved.as_ref().map(|parent| {
            let source = &plan.video_hold().unwrap().source;
            bits_equal(&parent.video_tail(stage)[source.start * video_plane..source.end * video_plane],
                &video[..video_held * video_plane])
        });
        let audio_exact = saved.as_ref().map(|parent| {
            let source = &plan.audio_hold().unwrap().source;
            bits_equal(&parent.audio_tail(stage)[source.start * audio_plane..source.end * audio_plane],
                &audio_latent[..audio_held * audio_plane])
        });
        assert!(video_exact.unwrap_or(true) && audio_exact.unwrap_or(true), "native hold changed at {id} stage {stage:?}");
        let first_interval = std::array::from_fn::<_, 2, _>(|end| {
            (video_pos[i]["first_seconds"][end].as_f64().unwrap() * f64::from(fps)).round() as u64
        });
        assert_eq!(first_interval, plan.video_interval_frames(0));
        let steps = schedules[i]["digest"]["count"].as_u64().unwrap() - 1;
        assert_eq!(steps, [8, 3][i]);
        #[cfg(feature = "model-inference-proof")]
        let anchor_event = scene_anchor.iter().copied().find(|event| event["stage"] == json!(i + 1));
        #[cfg(not(feature = "model-inference-proof"))]
        let anchor_event = scene_anchor.get(i).copied();
        let expected_anchor = plan.scene_anchor().filter(|_| !stage1_only_scene || i == 0);
        let observed_anchor = anchor_event.and_then(|event| event["row"].as_u64());
        assert_eq!(observed_anchor, expected_anchor.map(|(row, _)| row as u64));
        assert_eq!(anchor_event.is_some(), expected_anchor.is_some());
        json!({
            "stage": i + 1, "steps": steps, "video_shape": shapes[i]["video_shape"], "audio_shape": shapes[i]["audio_shape"],
            "video_held_rows":video_held, "audio_held_rows":audio_held, "video_hold_exact":video_exact, "audio_hold_exact":audio_exact,
            "video_first_interval_frames":first_interval, "audio_start_latent":audio_start_latent, "scene_anchor_row":observed_anchor,
            "scene_anchor_strength":anchor_event.map(|event| &event["strength"]),
            "unheld_video_sha256": hash_f32(video[video_held * video_plane..].iter().copied()),
            "unheld_audio_sha256": hash_f32(audio_latent[audio_held * audio_plane..].iter().copied()),
        })
    }).collect();
    let scene_digest = hash_f32(
        LtxCarryStage::ALL
            .into_iter()
            .flat_map(|stage| state.scene(stage).iter().copied()),
    );
    let join = plan.join();
    let seam = join.map_or(0, |join| join.drop_incoming_frames);
    if let Some(join) = join {
        let samples = join.incoming_audio_samples(RATE).unwrap();
        assert_audible(&audio.samples[(samples.start * 2) as usize..(samples.end * 2) as usize]);
    }
    let origin = origin.frame(&frames);
    let histogram = luma_histogram(origin);
    let net_new = &frames[OVERLAP..];
    let appearance = net_new
        .iter()
        .map(|frame| {
            histogram
                .iter()
                .zip(luma_histogram(frame))
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                * 0.5
        })
        .sum::<f64>()
        / net_new.len() as f64;
    let motion = net_new
        .windows(2)
        .map(|pair| mean_luma_delta(&pair[0], &pair[1]))
        .sum::<f64>()
        / (net_new.len() - 1) as f64;
    assert!(motion > 0.0 && appearance.is_finite());
    let receipt = json!({
        "id":id, "parent_id":parent.map(|parent| parent.id.as_str()), "seed":metadata.sampling.seed, "prompt":prompt,
        "start_frame":metadata.start_frame, "state_sha256":digest(state.digest()),
        "reloaded_parent_sha256":saved.as_ref().map(|state| digest(state.digest())), "scene_sha256":scene_digest,
        "scene_strength":metadata.sampling.scene_strength, "decoded_video_frames":frames.len(),
        "audio_sample_rate":audio.sample_rate, "audio_channels":audio.channels,
        "audio_sample_frames":audio.samples.len() / usize::from(audio.channels), "pcm_adjustment_samples":adjustment,
        "mean_origin_histogram_distance":appearance, "mean_adjacent_luma_delta":motion, "stages":stages,
    });
    #[cfg(feature = "model-inference-proof")]
    let long_metrics = gen_core_testkit::long_chain::video_metrics(
        &frames,
        origin,
        parent.map(|parent| (&parent.retained_tail, seam)),
    )
    .unwrap();
    let preview = if let Some(parent) = parent {
        [
            parent.retained_tail.clone(),
            frames[seam].clone(),
            frames[40].clone(),
            frames[GEOMETRY.frames - 1].clone(),
        ]
    } else {
        [0, OVERLAP, 40, GEOMETRY.frames - 1].map(|i| frames[i].clone())
    };
    Take {
        id: id.into(),
        state_path,
        audio,
        preview,
        retained_tail: frames[GEOMETRY.frames - REDRAW - 1].clone(),
        guide: parent.is_none().then(|| frames[..9].to_vec()),
        overlap_guide: parent.is_none().then(|| {
            let start = GEOMETRY.frames - OVERLAP;
            frames[start..start + 9].to_vec()
        }),
        join,
        receipt,
        #[cfg(feature = "model-inference-proof")]
        elapsed,
        #[cfg(feature = "model-inference-proof")]
        long_metrics,
        #[cfg(feature = "model-inference-proof")]
        metric_origin_digest: gen_core_testkit::long_chain::metric_origin_digest(origin),
    }
}

fn luma(pixel: &[u8]) -> u32 {
    (54 * u32::from(pixel[0]) + 183 * u32::from(pixel[1]) + 19 * u32::from(pixel[2])) >> 8
}

fn luma_histogram(image: &Image) -> [f64; 16] {
    let mut bins = [0.0; 16];
    for pixel in image.pixels.chunks_exact(3) {
        bins[(luma(pixel) / 16) as usize] += 1.0;
    }
    bins.map(|count| count / (image.pixels.len() / 3) as f64)
}

fn mean_luma_delta(a: &Image, b: &Image) -> f64 {
    a.pixels
        .chunks_exact(3)
        .zip(b.pixels.chunks_exact(3))
        .map(|(a, b)| f64::from(luma(a).abs_diff(luma(b))))
        .sum::<f64>()
        / (a.pixels.len() / 3) as f64
}

fn write_wav(out: &Path, name: &str, branch: [&Take; 3]) {
    let [parent, first, second] = branch;
    let mut branch = parent.audio.samples.clone();
    let mut cuts = vec![0];
    for link in [first, second] {
        let join = link.join.expect("continued take");
        let offset = audio_absolute_samples(join.start_frame - (GEOMETRY.frames - OVERLAP) as u64);
        let previous = join.previous_audio_samples(RATE).unwrap();
        let incoming = join.incoming_audio_samples(RATE).unwrap();
        branch.truncate(((offset + previous.end) * 2) as usize);
        cuts.push(branch.len());
        branch.extend_from_slice(
            &link.audio.samples[(incoming.start * 2) as usize..(incoming.end * 2) as usize],
        );
    }
    assert_eq!(branch.len(), 580_000);
    cuts.push(branch.len());
    for interval in cuts.windows(2) {
        assert_audible(&branch[interval[0]..interval[1]]);
    }
    let mut wav = BufWriter::new(File::create(out.join(name)).unwrap());
    let bytes = (branch.len() * 2) as u32;
    wav.write_all(b"RIFF").unwrap();
    wav.write_all(&(36 + bytes).to_le_bytes()).unwrap();
    wav.write_all(b"WAVEfmt ").unwrap();
    wav.write_all(&16u32.to_le_bytes()).unwrap();
    wav.write_all(&1u16.to_le_bytes()).unwrap();
    wav.write_all(&2u16.to_le_bytes()).unwrap();
    wav.write_all(&RATE.to_le_bytes()).unwrap();
    wav.write_all(&(RATE * 4).to_le_bytes()).unwrap();
    wav.write_all(&4u16.to_le_bytes()).unwrap();
    wav.write_all(&16u16.to_le_bytes()).unwrap();
    wav.write_all(b"data").unwrap();
    wav.write_all(&bytes.to_le_bytes()).unwrap();
    for sample in branch {
        wav.write_all(&pcm_i16(sample).to_le_bytes()).unwrap();
    }
    wav.flush().unwrap();
}

fn pcm_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16
}

fn assert_audible(samples: &[f32]) {
    assert!(
        samples.iter().all(|sample| sample.is_finite()),
        "retained PCM contains nonfinite samples"
    );
    assert!(
        samples
            .iter()
            .copied()
            .map(pcm_i16)
            .any(|sample| sample != 0),
        "retained PCM is silent at the proof's export precision"
    );
}

fn audio_absolute_samples(frame: u64) -> u64 {
    mlx_gen::gen_core::ltx_continuity::pcm_boundary(frame, GEOMETRY.fps, RATE).unwrap()
}

// Each row's take ID is drawn into a high-contrast 5x7 bitmap band. Digits label the four
// observed frame offsets; the PNG and receipt preserve the same take order.
fn glyph(c: u8) -> [u8; 7] {
    match c {
        b'A' => [14, 17, 17, 31, 17, 17, 17],
        b'C' => [14, 17, 16, 16, 16, 17, 14],
        b'D' => [30, 17, 17, 17, 17, 17, 30],
        b'E' => [31, 16, 16, 30, 16, 16, 31],
        b'G' => [14, 17, 16, 23, 17, 17, 15],
        b'I' => [14, 4, 4, 4, 4, 4, 14],
        b'L' => [16, 16, 16, 16, 16, 16, 31],
        b'N' => [17, 25, 21, 19, 17, 17, 17],
        b'O' => [14, 17, 17, 17, 17, 17, 14],
        b'P' => [30, 17, 17, 30, 16, 16, 16],
        b'R' => [30, 17, 17, 30, 20, 18, 17],
        b'S' => [15, 16, 16, 14, 1, 1, 30],
        b'T' => [31, 4, 4, 4, 4, 4, 4],
        b'U' => [17, 17, 17, 17, 17, 17, 14],
        b'_' => [0, 0, 0, 0, 0, 0, 31],
        b'0' => [14, 17, 19, 21, 25, 17, 14],
        b'1' => [4, 12, 4, 4, 4, 4, 14],
        b'2' => [14, 17, 1, 2, 4, 8, 31],
        b'4' => [2, 6, 10, 18, 31, 2, 2],
        b'5' => [31, 16, 16, 30, 1, 1, 30],
        b'6' => [14, 16, 16, 30, 17, 17, 14],
        b'7' => [31, 1, 2, 4, 8, 8, 8],
        _ => [0; 7],
    }
}

fn caption(canvas: &mut RgbImage, x: u32, y: u32, text: &str) {
    for (i, c) in text.bytes().enumerate() {
        for (row, bits) in glyph(c.to_ascii_uppercase()).into_iter().enumerate() {
            for col in 0..5 {
                if bits & (16 >> col) != 0 {
                    canvas.put_pixel(x + i as u32 * 6 + col, y + row as u32, Rgb([240, 240, 240]));
                }
            }
        }
    }
}

fn preview_cell(canvas: &mut RgbImage, frame: &Image, col: usize, row: usize, label: &str) {
    let frame = RgbImage::from_raw(frame.width, frame.height, frame.pixels.clone()).unwrap();
    let preview = image::imageops::resize(&frame, 192, 100, image::imageops::FilterType::Triangle);
    let (x, y) = ((col * 192) as u32, (row * 112) as u32);
    image::imageops::replace(canvas, &preview, i64::from(x), i64::from(y));
    caption(canvas, x + 4, y + 102, label);
}

fn contact_sheet(out: &Path, takes: [&Take; 6]) {
    let mut canvas = RgbImage::new(768, 672);
    for (row, take) in takes.into_iter().enumerate() {
        let indices = match take.join {
            Some(join) => [
                GEOMETRY.frames - join.drop_previous_frames - 1,
                join.drop_incoming_frames,
                40,
                64,
            ],
            None => [0, OVERLAP, 40, 64],
        };
        for (col, (frame, index)) in take.preview.iter().zip(indices).enumerate() {
            let owner = if col == 0 && take.join.is_some() {
                "SOURCE"
            } else {
                take.id.as_str()
            };
            preview_cell(&mut canvas, frame, col, row, &format!("{owner}  {index}"));
        }
    }
    canvas
        .save(out.join("ltx23_carry_contact_sheet.png"))
        .unwrap();
}

fn decoded_guide_sheet(out: &Path, frames: &[Image]) {
    let mut canvas = RgbImage::new(768, 112);
    for (col, index) in [0, 17, 40, 64].into_iter().enumerate() {
        preview_cell(
            &mut canvas,
            &frames[index],
            col,
            0,
            &format!("GUIDE  {index}"),
        );
    }
    canvas.save(out.join("ltx23_decoded_guide.png")).unwrap();
}

struct GuideRender {
    output: GenerationOutput,
    counts: (usize, usize, usize),
    strength: f32,
}

fn render_guide(model: &dyn Generator, clip: &GenerationRequest) -> GuideRender {
    #[cfg(feature = "model-inference-proof")]
    {
        let (output, observed) =
            mlx_gen_ltx::carry_proof::observe_decoded_guide(|| model.generate(clip, &mut |_| {}));
        GuideRender {
            output: output.unwrap(),
            counts: (
                observed.appended_video_tokens,
                observed.conditioned_video_tokens,
                observed.ic_lora_applied_projections,
            ),
            strength: observed.ic_lora_applied_strength,
        }
    }
    #[cfg(not(feature = "model-inference-proof"))]
    {
        let _ = (model, clip);
        unreachable!("the proof entry point requires model-inference-proof");
    }
}

fn expect_refusal(error: Error, text: &str) {
    assert!(
        matches!(error, Error::Unsupported(ref reason) if reason.contains(text)),
        "unexpected refusal: {error}"
    );
}

fn carry_spec() -> LoadSpec {
    let mut admission = request(PARENT_PROMPT, 7536);
    admission.extensions.ltx_mut().continuity = Some(LtxContinuity {
        capture: Some(LtxCarryCapture {
            tail_frames: OVERLAP,
            head_frames: None,
            sink: LtxCarrySink::new(|_| panic!("refused carry published")),
        }),
        ..Default::default()
    });
    let descriptor25 = mlx_gen_ltx::descriptor_25();
    expect_refusal(
        descriptor25
            .capabilities
            .validate_request(descriptor25.id, &admission)
            .unwrap_err(),
        "native LTX continuity",
    );
    let mut spec = LoadSpec::new(WeightsSource::Dir(env_path("LTX_CARRY_MODEL_DIR")))
        .with_quant(Quant::Q4)
        .with_text_encoder(WeightsSource::Dir(env_path("LTX_CARRY_GEMMA_DIR")));
    spec.bind_source_inventory(SourceInventory::capture(&spec).unwrap())
        .unwrap();
    assert_metal();
    spec
}

fn decoded_guide(
    out: &Path,
    spec: LoadSpec,
    model: Box<dyn Generator>,
    parent: &Take,
    matched: Option<(u64, &str)>,
) -> Value {
    let (seed, prompt) = matched.unwrap_or((7540, WALK_PROMPT));
    let mut clip = request(prompt, seed);
    clip.conditioning.push(Conditioning::VideoClip {
        frames: if matched.is_some() {
            parent.overlap_guide.clone()
        } else {
            parent.guide.clone()
        }
        .expect("contiguous decoded parent guide"),
        frame_idx: 0,
        strength: 0.7,
    });
    expect_refusal(model.validate(&clip).unwrap_err(), "IC-LoRA");
    drop(model);
    // A changed adapter stack owns a new source inventory.
    let mut with_adapter = LoadSpec::new(spec.weights.clone())
        .with_quant(Quant::Q4)
        .with_text_encoder(spec.text_encoder.clone().unwrap());
    with_adapter.adapters.push(AdapterSpec::new(
        env_path("LTX_CARRY_IC_LORA"),
        1.0,
        AdapterKind::Lora,
    ));
    with_adapter
        .bind_source_inventory(SourceInventory::capture(&with_adapter).unwrap())
        .unwrap();
    assert_metal();
    let adapter_model = mlx_gen_ltx::load(&with_adapter).unwrap();
    let mut mismatched = request(WALK_PROMPT, 7540);
    mismatched.extensions.ltx_mut().continuity = Some(LtxContinuity {
        input: Some(LtxCarryInput {
            state: reload(&parent.state_path),
            overlap_frames: OVERLAP,
            regenerate_frames: REDRAW,
            audio_hold_frames: AUDIO_HOLD,
        }),
        ..Default::default()
    });
    let error = adapter_model
        .generate(&mismatched, &mut |_| {
            panic!("mismatched carry reached generation")
        })
        .expect_err("native carry accepted a different adapter stack");
    assert!(
        matches!(error, Error::Msg(ref reason) if reason.contains("same weights, codecs and adapters"))
    );

    let GuideRender {
        output,
        counts: (appended, conditioned, projections),
        strength,
    } = render_guide(adapter_model.as_ref(), &clip);
    let GenerationOutput::Video {
        frames,
        fps,
        audio: Some(audio),
    } = output
    else {
        panic!("decoded IC-LoRA guide did not generate video and sound");
    };
    crate::model_inference_device::record_model_inference_device();
    assert_eq!((frames.len(), fps), (GEOMETRY.frames, GEOMETRY.fps));
    assert_ne!(
        frames[0],
        frames[GEOMETRY.frames - 1],
        "decoded IC-LoRA guide produced no visible motion"
    );
    assert_audible(&audio.samples);
    assert_eq!((appended, conditioned), (GUIDE_TOKENS, GUIDE_TOKENS));
    assert!(projections > 0 && strength.is_finite() && strength > 0.0);
    decoded_guide_sheet(out, &frames);
    json!({"without_adapter_rejected":true,"with_adapter_rendered":true,
            "decoded_video_frames":frames.len(),"ltx25_rejected":true,
            "appended_video_tokens":appended,"conditioned_video_tokens":conditioned,
            "ic_lora_applied_projections":projections,"ic_lora_applied_strength":strength})
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn ltx23_native_carry_real() {
    let scope = std::env::var("MODEL_INFERENCE_CASE_FQN").ok();
    assert_eq!(
        scope
            .as_deref()
            .filter(|_| cfg!(feature = "model-inference-proof")),
        Some("ltx23_carry_real::ltx23_native_carry_real"),
        "requires the registered MLX model proof"
    );
    let out = env_path("MODEL_PROOF_OUTPUT_DIR");
    std::fs::create_dir_all(&out).unwrap();
    let spec = carry_spec();
    let model = mlx_gen_ltx::load(&spec).unwrap();
    let parent = take(
        model.as_ref(),
        &out,
        "parent",
        PARENT_PROMPT,
        7536,
        None,
        LtxScene::default(),
        None,
    );
    let origin = Some(&parent.preview[0]);
    let protected_scene = LtxScene {
        source: LtxSceneSource::Inherit,
        strength: 0.25,
    };
    let control = take(
        model.as_ref(),
        &out,
        "control",
        WALK_PROMPT,
        7537,
        Some(&parent),
        LtxScene::default(),
        origin,
    );
    let protected = take(
        model.as_ref(),
        &out,
        "protected",
        WALK_PROMPT,
        7537,
        Some(&parent),
        protected_scene.clone(),
        origin,
    );
    let control_repeat = take(
        model.as_ref(),
        &out,
        "control_repeat",
        TURN_PROMPT,
        7538,
        Some(&control),
        LtxScene::default(),
        origin,
    );
    let protected_repeat = take(
        model.as_ref(),
        &out,
        "protected_repeat",
        TURN_PROMPT,
        7538,
        Some(&protected),
        protected_scene,
        origin,
    );
    let reset = take(
        model.as_ref(),
        &out,
        "reset",
        TURN_PROMPT,
        7539,
        Some(&protected),
        LtxScene {
            source: LtxSceneSource::Reset,
            strength: 0.0,
        },
        origin,
    );
    let takes = [
        &parent,
        &control,
        &protected,
        &control_repeat,
        &protected_repeat,
        &reset,
    ];
    contact_sheet(&out, takes);
    write_wav(&out, "control.wav", [&parent, &control, &control_repeat]);
    write_wav(
        &out,
        "protected.wav",
        [&parent, &protected, &protected_repeat],
    );

    let guide_receipt = decoded_guide(&out, spec, model, &parent, None);
    let receipt = json!({
        "schema_version":1, "family":"ltx_2_3", "backend":"mlx-metal",
        "width":parent.preview[0].width, "height":parent.preview[0].height, "frames": GEOMETRY.frames, "fps":GEOMETRY.fps,
        "overlap_frames":OVERLAP, "regenerate_frames":REDRAW, "audio_hold_frames":AUDIO_HOLD,
        "takes":takes.map(|take| &take.receipt),
        "clip_conditioning": guide_receipt,
    });
    let mut file = BufWriter::new(File::create(out.join("ltx23_carry_receipt.json")).unwrap());
    serde_json::to_writer_pretty(&mut file, &receipt).unwrap();
    file.flush().unwrap();
    #[cfg(feature = "model-inference-proof")]
    println!("MODEL_INFERENCE_BODY_COMPLETED ltx23_carry_real::ltx23_native_carry_real");
}

#[cfg(feature = "model-inference-proof")]
impl gen_core_testkit::long_chain::Take for Take {
    fn record(&self) -> &Value {
        &self.receipt
    }

    fn previews<'a>(&'a self, source: Option<&'a Self>) -> [&'a Image; 4] {
        let _ = source;
        [
            &self.preview[0],
            &self.preview[1],
            &self.preview[2],
            &self.preview[3],
        ]
    }

    fn audio(&self) -> &AudioTrack {
        &self.audio
    }

    fn retire(&self) {
        std::fs::remove_file(&self.state_path).unwrap();
    }
}

#[cfg(feature = "model-inference-proof")]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn ltx23_native_long_chain_real() {
    use gen_core_testkit::long_chain::{run, verify_take, Arm, Fixture, Link, Take as _};

    const FQN: &str = "ltx23_carry_real::ltx23_native_long_chain_real";
    assert_eq!(
        std::env::var("MODEL_INFERENCE_CASE_FQN").as_deref(),
        Ok(FQN)
    );
    let out = env_path("MODEL_PROOF_OUTPUT_DIR");
    std::fs::create_dir_all(&out).unwrap();
    let configured_scratch =
        std::env::var_os("LONG_CHAIN_SCRATCH_DIR").expect("stage private carry scratch");
    let scratch =
        gen_core_testkit::long_chain::private_scratch(&out, Path::new(&configured_scratch));
    let fixture = Fixture {
        family: "ltx_2_3",
        backend: "mlx-metal",
        width: GEOMETRY.width,
        height: GEOMETRY.height,
        frames: GEOMETRY.frames,
        overlap: OVERLAP,
        regenerate: REDRAW,
        audio_hold: AUDIO_HOLD,
        sample_rate: RATE,
        steps: &[8, 3],
        seed: 7545,
        parent_prompt: PARENT_PROMPT,
        subject: "The yellow toy robot with a blue visor makes rhythmic metallic footstep sounds.",
        takes_env: "LTX23_LONG_CHAIN_TAKES",
        full_ablation: false,
    };
    gen_core_testkit::long_chain::take_count(fixture);
    let spec = carry_spec();
    let model = mlx_gen_ltx::load(&spec).unwrap();
    let mut diagnostic_sheet = RgbImage::new(768, 4 * 112);
    let mut scene_stage_replays = Vec::with_capacity(2);
    let (parent, mut receipt) = run(&out, fixture, |link, predecessor: Option<&Take>, origin| {
        let strength = if link.arm == Arm::Protected && !link.reset {
            0.25
        } else {
            0.0
        };
        let render = |id: &str, stage1_only_scene| {
            let mut take = take_with_metric_origin(
                model.as_ref(),
                scratch.path(),
                id,
                link.prompt,
                link.seed,
                predecessor,
                LtxScene {
                    source: if link.reset {
                        LtxSceneSource::Reset
                    } else {
                        LtxSceneSource::Inherit
                    },
                    strength,
                },
                origin,
                stage1_only_scene,
            );
            let metrics = take.long_metrics.clone();
            let stage = &take.receipt["stages"][1];
            let stage_video = stage["unheld_video_sha256"].clone();
            let video_exact = stage["video_hold_exact"].clone();
            let audio_exact = stage["audio_hold_exact"].clone();
            take.receipt["state_digest"] = take.receipt["state_sha256"].clone();
            take.receipt["parent_digest"] = take.receipt["reloaded_parent_sha256"].clone();
            take.receipt["scene_digest"] = take.receipt["scene_sha256"].clone();
            take.receipt["unheld_video_digest"] = stage_video;
            take.receipt["video_hold_exact"] = video_exact;
            take.receipt["audio_hold_exact"] = audio_exact;
            take.receipt["ltx_scene_strength"] = take.receipt["scene_strength"].clone();
            take.receipt["h3_front_steps"] = json!([]);
            take.receipt
                .as_object_mut()
                .unwrap()
                .remove("mean_origin_histogram_distance");
            take.receipt["metric_origin_digest"] = json!(take.metric_origin_digest);
            take.receipt["metrics"] = metrics;
            take.receipt["elapsed_seconds"] = json!(take.elapsed);
            take
        };
        let replay = if strength > 0.0 && matches!(link.index, 3 | 13) {
            // Replay the original two-stage reference on the candidate's own predecessor, seed
            // and prompt. Never advance the chain with, or retain the carry bytes from, a replay.
            let replay_link = Link {
                id: format!("both-stages-{:02}", link.index),
                arm: link.arm,
                index: link.index,
                seed: link.seed,
                prompt: link.prompt,
                reset: link.reset,
            };
            let replay = render(&replay_link.id, false);
            let row = scene_stage_replays.len() * 2;
            let mut observed = verify_take(
                &mut diagnostic_sheet,
                row + 1,
                fixture,
                &replay_link,
                &replay,
                predecessor,
            );
            observed["candidate_preview_row"] = json!(row);
            observed["replay_preview_row"] = json!(row + 1);
            replay.retire();
            Some(observed)
        } else {
            None
        };
        let candidate = render(&link.id, strength > 0.0);
        if let Some(replay) = replay {
            assert_eq!(candidate.receipt["parent_digest"], replay["parent_digest"]);
            assert_eq!(
                candidate.receipt["stages"][0]["unheld_video_sha256"],
                replay["stages"][0]["unheld_video_sha256"],
                "qualification requires deterministic stage 1 video on identical inputs"
            );
            assert_eq!(
                candidate.receipt["stages"][0]["unheld_audio_sha256"],
                replay["stages"][0]["unheld_audio_sha256"],
                "qualification requires deterministic stage 1 audio on identical inputs"
            );
            assert_ne!(
                candidate.receipt["unheld_video_digest"],
                replay["unheld_video_digest"]
            );
            let row = scene_stage_replays.len() * 2;
            verify_take(
                &mut diagnostic_sheet,
                row,
                fixture,
                link,
                &candidate,
                predecessor,
            );
            scene_stage_replays.push(replay);
        }
        candidate
    });
    assert_eq!(scene_stage_replays.len(), 2);
    for replay in &mut scene_stage_replays {
        let index = replay["index"].as_u64().unwrap() as usize;
        let candidate = &receipt["protected"][index];
        assert_eq!(
            replay["metric_origin_digest"],
            candidate["metric_origin_digest"]
        );
        replay["metric_origin_index"] = candidate["metric_origin_index"].clone();
        replay["metric_origin_frame"] = candidate["metric_origin_frame"].clone();
    }
    receipt["scene_stage_replays"] = json!(scene_stage_replays);
    diagnostic_sheet
        .save(out.join("ltx23_scene_stage_replays.png"))
        .unwrap();
    let first = &receipt["control"][1];
    let seed = first["seed"].as_u64().unwrap();
    let prompt = first["prompt"].as_str().unwrap();
    let mut decoded = decoded_guide(&out, spec, model, &parent, Some((seed, prompt)));
    decoded["index"] = json!(1);
    decoded["seed"] = json!(seed);
    decoded["prompt"] = json!(prompt);
    decoded["parent_digest"] = parent.receipt["state_digest"].clone();
    decoded["native_carry_used"] = json!(false);
    decoded["source_frame_start"] = json!(GEOMETRY.frames - OVERLAP);
    decoded["source_frame_count"] = json!(9);
    receipt["decoded_guide"] = decoded;
    std::fs::write(
        out.join("long_chain_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ltx23_carry_real::ltx23_native_long_chain_real");
}
