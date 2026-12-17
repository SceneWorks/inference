//! Real-weight proof for paired MLX H3 renders on the composed reference checkpoint.

use std::fs::{self, File};
use std::io::{BufWriter, Seek, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gen_core_h3::h3_continuity::{prepare, weights_identity_with_sources};
use mlx_gen::gen_core::h3_continuity::{
    H3CarryCapture, H3CarryGeometry, H3CarryInput, H3CarrySink, H3CarryState, H3Continuity,
    H3EndAnchor,
};
use mlx_gen::gen_core::{
    Conditioning, GenerationMemory, GenerationOutput, GenerationRequest, H3Checkpoint, LoadShape,
    LoadSpec, Quant, TransformerComponent, WeightsSource,
};
use mlx_gen::media::{AudioTrack, Image};
use mlx_gen_minimax_h3::memory_strategy::TRANSFORMER_WINDOW_SIZE;
use mlx_gen_minimax_h3::model::{DIT_COMPONENT, REFERENCE_DIT_PARTITION, TEXT_ENCODER_COMPONENT};
use serde_json::json;

pub(super) const WIDTH: u32 = 384;
pub(super) const HEIGHT: u32 = 224;
pub(super) const FRAMES: u32 = 124;
pub(super) const STEPS: u32 = 4;
pub(super) const OVERLAP: usize = 39;
pub(super) const REGENERATE: usize = 17;
pub(super) const AUDIO_HOLD: usize = 13;
const END: usize = 5;
const PARENT_SEED: u64 = 7530;
const CHILD_SEED: u64 = 7531;

pub(super) fn required_path(key: &str) -> PathBuf {
    let value = std::env::var_os(key).unwrap_or_else(|| panic!("set {key}"));
    assert!(!value.is_empty(), "set {key}");
    PathBuf::from(value)
}

fn reference_plate() -> Image {
    let pixels = (0..HEIGHT)
        .flat_map(|y| {
            (0..WIDTH).flat_map(move |x| {
                if x.abs_diff(WIDTH / 2) < WIDTH / 8 && y.abs_diff(HEIGHT / 2) < HEIGHT / 4 {
                    [185, 42, 54]
                } else {
                    [35 + (x % 91) as u8, 80 + (y % 83) as u8, 120]
                }
            })
        })
        .collect();
    Image {
        width: WIDTH,
        height: HEIGHT,
        pixels,
    }
}

pub(super) fn request(prompt: &str, seed: u64, continuity: H3Continuity) -> GenerationRequest {
    let mut req = GenerationRequest {
        prompt: prompt.into(),
        width: WIDTH,
        height: HEIGHT,
        frames: Some(FRAMES),
        steps: Some(STEPS),
        seed: Some(seed),
        conditioning: vec![Conditioning::Reference {
            image: reference_plate(),
            strength: None,
        }],
        memory: Some(GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            transformer_window_size: Some(TRANSFORMER_WINDOW_SIZE),
            transformer_window_component: Some(TransformerComponent::Both),
            ..Default::default()
        }),
        ..Default::default()
    };
    let h3 = req.extensions.h3_mut();
    h3.checkpoint = Some(H3Checkpoint::Reference);
    h3.continuity = Some(continuity);
    req
}

pub(super) fn capture(
    tail_frames: usize,
    head_frames: usize,
    state: &Arc<Mutex<Option<H3CarryState>>>,
) -> H3CarryCapture {
    let state = Arc::clone(state);
    H3CarryCapture {
        tail_frames,
        head_frames: Some(head_frames),
        sink: H3CarrySink::new(move |captured| {
            assert!(
                state.lock().unwrap().replace(captured).is_none(),
                "captured twice"
            );
        }),
    }
}

fn write_audio(path: &Path, audio: &AudioTrack) -> std::io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    let bits = 32u16;
    let bytes_per_frame = audio.channels * (bits / 8);
    let data_size = (audio.samples.len() * std::mem::size_of::<f32>()) as u32;
    file.write_all(b"RIFF")?;
    file.write_all(&(36 + data_size).to_le_bytes())?;
    file.write_all(b"WAVEfmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&3u16.to_le_bytes())?; // IEEE float PCM.
    file.write_all(&audio.channels.to_le_bytes())?;
    file.write_all(&audio.sample_rate.to_le_bytes())?;
    file.write_all(&(audio.sample_rate * u32::from(bytes_per_frame)).to_le_bytes())?;
    file.write_all(&bytes_per_frame.to_le_bytes())?;
    file.write_all(&bits.to_le_bytes())?;
    file.write_all(b"data")?;
    file.write_all(&data_size.to_le_bytes())?;
    for sample in &audio.samples {
        file.write_all(&sample.to_le_bytes())?;
    }
    file.flush()
}

fn verify_media(
    output: GenerationOutput,
    index: usize,
    image_path: &Path,
    audio_path: &Path,
    expected_pcm_frames: usize,
) -> AudioTrack {
    let GenerationOutput::Video { frames, fps, audio } = output else {
        panic!("H3 must return video");
    };
    assert_eq!(fps, 24);
    assert_eq!(frames.len(), FRAMES as usize);
    assert!(frames
        .iter()
        .all(|f| (f.width, f.height) == (WIDTH, HEIGHT)));
    assert_ne!(
        frames.first().unwrap().pixels,
        frames.last().unwrap().pixels
    );
    let frame = &frames[index];
    image::save_buffer(
        image_path,
        &frame.pixels,
        frame.width,
        frame.height,
        image::ColorType::Rgb8,
    )
    .expect("write preview");
    let audio = audio.expect("joint H3 generation returns a soundtrack");
    assert_eq!((audio.sample_rate, audio.channels), (32_000, 2));
    assert_eq!(
        audio.samples.len(),
        expected_pcm_frames * usize::from(audio.channels)
    );
    assert!(audio.samples.iter().all(|x| x.is_finite()));
    assert!(audio.samples.iter().any(|&x| x != 0.0));
    write_audio(audio_path, &audio).expect("write soundtrack");
    audio
}

fn pcm_frames(audio: &AudioTrack) -> usize {
    audio.samples.len() / usize::from(audio.channels)
}

fn selected_pcm_frames(audio: &AudioTrack, samples: Range<u64>) -> usize {
    let channels = usize::from(audio.channels);
    audio.samples[samples.start as usize * channels..samples.end as usize * channels].len()
        / channels
}

pub(super) fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

pub(super) fn packed_audio<'a>(
    samples: &'a [f32],
    window_latents: usize,
    channel: usize,
    span: &Range<usize>,
) -> &'a [f32] {
    let first = channel * window_latents;
    &samples[(first + span.start) * 32..(first + span.end) * 32]
}

pub(super) fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn q8_base_load_spec(dit_dir: PathBuf) -> LoadSpec {
    LoadSpec::new(WeightsSource::Dir(required_path("MINIMAX_H3_SNAPSHOT")))
        .with_component(DIT_COMPONENT, WeightsSource::Dir(dit_dir))
        .with_component(
            TEXT_ENCODER_COMPONENT,
            WeightsSource::Dir(required_path("MINIMAX_H3_REFMOD_TE")),
        )
        .with_quant(Quant::Q8)
        .with_load_shape(LoadShape::DeferredMaterialization)
}

#[cfg(feature = "model-inference-proof")]
pub(super) fn base_proof_spec(out: &Path) -> LoadSpec {
    let mut spec = q8_base_load_spec(required_path("MINIMAX_H3_REFMOD_DIT"));
    gen_core_h3::h3_proof_inputs::authenticate_q8(&mut spec, out)
        .expect("authenticate the pinned Base DiT and text encoder");
    spec
}

pub(super) fn proof_spec(out: &Path) -> (LoadSpec, PathBuf) {
    let dit_dir = required_path("MINIMAX_H3_REFMOD_DIT");
    let reference_dir = dit_dir.with_file_name(REFERENCE_DIT_PARTITION);
    let spec = q8_base_load_spec(dit_dir);
    #[cfg(feature = "model-inference-proof")]
    let spec = {
        let mut spec = spec.with_component(
            REFERENCE_DIT_PARTITION,
            WeightsSource::Dir(reference_dir.clone()),
        );
        gen_core_h3::h3_proof_inputs::authenticate_q8(&mut spec, out)
            .expect("authenticate the pinned Q8 fixture");
        spec
    };
    #[cfg(not(feature = "model-inference-proof"))]
    let _ = out;
    (spec, reference_dir)
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_native_continuity_real() {
    let out = required_path("MODEL_PROOF_OUTPUT_DIR");
    fs::create_dir_all(&out).expect("create proof directory");
    let (spec, reference_dir) = proof_spec(&out);
    let generator = mlx_gen_minimax_h3::load(&spec).expect("load the production provider");
    let parent_capture = Arc::new(Mutex::new(None));
    let parent_request = request(
        "A person in a red coat walks towards the right while the camera tracks them. Calm speech.",
        PARENT_SEED,
        H3Continuity {
            input: None,
            end: None,
            capture: Some(capture(OVERLAP, END, &parent_capture)),
        },
    );
    assert!(matches!(
        mlx_rs::Stream::task_local_or_default()
            .get_device()
            .unwrap()
            .get_type()
            .unwrap(),
        mlx_rs::DeviceType::Gpu,
    ));
    crate::model_inference_device::record_model_inference_device();
    mlx_rs::memory::reset_peak_memory();
    let started = std::time::Instant::now();
    let parent = generator
        .generate(&parent_request, &mut |_| {})
        .expect("render parent");
    let parent_peak = mlx_rs::memory::get_peak_memory();
    let parent_audio = verify_media(
        parent,
        (FRAMES as usize) - REGENERATE - 1,
        &out.join("parent_tail.png"),
        &out.join("parent.wav"),
        165_333,
    );

    let parent = parent_capture
        .lock()
        .unwrap()
        .take()
        .expect("capture parent");
    let mut persisted = tempfile::tempfile_in(&out).expect("open temporary persistence file");
    let parent_digest = parent.digest();
    parent.write_to(&mut persisted).expect("serialize parent");
    drop(parent);
    persisted.rewind().unwrap();
    let parent = H3CarryState::read_from(&mut persisted).expect("reload parent");
    assert_eq!(parent.digest(), parent_digest);
    drop(persisted);
    assert!(H3CarryState::read_from(&b"invalid state"[..]).is_err());

    let child_capture = Arc::new(Mutex::new(None));
    let child_request = request(
        "The person in the red coat keeps walking, turns to look over one shoulder, and speaks.",
        CHILD_SEED,
        H3Continuity {
            input: Some(H3CarryInput {
                state: parent.clone(),
                overlap_frames: OVERLAP,
                regenerate_frames: REGENERATE,
                audio_hold_frames: AUDIO_HOLD,
            }),
            end: Some(H3EndAnchor {
                state: parent.clone(),
                frames: END,
                audio_hold_frames: END,
            }),
            capture: Some(capture(END, OVERLAP, &child_capture)),
        },
    );

    let mut invalid = child_request.clone();
    invalid.width += 32;
    assert!(generator
        .generate(&invalid, &mut |_| panic!(
            "invalid state reached model execution"
        ))
        .is_err());
    assert!(child_capture.lock().unwrap().is_none());

    let video_rows_per_latent = ((WIDTH / 32) * (HEIGHT / 32)) as usize;
    let video_features = 96;
    let weights = weights_identity_with_sources(&spec, &[("selected_dit", &reference_dir)])
        .expect("resolve weight identity");
    let plan = prepare(
        &child_request,
        &H3CarryGeometry {
            width: WIDTH,
            height: HEIGHT,
            frames: FRAMES as usize,
            video_rows_per_latent,
            video_features,
            audio_channels: 2,
            audio_features: 32,
        },
        H3Checkpoint::Reference,
        weights,
    )
    .expect("prepare carry")
    .expect("requested carry");
    let join = plan.join().expect("carry has a join");
    assert_eq!(join.start_frame, 85);
    assert_eq!(join.video_join_frame, 107);
    assert_eq!(join.audio_join_frame, 98);
    assert_eq!(join.drop_previous_frames, REGENERATE);
    assert_eq!(join.drop_incoming_frames, OVERLAP - REGENERATE);
    let prev_audio = join
        .previous_audio_samples(32_000)
        .expect("previous PCM range");
    let next_audio = join
        .incoming_audio_samples(32_000)
        .expect("incoming PCM range");
    assert_eq!(prev_audio, 0..130_667);
    assert_eq!(next_audio, 17_334..165_334);
    assert_eq!(prev_audio.end + next_audio.end - next_audio.start, 278_667);

    mlx_rs::memory::reset_peak_memory();
    let child = generator
        .generate_with_report(&child_request, &mut |_| {})
        .expect("render continuation")
        .output
        .expect("report carries video");
    let child_peak = mlx_rs::memory::get_peak_memory();
    let child_audio = verify_media(
        child,
        OVERLAP - REGENERATE,
        &out.join("child_head.png"),
        &out.join("child.wav"),
        165_334,
    );
    let child = child_capture.lock().unwrap().take().expect("capture child");
    let parent_samples = pcm_frames(&parent_audio);
    let child_samples = pcm_frames(&child_audio);
    assert_eq!(next_audio.end, child_samples as u64);
    let joined_samples = selected_pcm_frames(&parent_audio, prev_audio.clone())
        + selected_pcm_frames(&child_audio, next_audio.clone());
    assert_eq!(joined_samples, 278_667);
    assert!(same_bits(child.scene_origin(), parent.scene_origin()));
    let video_hold = &plan.video_holds()[0];
    let video_stride = video_rows_per_latent * video_features;
    let video_source = video_hold.source.start * video_stride..video_hold.source.end * video_stride;
    let video_target = video_hold.target.start * video_stride..video_hold.target.end * video_stride;
    let child_head = child
        .video_head()
        .expect("child captures its untrimmed head");
    assert_eq!(video_hold.target, 0..7);
    assert!(same_bits(
        &parent.video_tail()[video_source.clone()],
        &child_head[video_target.clone()]
    ));
    assert!(parent.video_tail()[video_source.clone()]
        .iter()
        .any(|&x| x != 0.0));
    // The rest of the overlap was regenerated, even though the whole source span was available.
    assert!(!same_bits(
        &parent.video_tail()[video_source.end..],
        &child_head[video_target.end..]
    ));
    let end_video = plan.end_video_hold().expect("video end hold");
    assert_eq!(end_video.source.len(), child.video_tail_latents());
    assert!(same_bits(parent.video_head().unwrap(), child.video_tail()));

    let audio_hold = plan.audio_hold().expect("independent audio hold");
    let end_audio = plan.end_audio_hold().expect("independent end audio hold");
    let final_audio_latents =
        mlx_gen_minimax_h3::denoise::audio_latent_num_frames(FRAMES as i32) as usize;
    let child_end = (end_audio.target.start - (final_audio_latents - child.audio_tail_latents()))
        ..(end_audio.target.end - (final_audio_latents - child.audio_tail_latents()));
    for channel in 0..2 {
        assert!(same_bits(
            packed_audio(
                parent.audio_tail().unwrap(),
                parent.audio_tail_latents(),
                channel,
                &audio_hold.source
            ),
            packed_audio(
                child.audio_head().unwrap(),
                child.audio_head_latents(),
                channel,
                &audio_hold.target
            ),
        ));
        assert!(same_bits(
            packed_audio(
                parent.audio_head().unwrap(),
                parent.audio_head_latents(),
                channel,
                &end_audio.source
            ),
            packed_audio(
                child.audio_tail().unwrap(),
                child.audio_tail_latents(),
                channel,
                &child_end
            ),
        ));
    }

    let receipt = json!({
        "backend": "mlx-metal",
        "checkpoint": "reference",
        "weight_tier": "q8",
        "weights": hex(weights),
        "width": WIDTH, "height": HEIGHT, "frames_per_clip": FRAMES, "fps": 24, "steps": STEPS,
        "parent_seed": PARENT_SEED, "child_seed": CHILD_SEED,
        "parent_carry_digest": hex(parent_digest), "child_carry_digest": hex(child.digest()),
        "overlap_frames": OVERLAP, "regenerated_frames": REGENERATE, "audio_hold_frames": AUDIO_HOLD,
        "held_video_latents": video_hold.target.len(), "held_audio_latents_per_channel": audio_hold.target.len(),
        "held_row_model_timestep": 1.0,
        "end_video_latents": end_video.target.len(), "end_audio_latents_per_channel": end_audio.target.len(),
        "raw_parent_pcm_sample_frames": parent_samples, "raw_child_pcm_sample_frames": child_samples,
        "previous_pcm_sample_range": [prev_audio.start, prev_audio.end],
        "incoming_pcm_sample_range": [next_audio.start, next_audio.end],
        "incoming_pcm_assembly_reconciliation_samples_per_channel": 0,
        "joined_pcm_sample_frames": joined_samples,
        "parent_allocator_peak_bytes": parent_peak, "child_allocator_peak_bytes": child_peak,
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    });
    fs::write(
        out.join("continuity_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .expect("write continuity receipt");
    #[cfg(feature = "model-inference-proof")]
    spec.source_inventory()
        .expect("pinned Q8 proof inputs")
        .verify_unchanged()
        .expect("proof weights remained unchanged");
    println!("\nMODEL_INFERENCE_BODY_COMPLETED continuity_real::h3_native_continuity_real");
}
