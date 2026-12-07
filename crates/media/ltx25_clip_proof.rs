//! Shared deterministic audio/video fixture and acceptance assertions for the native clip proofs.

use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use super::gen_core::{
    train::{TrainingConfig, TrainingItem, TrainingRequest},
    AudioTrack, CancelFlag, LoadSpec, Result, WeightsSource,
};
use gen_core_ltx::training_clip::{
    Ltx25ClipGeometry, Ltx25ClipInput, Ltx25ClipWorkflow, Ltx25PreparedReceipt,
};
use sha2::{Digest, Sha256};

pub(super) fn staged_assets() -> (tempfile::TempDir, LoadSpec, PathBuf) {
    let staged = |key| {
        PathBuf::from(
            std::env::var_os(key).unwrap_or_else(|| panic!("missing pinned proof input {key}")),
        )
    };
    let video_encoder = staged("SW_LTX25_CLIP_VIDEO_ENCODER");
    let video_config = staged("SW_LTX25_CLIP_VIDEO_CONFIG");
    let split_manifest = staged("SW_LTX25_CLIP_SPLIT_MANIFEST");
    let audio_encoder = staged("SW_LTX25_CLIP_AUDIO_ENCODER");
    assert_eq!(video_encoder.parent(), video_config.parent());
    assert_eq!(split_manifest.parent(), video_config.parent());
    let discovery =
        tempfile::tempdir().expect("empty discovery root for explicitly pinned fixtures");
    let mut spec = LoadSpec::new(WeightsSource::Dir(discovery.path().to_owned()));
    spec.components
        .insert("conv_video_vae".into(), WeightsSource::File(video_config));
    (discovery, spec, audio_encoder)
}

pub(super) struct ClipAllocatorPeaks {
    pub active_bytes: u64,
    pub reserved_bytes: Option<u64>,
}

pub(super) fn prove_clip_preparation(
    cancel: &CancelFlag,
    mut prepare: impl FnMut(&Ltx25ClipInput<'_>, &Path, &CancelFlag) -> Result<Ltx25PreparedReceipt>,
    validate: impl Fn(&TrainingRequest),
    allocator_peaks: impl FnOnce() -> ClipAllocatorPeaks,
) {
    let scope = tempfile::tempdir().expect("proof workspace");
    let output = scope.path().join("clip.safetensors");
    let altered_output = scope.path().join("altered-audio.safetensors");
    let geometry = Ltx25ClipGeometry {
        width: 768,
        height: 512,
        frames: 25,
        fps_numerator: 24,
        fps_denominator: 1,
    };
    let [width, height] = [geometry.width as usize, geometry.height as usize];
    let mut rgb = vec![0; geometry.raw_video_bytes().unwrap()];
    for (index, pixel) in rgb.chunks_exact_mut(3).enumerate() {
        let t = index / (width * height);
        let x = index % width;
        let y = index / width % height;
        pixel.copy_from_slice(&[
            ((255 * x / width + t * 3) % 256) as u8,
            ((255 * y / height + t * 2) % 256) as u8,
            ((120 * (x + y) / (width + height) + t * 4) % 256) as u8,
        ]);
    }
    let audio = AudioTrack {
        samples: (0..geometry.audio_samples_per_channel().unwrap())
            .flat_map(|i| {
                let t = i as f32 / 16000.0;
                [
                    0.18 * (std::f32::consts::TAU * 330.0 * t).sin(),
                    0.25 * (std::f32::consts::TAU * 550.0 * t).sin(),
                ]
            })
            .collect(),
        sample_rate: 16_000,
        channels: 2,
        stems: Vec::new(),
    };
    let clip = Ltx25ClipInput {
        geometry,
        rgb24: &rgb,
        audio: Some(&audio),
        caption: "A moving colour gradient with a two-tone stereo soundtrack.",
        workflow: Ltx25ClipWorkflow::TextToVideo,
        source_sha256: Sha256::digest(&rgb).into(),
    };
    let started = Instant::now();

    let receipt = prepare(&clip, &output, cancel).expect("encode the real clip");
    assert_eq!(
        receipt.video_encoder_sha256,
        "0124009dd40370a08672c71ab7918cbafeb3eb4a99fab1bfdfa65bce476a1f1a"
    );
    assert_eq!(
        receipt.audio_encoder_sha256,
        "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5"
    );
    assert_eq!(receipt.video_shape, [1, 128, 4, 16, 24]);
    assert_eq!(receipt.audio_shape, [1, 8, 26, 16]);

    let altered_audio = AudioTrack {
        samples: audio
            .samples
            .chunks_exact(2)
            .enumerate()
            .flat_map(|(i, stereo)| {
                let t = i as f32 / 16000.0;
                [stereo[0], 0.22 * (std::f32::consts::TAU * 770.0 * t).sin()]
            })
            .collect(),
        ..audio.clone()
    };
    let altered = prepare(
        &Ltx25ClipInput {
            audio: Some(&altered_audio),
            ..clip
        },
        &altered_output,
        cancel,
    )
    .expect("prepare the same example with a different right audio channel");
    let peaks = allocator_peaks();
    assert!(peaks.active_bytes > 0);
    assert_eq!(receipt.workflow, altered.workflow);
    assert_ne!(receipt.fingerprint, altered.fingerprint);
    let first_bytes = std::fs::read(&output).unwrap();
    let second_bytes = std::fs::read(&altered_output).unwrap();
    let first = safetensors::SafeTensors::deserialize(&first_bytes).unwrap();
    let second = safetensors::SafeTensors::deserialize(&second_bytes).unwrap();
    let tensor_values = |tensor: safetensors::tensor::TensorView<'_>| {
        assert_eq!(tensor.dtype(), safetensors::Dtype::F32);
        let values: Vec<f32> = tensor
            .data()
            .chunks_exact(4)
            .map(|row| f32::from_le_bytes(row.try_into().unwrap()))
            .collect();
        assert!(values.iter().all(|value| value.is_finite()));
        assert!(values
            .windows(2)
            .any(|pair| (pair[0] - pair[1]).abs() > 1e-4));
        values
    };
    let video = tensor_values(first.tensor("video_latents").unwrap());
    let audio_latents = tensor_values(first.tensor("audio_latents").unwrap());
    assert_eq!(
        video,
        tensor_values(second.tensor("video_latents").unwrap())
    );
    let altered_audio_latents = tensor_values(second.tensor("audio_latents").unwrap());
    let audio_max_delta = audio_latents
        .iter()
        .zip(&altered_audio_latents)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        audio_max_delta > 1e-4,
        "changing the waveform must change the audio latent"
    );
    let admitted_workflows = [
        Ltx25ClipWorkflow::TextToVideo,
        Ltx25ClipWorkflow::ImageToVideo,
    ];
    for workflow in admitted_workflows {
        let mut item = TrainingItem::captioned(output.clone(), clip.caption.into());
        item.model_options
            .insert("ltxPreparedBundlePath".into(), serde_json::json!(output));
        let mut config = TrainingConfig {
            rank: 4,
            alpha: 4.0,
            steps: 1,
            train_dtype: "f32".into(),
            ..Default::default()
        };
        config.model_options.insert(
            "ltxWorkflow".into(),
            serde_json::json!(workflow.trainer_id()),
        );
        validate(&TrainingRequest {
            items: vec![item],
            config,
            output_dir: scope.path().join("adapter"),
            file_name: "clip-lora.safetensors".into(),
            trigger_words: vec![],
            cancel: CancelFlag::new(),
        });
    }
    let mut evidence = serde_json::json!({
        "sourceFixture": "deterministic RGB gradient, 330+550 Hz stereo versus 330+770 Hz",
        "sampleRate": 16000,
        "channels": 2,
        "proofDtype": "F32",
        "base": receipt,
        "altered": altered,
        "admittedWorkflows": admitted_workflows.map(Ltx25ClipWorkflow::trainer_id),
        "maxAudioDelta": audio_max_delta,
        "elapsedMillis": started.elapsed().as_millis(),
        "peakAllocatorScope": "two consecutive prepares on one encoder, from first model weight load through second bundle write",
        "peakAllocatorBytes": peaks.active_bytes,
    });
    if let Some(reserved_bytes) = peaks.reserved_bytes {
        assert!(reserved_bytes >= peaks.active_bytes);
        evidence["peakAllocatorReservedBytes"] = serde_json::json!(reserved_bytes);
    }
    eprintln!("LTX-2.5 clip preparation evidence {evidence}");
    if let Some(artifacts) = std::env::var_os("MODEL_PROOF_OUTPUT_DIR") {
        let artifacts = PathBuf::from(artifacts);
        std::fs::write(
            artifacts.join("ltx25-clip-preparation.json"),
            serde_json::to_vec_pretty(&evidence).unwrap(),
        )
        .unwrap();
        std::fs::copy(&output, artifacts.join("ltx25-clip-baseline.safetensors")).unwrap();
        std::fs::copy(
            &altered_output,
            artifacts.join("ltx25-clip-altered-audio.safetensors"),
        )
        .unwrap();
    }
}
