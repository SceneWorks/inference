use super::*;
use crate::model::tests::tiny_reference;

pub(crate) fn tiny_files() -> ClosureFiles {
    let reference = tiny_reference();
    let config = reference["sheetsage2_config"].clone();
    let tensors = |bytes: &[u8]| {
        candle_audio::candle_core::safetensors::load_buffer(bytes, &Device::Cpu).unwrap()
    };
    ClosureFiles {
        mert_config: config["backbone_config"].clone(),
        sheetsage2_config: config,
        head: Weights::from_map(
            "tiny head",
            tensors(include_bytes!(
                "../../testdata/tiny/sheetsage2_head.safetensors"
            )),
        ),
        parent: Weights::from_map(
            "tiny parent",
            tensors(include_bytes!(
                "../../testdata/tiny/mert_parent.safetensors"
            )),
        ),
    }
}

/// Window settings that fit the tiny model's 1 s window (the defaults assume 300 s).
pub(crate) fn tiny_settings() -> TranscriptionSettings {
    TranscriptionSettings {
        overlap_seconds: 0.5,
        lookahead_seconds: 0.25,
        ..TranscriptionSettings::default()
    }
}

pub(crate) fn tiny_identity() -> ClosureIdentity {
    ClosureIdentity {
        sheetsage2: ["tiny".into(), "fixture".into(), "-".into(), "-".into()],
        mert: ["tiny".into(), "fixture".into(), "-".into(), "-".into()],
        ported_code_revision: crate::PORTED_CODE_REVISION.into(),
        tokenizer_fingerprint: String::new(),
        device: "cpu".into(),
    }
}

/// Unload is observable: the model is dropped (no reference survives), the process-wide live-model
/// count returns to where it was, and the receipt reports what was released.
///
/// Mutation that must fail: keep a clone of the `Arc` inside the transcriber (e.g. a cache), or
/// skip the `LIVE_MODELS` decrement in `Drop`.
#[test]
fn unload_releases_the_model_observably() {
    let _serial = crate::test_lock();
    let before = live_models();
    let transcriber = Transcriber::from_files(tiny_files(), tiny_identity(), &Device::Cpu).unwrap();
    assert_eq!(live_models(), before + 1);
    assert!(transcriber.model().parameter_bytes() > 0);
    let receipt = transcriber.unload();
    assert!(receipt.released);
    assert!(receipt.parameter_bytes > 0);
    assert_eq!(receipt.live_models_after, before);
    assert_eq!(live_models(), before);
}

/// End to end on the tiny real-architecture model, in CI: the provider window-plans the source,
/// encodes, decodes greedily under the grammar with the same window, stop time and token limit as
/// upstream's reference run, and builds a complete [`Transcription`] (stitching, every export, both
/// scores, octave evidence, review) from upstream's exact tokens.
///
/// Mutation that must fail: a token limit one below the decoder context (`max_len - 1`).
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn transcribe_reproduces_the_reference_and_builds_a_transcription() {
    let _serial = crate::test_lock();
    let transcriber = Transcriber::from_files(tiny_files(), tiny_identity(), &Device::Cpu).unwrap();
    let reference = crate::model::tests::tiny_reference();
    let tensors = candle_audio::candle_core::safetensors::load_buffer(
        include_bytes!("../../testdata/tiny/reference.safetensors"),
        &Device::Cpu,
    )
    .unwrap();
    let waveform = tensors["input.waveform"].to_vec1::<f32>().unwrap();
    let mut progress = Vec::new();
    let t = transcriber
        .transcribe(
            &SourceAudio::mono(waveform.clone()),
            &tiny_settings(),
            |p| {
                progress.push(p);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(
        progress[0],
        Progress::Encoding {
            window: 1,
            windows: 1
        }
    );
    assert_eq!(progress.last(), Some(&Progress::Notation));
    let expected: Vec<u32> = reference["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(t.stitched.records.len(), 1);
    assert_eq!(t.stitched.records[0].tokens, expected);
    assert_eq!(t.source.samples, waveform.len());
    assert_eq!(t.source.sample_rate, 1600);
    assert_eq!(t.audio(), waveform.as_slice());
    assert!(t.stitched.decoded.events.len() > 3);
    assert!(t.full.text("events.json").is_some());
    assert!(t.full.midi("transcription.mid").is_some());
    assert_eq!(
        t.closure.tokenizer_fingerprint,
        reference["tokenizer"]["fingerprint"]
    );
    transcriber.unload();

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::tests::transcribe_reproduces_the_reference_and_builds_a_transcription");
}

/// A generated sequence that does not decode is an error, never an empty transcription: the
/// upstream rule "an event must start with a sub-beat shift" is enforced when a window is accepted.
#[test]
fn undecodable_tokens_surface_as_an_error() {
    use crate::pipeline::Stitcher;
    let tokenizer = crate::tokenizer::Tokenizer::new(1.0, 100, None).unwrap();
    let mut stitcher = Stitcher::new(
        &tokenizer,
        &crate::tokenizer::FULL_TASK_PROMPTS,
        0.8,
        0.5,
        0.25,
        48,
    )
    .unwrap();
    let (mut tokens, prefix_len) = stitcher.prefix(0).unwrap();
    tokens.push(tokenizer.eighth_position.start);
    tokens.push(crate::tokenizer::EOS);
    let err = stitcher.accept(0, tokens, prefix_len).unwrap_err();
    assert!(err.to_string().contains("has no subbeat shift"), "{err}");
}

/// Cancellation through the progress callback stops the transcription with the caller's error.
#[test]
fn progress_can_cancel() {
    let _serial = crate::test_lock();
    let transcriber = Transcriber::from_files(tiny_files(), tiny_identity(), &Device::Cpu).unwrap();
    let err = transcriber
        .transcribe(
            &SourceAudio::mono(vec![0.1; 1200]),
            &tiny_settings(),
            |_| Err(Error::Request("cancelled".into())),
        )
        .unwrap_err();
    assert_eq!(err.to_string(), "request: cancelled");
    transcriber.unload();
}

#[test]
fn source_audio_is_validated_and_identified() {
    let short = SourceAudio::mono(vec![0.0; 1000]);
    assert!(short.prepare(None, 24_000, 1025).is_err());
    let mut nan = vec![0.0; 2000];
    nan[7] = f32::NAN;
    assert!(SourceAudio::mono(nan).prepare(None, 24_000, 1025).is_err());
    let (samples, identity) = SourceAudio::mono(vec![0.25; 48_000])
        .with_name("clip")
        .prepare(Some(1.5), 24_000, 1025)
        .unwrap();
    assert_eq!(samples.len(), 36_000);
    assert_eq!(identity.samples, 36_000);
    assert!(identity.conversion.contains("cropped to 1.5 s"));
    let mut hasher = Sha256::new();
    for s in &samples {
        hasher.update(s.to_le_bytes());
    }
    let expected: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(identity.sha256, expected);
    // Resampled sources must match the model rate.
    let stereo = SourceAudio::interleaved(&vec![0.1; 44_100 * 2], 44_100, 2).unwrap();
    assert_eq!(stereo.samples().len(), 24_000);
    assert!(stereo.prepare(None, 1_600, 65).is_err());
}

/// sc-27345: a source past the ceiling is refused uncropped, and `max_seconds` admits it.
#[test]
fn over_long_sources_are_refused_unless_cropped() {
    let rate = 100;
    let over = SourceAudio::mono(vec![
        0.25;
        (MAX_SOURCE_LENGTH_S as usize) * rate as usize + 1
    ]);
    let err = over.prepare(None, rate, 1).unwrap_err().to_string();
    assert!(err.contains("to crop it"), "{err}");
    assert!(over
        .prepare(Some(MAX_SOURCE_LENGTH_S + 10.0), rate, 1)
        .is_err());
    let (samples, identity) = over.prepare(Some(60.0), rate, 1).unwrap();
    assert_eq!(samples.len(), 6_000);
    assert!(identity.conversion.contains("cropped to 60 s"));
    let at_ceiling = SourceAudio::mono(vec![0.25; (MAX_SOURCE_LENGTH_S as usize) * rate as usize]);
    assert!(at_ceiling.prepare(None, rate, 1).is_ok());
}

/// The SheetSage2 config must pin the inventory's MERT parent.
#[test]
fn parent_pin_is_cross_checked() {
    let reference = tiny_reference();
    let mut config = reference["sheetsage2_config"].clone();
    check_parent_pin(&config).unwrap();
    config["base_model_sha256"] = serde_json::json!("0".repeat(64));
    assert!(check_parent_pin(&config).is_err());
}

/// The published component mapping names exactly the cover closure, every key resolves to a
/// licence row, and the derived provider terms are noncommercial.
///
/// Mutation that must fail: drop MERT from `PROVIDER_COMPONENTS`, or publish an Apache row.
#[test]
fn published_components_are_the_cover_closure_with_noncommercial_terms() {
    use candle_audio::gen_core::{provider_terms, LicenseTerm, LICENSE_FAMILIES};
    let keys: Vec<&str> = Closure::Cover
        .components()
        .iter()
        .map(|id| id.component().key)
        .collect();
    assert_eq!(PROVIDER_COMPONENTS[0].components, keys.as_slice());
    for key in &keys {
        assert!(
            COMPONENT_LICENSES.iter().any(|row| row.component == *key),
            "{key}"
        );
    }
    let terms = provider_terms(
        &PROVIDER_COMPONENTS[0],
        COMPONENT_LICENSES,
        LICENSE_FAMILIES,
    );
    assert!(
        terms.contains(&LicenseTerm::NonCommercialWeights),
        "{terms:?}"
    );
}

/// The CPU is accepted by the device check (and the tiny model loads on it — every test above).
#[test]
fn the_cpu_is_an_accepted_device() {
    check_device(&Device::Cpu).unwrap();
    assert_eq!(device_label(&Device::Cpu), "cpu");
    assert!(select_device(ExecutionMode::Cpu).unwrap().is_cpu());
}

/// Pure pricing & droppable speed-rung policy test (zero inference compute):
/// * optimized composition always drops GPU acceleration to [`ExecutionMode::Cpu`];
/// * tight GPU budget falls back cleanly to [`ExecutionMode::Cpu`];
/// * sufficient GPU budget engages [`ExecutionMode::AcceleratorOrCpu`].
#[test]
fn plan_execution_mode_drops_accelerator_in_optimized_composition_or_tight_budget() {
    let weights = 2_760_000_000u64;
    let est = estimate_pinned_window_memory(weights, 300);
    assert!(est.total_device_bytes() > weights);
    assert_eq!(est.device_bytes_for(&Device::Cpu), 0);
    assert_eq!(est.host_bytes_for(&Device::Cpu), est.total_device_bytes());
    assert_eq!(
        plan_execution_mode(&est, u64::MAX, true),
        ExecutionMode::Cpu,
        "optimized composition must exclude the droppable GPU rung"
    );
    assert_eq!(
        plan_execution_mode(&est, est.total_device_bytes() - 1, false),
        ExecutionMode::Cpu,
        "tight GPU budget must fall back cleanly to CPU"
    );
    assert_eq!(
        plan_execution_mode(&est, est.total_device_bytes(), false),
        ExecutionMode::AcceleratorOrCpu,
        "sufficient GPU budget should engage the droppable GPU rung"
    );
}

/// Pure memory-contract test (zero inference compute): pinned window memory estimate includes
/// dense weights, chunked MERT encoder working set, BART `StaticKvCache`, and cross-attention K/V,
/// clamps source duration to one 300 s window, and agrees with config-driven estimation.
#[test]
fn pinned_window_memory_estimate_matches_architecture_and_config_estimate() {
    let weights = 2_760_000_000u64;
    let full = estimate_pinned_window_memory(weights, 300);
    let longer = estimate_pinned_window_memory(weights, 900);
    assert_eq!(full, longer, "pricing must clamp to one 300 s window");
    // 6 layers * 8 heads * 64 head_dim * 5120 positions * 2 (K+V) * 4 bytes = 120 MiB
    assert_eq!(full.decoder_static_kv_bytes, 125_829_120);
    // 6 layers * 8 heads * 64 head_dim * 7500 frames * 2 (K+V) * 4 bytes
    assert_eq!(full.decoder_cross_kv_bytes, 184_320_000);
    assert_eq!(full.encoder_memory_bytes, 7_500 * 512 * 4);
    assert!(full.encoder_working_bytes > full.decoder_working_bytes());
    assert_eq!(full.peak_working_bytes(), full.encoder_working_bytes);

    let reference = tiny_reference();
    let cfg =
        crate::model::config::SheetSage2Config::from_json(&reference["sheetsage2_config"]).unwrap();
    let tiny_full = estimate_window_memory(&cfg, 1024, 1.0, cfg.max_output_seq_len);
    let tiny_half = estimate_window_memory(&cfg, 1024, 1.0, cfg.max_output_seq_len / 2);
    assert_eq!(
        tiny_full.decoder_static_kv_bytes,
        tiny_half.decoder_static_kv_bytes * 2
    );
}

/// Pure pricing test (zero inference compute): because `prepare_window` and
/// `transcribe_with_cancel` unconditionally zero-pad every active window to the fixed model
/// window (`PINNED_WINDOW_SECONDS = 300`, 7,500 frames), a short 10 s recording prices the exact
/// same full-window working set as a 300 s recording, so tight VRAM (3.2 GiB free with 2.76 GiB
/// weights) still drops cleanly to CPU; only zero / non-positive / non-finite durations yield 0
/// frames.
#[test]
fn short_clip_prices_full_padded_window_and_drops_to_cpu_under_tight_vram() {
    let weights = 2_760_000_000u64;
    let short_clip = estimate_pinned_window_memory(weights, 10);
    let full_window = estimate_pinned_window_memory(weights, 300);
    assert_eq!(
        short_clip, full_window,
        "10 s clip must price the full 300 s padded window working set"
    );

    let tight_vram_bytes: u64 = (3.2 * 1024.0 * 1024.0 * 1024.0) as u64; // 3.2 GiB
    assert!(
        short_clip.total_device_bytes() > tight_vram_bytes,
        "weights + full padded working set ({}) must exceed 3.2 GiB ({tight_vram_bytes})",
        short_clip.total_device_bytes()
    );
    assert_eq!(
        plan_execution_mode(&short_clip, tight_vram_bytes, false),
        ExecutionMode::Cpu,
        "short clip under tight 3.2 GiB VRAM must drop cleanly to CPU"
    );

    let zero_pinned = estimate_pinned_window_memory(weights, 0);
    assert_eq!(zero_pinned.encoder_working_bytes, 0);
    assert_eq!(zero_pinned.decoder_cross_kv_bytes, 0);
    assert_eq!(zero_pinned.encoder_memory_bytes, 0);

    let reference = tiny_reference();
    let cfg =
        crate::model::config::SheetSage2Config::from_json(&reference["sheetsage2_config"]).unwrap();
    let tiny_short = estimate_window_memory(&cfg, 1024, 0.1, cfg.max_output_seq_len);
    let tiny_full = estimate_window_memory(&cfg, 1024, 1.0, cfg.max_output_seq_len);
    assert_eq!(
        tiny_short, tiny_full,
        "config-driven short clip must price the full padded window"
    );
    for inactive in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        let est = estimate_window_memory(&cfg, 1024, inactive, cfg.max_output_seq_len);
        assert_eq!(est.encoder_working_bytes, 0, "duration {inactive:?}");
        assert_eq!(est.decoder_cross_kv_bytes, 0, "duration {inactive:?}");
        assert_eq!(est.encoder_memory_bytes, 0, "duration {inactive:?}");
    }
}

/// On CPU-only builds (no `cuda`/`metal` feature), `AcceleratorOrCpu` falls back cleanly to CPU
/// and explicit `Accelerator` fails with a typed `Error::Config`.
#[cfg(not(any(feature = "cuda", feature = "metal")))]
#[test]
fn select_device_without_gpu_feature_falls_back_or_refuses_explicit_accelerator() {
    assert!(select_device(ExecutionMode::AcceleratorOrCpu)
        .unwrap()
        .is_cpu());
    let err = select_device(ExecutionMode::Accelerator).unwrap_err();
    assert!(matches!(err, Error::Config(_)), "{err}");
}

/// OPT-21 / SW-7448: Metal is now accepted by `check_device` (via the CPU F64 GRN bridge in
/// `mert::Grn`), while [`ExecutionMode::Cpu`] keeps the droppable rung cleanly on CPU.
/// Creates a Metal device handle only; runs no Metal computation.
#[cfg(feature = "metal")]
#[test]
fn metal_device_is_accepted_and_droppable_cpu_mode_stays_on_cpu() {
    let metal = Device::new_metal(0).expect("a Metal device on a metal build");
    check_device(&metal).unwrap();
    assert_eq!(device_label(&metal), "metal");
    assert!(select_device(ExecutionMode::Cpu).unwrap().is_cpu());
    assert!(select_device(ExecutionMode::Accelerator)
        .unwrap()
        .is_metal());
    assert!(select_device(ExecutionMode::AcceleratorOrCpu)
        .unwrap()
        .is_metal());
    let est = estimate_pinned_window_memory(2_760_000_000, 300);
    assert_eq!(est.device_bytes_for(&metal), est.total_device_bytes());
    assert_eq!(est.host_bytes_for(&metal), 0);
}

/// OPT-21 / SW-7448: CUDA is accepted by `check_device` and [`ExecutionMode::Cpu`] stays on CPU
/// without touching the GPU. Runs no CUDA computation.
#[cfg(feature = "cuda")]
#[test]
fn cuda_device_is_accepted_and_droppable_cpu_mode_stays_on_cpu() {
    assert!(select_device(ExecutionMode::Cpu).unwrap().is_cpu());
    if let Ok(cuda) = Device::new_cuda(0) {
        check_device(&cuda).unwrap();
        assert_eq!(device_label(&cuda), "cuda");
        assert!(select_device(ExecutionMode::Accelerator).unwrap().is_cuda());
        let est = estimate_pinned_window_memory(2_760_000_000, 300);
        assert_eq!(est.device_bytes_for(&cuda), est.total_device_bytes());
        assert_eq!(est.host_bytes_for(&cuda), est.weight_bytes);
    }
}
