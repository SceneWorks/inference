//! Integration tests for SW-7020:
//! - E3 / XL-1: All 11 autoregressive & non-diffusion audio generator routes retain native
//!   token-generation / specialist drivers (`DenoiserKind::NonDiffusion`) and never route through
//!   a diffusion runner, while adopting shared runtime lifecycle contracts (`CancelFlag`,
//!   `Progress`, `LoadActivity`, `PreparedFilePins`).
//! - XL-2: All 5 LLM runtime contract axes (cancel, progress, load activity, weight source &
//!   residency, source pins) unify cleanly across `core-llm`, `gen-core`, `candle-llm`, and
//!   `candle-audio-yue` Stage-1/Stage-2 LLM loaders.
//! - XL-4: Public consumer compatibility surface (`ChatWorks`, `SceneWorks-Art`, `SceneWorks-mobile`).

use std::any::TypeId;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use candle_audio_catalog::core_llm;
use candle_audio_catalog::gen_core::{
    self, ArtifactSeal, CancelFlag, LoadPhase, LoadSpec, ModelBinding, OffloadPolicy, Progress,
    WeightsSource,
};
use candle_audio_catalog::providers::{
    candle_audio_chatterbox, candle_audio_chatterbox_ve, candle_audio_clap, candle_audio_kokoro,
    candle_audio_moss_tts, candle_audio_moss_tts_realtime, candle_audio_openvoice,
    candle_audio_sheetsage2, candle_audio_whisper, candle_audio_yue, candle_audio_yue2,
};

const AR_AND_NON_DIFFUSION_GENERATOR_IDS: [&str; 11] = [
    "kokoro_82m",
    "moss_tts_realtime",
    "chatterbox_tts",
    "moss_ttsd_v05",
    "yue_en_cot",
    "yue_en_icl",
    "yue_zh_cot",
    "yue_zh_icl",
    "yue_jp_kr_cot",
    "yue_jp_kr_icl",
    "yue2",
];

const NON_GENERATOR_AUDIO_PROVIDER_IDS: [&str; 5] = [
    "chatterbox_ve",
    "openvoice_v2",
    "whisper_base",
    "clap_htsat_unfused",
    "sheetsage2",
];

#[test]
fn ar_and_non_diffusion_audio_routes_retain_non_diffusion_drivers_and_specialist_kinds() {
    let registry = candle_audio_catalog::provider_registry().unwrap();
    let expected_ar: BTreeSet<&str> = AR_AND_NON_DIFFUSION_GENERATOR_IDS.into_iter().collect();

    // Check every AR/non-diffusion generator route record explicitly: denoiser MUST be NonDiffusion.
    let routes = [
        candle_audio_kokoro::model::route(),
        candle_audio_moss_tts_realtime::model::route(),
        candle_audio_chatterbox::model::route(),
        candle_audio_moss_tts::model::route(),
        candle_audio_yue::model::route_en_cot(),
        candle_audio_yue::model::route_en_icl(),
        candle_audio_yue::model::route_zh_cot(),
        candle_audio_yue::model::route_zh_icl(),
        candle_audio_yue::model::route_jp_kr_cot(),
        candle_audio_yue::model::route_jp_kr_icl(),
        candle_audio_yue2::provider::route(),
    ];
    let mut seen = BTreeSet::new();
    for route in &routes {
        assert!(
            matches!(route.structure.denoiser, ModelBinding::NonDiffusion { .. }),
            "route `{}` must retain its native non-diffusion / AR driver, never a diffusion runner (got {:?})",
            route.route_id,
            route.structure.denoiser
        );
        seen.insert(route.route_id);
    }
    assert_eq!(seen, expected_ar);

    // Confirm every specialist non-generator audio provider retains its native provider kind.
    let mut non_gen_seen = BTreeSet::new();
    for r in registry.voice_embedders() {
        non_gen_seen.insert((r.descriptor)().id);
    }
    for r in registry.audio_transforms() {
        non_gen_seen.insert((r.descriptor)().id);
    }
    for r in registry.transcribers() {
        non_gen_seen.insert((r.descriptor)().id);
    }
    for r in registry.audio_embedders() {
        non_gen_seen.insert((r.descriptor)().id);
    }
    for id in candle_audio_catalog::CRATE_API_PROVIDERS {
        non_gen_seen.insert(*id);
    }
    let expected_non_gen: BTreeSet<&str> = NON_GENERATOR_AUDIO_PROVIDER_IDS.into_iter().collect();
    assert_eq!(non_gen_seen, expected_non_gen);
}

#[test]
fn xl2_five_axes_unify_core_llm_gen_core_and_candle_llm() {
    // Axis 1: CancelFlag is ONE canonical type across gen-core and core-llm.
    assert_eq!(
        TypeId::of::<CancelFlag>(),
        TypeId::of::<core_llm::CancelFlag>()
    );
    let flag = CancelFlag::new();
    let llm_flag: core_llm::CancelFlag = flag.to_llm();
    assert!(Arc::ptr_eq(flag.as_arc(), llm_flag.as_arc()));
    flag.cancel();
    assert!(llm_flag.is_cancelled());
    llm_flag.reset();
    assert!(!flag.is_cancelled());

    // Axis 2: LoadPhase is ONE canonical type + UnifiedProgressSink & bridge preserve boundaries.
    assert_eq!(
        TypeId::of::<LoadPhase>(),
        TypeId::of::<core_llm::LoadPhase>()
    );
    let progress_events = Arc::new(Mutex::new(Vec::new()));
    let p_out = Arc::clone(&progress_events);
    let observer = gen_core::runtime::generation_progress_observer_for(move |ev| {
        p_out.lock().unwrap().push(ev);
    });
    let llm_req = core_llm::TextLlmRequest {
        progress: Some(observer),
        ..Default::default()
    };
    {
        let _guard = llm_req.install_progress();
        {
            let _enc =
                core_llm::GenerationProgressScope::enter(core_llm::GenerationPhase::EncodingPrompt);
        }
        core_llm::report_generation_phase(core_llm::GenerationPhase::Generating);
    }
    assert_eq!(
        *progress_events.lock().unwrap(),
        vec![
            Progress::Loading(LoadPhase::EncodingPrompt),
            Progress::PromptEncodingComplete,
            Progress::Decoding,
        ]
    );

    // Axis 4: WeightsSource and OffloadPolicy are ONE canonical type across gen-core and core-llm.
    assert_eq!(
        TypeId::of::<WeightsSource>(),
        TypeId::of::<core_llm::WeightsSource>()
    );
    assert_eq!(
        TypeId::of::<OffloadPolicy>(),
        TypeId::of::<core_llm::OffloadPolicy>()
    );

    // Axis 3 & 5: LoadActivity emission on tiny safetensors + ArtifactSeal/PreparedFilePins bridge.
    let dir = tempfile::tempdir().unwrap();
    let weights_path = dir.path().join("model.safetensors");
    let dev = candle_audio_catalog::audio::candle_core::Device::Cpu;
    let t = candle_audio_catalog::audio::candle_core::Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0],
        (2, 2),
        &dev,
    )
    .unwrap();
    let mut map = HashMap::new();
    map.insert("w".to_string(), t);
    candle_audio_catalog::audio::candle_core::safetensors::save(&map, &weights_path).unwrap();
    let expected_bytes = std::fs::metadata(&weights_path).unwrap().len();

    let io_events = Arc::new(Mutex::new(Vec::new()));
    let io_out = Arc::clone(&io_events);
    let _io_obs = core_llm::LoadActivityObserver::new(move |ev| {
        io_out.lock().unwrap().push(ev);
    });
    let loaded = candle_llm::primitives::Weights::from_file(&weights_path, &dev).unwrap();
    assert!(loaded.contains("w"));
    assert!(
        io_events.lock().unwrap().iter().flatten().any(|a| {
            a.phase == core_llm::LoadActivityPhase::Loading
                && a.bytes_read > 0
                && a.component_total_bytes == Some(expected_bytes)
        }),
        "candle-llm safetensors load must emit LoadActivity with component_total_bytes"
    );

    let seal = ArtifactSeal::pin(&weights_path).unwrap();
    let mut gen_spec = LoadSpec::new(WeightsSource::File(weights_path.clone()));
    gen_spec.prepare_file_sources().unwrap();
    let llm_spec =
        core_llm::LoadSpec::from_weights_source(WeightsSource::File(weights_path.clone()))
            .with_source_seal(seal.to_llm_seal())
            .with_prepared_pins(gen_spec.prepared_file_pins().to_llm_pins());
    assert!(llm_spec.verify_source_pins().is_ok());

    // Tamper the pinned file -> candle-llm LlamaProvider::load refuses BEFORE reading weights.
    std::fs::write(&weights_path, b"tampered-bytes").unwrap();
    assert!(matches!(
        candle_llm::LlamaProvider::load(&llm_spec),
        Err(core_llm::Error::Unsupported(_))
    ));
}

#[test]
fn ar_and_non_diffusion_audio_providers_enforce_prepared_file_pins_and_unified_cancel() {
    let dir = tempfile::tempdir().unwrap();
    let weights_file = dir.path().join("weights.safetensors");
    std::fs::write(&weights_file, b"original-audio-weights").unwrap();
    let seal = ArtifactSeal::pin(&weights_file).unwrap();

    // Build an intentionally prepared but UNFINALIZED LoadSpec for single-file chatterbox_ve,
    // plus a prepared & finalized spec whose pinned file is tampered before load.
    let unfinalized_ve = LoadSpec::new(WeightsSource::File(weights_file.clone()))
        .with_prepared_file_pin(&weights_file, seal.clone())
        .unwrap();
    assert!(
        matches!(
            candle_audio_chatterbox_ve::load(&unfinalized_ve),
            Err(gen_core::Error::Unsupported(_))
        ),
        "chatterbox_ve must refuse unfinalized PreparedFilePins"
    );

    let mut prepared_ve = LoadSpec::new(WeightsSource::File(weights_file.clone()));
    prepared_ve.prepare_file_sources().unwrap();
    std::fs::write(&weights_file, b"tampered-audio-weights-modified").unwrap();
    assert!(
        matches!(
            candle_audio_chatterbox_ve::load(&prepared_ve),
            Err(gen_core::Error::Unsupported(_))
        ),
        "chatterbox_ve must refuse tampered PreparedFilePins"
    );

    // Every directory-based AR / non-diffusion audio provider refuses a tampered prepared pin
    // attached to a configured file component before touching model payloads.
    let tamper_file = dir.path().join("component.safetensors");
    std::fs::write(&tamper_file, b"original-component").unwrap();
    let make_tampered_dir_spec = |component_key: &str| {
        std::fs::write(&tamper_file, b"original-component").unwrap();
        let mut spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()))
            .with_component(component_key, WeightsSource::File(tamper_file.clone()));
        spec.prepare_file_sources().unwrap();
        std::fs::write(&tamper_file, b"tampered-component-bytes").unwrap();
        spec
    };

    assert!(matches!(
        candle_audio_kokoro::load(&make_tampered_dir_spec("extra")),
        Err(gen_core::Error::Unsupported(_))
    ));
    assert!(matches!(
        candle_audio_chatterbox::load(&make_tampered_dir_spec("perth")),
        Err(gen_core::Error::Unsupported(_))
    ));
    assert!(matches!(
        candle_audio_moss_tts::load(&make_tampered_dir_spec("codec")),
        Err(gen_core::Error::Unsupported(_))
    ));
    assert!(matches!(
        candle_audio_moss_tts_realtime::load(&make_tampered_dir_spec("codec")),
        Err(gen_core::Error::Unsupported(_))
    ));
    assert!(matches!(
        candle_audio_yue::model::load_en_cot(&make_tampered_dir_spec("stage2")),
        Err(gen_core::Error::Unsupported(_))
    ));
    assert!(matches!(
        candle_audio_yue2::provider::load(&make_tampered_dir_spec("vae")),
        Err(gen_core::Error::Unsupported(_))
    ));
    assert!(matches!(
        candle_audio_openvoice::load(&make_tampered_dir_spec("extra")),
        Err(gen_core::Error::Unsupported(_))
    ));
    assert!(matches!(
        candle_audio_whisper::load(&make_tampered_dir_spec("extra")),
        Err(gen_core::Error::Unsupported(_))
    ));
    assert!(matches!(
        candle_audio_clap::load(&make_tampered_dir_spec("extra")),
        Err(gen_core::Error::Unsupported(_))
    ));

    // SheetSage2 exposes cooperative unified CancelFlag hooks on both load and transcribe.
    let _load_with_cancel: fn(
        &candle_audio_yue2::VerifiedClosure,
        &candle_audio_catalog::audio::candle_core::Device,
        &CancelFlag,
    ) -> Result<
        candle_audio_sheetsage2::provider::Transcriber,
        candle_audio_sheetsage2::Error,
    > = candle_audio_sheetsage2::provider::Transcriber::load_with_cancel;
    let _canceled_variant = candle_audio_sheetsage2::Error::Canceled;
}

#[test]
fn yue_stage1_and_stage2_propagate_unified_cancel_and_weights_source_to_candle_llm() {
    let dir = tempfile::tempdir().unwrap();
    let cancel = CancelFlag::new();
    let spec = candle_audio_yue::snapshot::lm_load_spec_with_cancel(
        dir.path(),
        None,
        Some(cancel.clone()),
    );
    assert_eq!(
        spec.resolved_weights_source(),
        WeightsSource::Dir(dir.path().to_path_buf())
    );
    assert!(Arc::ptr_eq(
        spec.cancel.as_ref().unwrap().as_arc(),
        cancel.as_arc()
    ));

    // Pre-tripped unified CancelFlag aborts both YuE stage-1 and stage-2 candle-llm loads with
    // typed `gen_core::Error::Canceled` before reading config/weights.
    cancel.cancel();
    let s1 = candle_audio_yue::stage1::Stage1Lm::load_with_cancel(
        dir.path(),
        None,
        Some(cancel.clone()),
    );
    assert!(
        matches!(s1, Err(gen_core::Error::Canceled)),
        "expected Canceled from Stage1Lm::load_with_cancel, got {s1:?}"
    );
    let s2 = candle_audio_yue::stage2::CandleStage2Lm::load_with_cancel(
        dir.path(),
        None,
        Some(cancel.clone()),
    );
    assert!(
        matches!(s2, Err(gen_core::Error::Canceled)),
        "expected Canceled from CandleStage2Lm::load_with_cancel, got {s2:?}"
    );
}
