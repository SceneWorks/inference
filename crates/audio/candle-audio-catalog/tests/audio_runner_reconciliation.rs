//! Weights-free reconciliation tests for `SW-7019` (ENG-14: Adopt the runner for diffusion and
//! flow audio).
//!
//! Verifies, with **zero inference compute** (metadata, pre-load plan compilation, and pure-closure
//! mock runner traces only):
//! 1. All 21 registered audio generator routes partition cleanly into the 10 runner-backed
//!    diffusion/flow routes (`has_render_plan == true`, non-empty `samplers`, `FamilyModel`) and
//!    the 11 non-diffusion/AR routes (`has_render_plan == false`, `ModelBinding::NonDiffusion`),
//!    reconciling both `ProviderRegistry` and `sga.capabilities/2` (`ExportedRouteV2`).
//! 2. Every one of the 10 runner-backed routes compiles a valid pre-load [`RenderPlan`] with
//!    accurate schedules, exact step/evaluation/noise-draw/duration pricing, and strict request,
//!    conditioning, and load bindings.
//! 3. Driving [`candle_audio::runner::run_audio_render_plan`] and [`candle_audio::runner::run_flow_euler`]
//!    with a lightweight mock closure observes `MemoryPhase` transitions, monotone [`Progress`]
//!    events, typed [`GenerationOutput::Audio`] output, reconciled `audio_runner` execution report
//!    metadata, zero-step SA3 short-circuit phase skipping, and responsive mid-loop cancellation.

use std::collections::BTreeSet;
use std::path::PathBuf;

use candle_audio_catalog::audio::runner::{
    run_audio_render_plan, run_flow_euler, FlowMatchSchedule,
};
use candle_audio_catalog::gen_core::export::ExportedRouteV2;
use candle_audio_catalog::gen_core::render::RenderPhaseIdentity;
use candle_audio_catalog::gen_core::{
    self, AudioEditMode, AudioParams, AudioScheduleDirection, AudioTrack, CancelFlag, Conditioning,
    Error, GenerationOutput, GenerationRequest, Image, LoadPhase, LoadSpec, MemoryPhase,
    ModelBinding, PhaseObserver, Progress, RenderLoadBinding, TimeRegion, WeightsSource,
};
use candle_audio_catalog::providers::{
    candle_audio_acestep, candle_audio_mmaudio, candle_audio_moss_sfx, candle_audio_stable_audio_3,
};

const EXPECTED_DIFFUSION_FLOW_ROUTES: &[&str] = &[
    "moss_sfx_v2",
    "acestep_v15_turbo",
    "stable_audio_3_small_music",
    "stable_audio_3_small_sfx",
    "stable_audio_3_medium",
    "stable_audio_3_small_music_base",
    "stable_audio_3_small_sfx_base",
    "stable_audio_3_medium_base",
    "mmaudio_small_16k",
    "mmaudio_large_44k",
];

const EXPECTED_NON_DIFFUSION_ROUTES: &[&str] = &[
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

fn dummy_spec(id: &str) -> LoadSpec {
    LoadSpec::new(WeightsSource::Dir(PathBuf::from(format!("/models/{id}"))))
}

fn text_request(prompt: &str) -> GenerationRequest {
    GenerationRequest {
        prompt: prompt.into(),
        ..Default::default()
    }
}

fn synthetic_video_sync_request(prompt: &str, frames: usize, fps: u32) -> GenerationRequest {
    let mut req = text_request(prompt);
    req.fps = Some(fps);
    req.seed = Some(42);
    let clip: Vec<Image> = (0..frames)
        .map(|i| Image {
            width: 2,
            height: 2,
            pixels: vec![(i as u8).wrapping_mul(17); 2 * 2 * 3],
        })
        .collect();
    req.conditioning
        .push(Conditioning::VideoSync { frames: clip });
    req
}

fn synthetic_stereo_track(sample_rate: u32, duration_secs: f32) -> AudioTrack {
    let frames = (sample_rate as f32 * duration_secs).round() as usize;
    AudioTrack {
        samples: vec![0.125; frames * 2],
        sample_rate,
        channels: 2,
        stems: Vec::new(),
    }
}

#[derive(Default)]
struct RecordingPhaseObserver {
    events: Vec<(String, MemoryPhase)>,
}

impl PhaseObserver for RecordingPhaseObserver {
    fn on_enter_phase(
        &mut self,
        phase: MemoryPhase,
        _id: &RenderPhaseIdentity,
    ) -> gen_core::Result<()> {
        self.events.push(("enter".into(), phase));
        Ok(())
    }

    fn on_leave_phase(&mut self, phase: MemoryPhase) -> gen_core::Result<()> {
        self.events.push(("leave".into(), phase));
        Ok(())
    }
}

#[test]
fn audio_registry_partitions_diffusion_flow_vs_non_diffusion_routes() {
    let registry = candle_audio_catalog::provider_registry().expect("audio provider registry");
    let routes = registry.route_records();
    assert_eq!(
        routes.len(),
        EXPECTED_DIFFUSION_FLOW_ROUTES.len() + EXPECTED_NON_DIFFUSION_ROUTES.len(),
        "expected exactly 21 registered audio generator routes"
    );

    let expected_diffusion: BTreeSet<&str> =
        EXPECTED_DIFFUSION_FLOW_ROUTES.iter().copied().collect();
    let expected_non_diffusion: BTreeSet<&str> =
        EXPECTED_NON_DIFFUSION_ROUTES.iter().copied().collect();

    let mut seen_diffusion = BTreeSet::new();
    let mut seen_non_diffusion = BTreeSet::new();

    for route in routes {
        let exported = ExportedRouteV2::from_route_record(route, Some(&registry), false);
        assert_eq!(exported.route_id, route.route_id);
        assert_eq!(exported.modality, "audio");

        if expected_diffusion.contains(route.route_id) {
            seen_diffusion.insert(route.route_id);
            assert!(
                route.bindings.render_plan.is_some(),
                "{}: diffusion/flow route must bind a RenderPlan compiler",
                route.route_id
            );
            assert!(
                registry.render_plan_registration(route.route_id).is_some(),
                "{}: diffusion/flow route must expose RenderPlanRegistration in ProviderRegistry",
                route.route_id
            );
            assert!(
                matches!(route.structure.denoiser, ModelBinding::FamilyModel(_)),
                "{}: diffusion/flow route must declare a FamilyModel denoiser",
                route.route_id
            );
            assert!(
                !route.structure.sampling.samplers.is_empty(),
                "{}: diffusion/flow route must declare real samplers",
                route.route_id
            );
            assert!(
                exported.memory.has_render_plan,
                "{}: sga.capabilities/2 export must report has_render_plan=true",
                route.route_id
            );
            let expected_solvers: Vec<String> = route
                .structure
                .sampling
                .samplers
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
            assert_eq!(
                exported.solvers, expected_solvers,
                "{}: exported solvers must match registered samplers",
                route.route_id
            );
        } else {
            seen_non_diffusion.insert(route.route_id);
            assert!(
                route.bindings.render_plan.is_none(),
                "{}: non-diffusion route must not register a diffusion RenderPlan",
                route.route_id
            );
            assert!(
                registry.render_plan_registration(route.route_id).is_none(),
                "{}: non-diffusion route must not appear in render_plan_registration",
                route.route_id
            );
            assert!(
                matches!(route.structure.denoiser, ModelBinding::NonDiffusion { .. }),
                "{}: non-diffusion route must keep ModelBinding::NonDiffusion",
                route.route_id
            );
            assert!(
                !exported.memory.has_render_plan,
                "{}: sga.capabilities/2 export must report has_render_plan=false",
                route.route_id
            );
        }
    }

    assert_eq!(seen_diffusion, expected_diffusion);
    assert_eq!(seen_non_diffusion, expected_non_diffusion);
}

#[test]
fn all_ten_diffusion_flow_audio_routes_compile_valid_render_plans_and_reconcile_pricing() {
    let registry = candle_audio_catalog::provider_registry().expect("audio provider registry");

    // 1. MOSS-SoundEffect v2 (`moss_sfx_v2`)
    {
        let spec = dummy_spec(candle_audio_moss_sfx::MODEL_ID);
        let mut req = text_request("rain hitting a tin roof");
        req.seed = Some(7);
        req.audio = Some(AudioParams {
            target_duration: Some(6.0),
            ..Default::default()
        });
        let plan = registry
            .compile_render_plan(candle_audio_moss_sfx::MODEL_ID, &spec, &req)
            .expect("moss_sfx_v2 compile")
            .expect("moss_sfx_v2 plan");
        assert!(plan.is_audio());
        assert_eq!(plan.sampler(), "flow-match-euler");
        assert_eq!(plan.executed_steps(), 100);
        let pass = plan.audio_pass().expect("audio pass");
        assert_eq!(pass.direction, AudioScheduleDirection::Descending);
        assert_eq!(pass.sigmas.len(), 101);
        assert!((pass.sigmas[0] - 1.0).abs() < 1e-6);
        assert_eq!(pass.sigmas[100], 0.0);
        assert_eq!(pass.stream.sample_rate, 48_000);
        assert_eq!(pass.stream.channels, 1);
        assert_eq!(pass.stream.output_duration_secs, 6.0);
        assert_eq!(pass.stream.denoised_duration_secs, 30.0);
        assert_eq!(pass.pricing.cfg_branches, 2);
        assert_eq!(pass.pricing.model_evaluations, 200);

        // CFG disabled -> 1 branch
        req.guidance = Some(1.0);
        req.steps = Some(12);
        req.scheduler_shift = Some(3.0);
        let no_cfg = registry
            .compile_render_plan(candle_audio_moss_sfx::MODEL_ID, &spec, &req)
            .expect("moss_sfx_v2 no-cfg")
            .expect("plan");
        let pricing = no_cfg.audio_pricing().expect("pricing");
        assert_eq!(pricing.executed_steps, 12);
        assert_eq!(pricing.cfg_branches, 1);
        assert_eq!(pricing.model_evaluations, 12);
    }

    // 2. ACE-Step v1.5 Turbo (`acestep_v15_turbo`) — text2music, inpaint, extend, and cover
    {
        let spec = dummy_spec(candle_audio_acestep::MODEL_ID);
        let mut req = text_request("upbeat synthwave track");
        req.seed = Some(11);
        req.audio = Some(AudioParams {
            target_duration: Some(8.0),
            ..Default::default()
        });
        let plan = registry
            .compile_render_plan(candle_audio_acestep::MODEL_ID, &spec, &req)
            .expect("acestep compile")
            .expect("plan");
        assert!(plan.is_audio());
        assert_eq!(plan.sampler(), "flow-match-euler");
        assert_eq!(plan.executed_steps(), 8);
        let pass = plan.audio_pass().expect("audio pass");
        assert_eq!(pass.direction, AudioScheduleDirection::Descending);
        assert_eq!(pass.sigmas.len(), 9);
        assert_eq!(pass.stream.sample_rate, 48_000);
        assert_eq!(pass.stream.channels, 2);
        assert_eq!(pass.pricing.cfg_branches, 1);
        assert_eq!(pass.pricing.model_evaluations, 8);

        // Cover mode forces COVER_SFT_STEPS (24) steps cleanly
        let mut cover_req = text_request("acoustic folk cover");
        cover_req.seed = Some(12);
        cover_req.conditioning.push(Conditioning::AudioEdit {
            audio: synthetic_stereo_track(48_000, 4.0),
            mode: AudioEditMode::Cover,
            region: None,
            strength: Some(0.8),
        });
        let cover_plan = registry
            .compile_render_plan(candle_audio_acestep::MODEL_ID, &spec, &cover_req)
            .expect("acestep cover compile")
            .expect("plan");
        assert_eq!(cover_plan.executed_steps(), 24);
        assert_eq!(cover_plan.sigmas().len(), 25);
        assert_eq!(cover_plan.audio_pricing().unwrap().model_evaluations, 24);

        // Extend mode scales denoised/output duration to region end
        let mut extend_req = text_request("continue the melody");
        extend_req.seed = Some(13);
        extend_req.conditioning.push(Conditioning::AudioEdit {
            audio: synthetic_stereo_track(48_000, 4.0),
            mode: AudioEditMode::Extend,
            region: Some(TimeRegion {
                start_secs: 4.0,
                end_secs: Some(10.0),
            }),
            strength: None,
        });
        let extend_plan = registry
            .compile_render_plan(candle_audio_acestep::MODEL_ID, &spec, &extend_req)
            .expect("acestep extend compile")
            .expect("plan");
        assert!(extend_plan.audio_stream().unwrap().output_duration_secs >= 9.9);
    }

    // 3..8. All six Stable Audio 3 routes (`stable_audio_3_*`)
    for variant in candle_audio_stable_audio_3::model::Variant::ALL {
        let id = variant.model_id();
        let spec = dummy_spec(id);
        let mut req = text_request("warm analog pad with gentle pulse");
        req.seed = Some(99);
        req.audio = Some(AudioParams {
            target_duration: Some(10.0),
            ..Default::default()
        });
        let plan = registry
            .compile_render_plan(id, &spec, &req)
            .unwrap_or_else(|e| panic!("{id}: compile failed: {e}"))
            .expect("sa3 plan");
        assert!(plan.is_audio());
        let pass = plan.audio_pass().expect("audio pass");
        assert_eq!(pass.direction, AudioScheduleDirection::Descending);
        assert_eq!(pass.stream.sample_rate, 44_100);
        assert_eq!(pass.stream.channels, 2);
        assert_eq!(pass.stream.output_duration_secs, 10.0);

        // Reconcile against SA3 SamplerResourceEstimate
        let expected_est = candle_audio_stable_audio_3::sampler::resource_estimate(
            variant.recommended_sampler(),
            variant.default_steps(),
            1,
            256 * pass.stream.latent_frames,
        )
        .expect("resource_estimate");
        let expected_cfg_branches = if variant.default_guidance() == 1.0 {
            1
        } else {
            2
        };
        assert_eq!(pass.pricing.executed_steps, variant.default_steps());
        assert_eq!(pass.pricing.cfg_branches, expected_cfg_branches);
        assert_eq!(
            pass.pricing.model_evaluations,
            expected_est.model_calls * expected_cfg_branches as usize
        );
        assert_eq!(
            pass.pricing.stochastic_noise_draws,
            1 + expected_est.full_latent_noise_draws
        );
        assert_eq!(
            pass.pricing.total_host_to_device_elements,
            expected_est.total_host_to_device_elements
        );
        if variant.is_base() {
            assert_eq!(plan.sampler(), "euler");
            assert_eq!(pass.pricing.executed_steps, 50);
            assert_eq!(pass.pricing.cfg_branches, 2);
            assert_eq!(pass.pricing.model_evaluations, 100);
            assert_eq!(pass.pricing.stochastic_noise_draws, 1);
        } else {
            assert_eq!(plan.sampler(), "pingpong");
            assert_eq!(pass.pricing.executed_steps, 8);
            assert_eq!(pass.pricing.cfg_branches, 1);
            assert_eq!(pass.pricing.model_evaluations, 8);
            assert_eq!(pass.pricing.stochastic_noise_draws, 9);
        }
    }

    // SA3 RK4 / DPM++ / ReferenceAudio partial strength / strength=1.0 zero-step short circuit /
    // Multi-region AudioEditRegions
    {
        let id = candle_audio_stable_audio_3::MODEL_ID;
        let spec = dummy_spec(id);

        // RK4 -> 4 DiT calls per step * 2 CFG branches = 8 model evals/step
        let mut rk4_req = text_request("orchestral hit");
        rk4_req.seed = Some(5);
        rk4_req.sampler = Some("rk4".into());
        rk4_req.steps = Some(6);
        rk4_req.guidance = Some(5.0);
        rk4_req.audio = Some(AudioParams {
            target_duration: Some(4.0),
            ..Default::default()
        });
        let rk4_plan = registry
            .compile_render_plan(id, &spec, &rk4_req)
            .expect("sa3 rk4")
            .expect("plan");
        let rk4_pricing = rk4_plan.audio_pricing().unwrap();
        assert_eq!(rk4_plan.sampler(), "rk4");
        assert_eq!(rk4_pricing.executed_steps, 6);
        assert_eq!(rk4_pricing.cfg_branches, 2);
        assert_eq!(rk4_pricing.model_evaluations, 48);
        assert_eq!(rk4_pricing.stochastic_noise_draws, 1);

        // ReferenceAudio partial strength (retention = 0.4 -> init noise level = 0.6)
        let mut ref_req = text_request("restyle guitar");
        ref_req.seed = Some(6);
        ref_req.audio = Some(AudioParams {
            target_duration: Some(4.0),
            ..Default::default()
        });
        ref_req.conditioning.push(Conditioning::ReferenceAudio {
            audio: synthetic_stereo_track(44_100, 4.0),
            strength: Some(0.4),
        });
        let ref_plan = registry
            .compile_render_plan(id, &spec, &ref_req)
            .expect("sa3 ref")
            .expect("plan");
        assert!((ref_plan.sigmas()[0] - 0.6).abs() < 1e-6);
        assert_eq!(ref_plan.executed_steps(), 8);

        // ReferenceAudio retention = 1.0 -> init noise level = 0.0 -> zero-step no-DiT short circuit
        let mut zero_req = text_request("preserve source exactly");
        zero_req.seed = Some(7);
        zero_req.audio = Some(AudioParams {
            target_duration: Some(4.0),
            ..Default::default()
        });
        zero_req.conditioning.push(Conditioning::ReferenceAudio {
            audio: synthetic_stereo_track(44_100, 4.0),
            strength: Some(1.0),
        });
        let zero_plan = registry
            .compile_render_plan(id, &spec, &zero_req)
            .expect("sa3 zero-step")
            .expect("plan");
        assert_eq!(zero_plan.executed_steps(), 0);
        assert_eq!(zero_plan.sigmas(), &[0.0]);
        assert_eq!(zero_plan.audio_pricing().unwrap().model_evaluations, 0);

        // Multi-region AudioEditRegions
        let mut edit_req = text_request("replace two drum fills");
        edit_req.seed = Some(8);
        edit_req.conditioning.push(Conditioning::AudioEditRegions {
            audio: synthetic_stereo_track(44_100, 6.0),
            mode: AudioEditMode::Inpaint,
            regions: vec![
                TimeRegion {
                    start_secs: 1.0,
                    end_secs: Some(2.0),
                },
                TimeRegion {
                    start_secs: 4.0,
                    end_secs: Some(5.0),
                },
            ],
            strength: None,
        });
        let edit_plan = registry
            .compile_render_plan(id, &spec, &edit_req)
            .expect("sa3 multi-region edit")
            .expect("plan");
        assert!((edit_plan.audio_stream().unwrap().output_duration_secs - 6.0).abs() < 1e-4);
    }

    // 9..10. Both MMAudio routes (`mmaudio_small_16k`, `mmaudio_large_44k`)
    for (id, expected_rate) in [
        (candle_audio_mmaudio::generator::MODEL_ID, 16_000u32),
        (candle_audio_mmaudio::generator_44k::MODEL_ID, 44_100u32),
    ] {
        let spec = dummy_spec(id);
        let mut req = synthetic_video_sync_request("footsteps on gravel", 4, 2);
        let plan = registry
            .compile_render_plan(id, &spec, &req)
            .unwrap_or_else(|e| panic!("{id}: compile failed: {e}"))
            .expect("mmaudio plan");
        assert!(plan.is_audio());
        assert_eq!(plan.sampler(), "mmaudio-euler");
        let pass = plan.audio_pass().expect("audio pass");
        assert_eq!(pass.direction, AudioScheduleDirection::Ascending);
        assert_eq!(pass.pricing.executed_steps, 25);
        assert_eq!(pass.sigmas.len(), 26);
        assert_eq!(pass.sigmas[0], 0.0);
        assert!((pass.sigmas[25] - 1.0).abs() < 1e-6);
        assert_eq!(pass.stream.sample_rate, expected_rate);
        assert_eq!(pass.stream.channels, 1);
        assert_eq!(pass.stream.output_duration_secs, 2.0);
        assert_eq!(pass.pricing.cfg_branches, 2);
        assert_eq!(pass.pricing.model_evaluations, 50);

        // CFG < 1.0 disables uncond branch
        req.guidance = Some(0.5);
        req.steps = Some(10);
        let no_cfg = registry
            .compile_render_plan(id, &spec, &req)
            .expect("mmaudio no-cfg")
            .expect("plan");
        assert_eq!(no_cfg.audio_pricing().unwrap().cfg_branches, 1);
        assert_eq!(no_cfg.audio_pricing().unwrap().model_evaluations, 10);
    }
}

#[test]
fn audio_render_plans_enforce_request_conditioning_and_load_bindings() {
    let registry = candle_audio_catalog::provider_registry().expect("audio provider registry");

    // Test load binding + prompt/steps/seed/conditioning drift on MMAudio
    let id = candle_audio_mmaudio::generator::MODEL_ID;
    let desc = candle_audio_mmaudio::generator::descriptor();
    let spec = dummy_spec(id);
    let req = synthetic_video_sync_request("waves on beach", 4, 2);
    let plan = registry
        .compile_render_plan(id, &spec, &req)
        .expect("compile")
        .expect("plan");

    plan.check_request(&desc, &req)
        .expect("unchanged request matches plan");
    plan.check_load(&RenderLoadBinding::from_spec(&spec))
        .expect("unchanged load matches plan");

    // Mutated load spec fails
    let other_spec = dummy_spec("other_model_dir");
    assert!(plan
        .check_load(&RenderLoadBinding::from_spec(&other_spec))
        .is_err());

    // Mutated prompt fails
    let mut bad_prompt = req.clone();
    bad_prompt.prompt = "thunderstorm".into();
    assert!(plan.check_request(&desc, &bad_prompt).is_err());

    // Mutated VideoSync frame bytes fail (SHA-256 binding)
    let mut bad_frame = req.clone();
    if let Conditioning::VideoSync { frames } = &mut bad_frame.conditioning[0] {
        frames[0].pixels[0] ^= 0xff;
    }
    assert!(plan.check_request(&desc, &bad_frame).is_err());

    // Test ReferenceAudio PCM drift on SA3
    let sa3_id = candle_audio_stable_audio_3::MODEL_ID;
    let sa3_desc = candle_audio_stable_audio_3::descriptor();
    let sa3_spec = dummy_spec(sa3_id);
    let mut sa3_req = text_request("restyle piano");
    sa3_req.seed = Some(77);
    sa3_req.audio = Some(AudioParams {
        target_duration: Some(3.0),
        ..Default::default()
    });
    sa3_req.conditioning.push(Conditioning::ReferenceAudio {
        audio: synthetic_stereo_track(44_100, 3.0),
        strength: Some(0.25),
    });
    let sa3_plan = registry
        .compile_render_plan(sa3_id, &sa3_spec, &sa3_req)
        .expect("sa3 compile")
        .expect("plan");
    sa3_plan
        .check_request(&sa3_desc, &sa3_req)
        .expect("unchanged SA3 request matches");
    let mut mutated_pcm = sa3_req.clone();
    if let Conditioning::ReferenceAudio { audio, .. } = &mut mutated_pcm.conditioning[0] {
        audio.samples[0] = -0.5;
    }
    assert!(sa3_plan.check_request(&sa3_desc, &mutated_pcm).is_err());
}

#[test]
fn mock_audio_runner_executes_plan_with_phases_progress_execution_report_and_cancellation() {
    let registry = candle_audio_catalog::provider_registry().expect("audio provider registry");

    // 1. Full 4-step flow-Euler trace on moss_sfx_v2 (pure scalar closure, zero inference compute)
    {
        let route = candle_audio_moss_sfx::model::route();
        let desc = candle_audio_moss_sfx::descriptor();
        let spec = dummy_spec(candle_audio_moss_sfx::MODEL_ID);
        let mut req = text_request("crisp footsteps in snow");
        req.steps = Some(4);
        req.seed = Some(123);
        req.audio = Some(AudioParams {
            target_duration: Some(2.0),
            ..Default::default()
        });
        let plan = registry
            .compile_render_plan(candle_audio_moss_sfx::MODEL_ID, &spec, &req)
            .expect("compile")
            .expect("plan");

        let mut observer = RecordingPhaseObserver::default();
        let mut progress_events = Vec::new();
        let completed =
            candle_audio_catalog::audio::execution::capture_report(&desc, &req.cancel, || {
                run_audio_render_plan(
                    &route,
                    &spec,
                    &desc,
                    &req,
                    &plan,
                    None,
                    Some(&mut observer),
                    &mut |ev| progress_events.push(ev),
                    |progress| {
                        gen_core::with_prompt_encoding(progress, || {
                            Ok::<_, candle_audio_catalog::audio::AudioError>("encoded")
                        })
                    },
                    |seed, _enc| {
                        candle_audio_catalog::audio::execution::runtime(
                            &candle_audio_catalog::audio::candle_core::Device::Cpu,
                            candle_audio_catalog::audio::candle_core::DType::F32,
                        );
                        candle_audio_catalog::audio::execution::sampling(
                            "mock_flow_euler",
                            candle_audio_catalog::audio::execution::json!({
                                "sampler": plan.sampler(),
                                "steps": plan.executed_steps(),
                                "guidance": plan.guidance(),
                            }),
                        );
                        let _ = candle_audio_catalog::audio::execution::seed(
                            "mock_initial_latent",
                            "deterministic",
                            seed,
                        );
                        Ok(1.0f64)
                    },
                    |seed, _enc, initial, progress| {
                        let schedule = FlowMatchSchedule::descending(4, 0.0, 5.0, true, 1000);
                        let (latent, state) = run_flow_euler(
                            "mock_moss_sfx",
                            plan.sampler(),
                            &schedule,
                            2,
                            initial,
                            seed,
                            &req.cancel,
                            progress,
                            |_idx, x, _t, dt, _cancel| Ok(x + dt),
                        )?;
                        assert_eq!(state.completed_outer_steps, 4);
                        assert_eq!(state.internal_evaluations, 8);
                        Ok(latent)
                    },
                    |_seed, _enc, latent, _progress| {
                        Ok(AudioTrack {
                            samples: vec![latent as f32; 48_000],
                            sample_rate: 48_000,
                            channels: 1,
                            stems: Vec::new(),
                        })
                    },
                )
            })
            .expect("mock flow-Euler run succeeds");

        let report = completed.generation;
        match report.output {
            Some(GenerationOutput::Audio(track)) => {
                assert_eq!(track.sample_rate, 48_000);
                assert_eq!(track.channels, 1);
                assert_eq!(track.samples.len(), 48_000);
                // x started at 1.0 and integrated sum(dt) = -1.0 -> 0.0
                assert!(track.samples[0].abs() < 1e-5);
            }
            other => panic!("expected GenerationOutput::Audio, got {other:?}"),
        }
        assert_eq!(
            observer.events,
            vec![
                ("enter".into(), MemoryPhase::Conditioning),
                ("leave".into(), MemoryPhase::Conditioning),
                ("enter".into(), MemoryPhase::Denoise),
                ("leave".into(), MemoryPhase::Denoise),
                ("enter".into(), MemoryPhase::Decode),
                ("leave".into(), MemoryPhase::Decode),
            ]
        );
        assert_eq!(
            progress_events,
            vec![
                Progress::Loading(LoadPhase::EncodingPrompt),
                Progress::PromptEncodingComplete,
                Progress::Step {
                    current: 1,
                    total: 4
                },
                Progress::Step {
                    current: 2,
                    total: 4
                },
                Progress::Step {
                    current: 3,
                    total: 4
                },
                Progress::Step {
                    current: 4,
                    total: 4
                },
                Progress::Decoding,
            ]
        );
        let debug_exec = format!("{:?}", completed.execution);
        assert!(
            debug_exec.contains("audio_runner"),
            "execution report must record reconciled audio_runner policy: {debug_exec}"
        );
    }

    // 2. Zero-step SA3 short circuit skips MemoryPhase::Denoise and emits zero Progress::Step events
    {
        let route = candle_audio_stable_audio_3::model::route();
        let desc = candle_audio_stable_audio_3::descriptor();
        let spec = dummy_spec(candle_audio_stable_audio_3::MODEL_ID);
        let mut req = text_request("keep source untouched");
        req.seed = Some(55);
        req.audio = Some(AudioParams {
            target_duration: Some(2.0),
            ..Default::default()
        });
        req.conditioning.push(Conditioning::ReferenceAudio {
            audio: synthetic_stereo_track(44_100, 2.0),
            strength: Some(1.0),
        });
        let plan = registry
            .compile_render_plan(candle_audio_stable_audio_3::MODEL_ID, &spec, &req)
            .expect("sa3 zero-step compile")
            .expect("plan");
        assert_eq!(plan.executed_steps(), 0);

        let mut observer = RecordingPhaseObserver::default();
        let mut progress_events = Vec::new();
        let report = run_audio_render_plan(
            &route,
            &spec,
            &desc,
            &req,
            &plan,
            None,
            Some(&mut observer),
            &mut |ev| progress_events.push(ev),
            |progress| {
                gen_core::with_prompt_encoding(progress, || {
                    Ok::<_, candle_audio_catalog::audio::AudioError>(())
                })
            },
            |_seed, _enc| Ok(()),
            |_seed, _enc, (), _progress| Ok(()),
            |_seed, _enc, (), _progress| {
                Ok(AudioTrack {
                    samples: vec![0.25; 16],
                    sample_rate: 44_100,
                    channels: 2,
                    stems: Vec::new(),
                })
            },
        )
        .expect("zero-step short circuit succeeds");
        assert!(matches!(report.output, Some(GenerationOutput::Audio(_))));
        assert_eq!(
            observer.events,
            vec![
                ("enter".into(), MemoryPhase::Conditioning),
                ("leave".into(), MemoryPhase::Conditioning),
                ("enter".into(), MemoryPhase::Decode),
                ("leave".into(), MemoryPhase::Decode),
            ]
        );
        assert_eq!(
            progress_events,
            vec![
                Progress::Loading(LoadPhase::EncodingPrompt),
                Progress::PromptEncodingComplete,
                Progress::Decoding,
            ]
        );
    }

    // 3. Cooperative mid-loop cancellation via CancelFlag aborts cleanly with Error::Canceled
    {
        let route = candle_audio_mmaudio::generator::route();
        let desc = candle_audio_mmaudio::generator::descriptor();
        let spec = dummy_spec(candle_audio_mmaudio::generator::MODEL_ID);
        let cancel = CancelFlag::new();
        let mut req = synthetic_video_sync_request("door slam", 4, 2);
        req.steps = Some(6);
        req.cancel = cancel.clone();
        let plan = registry
            .compile_render_plan(candle_audio_mmaudio::generator::MODEL_ID, &spec, &req)
            .expect("compile")
            .expect("plan");

        let mut observer = RecordingPhaseObserver::default();
        let mut progress_events = Vec::new();
        let mut steps_executed = 0usize;
        let err = run_audio_render_plan(
            &route,
            &spec,
            &desc,
            &req,
            &plan,
            None,
            Some(&mut observer),
            &mut |ev| progress_events.push(ev),
            |_progress| Ok(()),
            |_seed, _enc| Ok(0.0f64),
            |seed, _enc, initial, progress| {
                let schedule = FlowMatchSchedule::ascending_unit(6);
                let (latent, _state) = run_flow_euler(
                    "mock_mmaudio",
                    plan.sampler(),
                    &schedule,
                    2,
                    initial,
                    seed,
                    &req.cancel,
                    progress,
                    |idx, x, _t, dt, flag| {
                        steps_executed += 1;
                        if idx == 1 {
                            flag.cancel();
                        }
                        Ok(x + dt)
                    },
                )?;
                Ok(latent)
            },
            |_seed, _enc, _latent, _progress| {
                panic!("decode must never run after mid-denoise cancellation")
            },
        )
        .expect_err("mid-loop cancellation must abort");

        assert!(
            matches!(err, Error::Canceled),
            "expected Error::Canceled, got {err:?}"
        );
        assert_eq!(steps_executed, 2, "must stop immediately after step 2");
        assert!(
            !observer
                .events
                .iter()
                .any(|(_, phase)| *phase == MemoryPhase::Decode),
            "must never enter MemoryPhase::Decode after cancellation"
        );
        assert!(
            !progress_events
                .iter()
                .any(|ev| matches!(ev, Progress::Decoding)),
            "must never emit Progress::Decoding after cancellation"
        );
    }
}
