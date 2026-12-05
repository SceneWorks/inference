//! Bounded real-output `SW-7049` (`ENG-16`) chained-denoise proof for Candle Audio diffusion
//! (`mmaudio_small_16k`).
//!
//! Frozen comparison contract (`DEC-7`, `DEC-14`, `DEC-15`, `FEAT-2`, `PIPE-2..4`):
//! - Model / snapshots: `mmaudio_small_16k` from `MMAUDIO_MMAUDIO_SNAPSHOT` +
//!   `MMAUDIO_CLIP_SNAPSHOT` (or `DFN_CLIP_SNAPSHOT`)
//! - Fixed parameters: `seed = 42`, `2.0s` audio, deterministic 8-fps synthetic `VideoSync` clip
//! - Single-pass baseline (`steps = 8`, `chained_denoise_passes = None`)
//! - 2-pass chained denoise (`[Pass 0: 6 steps @ denoise 1.0 Start/Reset, Pass 1: 4 steps @ denoise 0.5 Renoise/Reset]`)
//! - Identical 2-pass deterministic replay run
//!
//! Compiles cleanly on both CPU and CUDA. NEVER runs in normal CI; invoked exclusively through
//! `.github/workflows/real-weights.yml` (`profile=eng16-chained-denoise-cuda`).

mod common;

use std::path::PathBuf;
use std::time::Instant;

use candle_audio_mmaudio as mm;
use mm::candle_audio;
use mm::candle_audio::harness::{count_clipped, pcm_sha256, peak_rss_bytes};
use mm::candle_audio::serde_json;
use mm::gen_core::{
    AudioParams, AudioTrack, ChainedDenoiseHistoryPolicy, ChainedDenoisePassEntry,
    ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode, Conditioning, FeatureParams,
    GenerationOutput, GenerationRequest, Image, LoadSpec, WeightsSource,
};

const FROZEN_PROMPT: &str = "rain falling steadily on a tin roof";
const FROZEN_SEED: u64 = 42;
const FROZEN_DURATION_SECS: f32 = 2.0;
const FROZEN_FPS: u32 = 8;
const FROZEN_FRAME_COUNT: usize = 16;
const BASELINE_STEPS: u32 = 8;
const PASS0_STEPS: u32 = 6;
const PASS1_STEPS: u32 = 4;
const PASS1_DENOISE: f32 = 0.5;
const REPLAY_MAX_ABS_TOLERANCE: f64 = 1e-4;
const REPLAY_MEAN_L1_TOLERANCE: f64 = 1e-5;

struct WaveformStats {
    sample_count: usize,
    sample_rate: u32,
    channels: u16,
    rms: f64,
    peak_abs: f64,
    non_finite_count: usize,
    clipped_samples: usize,
    pcm_sha256: String,
}

fn waveform_stats(track: &AudioTrack) -> WaveformStats {
    let mut non_finite = 0usize;
    let mut sq_sum = 0.0_f64;
    let mut peak = 0.0_f64;
    for &s in &track.samples {
        if !s.is_finite() {
            non_finite += 1;
        } else {
            let v = f64::from(s);
            sq_sum += v * v;
            peak = peak.max(v.abs());
        }
    }
    let rms = if track.samples.is_empty() {
        0.0
    } else {
        (sq_sum / track.samples.len() as f64).sqrt()
    };
    WaveformStats {
        sample_count: track.samples.len(),
        sample_rate: track.sample_rate,
        channels: track.channels,
        rms,
        peak_abs: peak,
        non_finite_count: non_finite,
        clipped_samples: count_clipped(&track.samples),
        pcm_sha256: pcm_sha256(&track.samples),
    }
}

struct WaveformDiff {
    max_abs_diff: f64,
    mean_l1_diff: f64,
    exact_match: bool,
}

fn diff_waveforms(lhs: &AudioTrack, rhs: &AudioTrack) -> WaveformDiff {
    assert_eq!(lhs.sample_rate, rhs.sample_rate);
    assert_eq!(lhs.channels, rhs.channels);
    assert_eq!(lhs.samples.len(), rhs.samples.len());
    let mut max_abs = 0.0_f64;
    let mut l1_sum = 0.0_f64;
    let mut exact = true;
    for (&a, &b) in lhs.samples.iter().zip(&rhs.samples) {
        if a.to_bits() != b.to_bits() {
            exact = false;
        }
        let d = (f64::from(a) - f64::from(b)).abs();
        max_abs = max_abs.max(d);
        l1_sum += d;
    }
    let mean_l1 = if lhs.samples.is_empty() {
        0.0
    } else {
        l1_sum / lhs.samples.len() as f64
    };
    WaveformDiff {
        max_abs_diff: max_abs,
        mean_l1_diff: mean_l1,
        exact_match: exact,
    }
}

fn synthetic_clip(n: usize, w: u32, h: u32) -> Vec<Image> {
    (0..n)
        .map(|f| {
            let mut px = vec![0u8; (w * h * 3) as usize];
            let bar = ((f as u32) * 11) % w;
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 3) as usize;
                    let on = x.abs_diff(bar) < 6;
                    px[i] = if on { 220 } else { 28 };
                    px[i + 1] = if on { 185 } else { 36 };
                    px[i + 2] = ((x + y + f as u32 * 13) % 210) as u8;
                }
            }
            Image {
                width: w,
                height: h,
                pixels: px,
            }
        })
        .collect()
}

fn resolve_spec_16k() -> (LoadSpec, String, String) {
    let mmaudio_dir = std::env::var(common::MMAUDIO_SNAPSHOT_ENV)
        .expect("set MMAUDIO_MMAUDIO_SNAPSHOT to the hkchengrex/MMAudio snapshot dir");
    let clip_dir = std::env::var(common::CLIP_SNAPSHOT_ENV)
        .or_else(|_| std::env::var("DFN_CLIP_SNAPSHOT"))
        .expect("set MMAUDIO_CLIP_SNAPSHOT or DFN_CLIP_SNAPSHOT to the DFN5B-CLIP snapshot dir");
    let mmaudio_path = PathBuf::from(&mmaudio_dir);
    let clip_path = PathBuf::from(&clip_dir);
    let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("mmaudio-unused-base")))
        .with_component(
            "clip",
            WeightsSource::File(clip_path.join(mm::clip::CLIP_WEIGHTS_PATH)),
        )
        .with_component(
            "synchformer",
            WeightsSource::File(mmaudio_path.join(mm::model::WEIGHTS_PATH)),
        )
        .with_component(
            "dit",
            WeightsSource::File(mmaudio_path.join(mm::mmdit::WEIGHTS_PATH)),
        )
        .with_component(
            "vae",
            WeightsSource::File(mmaudio_path.join(mm::output::VAE_WEIGHTS_PATH)),
        )
        .with_component(
            "vocoder",
            WeightsSource::File(mmaudio_path.join(mm::output::BIGVGAN_WEIGHTS_PATH)),
        );
    (spec, mmaudio_dir, clip_dir)
}

fn extract_audio_track(output: Option<GenerationOutput>) -> AudioTrack {
    match output {
        Some(GenerationOutput::Audio(track)) => track,
        other => panic!("expected GenerationOutput::Audio, got {other:?}"),
    }
}

fn two_pass_spec() -> ChainedDenoisePassesSpec {
    ChainedDenoisePassesSpec::new(vec![
        ChainedDenoisePassEntry {
            pass_role: Some("coarse".into()),
            steps: Some(PASS0_STEPS),
            denoise: Some(1.0),
            transition: Some(ChainedDenoiseTransitionMode::Start),
            history: Some(ChainedDenoiseHistoryPolicy::Reset),
            ..Default::default()
        },
        ChainedDenoisePassEntry {
            pass_role: Some("refine".into()),
            steps: Some(PASS1_STEPS),
            denoise: Some(PASS1_DENOISE),
            transition: Some(ChainedDenoiseTransitionMode::Renoise),
            history: Some(ChainedDenoiseHistoryPolicy::Reset),
            ..Default::default()
        },
    ])
}

fn receipt_path(filename: &str) -> PathBuf {
    let dir = std::env::var("SW7049_PROOF_OUT_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let _ = std::fs::create_dir_all(&dir);
    dir.join(filename)
}

#[test]
#[ignore = "model inference; explicit model-proof workflow (SW-7049)"]
fn sw7049_cuda_mmaudio_small_16k_chained_denoise_proof() {
    let (spec, mmaudio_snapshot, clip_snapshot) = resolve_spec_16k();
    let generator = mm::provider_registry()
        .expect("mmaudio provider registry")
        .load(mm::GENERATOR_ID, &spec)
        .expect("load mmaudio_small_16k");

    let frames = synthetic_clip(FROZEN_FRAME_COUNT, 64, 64);
    let baseline_req = GenerationRequest {
        prompt: FROZEN_PROMPT.into(),
        fps: Some(FROZEN_FPS),
        seed: Some(FROZEN_SEED),
        steps: Some(BASELINE_STEPS),
        conditioning: vec![Conditioning::VideoSync { frames }],
        audio: Some(AudioParams {
            target_duration: Some(FROZEN_DURATION_SECS),
            ..Default::default()
        }),
        ..Default::default()
    };
    let chained_req = GenerationRequest {
        features: FeatureParams {
            chained_denoise_passes: Some(two_pass_spec()),
            ..Default::default()
        },
        ..baseline_req.clone()
    };

    // 1. Single-pass baseline.
    let baseline_t0 = Instant::now();
    let baseline_done = generator
        .generate_with_execution_report(&baseline_req, &mut |_| {})
        .expect("baseline single-pass audio render");
    let baseline_wall_ms = baseline_t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        baseline_done.generation.chained_denoise.is_none(),
        "single-pass baseline must not emit chained_denoise report"
    );
    let baseline_track = extract_audio_track(baseline_done.generation.output);

    // 2. First 2-pass chained run.
    let chained_t0 = Instant::now();
    let chained_done = generator
        .generate_with_execution_report(&chained_req, &mut |_| {})
        .expect("2-pass chained audio render");
    let chained_wall_ms = chained_t0.elapsed().as_secs_f64() * 1000.0;
    let chained_report = chained_done
        .generation
        .chained_denoise
        .clone()
        .expect("2-pass chained audio render must populate GenerationReport.chained_denoise");
    let chained_track = extract_audio_track(chained_done.generation.output);

    // 3. Second identical 2-pass deterministic replay run.
    let replay_t0 = Instant::now();
    let replay_done = generator
        .generate_with_execution_report(&chained_req, &mut |_| {})
        .expect("2-pass chained audio deterministic replay render");
    let replay_wall_ms = replay_t0.elapsed().as_secs_f64() * 1000.0;
    let replay_report = replay_done
        .generation
        .chained_denoise
        .clone()
        .expect("replay chained audio render must populate GenerationReport.chained_denoise");
    let replay_track = extract_audio_track(replay_done.generation.output);

    let baseline_stats = waveform_stats(&baseline_track);
    let chained_stats = waveform_stats(&chained_track);
    let replay_stats = waveform_stats(&replay_track);

    for (label, stats) in [
        ("baseline", &baseline_stats),
        ("chained", &chained_stats),
        ("replay", &replay_stats),
    ] {
        assert!(stats.sample_count > 0, "{label} empty PCM output");
        assert_eq!(
            stats.non_finite_count, 0,
            "{label} produced NaN/Inf samples"
        );
        assert!(
            stats.rms > 1e-4,
            "{label} silent waveform (rms={})",
            stats.rms
        );
        assert!(
            stats.peak_abs <= 1.05,
            "{label} excessive peak amplitude (peak={})",
            stats.peak_abs
        );
    }

    assert_eq!(chained_report.passes.len(), 2, "expected 2 executed passes");
    assert_eq!(
        chained_report.total_executed_outer_steps,
        (PASS0_STEPS + PASS1_STEPS) as usize,
        "total executed outer steps must equal 6 + 4 = 10"
    );
    assert_eq!(
        chained_report.passes[0].executed_steps,
        PASS0_STEPS as usize
    );
    assert_eq!(
        chained_report.passes[1].executed_steps,
        PASS1_STEPS as usize
    );
    assert!(
        chained_report
            .passes
            .last()
            .is_some_and(|p| p.history_resets_after_pass >= 1),
        "expected >= 1 history reset across 2-pass Reset chain: {:?}",
        chained_report.passes
    );
    assert_eq!(
        chained_report, replay_report,
        "deterministic replay must produce an identical ChainedDenoiseExecutionReport and seeds"
    );

    let vs_baseline = diff_waveforms(&baseline_track, &chained_track);
    assert!(
        vs_baseline.max_abs_diff > 1e-4 && vs_baseline.mean_l1_diff > 1e-5,
        "chained 2-pass waveform must measurably differ from 8-step single-pass baseline (max={}, mean_l1={})",
        vs_baseline.max_abs_diff,
        vs_baseline.mean_l1_diff
    );
    let replay_diff = diff_waveforms(&chained_track, &replay_track);
    assert!(
        replay_diff.max_abs_diff <= REPLAY_MAX_ABS_TOLERANCE
            && replay_diff.mean_l1_diff <= REPLAY_MEAN_L1_TOLERANCE,
        "chained audio replay diverged beyond tolerance ({REPLAY_MAX_ABS_TOLERANCE} max / {REPLAY_MEAN_L1_TOLERANCE} mean L1): max={}, mean_l1={}",
        replay_diff.max_abs_diff,
        replay_diff.mean_l1_diff
    );

    let device_label = candle_audio::default_device()
        .map(|d| format!("{d:?}"))
        .unwrap_or_else(|_| "unknown".into());

    let receipt = serde_json::json!({
        "story": "SW-7049",
        "model": mm::GENERATOR_ID,
        "backend": "candle-audio",
        "device": device_label,
        "snapshots": {
            "mmaudio": mmaudio_snapshot,
            "clip": clip_snapshot
        },
        "frozen_contract": {
            "prompt": FROZEN_PROMPT,
            "duration_secs": FROZEN_DURATION_SECS,
            "fps": FROZEN_FPS,
            "frame_count": FROZEN_FRAME_COUNT,
            "seed": FROZEN_SEED,
            "baseline_steps": BASELINE_STEPS,
            "chained_passes": [
                {"pass_role": "coarse", "steps": PASS0_STEPS, "denoise": 1.0, "transition": "start", "history": "reset"},
                {"pass_role": "refine", "steps": PASS1_STEPS, "denoise": PASS1_DENOISE, "transition": "renoise", "history": "reset"}
            ],
            "replay_max_abs_tolerance": REPLAY_MAX_ABS_TOLERANCE,
            "replay_mean_l1_tolerance": REPLAY_MEAN_L1_TOLERANCE
        },
        "observations": {
            "baseline_wall_ms": baseline_wall_ms,
            "chained_wall_ms": chained_wall_ms,
            "replay_wall_ms": replay_wall_ms,
            "peak_rss_bytes": peak_rss_bytes()
        },
        "waveform_stats": {
            "baseline": {
                "sample_count": baseline_stats.sample_count,
                "sample_rate": baseline_stats.sample_rate,
                "channels": baseline_stats.channels,
                "rms": baseline_stats.rms,
                "peak_abs": baseline_stats.peak_abs,
                "clipped_samples": baseline_stats.clipped_samples,
                "pcm_sha256": baseline_stats.pcm_sha256
            },
            "chained": {
                "sample_count": chained_stats.sample_count,
                "sample_rate": chained_stats.sample_rate,
                "channels": chained_stats.channels,
                "rms": chained_stats.rms,
                "peak_abs": chained_stats.peak_abs,
                "clipped_samples": chained_stats.clipped_samples,
                "pcm_sha256": chained_stats.pcm_sha256
            },
            "replay": {
                "sample_count": replay_stats.sample_count,
                "sample_rate": replay_stats.sample_rate,
                "channels": replay_stats.channels,
                "rms": replay_stats.rms,
                "peak_abs": replay_stats.peak_abs,
                "clipped_samples": replay_stats.clipped_samples,
                "pcm_sha256": replay_stats.pcm_sha256
            },
            "chained_vs_baseline": {
                "max_abs_diff": vs_baseline.max_abs_diff,
                "mean_l1_diff": vs_baseline.mean_l1_diff
            },
            "replay_vs_chained": {
                "max_abs_diff": replay_diff.max_abs_diff,
                "mean_l1_diff": replay_diff.mean_l1_diff,
                "exact_match": replay_diff.exact_match
            }
        },
        "chained_denoise_report": chained_report
    });

    let out_path = receipt_path("sw7049-cuda-mmaudio-small-16k-proof.json");
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&receipt).expect("serialize MMAudio proof receipt"),
    )
    .expect("write MMAudio proof receipt");
    eprintln!("SW7049_PROOF_RECEIPT {}", out_path.display());

    eprintln!(
        "\nMODEL_INFERENCE_BODY_COMPLETED sw7049_cuda_mmaudio_small_16k_chained_denoise_proof"
    );
}
