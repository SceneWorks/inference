//! Bounded real-output `SW-7049` (`ENG-16`) chained-denoise proof for Candle CUDA `z_image_turbo`.
//!
//! Exact 1:1 frozen comparison contract with `mlx-gen-z-image/tests/chained_denoise_proof.rs`
//! (`DEC-7`, `DEC-14`, `DEC-15`, `FEAT-2`, `PIPE-2..4`):
//! - Model / snapshot: `z_image_turbo` from `Z_IMAGE_SNAPSHOT`
//! - Fixed geometry & seed: `512x512`, `seed = 42`, `count = 1`
//! - Single-pass baseline (`steps = 4`, `chained_denoise_passes = None`)
//! - 2-pass chained denoise (`[Pass 0: 3 steps @ denoise 1.0 Start/Reset, Pass 1: 2 steps @ denoise 0.5 Renoise/Reset]`)
//! - Identical 2-pass deterministic replay run
//!
//! Compiles cleanly on CPU-only macOS as well as CUDA Windows. NEVER runs in normal CI;
//! invoked exclusively through `.github/workflows/real-weights.yml`
//! (`profile=eng16-chained-denoise-cuda`).

use std::path::PathBuf;
use std::time::Instant;

use candle_gen::gen_core::{
    ChainedDenoiseHistoryPolicy, ChainedDenoisePassEntry, ChainedDenoisePassesSpec,
    ChainedDenoiseTransitionMode, FeatureParams, GenerationOutput, GenerationRequest, Image,
    LoadSpec, WeightsSource,
};
use sha2::{Digest, Sha256};

const FROZEN_PROMPT: &str =
    "a brass compass resting on weathered oak planks, natural studio lighting";
const FROZEN_WIDTH: u32 = 512;
const FROZEN_HEIGHT: u32 = 512;
const FROZEN_SEED: u64 = 42;
const BASELINE_STEPS: u32 = 4;
const PASS0_STEPS: u32 = 3;
const PASS1_STEPS: u32 = 2;
const PASS1_DENOISE: f32 = 0.5;
const REPLAY_TOLERANCE_U8: u8 = 1;
const REPLAY_MEAN_L1_TOLERANCE: f64 = 0.01;

struct PixelStats {
    mean: f64,
    std_dev: f64,
    min: u8,
    max: u8,
    sha256: String,
}

fn image_stats(img: &Image) -> PixelStats {
    let n = img.pixels.len() as f64;
    let sum: f64 = img.pixels.iter().map(|&p| f64::from(p)).sum();
    let mean = sum / n;
    let var: f64 = img
        .pixels
        .iter()
        .map(|&p| {
            let d = f64::from(p) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let min = img.pixels.iter().copied().min().unwrap_or(0);
    let max = img.pixels.iter().copied().max().unwrap_or(0);
    let digest = Sha256::digest(&img.pixels);
    let mut sha256 = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(sha256, "{byte:02x}");
    }
    PixelStats {
        mean,
        std_dev: var.sqrt(),
        min,
        max,
        sha256,
    }
}

struct ImageDiff {
    max_abs_diff: u8,
    mean_l1_diff: f64,
    psnr_db: Option<f64>,
    exact_match: bool,
}

fn diff_images(lhs: &Image, rhs: &Image) -> ImageDiff {
    assert_eq!((lhs.width, lhs.height), (rhs.width, rhs.height));
    assert_eq!(lhs.pixels.len(), rhs.pixels.len());
    let mut max_abs = 0u8;
    let mut l1_sum = 0u64;
    let mut sq_sum = 0u64;
    for (&a, &b) in lhs.pixels.iter().zip(&rhs.pixels) {
        let d = a.abs_diff(b);
        max_abs = max_abs.max(d);
        l1_sum += u64::from(d);
        sq_sum += u64::from(d) * u64::from(d);
    }
    let n = lhs.pixels.len() as f64;
    let mean_l1 = l1_sum as f64 / n;
    let mse = sq_sum as f64 / n;
    let psnr_db = if mse > 0.0 {
        Some(10.0 * ((255.0_f64 * 255.0_f64) / mse).log10())
    } else {
        None
    };
    ImageDiff {
        max_abs_diff: max_abs,
        mean_l1_diff: mean_l1,
        psnr_db,
        exact_match: max_abs == 0,
    }
}

fn extract_single_image(output: Option<GenerationOutput>) -> Image {
    match output {
        Some(GenerationOutput::Images(mut images)) => {
            assert_eq!(images.len(), 1, "expected exactly one output image");
            images.remove(0)
        }
        other => panic!("expected GenerationOutput::Images, got {other:?}"),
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

fn reset_vram_high_water() {
    #[cfg(feature = "cuda")]
    let _ = candle_gen::cuda_mempool::reset_cuda_mempool_high_water(0);
}

fn vram_used_high_bytes() -> Option<u64> {
    #[cfg(feature = "cuda")]
    {
        candle_gen::cuda_mempool::cuda_mempool_used_high_bytes(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

fn vram_mem_info() -> Option<(u64, u64)> {
    #[cfg(feature = "cuda")]
    {
        candle_gen::cuda_mempool::mem_info()
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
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
fn sw7049_cuda_z_image_turbo_chained_denoise_proof() {
    let snap = PathBuf::from(
        std::env::var("Z_IMAGE_SNAPSHOT")
            .expect("set Z_IMAGE_SNAPSHOT to a Tongyi-MAI/Z-Image-Turbo snapshot dir"),
    );
    let spec = LoadSpec::new(WeightsSource::Dir(snap.clone()));
    let generator = candle_gen_z_image::provider_registry()
        .expect("candle z-image provider registry")
        .load("z_image_turbo", &spec)
        .expect("load candle z_image_turbo");

    let baseline_req = GenerationRequest {
        prompt: FROZEN_PROMPT.into(),
        width: FROZEN_WIDTH,
        height: FROZEN_HEIGHT,
        steps: Some(BASELINE_STEPS),
        seed: Some(FROZEN_SEED),
        count: 1,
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
    reset_vram_high_water();
    let baseline_t0 = Instant::now();
    let baseline_done = generator
        .generate_with_execution_report(&baseline_req, &mut |_| {})
        .expect("baseline single-pass render");
    let baseline_wall_ms = baseline_t0.elapsed().as_secs_f64() * 1000.0;
    let baseline_vram_high_bytes = vram_used_high_bytes();
    assert!(
        baseline_done.generation.chained_denoise.is_none(),
        "single-pass baseline must not emit chained_denoise report"
    );
    let baseline_img = extract_single_image(baseline_done.generation.output);

    // 2. First 2-pass chained run.
    reset_vram_high_water();
    let chained_t0 = Instant::now();
    let chained_done = generator
        .generate_with_execution_report(&chained_req, &mut |_| {})
        .expect("2-pass chained render");
    let chained_wall_ms = chained_t0.elapsed().as_secs_f64() * 1000.0;
    let chained_vram_high_bytes = vram_used_high_bytes();
    let chained_report = chained_done
        .generation
        .chained_denoise
        .clone()
        .expect("2-pass chained render must populate GenerationReport.chained_denoise");
    let chained_img = extract_single_image(chained_done.generation.output);

    // 3. Second identical 2-pass deterministic replay run.
    reset_vram_high_water();
    let replay_t0 = Instant::now();
    let replay_done = generator
        .generate_with_execution_report(&chained_req, &mut |_| {})
        .expect("2-pass chained deterministic replay render");
    let replay_wall_ms = replay_t0.elapsed().as_secs_f64() * 1000.0;
    let replay_vram_high_bytes = vram_used_high_bytes();
    let replay_report = replay_done
        .generation
        .chained_denoise
        .clone()
        .expect("replay chained render must populate GenerationReport.chained_denoise");
    let replay_img = extract_single_image(replay_done.generation.output);

    let vram_mem_info = vram_mem_info();

    // Validate dimensions and non-degenerate pixel statistics.
    let expected_len = (FROZEN_WIDTH * FROZEN_HEIGHT * 3) as usize;
    for (label, img) in [
        ("baseline", &baseline_img),
        ("chained", &chained_img),
        ("replay", &replay_img),
    ] {
        assert_eq!(
            (img.width, img.height),
            (FROZEN_WIDTH, FROZEN_HEIGHT),
            "{label}"
        );
        assert_eq!(img.pixels.len(), expected_len, "{label}");
    }
    let baseline_stats = image_stats(&baseline_img);
    let chained_stats = image_stats(&chained_img);
    let replay_stats = image_stats(&replay_img);

    for (label, stats) in [("baseline", &baseline_stats), ("chained", &chained_stats)] {
        assert!(
            stats.mean.is_finite() && stats.std_dev.is_finite(),
            "{label} finite stats"
        );
        assert!(
            stats.mean > 5.0 && stats.mean < 250.0,
            "{label} degenerate mean {}",
            stats.mean
        );
        assert!(
            stats.std_dev > 5.0,
            "{label} degenerate std_dev {}",
            stats.std_dev
        );
    }

    // Validate chained execution receipt and replay seed/report identity.
    assert_eq!(chained_report.passes.len(), 2, "expected 2 executed passes");
    assert_eq!(
        chained_report.total_executed_outer_steps,
        (PASS0_STEPS + PASS1_STEPS) as usize,
        "total executed outer steps must equal 3 + 2 = 5"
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

    // Validate measurable divergence from single-pass baseline and deterministic replay fidelity.
    let vs_baseline = diff_images(&baseline_img, &chained_img);
    assert!(
        vs_baseline.max_abs_diff > 0 && vs_baseline.mean_l1_diff > 0.0,
        "chained 2-pass output must measurably differ from 4-step single-pass baseline"
    );
    let replay_diff = diff_images(&chained_img, &replay_img);
    assert!(
        replay_diff.max_abs_diff <= REPLAY_TOLERANCE_U8
            && replay_diff.mean_l1_diff <= REPLAY_MEAN_L1_TOLERANCE,
        "chained replay diverged beyond tolerance ({REPLAY_TOLERANCE_U8} u8 / {REPLAY_MEAN_L1_TOLERANCE} mean L1): max={}, mean_l1={}",
        replay_diff.max_abs_diff,
        replay_diff.mean_l1_diff
    );

    let device_label = if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(feature = "metal") {
        "metal"
    } else {
        "cpu"
    };

    let receipt = serde_json::json!({
        "story": "SW-7049",
        "model": "z_image_turbo",
        "backend": "candle",
        "device": device_label,
        "snapshot": snap.display().to_string(),
        "frozen_contract": {
            "prompt": FROZEN_PROMPT,
            "width": FROZEN_WIDTH,
            "height": FROZEN_HEIGHT,
            "seed": FROZEN_SEED,
            "baseline_steps": BASELINE_STEPS,
            "chained_passes": [
                {"pass_role": "coarse", "steps": PASS0_STEPS, "denoise": 1.0, "transition": "start", "history": "reset"},
                {"pass_role": "refine", "steps": PASS1_STEPS, "denoise": PASS1_DENOISE, "transition": "renoise", "history": "reset"}
            ],
            "replay_tolerance_u8": REPLAY_TOLERANCE_U8,
            "replay_mean_l1_tolerance": REPLAY_MEAN_L1_TOLERANCE
        },
        "observations": {
            "baseline_wall_ms": baseline_wall_ms,
            "chained_wall_ms": chained_wall_ms,
            "replay_wall_ms": replay_wall_ms,
            "baseline_cuda_mempool_used_high_bytes": baseline_vram_high_bytes,
            "chained_cuda_mempool_used_high_bytes": chained_vram_high_bytes,
            "replay_cuda_mempool_used_high_bytes": replay_vram_high_bytes,
            "cuda_mem_free_bytes": vram_mem_info.map(|(free, _)| free),
            "cuda_mem_total_bytes": vram_mem_info.map(|(_, total)| total)
        },
        "pixel_stats": {
            "baseline": {
                "mean": baseline_stats.mean,
                "std_dev": baseline_stats.std_dev,
                "min": baseline_stats.min,
                "max": baseline_stats.max,
                "sha256": baseline_stats.sha256
            },
            "chained": {
                "mean": chained_stats.mean,
                "std_dev": chained_stats.std_dev,
                "min": chained_stats.min,
                "max": chained_stats.max,
                "sha256": chained_stats.sha256
            },
            "replay": {
                "mean": replay_stats.mean,
                "std_dev": replay_stats.std_dev,
                "min": replay_stats.min,
                "max": replay_stats.max,
                "sha256": replay_stats.sha256
            },
            "chained_vs_baseline": {
                "max_abs_diff": vs_baseline.max_abs_diff,
                "mean_l1_diff": vs_baseline.mean_l1_diff,
                "psnr_db": vs_baseline.psnr_db
            },
            "replay_vs_chained": {
                "max_abs_diff": replay_diff.max_abs_diff,
                "mean_l1_diff": replay_diff.mean_l1_diff,
                "psnr_db": replay_diff.psnr_db,
                "exact_match": replay_diff.exact_match
            }
        },
        "chained_denoise_report": chained_report
    });

    let out_path = receipt_path("sw7049-cuda-z-image-turbo-proof.json");
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&receipt).expect("serialize Candle proof receipt"),
    )
    .expect("write Candle proof receipt");
    eprintln!("SW7049_PROOF_RECEIPT {}", out_path.display());

    eprintln!(
        "\nMODEL_INFERENCE_BODY_COMPLETED chained_denoise_proof::sw7049_cuda_z_image_turbo_chained_denoise_proof"
    );
}
