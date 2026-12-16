//! Real-weight Windows CUDA proof for Candle Kandinsky ImageSR 2.0 (`SW-7279`).
//!
//! Reads the pinned `kandinskylab/Kandinsky-ImageSR-2.0@124c46dec91d01085e2f13cb791bb8ca04ff5722`
//! snapshot from `KANDINSKY_IMAGESR_2_SNAPSHOT`, loads via the explicit provider registry on
//! CUDA (`--features cuda`), runs the 4 cross-backend deterministic test cases (odd/rectangular
//! photo-like x2, small illustration x4 creativity 0 & 8, multi-tile grid+text x4 creativity 4 +
//! tile batch parity, raw `one_step_t` parity + mid-run cancellation), and writes input/output
//! PNGs and `receipt.json` into `MODEL_PROOF_OUTPUT_DIR` when set.

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_gen::gen_core::{
    Error, Image, KandinskyImageSrOptions, LoadSpec, Progress, TargetSize, TransformRequest,
    WeightsSource,
};
use candle_gen::testkit::save_image_png;

fn snapshot_dir() -> PathBuf {
    PathBuf::from(
        std::env::var_os("KANDINSKY_IMAGESR_2_SNAPSHOT")
            .expect("KANDINSKY_IMAGESR_2_SNAPSHOT is required"),
    )
}

fn output_dir() -> Option<PathBuf> {
    std::env::var_os("MODEL_PROOF_OUTPUT_DIR").map(PathBuf::from)
}

fn maybe_save_png(dir: Option<&Path>, name: &str, image: &Image) {
    if let Some(root) = dir {
        std::fs::create_dir_all(root).expect("create proof output directory");
        save_image_png(&root.join(name), image);
    }
}

/// Deterministic odd/rectangular photo-like synthetic scene (sky gradient + horizon + hills +
/// sunlit structure + fine foliage texture).
fn make_photo_like_image(width: u32, height: u32) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    let wf = width as f32;
    let hf = height as f32;
    for y in 0..height {
        let ny = y as f32 / hf;
        for x in 0..width {
            let nx = x as f32 / wf;
            let horizon =
                0.52 + 0.06 * (nx * std::f32::consts::TAU).sin() + 0.03 * (nx * 15.0).cos();
            let (r, g, b) = if ny < horizon {
                // Sky + soft sun disk
                let dx = nx - 0.72;
                let dy = ny - 0.24;
                let sun = (-(dx * dx + dy * dy) / 0.012).exp();
                let r = (0.32 + 0.45 * ny + 0.65 * sun).clamp(0.0, 1.0);
                let g = (0.50 + 0.35 * ny + 0.55 * sun).clamp(0.0, 1.0);
                let b = (0.82 - 0.12 * ny + 0.30 * sun).clamp(0.0, 1.0);
                (r, g, b)
            } else {
                // Ground + subtle grass/rock detail
                let detail = 0.08 * ((x as f32 * 0.6).sin() * (y as f32 * 0.7).cos());
                let r = (0.24 + 0.20 * (ny - horizon) + detail).clamp(0.0, 1.0);
                let g = (0.38 + 0.16 * (1.0 - ny) + detail).clamp(0.0, 1.0);
                let b = (0.18 + 0.10 * nx + 0.5 * detail).clamp(0.0, 1.0);
                (r, g, b)
            };
            pixels.push((r * 255.0) as u8);
            pixels.push((g * 255.0) as u8);
            pixels.push((b * 255.0) as u8);
        }
    }
    Image {
        width,
        height,
        pixels,
    }
}

/// Deterministic small graphic illustration (bold color blocks, diagonal stripe, crisp circle).
fn make_illustration_image(width: u32, height: u32) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    let radius = (width.min(height) as f32) * 0.30;
    for y in 0..height {
        for x in 0..width {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let (r, g, b) = if (dist - radius).abs() < 3.0 {
                (20u8, 24, 32)
            } else if dist < radius {
                if (x + y) % 16 < 8 {
                    (235, 180, 52)
                } else {
                    (218, 92, 64)
                }
            } else if x < width / 2 {
                (44, 118, 178)
            } else {
                (238, 232, 218)
            };
            pixels.extend_from_slice(&[r, g, b]);
        }
    }
    Image {
        width,
        height,
        pixels,
    }
}

/// Deterministic multi-tile fine grid + high-contrast text-like glyphs for seam & sharpness checks.
fn make_grid_text_image(width: u32, height: u32) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let on_major_grid = x % 32 == 0 || y % 32 == 0;
            let on_minor_grid = x % 8 == 0 || y % 8 == 0;
            let gx = (x % 32) as i32;
            let gy = (y % 32) as i32;
            let glyph = (gy == 8 || gy == 22) && (6..=24).contains(&gx)
                || (gx == 15 && (8..=22).contains(&gy))
                || ((gx - gy).abs() <= 1 && (10..=20).contains(&gx));
            let (r, g, b) = if glyph {
                (18u8, 22, 28)
            } else if on_major_grid {
                (185, 45, 45)
            } else if on_minor_grid {
                (196, 204, 214)
            } else {
                let tint = ((x * 255 / width) as u8) / 8;
                (244 - tint, 244, 240)
            };
            pixels.extend_from_slice(&[r, g, b]);
        }
    }
    Image {
        width,
        height,
        pixels,
    }
}

fn image_stats(img: &Image) -> (f64, f64) {
    let n = img.pixels.len() as f64;
    let mean = img.pixels.iter().map(|&p| p as f64).sum::<f64>() / n;
    let var = img
        .pixels
        .iter()
        .map(|&p| (p as f64 - mean).powi(2))
        .sum::<f64>()
        / n;
    (mean, var.sqrt())
}

fn rgb8_diff(a: &Image, b: &Image) -> (u8, f64) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let mut max_d = 0u8;
    let mut sum = 0u64;
    for (&x, &y) in a.pixels.iter().zip(&b.pixels) {
        let d = x.abs_diff(y);
        max_d = max_d.max(d);
        sum += u64::from(d);
    }
    (max_d, sum as f64 / a.pixels.len() as f64)
}

/// Mean absolute horizontal neighbor delta across a vertical column `col` vs interior baseline.
fn vertical_seam_ratio(img: &Image, col: u32) -> f64 {
    let w = img.width as usize;
    let h = img.height as usize;
    let c = col as usize;
    let col_delta = |x: usize| -> f64 {
        let mut sum = 0.0f64;
        for y in 0..h {
            let p0 = (y * w + x - 1) * 3;
            let p1 = (y * w + x) * 3;
            for ch in 0..3 {
                sum += f64::from(img.pixels[p0 + ch].abs_diff(img.pixels[p1 + ch]));
            }
        }
        sum / (h * 3) as f64
    };
    let seam = col_delta(c);
    let baseline = 0.5 * (col_delta(c.saturating_sub(16).max(1)) + col_delta((c + 16).min(w - 1)));
    if baseline < 1e-3 {
        1.0
    } else {
        seam / baseline
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn real_weights_kandinsky_imagesr_2_cuda_proof() {
    let snapshot = snapshot_dir();
    let out_dir = output_dir();
    let spec = LoadSpec::new(WeightsSource::Dir(snapshot.clone()));

    let load_start = Instant::now();
    let sr = candle_gen_kandinsky_imagesr::provider_registry()
        .expect("provider registry")
        .load_transform("kandinsky_imagesr_2", &spec)
        .expect("load kandinsky_imagesr_2");
    let load_secs = load_start.elapsed().as_secs_f64();

    // Case 1: odd/rectangular photo-like 257x193 at x2 (default creativity=4).
    let in1 = make_photo_like_image(257, 193);
    maybe_save_png(out_dir.as_deref(), "case1_photo_257x193_in.png", &in1);
    let req1 = TransformRequest {
        image: in1,
        target: TargetSize::Scale(2.0),
        ..Default::default()
    };
    let t1 = Instant::now();
    let res1 = sr
        .apply_with_execution_report(&req1, &mut |_| {})
        .expect("case 1 x2");
    let case1_secs = t1.elapsed().as_secs_f64();
    assert_eq!((res1.image.width, res1.image.height), (514, 386));
    let (mean1, std1) = image_stats(&res1.image);
    assert!(
        mean1 > 5.0 && mean1 < 250.0 && std1 > 5.0,
        "degenerate case 1 output: mean={mean1:.2}, std={std1:.2}"
    );
    maybe_save_png(
        out_dir.as_deref(),
        "case1_photo_514x386_x2.png",
        &res1.image,
    );

    // Case 2: small illustration 160x128 at x4, creativity=0 and creativity=8.
    let in2 = make_illustration_image(160, 128);
    maybe_save_png(out_dir.as_deref(), "case2_illus_160x128_in.png", &in2);
    let req2_c0 = TransformRequest {
        image: in2.clone(),
        target: TargetSize::Scale(4.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            creativity: Some(0),
            ..Default::default()
        }),
        ..Default::default()
    };
    let req2_c8 = TransformRequest {
        image: in2.clone(),
        target: TargetSize::Scale(4.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            creativity: Some(8),
            ..Default::default()
        }),
        ..Default::default()
    };
    let out2_c0 = sr.apply(&req2_c0, &mut |_| {}).expect("case 2 x4 c=0");
    let out2_c8 = sr.apply(&req2_c8, &mut |_| {}).expect("case 2 x4 c=8");
    assert_eq!((out2_c0.width, out2_c0.height), (640, 512));
    assert_eq!((out2_c8.width, out2_c8.height), (640, 512));
    let (creativity_max_diff, creativity_mean_diff) = rgb8_diff(&out2_c0, &out2_c8);
    assert!(
        creativity_mean_diff > 0.25 && creativity_max_diff >= 3,
        "creativity 0 vs 8 produced negligible change: max={creativity_max_diff}, mean={creativity_mean_diff:.3}"
    );
    maybe_save_png(
        out_dir.as_deref(),
        "case2_illus_640x512_x4_c0.png",
        &out2_c0,
    );
    maybe_save_png(
        out_dir.as_deref(),
        "case2_illus_640x512_x4_c8.png",
        &out2_c8,
    );

    // Case 3: multi-tile fine grid + text 320x280 at x4 creativity=4 (4 tiles = 2x2 grid),
    // verifying seam continuity and tile_batch_size=2 vs 1 parity.
    let in3 = make_grid_text_image(320, 280);
    maybe_save_png(out_dir.as_deref(), "case3_grid_320x280_in.png", &in3);
    let req3_b1 = TransformRequest {
        image: in3.clone(),
        target: TargetSize::Scale(4.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            creativity: Some(4),
            tile_batch_size: Some(1),
            ..Default::default()
        }),
        ..Default::default()
    };
    let req3_b2 = TransformRequest {
        image: in3.clone(),
        target: TargetSize::Scale(4.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            creativity: Some(4),
            tile_batch_size: Some(2),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut b1_steps = Vec::new();
    let out3_b1 = sr
        .apply(&req3_b1, &mut |p| {
            if let Progress::Step { current, total } = p {
                b1_steps.push((current, total));
            }
        })
        .expect("case 3 x4 batch=1");
    let out3_b2 = sr.apply(&req3_b2, &mut |_| {}).expect("case 3 x4 batch=2");
    assert_eq!((out3_b1.width, out3_b1.height), (1280, 1120));
    assert_eq!((out3_b2.width, out3_b2.height), (1280, 1120));
    assert_eq!(b1_steps.last().copied(), Some((4, 4)));
    let (batch_max_diff, batch_mean_diff) = rgb8_diff(&out3_b1, &out3_b2);
    assert!(
        batch_mean_diff <= 1.0 && batch_max_diff <= 4,
        "tile_batch_size=2 vs 1 diverged: max={batch_max_diff}, mean={batch_mean_diff:.3}"
    );
    let seam_ratio = vertical_seam_ratio(&out3_b1, 1024);
    assert!(
        seam_ratio < 3.0,
        "tile seam spike detected at x=1024: ratio={seam_ratio:.2}"
    );
    maybe_save_png(
        out_dir.as_deref(),
        "case3_grid_1280x1120_x4_c4_b1.png",
        &out3_b1,
    );
    maybe_save_png(
        out_dir.as_deref(),
        "case3_grid_1280x1120_x4_c4_b2.png",
        &out3_b2,
    );

    // Case 4: raw one_step_t=0.15 vs creativity=4 parity at x2, plus mid-run cancellation.
    let req4_c4 = TransformRequest {
        image: in2.clone(),
        target: TargetSize::Scale(2.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            creativity: Some(4),
            ..Default::default()
        }),
        ..Default::default()
    };
    let req4_t = TransformRequest {
        image: in2,
        target: TargetSize::Scale(2.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            one_step_t: Some(0.15),
            ..Default::default()
        }),
        ..Default::default()
    };
    let out4_c4 = sr.apply(&req4_c4, &mut |_| {}).expect("case 4 x2 c=4");
    let out4_t = sr.apply(&req4_t, &mut |_| {}).expect("case 4 x2 t=0.15");
    let (raw_t_max_diff, raw_t_mean_diff) = rgb8_diff(&out4_c4, &out4_t);
    assert_eq!(
        raw_t_max_diff, 0,
        "raw one_step_t=0.15 vs creativity=4 differed: max={raw_t_max_diff}, mean={raw_t_mean_diff:.4}"
    );

    let req_cancel = TransformRequest {
        image: in3,
        target: TargetSize::Scale(4.0),
        ..Default::default()
    };
    let cancel = req_cancel.cancel.clone();
    let mut cancelled_at = 0u32;
    let cancel_result = sr.apply(&req_cancel, &mut |p| {
        if let Progress::Step { current, total } = p {
            cancelled_at = current;
            if current < total {
                cancel.cancel();
            }
        }
    });
    assert!(
        matches!(cancel_result, Err(Error::Canceled)),
        "expected Error::Canceled mid-run, got {:?}",
        cancel_result.err()
    );
    assert_eq!(cancelled_at, 1, "cancel should halt after first tile chunk");

    if let Some(root) = out_dir {
        let receipt = serde_json::json!({
            "provider_id": "kandinsky_imagesr_2",
            "backend": "candle-cuda",
            "snapshot": snapshot.display().to_string(),
            "load_secs": load_secs,
            "case1": {
                "input": [257, 193],
                "output": [res1.image.width, res1.image.height],
                "scale": 2,
                "secs": case1_secs,
                "mean": mean1,
                "std": std1,
            },
            "case2": {
                "input": [160, 128],
                "output": [out2_c0.width, out2_c0.height],
                "scale": 4,
                "creativity_0_vs_8_max_diff": creativity_max_diff,
                "creativity_0_vs_8_mean_diff": creativity_mean_diff,
            },
            "case3": {
                "input": [320, 280],
                "output": [out3_b1.width, out3_b1.height],
                "scale": 4,
                "tiles": 4,
                "batch_1_vs_2_max_diff": batch_max_diff,
                "batch_1_vs_2_mean_diff": batch_mean_diff,
                "seam_ratio_x1024": seam_ratio,
            },
            "case4": {
                "raw_t_vs_creativity_max_diff": raw_t_max_diff,
                "raw_t_vs_creativity_mean_diff": raw_t_mean_diff,
                "cancelled_after_tile": cancelled_at,
            }
        });
        std::fs::write(
            root.join("receipt.json"),
            serde_json::to_vec_pretty(&receipt).unwrap(),
        )
        .expect("write receipt.json");
    }

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED kandinsky_imagesr_real_weights::real_weights_kandinsky_imagesr_2_cuda_proof"
    );
}
