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

fn make_photo_like_image(width: u32, height: u32) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        let fy = y as f32 / height.max(1) as f32;
        for x in 0..width {
            let fx = x as f32 / width.max(1) as f32;
            let wave = ((fx * 19.0).sin() * (fy * 13.0).cos()) * 0.5 + 0.5;
            let sky = (1.0 - fy).powf(1.2);
            let hill = if fy > 0.55 + 0.08 * (fx * 9.0).sin() {
                1.0
            } else {
                0.0
            };
            let r = ((0.22 + 0.55 * sky * (1.0 - hill) + 0.28 * hill * wave) * 255.0)
                .clamp(0.0, 255.0) as u8;
            let g = ((0.28 + 0.42 * sky * (1.0 - hill) + 0.46 * hill * (0.5 + 0.5 * wave)) * 255.0)
                .clamp(0.0, 255.0) as u8;
            let b = ((0.35 + 0.58 * sky * (1.0 - hill) + 0.14 * hill * (1.0 - wave)) * 255.0)
                .clamp(0.0, 255.0) as u8;
            pixels.extend_from_slice(&[r, g, b]);
        }
    }
    Image {
        width,
        height,
        pixels,
    }
}

fn make_illustration_image(width: u32, height: u32) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    let radius = width.min(height) as f32 * 0.32;
    for y in 0..height {
        for x in 0..width {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let (r, g, b) = if (dist - radius).abs() < 3.0 {
                (20, 24, 34)
            } else if dist < radius {
                if ((x / 12) + (y / 12)) % 2 == 0 {
                    (238, 178, 52)
                } else {
                    (222, 92, 62)
                }
            } else if y > (height * 3) / 4 {
                (44, 118, 96)
            } else {
                (234, 241, 248)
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

fn make_grid_text_pattern(width: u32, height: u32) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            // Offset grid lines by +3 LR pixels so synthetic grid edges do not coincide with
            // tile boundaries (LR 24, 64, 256 -> HR 96, 256, 1024).
            let major_grid = (x + 3) % 32 == 0 || (y + 3) % 32 == 0;
            let minor_grid = (x + 3) % 8 == 0 || (y + 3) % 8 == 0;
            // Crisp horizontal/vertical glyph-like bars spanning tile seams (x~192..256, y~192..256).
            let bar = (y % 24 >= 6 && y % 24 <= 10 && x % 18 >= 3 && x % 18 <= 14)
                || (x % 36 >= 6 && x % 36 <= 8 && y % 24 >= 4 && y % 24 <= 18);
            let (r, g, b) = if major_grid {
                (22, 34, 62)
            } else if bar {
                (38, 38, 42)
            } else if minor_grid {
                (186, 198, 214)
            } else {
                let bg = (232 + ((x + y) % 16)) as u8;
                (bg, bg.saturating_sub(4), bg.saturating_sub(10))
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

/// Measure vertical/horizontal gradient ratio across the tile-overlap seam vs adjacent interior rows/cols.
fn seam_continuity_ratio(img: &Image, seam_x: usize, seam_y: usize) -> (f64, f64) {
    let w = img.width as usize;
    let h = img.height as usize;
    let row_grad = |y: usize| -> f64 {
        let mut sum = 0.0;
        for x in 0..w {
            let a = (y * w + x) * 3;
            let b = ((y + 1) * w + x) * 3;
            for c in 0..3 {
                sum += f64::from(img.pixels[a + c].abs_diff(img.pixels[b + c]));
            }
        }
        sum / (w * 3) as f64
    };
    let col_grad = |x: usize| -> f64 {
        let mut sum = 0.0;
        for y in 0..h {
            let a = (y * w + x) * 3;
            let b = (y * w + (x + 1)) * 3;
            for c in 0..3 {
                sum += f64::from(img.pixels[a + c].abs_diff(img.pixels[b + c]));
            }
        }
        sum / (h * 3) as f64
    };
    let seam_y_g = row_grad(seam_y.min(h - 2));
    let ref_y_g = (row_grad(seam_y.saturating_sub(2)) + row_grad((seam_y + 2).min(h - 2))) * 0.5;
    let seam_x_g = col_grad(seam_x.min(w - 2));
    let ref_x_g = (col_grad(seam_x.saturating_sub(2)) + col_grad((seam_x + 2).min(w - 2))) * 0.5;
    (seam_y_g / ref_y_g.max(1.0), seam_x_g / ref_x_g.max(1.0))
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
    let (creativity_max_diff, creativity_mean_diff) = rgb8_diff(&out2_c0, &out2_c8);
    assert!(
        creativity_mean_diff > 0.1 && creativity_max_diff >= 3,
        "creativity 0 vs 8 produced negligible change: max={creativity_max_diff}, mean={creativity_mean_diff:.3}"
    );

    // Case 3: multi-tile fine grid + text 320x280 at x4 creativity=4 (4 tiles = 2x2 grid),
    // verifying seam continuity and tile_batch_size=2 vs 1 parity.
    let in3 = make_grid_text_pattern(320, 280);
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
    let (batch_max_diff, batch_mean_diff) = rgb8_diff(&out3_b1, &out3_b2);
    assert!(
        batch_mean_diff <= 1.0 && batch_max_diff <= 4,
        "tile_batch_size=2 vs 1 diverged: max={batch_max_diff}, mean={batch_mean_diff:.3}"
    );
    // Tile 0 ends at HR y=1024 and x=1024 for 320x280 x4 (tops=[0, 24], lefts=[0, 64]).
    let (seam_y_ratio, seam_x_ratio) = seam_continuity_ratio(&out3_b1, 1023, 1023);
    assert!(
        seam_y_ratio < 5.0 && seam_x_ratio < 5.0,
        "multi-tile seam discontinuity detected: y_ratio={seam_y_ratio:.3}, x_ratio={seam_x_ratio:.3}"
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
                "seam_y_ratio": seam_y_ratio,
                "seam_x_ratio": seam_x_ratio,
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
