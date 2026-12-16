//! Explicit Apple Silicon real-weight proof for Kandinsky ImageSR 2.0 (`kandinsky_imagesr_2`).
//!
//! Runs via `model-inference-proofs.yml` with `KANDINSKY_IMAGESR_2_SNAPSHOT` pointing to the
//! pinned ungated `kandinskylab/Kandinsky-ImageSR-2.0@124c46dec91d01085e2f13cb791bb8ca04ff5722`
//! snapshot.

use std::path::{Path, PathBuf};

use mlx_gen::gen_core::transform::{KandinskyImageSrOptions, TargetSize, TransformRequest};
use mlx_gen::gen_core::Error;
use mlx_gen::{CancelFlag, Image, LoadSpec, Progress, WeightsSource};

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

fn save_rgb_png(dir: &Path, name: &str, img: &Image) {
    let path = dir.join(name);
    let buf = image::RgbImage::from_raw(img.width, img.height, img.pixels.clone())
        .expect("valid RGB image dimensions");
    buf.save(&path)
        .unwrap_or_else(|e| panic!("failed to save {}: {e}", path.display()));
}

fn mean_and_max_abs_diff(a: &Image, b: &Image) -> (f64, u8) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    assert_eq!(a.pixels.len(), b.pixels.len());
    let mut sum = 0u64;
    let mut max_d = 0u8;
    for (&pa, &pb) in a.pixels.iter().zip(&b.pixels) {
        let d = pa.abs_diff(pb);
        sum += u64::from(d);
        max_d = max_d.max(d);
    }
    (sum as f64 / a.pixels.len().max(1) as f64, max_d)
}

fn pixel_stddev(img: &Image) -> f64 {
    let n = img.pixels.len() as f64;
    let mean = img.pixels.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = img
        .pixels
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.sqrt()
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
fn real_weights_kandinsky_imagesr_2_mlx_proof() {
    let snapshot = PathBuf::from(
        std::env::var_os("KANDINSKY_IMAGESR_2_SNAPSHOT")
            .expect("KANDINSKY_IMAGESR_2_SNAPSHOT must point to pinned Kandinsky-ImageSR-2.0 dir"),
    );
    let output_dir = std::env::var_os("MODEL_PROOF_OUTPUT_DIR").map(PathBuf::from);
    if let Some(dir) = &output_dir {
        std::fs::create_dir_all(dir).expect("create MODEL_PROOF_OUTPUT_DIR");
    }

    let registry = mlx_gen_kandinsky_imagesr::provider_registry().expect("provider registry");
    let transform = registry
        .load_transform(
            "kandinsky_imagesr_2",
            &LoadSpec::new(WeightsSource::Dir(snapshot)),
        )
        .expect("load kandinsky_imagesr_2 transform");
    assert_eq!(transform.descriptor().id, "kandinsky_imagesr_2");

    // Case 1: Odd/rectangular photo-like 257x193 x2 (default creativity 4).
    let photo = make_photo_like_image(257, 193);
    if let Some(dir) = &output_dir {
        save_rgb_png(dir, "input_photo_257x193.png", &photo);
    }
    let mut photo_steps = Vec::new();
    let req_photo = TransformRequest {
        image: photo.clone(),
        target: TargetSize::Scale(2.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            creativity: Some(4),
            ..Default::default()
        }),
        ..Default::default()
    };
    let completed_photo = transform
        .apply_with_execution_report(&req_photo, &mut |p| {
            if let Progress::Step { current, total } = p {
                photo_steps.push((current, total));
            }
        })
        .expect("case 1: 257x193 x2");
    let photo_out_dims = (completed_photo.image.width, completed_photo.image.height);
    assert_eq!(photo_out_dims, (514, 386));
    assert!(!photo_steps.is_empty());
    let photo_stddev = pixel_stddev(&completed_photo.image);
    assert!(photo_stddev > 5.0);
    if let Some(dir) = &output_dir {
        save_rgb_png(dir, "output_photo_x2_c4.png", &completed_photo.image);
    }

    // Case 4b: Raw one_step_t=0.15 must match creativity=4 on x2 exactly.
    let req_raw_t = TransformRequest {
        image: photo,
        target: TargetSize::Scale(2.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            one_step_t: Some(0.15),
            ..Default::default()
        }),
        ..Default::default()
    };
    let out_raw_t = transform
        .apply(&req_raw_t, &mut |_| {})
        .expect("case 4b: raw one_step_t=0.15 x2");
    let (raw_t_mean_diff, raw_t_max_diff) =
        mean_and_max_abs_diff(&completed_photo.image, &out_raw_t);
    assert_eq!(
        raw_t_max_diff, 0,
        "one_step_t=0.15 must match creativity=4 exactly on x2 (mean={raw_t_mean_diff})"
    );
    drop(completed_photo);
    drop(out_raw_t);

    // Case 2: Small illustration 160x128 x4 at creativity=0 and creativity=8.
    let illus = make_illustration_image(160, 128);
    if let Some(dir) = &output_dir {
        save_rgb_png(dir, "input_illus_160x128.png", &illus);
    }
    let out_illus_c0 = transform
        .apply(
            &TransformRequest {
                image: illus.clone(),
                target: TargetSize::Scale(4.0),
                kandinsky_imagesr: Some(KandinskyImageSrOptions {
                    creativity: Some(0),
                    ..Default::default()
                }),
                ..Default::default()
            },
            &mut |_| {},
        )
        .expect("case 2a: 160x128 x4 creativity=0");
    let illus_out_dims = (out_illus_c0.width, out_illus_c0.height);
    assert_eq!(illus_out_dims, (640, 512));
    if let Some(dir) = &output_dir {
        save_rgb_png(dir, "output_illus_x4_c0.png", &out_illus_c0);
    }
    let out_illus_c8 = transform
        .apply(
            &TransformRequest {
                image: illus,
                target: TargetSize::Scale(4.0),
                kandinsky_imagesr: Some(KandinskyImageSrOptions {
                    creativity: Some(8),
                    ..Default::default()
                }),
                ..Default::default()
            },
            &mut |_| {},
        )
        .expect("case 2b: 160x128 x4 creativity=8");
    assert_eq!((out_illus_c8.width, out_illus_c8.height), (640, 512));
    if let Some(dir) = &output_dir {
        save_rgb_png(dir, "output_illus_x4_c8.png", &out_illus_c8);
    }
    let (creativity_mean_diff, creativity_max_diff) =
        mean_and_max_abs_diff(&out_illus_c0, &out_illus_c8);
    assert!(
        creativity_mean_diff > 0.1,
        "creativity 0 vs 8 produced negligible change: mean={creativity_mean_diff}, max={creativity_max_diff}"
    );
    drop(out_illus_c0);
    drop(out_illus_c8);

    // Case 3: Multi-tile fine grid+text pattern 320x280 x4 creativity=4 (2x2 = 4 tiles).
    let grid = make_grid_text_pattern(320, 280);
    if let Some(dir) = &output_dir {
        save_rgb_png(dir, "input_grid_320x280.png", &grid);
    }
    let mut grid_b1_steps = Vec::new();
    let out_grid_b1 = transform
        .apply(
            &TransformRequest {
                image: grid.clone(),
                target: TargetSize::Scale(4.0),
                kandinsky_imagesr: Some(KandinskyImageSrOptions {
                    creativity: Some(4),
                    tile_batch_size: Some(1),
                    ..Default::default()
                }),
                ..Default::default()
            },
            &mut |p| {
                if let Progress::Step { current, total } = p {
                    grid_b1_steps.push((current, total));
                }
            },
        )
        .expect("case 3: 320x280 x4 creativity=4 batch=1");
    let grid_out_dims = (out_grid_b1.width, out_grid_b1.height);
    assert_eq!(grid_out_dims, (1280, 1120));
    assert_eq!(grid_b1_steps, vec![(1, 4), (2, 4), (3, 4), (4, 4)]);
    if let Some(dir) = &output_dir {
        save_rgb_png(dir, "output_grid_x4_c4_b1.png", &out_grid_b1);
    }
    // Tile 0 ends at HR y=1024 and x=1024 for 320x280 x4 (tops=[0, 24], lefts=[0, 64]).
    let (seam_y_ratio, seam_x_ratio) = seam_continuity_ratio(&out_grid_b1, 1023, 1023);
    assert!(
        seam_y_ratio < 5.0 && seam_x_ratio < 5.0,
        "multi-tile seam discontinuity detected: y_ratio={seam_y_ratio:.3}, x_ratio={seam_x_ratio:.3}"
    );

    // Case 4a: tile_batch_size=2 vs tile_batch_size=1 parity on multi-tile 320x280 x4.
    let mut grid_b2_steps = Vec::new();
    let out_grid_b2 = transform
        .apply(
            &TransformRequest {
                image: grid.clone(),
                target: TargetSize::Scale(4.0),
                kandinsky_imagesr: Some(KandinskyImageSrOptions {
                    creativity: Some(4),
                    tile_batch_size: Some(2),
                    ..Default::default()
                }),
                ..Default::default()
            },
            &mut |p| {
                if let Progress::Step { current, total } = p {
                    grid_b2_steps.push((current, total));
                }
            },
        )
        .expect("case 4a: 320x280 x4 creativity=4 batch=2");
    assert_eq!(grid_b2_steps, vec![(2, 4), (4, 4)]);
    if let Some(dir) = &output_dir {
        save_rgb_png(dir, "output_grid_x4_c4_b2.png", &out_grid_b2);
    }
    let (batch_mean_diff, batch_max_diff) = mean_and_max_abs_diff(&out_grid_b1, &out_grid_b2);
    assert!(
        batch_mean_diff < 1.0 && batch_max_diff <= 8,
        "tile_batch_size=2 vs 1 diverged: mean={batch_mean_diff:.4}, max={batch_max_diff}"
    );
    drop(out_grid_b1);
    drop(out_grid_b2);

    // Case 4c: Mid-run cooperative cancellation after chunk 1 on multi-tile 320x280 x4.
    let cancel = CancelFlag::new();
    let cancel_handle = cancel.clone();
    let cancel_err = transform
        .apply(
            &TransformRequest {
                image: grid,
                target: TargetSize::Scale(4.0),
                cancel,
                kandinsky_imagesr: Some(KandinskyImageSrOptions {
                    creativity: Some(4),
                    tile_batch_size: Some(1),
                    ..Default::default()
                }),
                ..Default::default()
            },
            &mut |p| {
                if let Progress::Step { current, .. } = p {
                    if current >= 1 {
                        cancel_handle.cancel();
                    }
                }
            },
        )
        .expect_err("mid-run cancellation must return Error::Canceled");
    assert!(
        matches!(cancel_err, Error::Canceled),
        "expected Error::Canceled, got {cancel_err:?}"
    );

    if let Some(dir) = &output_dir {
        let receipt = serde_json::json!({
            "model_id": "kandinsky_imagesr_2",
            "backend": "mlx",
            "cases": {
                "photo_257x193_x2_c4": {
                    "input": [257, 193],
                    "output": [photo_out_dims.0, photo_out_dims.1],
                    "stddev": photo_stddev,
                    "raw_t_0_15_mean_diff": raw_t_mean_diff,
                    "raw_t_0_15_max_diff": raw_t_max_diff,
                },
                "illus_160x128_x4_c0_vs_c8": {
                    "input": [160, 128],
                    "output": [illus_out_dims.0, illus_out_dims.1],
                    "creativity_mean_diff": creativity_mean_diff,
                    "creativity_max_diff": creativity_max_diff,
                },
                "grid_320x280_x4_c4_multitile": {
                    "input": [320, 280],
                    "output": [grid_out_dims.0, grid_out_dims.1],
                    "seam_y_ratio": seam_y_ratio,
                    "seam_x_ratio": seam_x_ratio,
                    "batch2_vs_batch1_mean_diff": batch_mean_diff,
                    "batch2_vs_batch1_max_diff": batch_max_diff,
                },
                "mid_run_cancellation": "Error::Canceled",
            }
        });
        std::fs::write(
            dir.join("receipt.json"),
            serde_json::to_string_pretty(&receipt).expect("serialize receipt"),
        )
        .expect("write receipt.json");
    }

    crate::model_inference_device::record_model_inference_device();
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED kandinsky_imagesr_real_weights::real_weights_kandinsky_imagesr_2_mlx_proof"
    );
}
