//! The reference project's own cases (`tests/test_region.py`), plus the byte guarantees SceneWorks
//! adds to the paste-back.

use super::*;
use gen_core::imageops::{resize_bicubic_u8, resize_lanczos_u8};

/// Smooth, deterministic colour variation with no flat areas and no hard edges.
fn scene(width: usize, height: usize, seed: u32) -> Image {
    let (cells_x, cells_y) = (width / 32, height / 32);
    let mut state = seed.wrapping_mul(0x9E37_79B9) | 1;
    let cells: Vec<u8> = (0..cells_x * cells_y * 3)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as u8
        })
        .collect();
    let pixels = resize_bicubic_u8(&cells, cells_y, cells_x, height, width).unwrap();
    Image {
        width: width as u32,
        height: height as u32,
        pixels: pixels.iter().map(|&v| v as u8).collect(),
    }
}

fn with_square(pixels: &mut [f32], width: usize, (x0, y0): (usize, usize), side: usize) {
    for y in y0..y0 + side {
        for x in x0..x0 + side {
            pixels[(y * width + x) * 3..][..3].copy_from_slice(&[0.9, 0.1, 0.1]);
        }
    }
}

fn edited(source: &Image, at: (usize, usize), side: usize) -> Vec<f32> {
    let mut pixels = unit_pixels(source);
    with_square(&mut pixels, source.width as usize, at, side);
    pixels
}

fn square_core(width: usize, height: usize, (x0, y0): (usize, usize), side: usize) -> Vec<bool> {
    (0..width * height)
        .map(|at| {
            (x0..x0 + side).contains(&(at % width)) && (y0..y0 + side).contains(&(at / width))
        })
        .collect()
}

const ALL_OPEN: OpenSides = OpenSides {
    left: true,
    top: true,
    right: true,
    bottom: true,
};

/// Mean absolute difference over `columns × rows`.
fn moved(
    a: &[f32],
    b: &[f32],
    width: usize,
    columns: std::ops::Range<usize>,
    rows: std::ops::Range<usize>,
) -> f32 {
    let mut sum = 0.0;
    for y in rows.clone() {
        for at in (y * width + columns.start) * 3..(y * width + columns.end) * 3 {
            sum += (a[at] - b[at]).abs();
        }
    }
    sum / (rows.len() * columns.len() * 3) as f32
}

#[test]
fn local_edit_gets_a_padded_box_on_the_grid() {
    let source = scene(640, 512, 1);
    let region = find_edit_region(&edited(&source, (280, 240), 120), &source)
        .unwrap()
        .unwrap();
    let b = region.bounds;
    assert!(b.x0 <= 280 - 64 && b.y0 <= 240 - 64 && b.x1 >= 400 + 64 && b.y1 >= 360 + 64);
    assert!([b.x0, b.y0, b.x1, b.y1]
        .iter()
        .all(|edge| edge % BOX_GRID == 0));
    assert!(b.frame_share(640, 512) < 0.6);
    assert!(region.core[300 * 640 + 340] && !region.core[20 * 640 + 20]);
}

#[test]
fn small_edit_box_has_the_minimum_side() {
    let source = scene(640, 512, 1);
    let region = find_edit_region(&edited(&source, (100, 100), 48), &source)
        .unwrap()
        .unwrap();
    assert!(region.bounds.width() >= 256 && region.bounds.height() >= 256);
}

#[test]
fn no_change_finds_no_region() {
    let source = scene(640, 512, 1);
    assert!(find_edit_region(&unit_pixels(&source), &source)
        .unwrap()
        .is_none());
}

#[test]
fn global_change_covers_the_frame() {
    let source = scene(640, 512, 1);
    let region = find_edit_region(&unit_pixels(&scene(640, 512, 2)), &source)
        .unwrap()
        .unwrap();
    assert!(region.bounds.frame_share(640, 512) > 0.7);
}

#[test]
fn box_reaches_the_edge_of_a_frame_the_scale_does_not_divide() {
    // Read at a third; neither edge is a multiple of 3.
    let (width, height) = (2576, 2560);
    let source = scene(width, height, 1);
    let region = find_edit_region(&edited(&source, (width - 300, height - 300), 300), &source)
        .unwrap()
        .unwrap();
    assert_eq!(region.scale, 3);
    assert_eq!(region.core.len(), width * height);
    let b = region.bounds;
    assert_eq!((b.x1, b.y1), (width, height));
    assert!([b.x0, b.y0, b.x1, b.y1]
        .iter()
        .all(|edge| edge % BOX_GRID == 0));
}

#[test]
fn feather_is_solid_inside_and_open_at_the_picture_edge() {
    let across = feather_profile(0, 512, 1024, 1);
    assert!(across[2] > 0.99 && across[256] > 0.99 && across[511] < 0.5);
    let down = feather_profile(256, 768, 768, 1);
    assert!(down[0] < 0.5 && down[244] > 0.99 && down[511] > 0.99);
}

#[test]
fn tone_match_removes_drift_outside_the_edit() {
    let source = unit_pixels(&scene(640, 480, 1));
    let mut crop = source.clone();
    with_square(&mut crop, 640, (200, 200), 100);
    crop.iter_mut().for_each(|v| *v += 0.04);
    let core = square_core(640, 480, (200, 200), 100);
    let matched = tone_matched(crop, &source, core, (640, 480), 1, ALL_OPEN).unwrap();
    assert!(moved(&matched, &source, 640, 520..620, 400..460) < 0.01);
    assert!(moved(&matched, &source, 640, 230..270, 230..270) > 0.2);
}

#[test]
fn tone_match_with_an_edit_filling_most_of_the_crop() {
    let source = unit_pixels(&scene(640, 640, 1));
    let mut crop = source.clone();
    with_square(&mut crop, 640, (100, 100), 440);
    crop.iter_mut().for_each(|v| *v += 0.04);
    let core = square_core(640, 640, (100, 100), 440);
    let matched = tone_matched(crop, &source, core, (640, 640), 1, ALL_OPEN).unwrap();
    assert!(moved(&matched, &source, 640, 0..640, 0..40) < 0.01);
    assert!(moved(&matched, &source, 640, 220..420, 220..420) > 0.2);
}

#[test]
fn shadow_beside_the_edit_does_not_tint_it() {
    let source = unit_pixels(&scene(640, 480, 1));
    let mut crop = source.clone();
    with_square(&mut crop, 640, (200, 200), 100);
    for y in 300..360 {
        for value in &mut crop[(y * 640 + 180) * 3..(y * 640 + 320) * 3] {
            *value -= 0.08;
        }
    }
    let core = square_core(640, 480, (200, 200), 100);
    let before = crop.clone();
    let matched = tone_matched(crop, &source, core, (640, 480), 1, ALL_OPEN).unwrap();
    assert!(moved(&matched, &before, 640, 230..270, 230..270) < 0.01);
}

fn cropped(pixels: &[f32], width: usize, b: RegionBox) -> Vec<f32> {
    (b.y0..b.y1)
        .flat_map(|y| &pixels[(y * width + b.x0) * 3..(y * width + b.x1) * 3])
        .copied()
        .collect()
}

#[test]
fn paste_keeps_the_source_bytes_outside_the_box_and_the_edit_inside() {
    let source = scene(640, 512, 1);
    let mut result = edited(&source, (280, 240), 120);
    let region = find_edit_region(&result, &source).unwrap().unwrap();
    // The finished crop drifts in tone, which must not leak past the box either.
    result.iter_mut().for_each(|v| *v = (*v + 0.03).min(1.0));
    let b = region.bounds;
    let pasted = paste_edit_region(&source, &cropped(&result, 640, b), &region).unwrap();
    for (at, (new, old)) in pasted
        .pixels
        .chunks_exact(3)
        .zip(source.pixels.chunks_exact(3))
        .enumerate()
    {
        let (x, y) = (at % 640, at / 640);
        if !((b.x0..b.x1).contains(&x) && (b.y0..b.y1).contains(&y)) {
            assert_eq!(new, old, "pixel ({x}, {y}) is outside {b:?}");
        }
    }
    let centre = &pasted.pixels[(300 * 640 + 340) * 3..][..3];
    assert!(
        centre[0] > 220 && centre[1] < 35 && centre[2] < 35,
        "{centre:?}"
    );
}

#[test]
fn an_unchanged_crop_pastes_back_as_the_source() {
    let source = scene(640, 512, 1);
    let region = find_edit_region(&edited(&source, (0, 240), 120), &source)
        .unwrap()
        .unwrap();
    assert_eq!(region.bounds.x0, 0);
    let crop = cropped(&unit_pixels(&source), 640, region.bounds);
    assert_eq!(
        paste_edit_region(&source, &crop, &region).unwrap().pixels,
        source.pixels
    );
}

#[test]
fn mismatched_buffers_are_refused() {
    let source = scene(640, 512, 1);
    let prediction = edited(&source, (280, 240), 120);
    assert!(find_edit_region(&prediction[3..], &source).is_err());
    let region = find_edit_region(&prediction, &source).unwrap().unwrap();
    assert!(paste_edit_region(&source, &prediction, &region).is_err());
    let smaller = scene(256, 256, 1);
    let crop = cropped(&prediction, 640, region.bounds);
    assert!(paste_edit_region(&smaller, &crop, &region).is_err());
}

#[test]
fn a_reference_is_fitted_without_stretching() {
    let image = |width, height| Image {
        width,
        height,
        pixels: vec![90; (width * height * 3) as usize],
    };
    let fitted = |from: (u32, u32), to: (u32, u32)| {
        let out = fit_reference(&image(from.0, from.1), to.0, to.1, resize_lanczos_u8).unwrap();
        assert_eq!(out.pixels.len(), (out.width * out.height * 3) as usize);
        (out.width, out.height)
    };
    // A portrait in a landscape region leaves room at its sides, on the 16 px grid.
    assert_eq!(fitted((300, 600), (512, 256)), (128, 256));
    assert_eq!(fitted((500, 300), (256, 512)), (256, 144));
    // Nearly the region's shape: cropped a little to fill it.
    assert_eq!(fitted((1000, 520), (512, 256)), (512, 256));
    assert_eq!(fitted((40, 1000), (256, 256)), (16, 256));
    assert!(fit_reference(&image(0, 10), 256, 256, resize_lanczos_u8).is_err());
}
