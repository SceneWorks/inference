use gen_core::imageops::{
    fit::{FitGeometry, FitMode},
    resize_lanczos_rgba_u8, resize_lanczos_u8,
};

#[test]
fn crop_keeps_center_and_pad_keeps_the_whole_image_on_black() {
    let source: Vec<u8> = [10, 20, 30, 40, 50, 60, 70, 80]
        .into_iter()
        .flat_map(|v| [v, v, v])
        .collect();
    let crop = FitGeometry::new((4, 2), (2, 2), FitMode::Crop).unwrap();
    assert_eq!(
        crop.apply(&source, 3).unwrap(),
        [20, 30, 60, 70]
            .into_iter()
            .flat_map(|v| [v, v, v])
            .collect::<Vec<_>>()
    );
    let pad = FitGeometry::new((4, 2), (4, 4), FitMode::Pad).unwrap();
    let mut expected = vec![0; 12];
    expected.extend_from_slice(&source);
    expected.extend_from_slice(&[0; 12]);
    assert_eq!(pad.apply(&source, 3).unwrap(), expected);
    assert_eq!(pad.canvas_region, [0, 1, 4, 3]);
    assert_eq!(pad.normalized_box([0., 0., 1., 1.]), [0.25, 0., 0.75, 1.]);
    assert_eq!(crop.normalized_box([0., 0.25, 1., 0.75]), [0., 0., 1., 1.]);
}

#[test]
fn crop_window_matches_full_resize_and_masks_follow_identical_geometry() {
    for (source, target) in [((7, 3), (3, 5)), ((3, 7), (5, 3)), ((12, 5), (4, 4))] {
        let pixels: Vec<u8> = (0..source.0 * source.1)
            .flat_map(|v| [(v * 7) as u8, (v * 11) as u8, v as u8])
            .collect();
        let g = FitGeometry::new(source, target, FitMode::Crop).unwrap();
        let full = resize_lanczos_u8(
            &pixels,
            source.1 as usize,
            source.0 as usize,
            g.resized.1 as usize,
            g.resized.0 as usize,
        )
        .unwrap();
        let mut kept = Vec::new();
        for y in g.source_region[1]..g.source_region[3] {
            for x in g.source_region[0]..g.source_region[2] {
                let i = ((y * g.resized.0 + x) * 3) as usize;
                kept.extend(full[i..i + 3].iter().map(|&v| v as u8));
            }
        }
        assert_eq!(g.apply(&pixels, 3).unwrap(), kept);
        let mask: Vec<u8> = pixels.chunks_exact(3).map(|p| p[0]).collect();
        assert_eq!(
            g.apply(&mask, 1).unwrap(),
            kept.chunks_exact(3).map(|p| p[0]).collect::<Vec<_>>()
        );
    }
}

#[test]
fn rgba_resampling_preserves_alpha_and_opaque_pad_bars() {
    let source = [
        255, 0, 0, 0, 0, 200, 0, 128, 0, 0, 255, 255, 80, 90, 100, 255,
    ];
    let g = FitGeometry::new((2, 2), (4, 4), FitMode::Crop).unwrap();
    let expected: Vec<u8> = resize_lanczos_rgba_u8(&source, 2, 2, 4, 4)
        .unwrap()
        .into_iter()
        .map(|v| v as u8)
        .collect();
    assert_eq!(g.apply(&source, 4).unwrap(), expected);
    let pad = FitGeometry::new((2, 2), (2, 4), FitMode::Pad)
        .unwrap()
        .apply(&source, 4)
        .unwrap();
    assert_eq!(&pad[..8], &[0, 0, 0, 255, 0, 0, 0, 255]);
    // No resize: retain hidden RGB exactly in the original transparent pixel.
    assert_eq!(&pad[8..24], &source);
    assert_eq!(&pad[24..], &[0, 0, 0, 255, 0, 0, 0, 255]);
}

#[test]
fn extreme_cover_is_bounded_and_bad_buffers_are_rejected() {
    let g = FitGeometry::new((1, 100_000), (256, 16), FitMode::Crop).unwrap();
    assert_eq!(g.resized, (256, 25_600_000));
    assert_eq!(
        g.apply(&vec![73; 300_000], 3).unwrap(),
        vec![73; 256 * 16 * 3]
    );
    assert!(g.apply(&[], 3).is_err());
    assert!(FitGeometry::new((0, 1), (4, 4), FitMode::Pad).is_err());
}
