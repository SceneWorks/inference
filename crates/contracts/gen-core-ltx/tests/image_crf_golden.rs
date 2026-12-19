//! Explicit external-codec comparison against the pinned upstream PyAV reference.

use gen_core::{CancelFlag, Image, LtxImageRecompression};
use gen_core_ltx::image_crf::recompress;

#[allow(dead_code)]
#[path = "fixtures/image_crf/cases.rs"]
mod cases;

#[test]
#[cfg(not(target_os = "ios"))]
fn upstream_rgb_golden() {
    // Ordinary contracts tests are independent of external media tooling. The Windows
    // codec lane and explicit local runs provide the exact executable to exercise.
    let Some(program) = std::env::var_os("LTX_CODEC_TEST_FFMPEG") else {
        return;
    };
    assert!(
        !program.is_empty(),
        "the configured FFmpeg path must be non-empty"
    );
    let codec = LtxImageRecompression::Ffmpeg {
        program: program.clone().into(),
    };
    let version = std::process::Command::new(program)
        .arg("-version")
        .output()
        .unwrap();
    assert!(version.status.success());
    println!(
        "{}",
        String::from_utf8_lossy(&version.stdout)
            .lines()
            .next()
            .unwrap()
    );
    let reference_dir =
        std::env::var_os("LTX_CODEC_TEST_REFERENCE_DIR").map(std::path::PathBuf::from);
    let cancel = CancelFlag::default();
    let (max_allowed, mean_allowed) = cases::tolerances();
    let mut failures = Vec::new();
    for case in cases::CASES {
        let source = Image {
            width: case.width,
            height: case.height,
            pixels: case.input.to_vec(),
        };
        let actual = recompress(&source, case.crf, Some(&codec), &cancel).unwrap();
        assert_eq!((actual.width, actual.height), case.output_size());
        let reference = reference_dir.as_ref().map_or_else(
            || case.golden.to_vec(),
            |root| std::fs::read(root.join(case.reference_name)).unwrap(),
        );
        assert_eq!(actual.pixels.len(), reference.len());
        let mut max = 0;
        let mut sum = 0u64;
        for (&value, &expected) in actual.pixels.iter().zip(&reference) {
            let error = value.abs_diff(expected);
            max = max.max(error);
            sum += u64::from(error);
        }
        let mean = sum as f32 / actual.pixels.len() as f32;
        println!(
            "LTX_CRF_RGB crf={} input={}x{} max_rgb={max} mean_rgb={mean:.5}",
            case.crf, case.width, case.height
        );
        if f32::from(max) > max_allowed || mean > mean_allowed {
            failures.push((case.reference_name, max, mean));
        }
    }
    assert!(
        failures.is_empty(),
        "CRF reference deviations: {failures:?}"
    );
}
