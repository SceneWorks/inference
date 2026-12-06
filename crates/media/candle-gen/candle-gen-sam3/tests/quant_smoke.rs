//! SAM3 quantization smoke (sc-6246): build the image segmenter + tracker dense / Q8 / Q4 from the
//! real `facebook/sam3` weights and check that Q8 stays near-lossless vs the dense baseline while Q4
//! stays coherent (the candle twin of `mlx-gen-sam3`'s `quant_smoke`).
//!
//! **KNOWN LIMITATION (sc-6361):** quantizing SAM3's PE vision ViT backbone yields NaN masks / zero
//! detections, because the backbone's massive activations overflow GGUF's f16 q8_1 block scale
//! (`amax/127` -> inf -> NaN). This is a model dynamic-range limitation, hardware-agnostic — NOT a
//! candle or Blackwell kernel bug: candle's GGUF `QMatMul` is correct on sm_120 (Q8/Q4 over
//! f32/f16/bf16 verified in isolation; seedvr2's DiT quantizes near-losslessly on the same box), and
//! the SAM3 heads (text/detector/geometry/mask) quantize fine — only the backbone breaks. Off-Mac the
//! worker therefore defaults to **dense** (bit-exact, fits the box, quant saves ~nothing); to use a
//! heads-only Q8 keep the backbone dense and re-validate here.
//!
//! `#[ignore]` until weights + fixtures are staged on the box (sc-6248). Run:
//!   SAM3_WEIGHTS=<snapshot> SAM3_E2E_FIXTURE=<e2e_fixture.safetensors> \
//!   SAM3_TRACKER_FIXTURE=<tracker_fixture.safetensors> \
//!     cargo test -p candle-gen-sam3 --release --features cuda --test integration quant_smoke:: -- --ignored --nocapture

use std::path::Path;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::default_device;
use candle_gen::gen_core::Quant;
use candle_gen::testkit::{tensor_cosine_device_sums, tensor_iou, Denom};
use candle_gen_sam3::{Instance, Sam3ImageSegmenter, Sam3Precision, Sam3Tracker, Weights};

/// Sign-threshold mask logits at 0 → {0,1} f32 (the binary mask depends only on the logit sign).
fn binarize(logits: &Tensor) -> Tensor {
    logits.gt(0f64).unwrap().to_dtype(DType::F32).unwrap()
}

/// Box IoU for xyxy boxes.
fn box_iou_xyxy(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let uni = area_a + area_b - inter;
    if uni <= 0.0 {
        1.0
    } else {
        inter / uni
    }
}

/// Worst index-aligned mask IoU between two instance lists (must be equal length).
fn worst_iou(a: &[Instance], b: &[Instance]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| tensor_iou(&x.mask, &y.mask))
        .fold(1.0f32, f32::min)
}

/// Worst index-aligned box IoU between two instance lists (must be equal length).
fn worst_box_iou(a: &[Instance], b: &[Instance]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| box_iou_xyxy(x.box_xyxy, y.box_xyxy))
        .fold(1.0f32, f32::min)
}

fn load_weights_with_precision(path: &str, device: &Device, precision: Sam3Precision) -> Weights {
    let wp = Path::new(path);
    if wp.is_dir() {
        Weights::from_dir_with_precision(wp, device, precision)
    } else {
        Weights::from_file_with_precision(wp, device, precision)
    }
    .expect("load sam3 weights")
}

fn load_weights(path: &str, device: &Device) -> Weights {
    let wp = Path::new(path);
    if wp.is_dir() {
        Weights::from_dir(wp, device)
    } else {
        Weights::from_file(wp, device)
    }
    .expect("load sam3 weights")
}

fn fx_i32(fx: &Weights, key: &str) -> Vec<i32> {
    fx.require(key)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .map(|&v| v as i32)
        .collect()
}

fn segment(seg: &Sam3ImageSegmenter, fx: &Weights) -> Vec<Instance> {
    let pixel_values = fx.require("pixel_values").unwrap();
    let input_ids = fx.require("input_ids").unwrap();
    let mask = fx_i32(fx, "attention_mask");
    seg.segment(&pixel_values, &input_ids, &mask, (1.0, 1.0), 0.5, 0.5)
        .expect("segment")
}

#[test]
#[ignore = "needs staged facebook/sam3 weights (SAM3_WEIGHTS) + SAM3_E2E_FIXTURE — sc-6248"]
fn quantized_segmenter_stays_close_to_dense() {
    let weights_path =
        std::env::var("SAM3_WEIGHTS").expect("set SAM3_WEIGHTS to the facebook/sam3 snapshot");
    let fixture_path =
        std::env::var("SAM3_E2E_FIXTURE").expect("set SAM3_E2E_FIXTURE to the oracle dump");

    let device = default_device().expect("default device");
    let w = load_weights(&weights_path, &device);
    let fx = Weights::from_file(&fixture_path, &device).expect("load e2e fixture");

    // Dense baseline (a fresh model per precision — quantize mutates in place).
    let dense = segment(&Sam3ImageSegmenter::from_weights(&w).unwrap(), &fx);

    let mut q8 = Sam3ImageSegmenter::from_weights(&w).unwrap();
    q8.quantize(Quant::Q8).expect("quantize q8");
    let q8_inst = segment(&q8, &fx);

    let mut q4 = Sam3ImageSegmenter::from_weights(&w).unwrap();
    q4.quantize(Quant::Q4).expect("quantize q4");
    let q4_inst = segment(&q4, &fx);

    println!(
        "instances: dense {} | Q8 {} | Q4 {}",
        dense.len(),
        q8_inst.len(),
        q4_inst.len()
    );

    // Q8 is near-lossless: same instance set as dense, near-identical masks.
    assert_eq!(q8_inst.len(), dense.len(), "Q8 instance count != dense");
    let q8_iou = worst_iou(&dense, &q8_inst);
    println!("Q8 vs dense: worst mask IoU = {q8_iou:.4}");
    assert!(q8_iou > 0.95, "Q8 worst mask IoU {q8_iou:.4} below 0.95");

    // Q4 stays coherent: it still finds the people.
    assert!(!q4_inst.is_empty(), "Q4 found no instances");
    if q4_inst.len() == dense.len() {
        let q4_iou = worst_iou(&dense, &q4_inst);
        println!("Q4 vs dense: worst mask IoU = {q4_iou:.4}");
        assert!(q4_iou > 0.80, "Q4 worst mask IoU {q4_iou:.4} below 0.80");
    } else {
        println!(
            "Q4 instance count {} differs from dense {} (coarser quant; coherence-only check)",
            q4_inst.len(),
            dense.len()
        );
    }

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED quant_smoke::quantized_segmenter_stays_close_to_dense"
    );
}

#[test]
#[ignore = "needs staged facebook/sam3 weights (SAM3_WEIGHTS) + SAM3_TRACKER_FIXTURE — sc-6248"]
fn quantized_tracker_stays_close_to_dense() {
    let weights_path =
        std::env::var("SAM3_WEIGHTS").expect("set SAM3_WEIGHTS to the facebook/sam3 snapshot");
    let fixture_path =
        std::env::var("SAM3_TRACKER_FIXTURE").expect("set SAM3_TRACKER_FIXTURE to the oracle dump");

    let device = default_device().expect("default device");
    let w = load_weights(&weights_path, &device);
    let fx = Weights::from_file(&fixture_path, &device).expect("load tracker fixture");

    let pixel_values = fx.require("pixel_values").unwrap();
    let box_v = fx
        .require("box_1008")
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let box_xyxy = [box_v[0], box_v[1], box_v[2], box_v[3]];

    let dense = Sam3Tracker::from_weights(&w)
        .unwrap()
        .segment(&pixel_values, box_xyxy)
        .expect("dense segment");

    let mut q8 = Sam3Tracker::from_weights(&w).unwrap();
    q8.quantize(Quant::Q8).expect("quantize tracker q8");
    let q8 = q8.segment(&pixel_values, box_xyxy).expect("q8 segment");

    let cos = tensor_cosine_device_sums(&dense.low_res, &q8.low_res, Denom::Exact);
    let mask_iou = tensor_iou(&binarize(&dense.low_res), &binarize(&q8.low_res));
    println!(
        "tracker Q8 vs dense: mask logit cosine={cos:.5} binary IoU={mask_iou:.4} (iou dense={:.3} q8={:.3})",
        dense.iou, q8.iou
    );
    // Primary near-lossless gate: the mask logits are essentially identical (cosine ~1).
    assert!(
        cos > 0.999,
        "tracker Q8 mask logit cosine {cos:.5} below 0.999"
    );
    assert!(
        mask_iou > 0.85,
        "tracker Q8 binary IoU {mask_iou:.4} below 0.85"
    );

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED quant_smoke::quantized_tracker_stays_close_to_dense"
    );
}

/// OPT-24 / SW-7451 real-checkpoint parity proof: verifies BF16 and selective-Q8
/// (`Bf16SelectiveQ8`, skipping the `sc-6361` PE ViT backbone) achieve box & mask IoU >= 0.998 vs
/// dense F32 on the staged `facebook/sam3` checkpoint while halving+ resident weight bytes.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn bf16_and_selective_q8_segmenter_match_f32_oracle() {
    let weights_path =
        std::env::var("SAM3_WEIGHTS").expect("set SAM3_WEIGHTS to the facebook/sam3 snapshot");
    let fixture_path =
        std::env::var("SAM3_E2E_FIXTURE").expect("set SAM3_E2E_FIXTURE to the oracle dump");

    let device = default_device().expect("default device");
    let fx = Weights::from_file(&fixture_path, &device).expect("load e2e fixture");

    let f32_w = load_weights_with_precision(&weights_path, &device, Sam3Precision::F32);
    let f32_seg =
        Sam3ImageSegmenter::from_weights_with_precision(&f32_w, Sam3Precision::F32).unwrap();
    let f32_bytes = f32_seg.resident_weight_bytes();
    let dense = segment(&f32_seg, &fx);
    assert!(
        !dense.is_empty(),
        "F32 oracle must detect at least one instance on fixture"
    );
    drop(f32_seg);
    drop(f32_w);

    for precision in [Sam3Precision::Bf16, Sam3Precision::Bf16SelectiveQ8] {
        let effective = precision.effective_for_device(&device);
        if effective == Sam3Precision::F32 {
            println!(
                "skipping {precision:?} on {device:?} (effective precision falls back to F32)"
            );
            continue;
        }
        let w = load_weights_with_precision(&weights_path, &device, precision);
        let seg = Sam3ImageSegmenter::from_weights_with_precision(&w, precision).unwrap();
        let bytes = seg.resident_weight_bytes();
        let got = segment(&seg, &fx);

        assert_eq!(
            got.len(),
            dense.len(),
            "{effective:?} instance count {} != F32 {}",
            got.len(),
            dense.len()
        );
        let mask_iou = worst_iou(&dense, &got);
        let box_iou = worst_box_iou(&dense, &got);
        println!(
            "{effective:?} vs F32: bytes={bytes} ({:.2}x of F32 {f32_bytes}) | worst box IoU={box_iou:.5} | worst mask IoU={mask_iou:.5}",
            bytes as f64 / f32_bytes as f64
        );
        if effective.compute_dtype() == DType::BF16 {
            assert!(
                bytes * 100 <= f32_bytes * 55,
                "{effective:?} resident bytes ({bytes}) must be ~0.5x of F32 ({f32_bytes})"
            );
        }
        if effective.heads_quant().is_some() {
            assert!(
                bytes < f32_bytes,
                "{effective:?} resident bytes ({bytes}) must shrink vs F32 ({f32_bytes})"
            );
        }
        assert!(
            box_iou >= 0.998,
            "{effective:?} worst box IoU {box_iou:.5} below 0.998"
        );
        assert!(
            mask_iou >= 0.998,
            "{effective:?} worst mask IoU {mask_iou:.5} below 0.998"
        );
    }

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED quant_smoke::bf16_and_selective_q8_segmenter_match_f32_oracle"
    );
}
