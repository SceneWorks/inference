//! Phase 5 real-weight GPU validation (sc-5491, epic 5480) — `#[ignore]`d by default.
//!
//! The unit tests in `model.rs` only prove shape/determinism with tiny random tensors. This drives the
//! REAL InstantID stack (RealVisXL_V5.0 + the InstantX IdentityNet + the `SceneWorks/instantid-mlx`
//! bundle + xinsir OpenPose) on the GPU and asserts **identity recovery** — the ArcFace cosine between
//! the reference face and the generated face — across the three production modes (Identity / AngleSet /
//! PoseSet) plus pre- and mid-denoise cancellation. It re-embeds each output through the model's own
//! face stack, so a broken inference path (≈0 cosine) is caught quantitatively, not just visually.
//!
//! Env-driven so no real weights live in the repo. Run (PowerShell, MSVC 14.44 vcvars +
//! `CUDA_COMPUTE_CAP=120`):
//! ```text
//! $env:IID_SDXL_BASE   = "<RealVisXL snapshot dir>"
//! $env:IID_IDENTITYNET = "<InstantX snapshot>/ControlNetModel"
//! $env:IID_IP_ADAPTER  = "<instantid-mlx snapshot>/ip-adapter.safetensors"
//! $env:IID_FACE_DIR    = "<instantid-mlx snapshot>"           # scrfd_10g + arcface_iresnet100
//! $env:IID_OPENPOSE    = "<xinsir snapshot dir>"              # optional → enables PoseSet
//! $env:IID_REF         = "<reference face .ppm (P6)>"
//! $env:IID_OUT         = "<output dir for the .ppm renders>"
//! cargo test -p candle-gen-instantid --features cuda --release validate::real_weight -- --ignored --nocapture
//! ```

#![cfg(test)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::{Image, LoadSpec, Progress, WeightsSource};
use candle_gen::testkit::{cosine, env_path, read_ppm, save_image_png, write_ppm};
use candle_gen::CandleError;

use crate::model::{InstantId, InstantIdPaths, InstantIdRequest, SdxlComponents};
use crate::openpose::BodyPoint;

/// An optional env path.
fn env_opt(key: &str) -> Option<PathBuf> {
    std::env::var(key).ok().map(PathBuf::from)
}

/// Re-embed the largest face in `img` and report its cosine to `ref_emb`. Returns `-1.0` (with a
/// warning) when no face is detected, so framing-dependent modes don't hard-panic.
fn output_cosine(model: &mut InstantId, ref_emb: &[f32], img: &Image, tag: &str) -> f32 {
    match model.largest_face(img) {
        Ok(face) => {
            let c = cosine(ref_emb, &face.embedding);
            eprintln!(
                "[{tag}] face detected (det={:.3}) cosine={c:.4}",
                face.det_score
            );
            c
        }
        Err(e) => {
            eprintln!("[{tag}] WARNING: no face detected in output ({e}) — cosine n/a");
            -1.0
        }
    }
}

/// A simple front-facing standing skeleton (COCO-18, normalized `[0,1]`) with the head visible, so
/// `face_box_from_keypoints` yields a head box → IdentityNet + the face IP tokens engage in pose mode.
fn front_pose() -> Vec<BodyPoint> {
    let p = |x: f64, y: f64| Some((x, y));
    vec![
        p(0.50, 0.18), // 0 nose
        p(0.50, 0.28), // 1 neck
        p(0.42, 0.30), // 2 r_sho
        p(0.38, 0.45), // 3 r_elb
        p(0.36, 0.58), // 4 r_wri
        p(0.58, 0.30), // 5 l_sho
        p(0.62, 0.45), // 6 l_elb
        p(0.64, 0.58), // 7 l_wri
        p(0.45, 0.55), // 8 r_hip
        p(0.44, 0.72), // 9 r_kne
        p(0.44, 0.90), // 10 r_ank
        p(0.55, 0.55), // 11 l_hip
        p(0.56, 0.72), // 12 l_kne
        p(0.56, 0.90), // 13 l_ank
        p(0.47, 0.16), // 14 r_eye
        p(0.53, 0.16), // 15 l_eye
        p(0.44, 0.17), // 16 r_ear
        p(0.56, 0.17), // 17 l_ear
    ]
}

/// A coarse step-progress printer (every 5th step) so a slow GPU run shows life under `--nocapture`.
fn make_progress() -> impl FnMut(Progress) {
    move |p: Progress| {
        if let Progress::Step { current, total } = p {
            if current == 1 || current % 5 == 0 || current == total {
                eprintln!("    step {current}/{total}");
            }
        }
    }
}

fn write_validation_image(dir: &Path, name: &str, image: &Image, pinned_proof: bool) {
    if pinned_proof {
        save_image_png(&dir.join(format!("{name}.png")), image);
    } else {
        write_ppm(&dir.join(format!("{name}.ppm")), image);
    }
}

#[test]
fn proof_image_is_lossless_png_and_manual_validation_keeps_ppm() {
    let dir = tempfile::tempdir().unwrap();
    let image = Image {
        width: 2,
        height: 1,
        pixels: vec![1, 127, 255, 240, 32, 0],
    };
    write_validation_image(dir.path(), "result", &image, true);
    let decoded =
        candle_gen::train::dataset::decode_rgb_oriented(&dir.path().join("result.png")).unwrap();
    assert_eq!(decoded.dimensions(), (2, 1));
    assert_eq!(decoded.into_raw(), image.pixels);
    assert!(!dir.path().join("result.ppm").exists());

    write_validation_image(dir.path(), "manual", &image, false);
    let decoded = read_ppm(&dir.path().join("manual.ppm"));
    assert_eq!(decoded.width, image.width);
    assert_eq!(decoded.height, image.height);
    assert_eq!(decoded.pixels, image.pixels);
    assert!(!dir.path().join("manual.png").exists());
}

#[test]
#[ignore = "real-weight GPU validation; set IID_* env + run with --features cuda --release"]
fn real_weight_instantid() {
    let proof_output = env_opt("MODEL_PROOF_OUTPUT_DIR");
    let pinned_proof = proof_output.is_some();
    let out_dir = proof_output.unwrap_or_else(|| env_path("IID_OUT"));
    let bundle = env_opt("IID_BUNDLE");
    let ip_adapter = bundle
        .as_ref()
        .map(|dir| dir.join("ip-adapter.safetensors"))
        .unwrap_or_else(|| env_path("IID_IP_ADAPTER"));
    let face_dir = bundle.unwrap_or_else(|| env_path("IID_FACE_DIR"));
    std::fs::create_dir_all(&out_dir).unwrap();

    // epic 13657 (sc-13739): the SDXL tokenizers + fp16-fix VAE are passed-in components, staged on a
    // LoadSpec via `with_component` (the env-pointed local dirs) and gated by `SdxlComponents::from_spec`
    // — a test-side explicit-path stage, never a production env read.
    let sdxl_spec = LoadSpec::new(WeightsSource::Dir(env_path("IID_SDXL_BASE")))
        .with_component(
            "tokenizer_clip_l",
            WeightsSource::Dir(env_path("IID_TOKENIZER_CLIP_L")),
        )
        .with_component(
            "tokenizer_clip_bigg",
            WeightsSource::Dir(env_path("IID_TOKENIZER_CLIP_BIGG")),
        )
        .with_component(
            "vae_fp16_fix",
            WeightsSource::Dir(env_path("IID_VAE_FP16_FIX")),
        );
    let paths = InstantIdPaths {
        sdxl_base: env_path("IID_SDXL_BASE"),
        identitynet: WeightsSource::Dir(env_path("IID_IDENTITYNET")),
        ip_adapter,
        adapters: Vec::new(),
        sdxl: SdxlComponents::from_spec(&sdxl_spec)
            .expect("stage SDXL components (IID_TOKENIZER_CLIP_L / _BIGG, IID_VAE_FP16_FIX)"),
        // Staged on the composition so the memory contract prices them; `with_face` /
        // `with_openpose` below then attach the already-priced networks.
        openpose: env_opt("IID_OPENPOSE").map(WeightsSource::Dir),
        face_dir: Some(face_dir.clone()),
    };

    let tier = crate::memory_strategy::resolved_backbone_tier(&paths.sdxl_base)
        .expect("resolve actual RealVisXL tier");
    eprintln!(
        "loading InstantId (RealVisXL {:?} + IdentityNet + IP-Adapter + VAE) ...",
        tier.quant
    );
    let t0 = Instant::now();
    let mut model = InstantId::load(&paths).expect("InstantId::load");
    model = model
        .with_face(&face_dir)
        .expect("with_face (SCRFD + ArcFace)");
    let pose_enabled = env_opt("IID_OPENPOSE").is_some();
    if let Some(op) = env_opt("IID_OPENPOSE") {
        model = model
            .with_openpose(&WeightsSource::Dir(op))
            .expect("with_openpose");
    }
    eprintln!("loaded in {:?} (pose mode: {pose_enabled})", t0.elapsed());

    let reference = if pinned_proof {
        let reference_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../docs/migration/evidence/sc-16956/pulid-reference.png");
        let rgb = candle_gen::train::dataset::decode_rgb_oriented(&reference_path)
            .expect("decode repository proof reference");
        Image {
            width: rgb.width(),
            height: rgb.height(),
            pixels: rgb.into_raw(),
        }
    } else {
        read_ppm(&env_path("IID_REF"))
    };
    write_validation_image(&out_dir, "reference", &reference, pinned_proof);
    let ref_emb = model
        .largest_face(&reference)
        .expect("detect a face in the reference image")
        .embedding;
    eprintln!(
        "reference {}x{} — ArcFace embedding {}-d",
        reference.width,
        reference.height,
        ref_emb.len()
    );

    let steps: usize = if pinned_proof {
        30
    } else {
        std::env::var("IID_STEPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(30)
    };
    // The worker's `instantid_realvisxl` production defaults (RealVisXL is tuned for a low CFG).
    let base = InstantIdRequest {
        prompt: "a professional studio portrait photograph of a person, looking at the camera, \
                 natural soft lighting, sharp focus, high detail"
            .to_owned(),
        negative: "lowres, blurry, out of focus, deformed, disfigured, extra limbs, bad anatomy, \
                   watermark, text, cartoon, 3d render"
            .to_owned(),
        width: 1024,
        height: 1024,
        steps,
        guidance: 3.0,
        ip_adapter_scale: 0.8,
        controlnet_scale: 0.8,
        openpose_scale: 0.7,
        sampler: None,
        scheduler: None,
        seed: 12345,
        // Native VAE decode: this harness validates the identity/pose pipeline, not the optional PiD
        // super-resolve (epic 7840, sc-8373). The PiD toggle is exercised end-to-end via the worker /
        // Character Studio smoke (sc-8386).
        use_pid: false,
        cancel: CancelFlag::new(),
        nag: None,
    };

    // --- 1) Identity (engine `generate`, W×H letterboxed) ---
    let t = Instant::now();
    let img = model
        .generate(&base, &reference, &mut make_progress())
        .expect("identity generate");
    eprintln!("[identity] {:?}", t.elapsed());
    write_validation_image(&out_dir, "identity", &img, pinned_proof);
    let id_cos = output_cosine(&mut model, &ref_emb, &img, "identity");

    // --- 2) AngleSet (engine `generate_angle`, front view, square) ---
    let t = Instant::now();
    let img = model
        .generate_angle(&base, &reference, "front", &mut make_progress())
        .expect("angle generate");
    eprintln!("[angle:front] {:?}", t.elapsed());
    write_validation_image(&out_dir, "angle_front", &img, pinned_proof);
    let ang_cos = output_cosine(&mut model, &ref_emb, &img, "angle:front");

    // --- 3) PoseSet (engine `generate_pose`, MultiControlNet IdentityNet + OpenPose, square) ---
    let mut pose_cos = None;
    if pose_enabled {
        let t = Instant::now();
        let img = model
            .generate_pose(&base, &reference, &front_pose(), &mut make_progress())
            .expect("pose generate");
        eprintln!("[pose:front] {:?}", t.elapsed());
        write_validation_image(&out_dir, "pose_front", &img, pinned_proof);
        pose_cos = Some(output_cosine(&mut model, &ref_emb, &img, "pose:front"));
    } else {
        eprintln!("[pose] skipped (IID_OPENPOSE unset)");
    }

    // --- 4) Cancel — pre-denoise (flag set before the call) ---
    let pre = InstantIdRequest {
        cancel: {
            let c = CancelFlag::new();
            c.cancel();
            c
        },
        ..base.clone()
    };
    let r = model.generate(&pre, &reference, &mut make_progress());
    assert!(
        matches!(r, Err(CandleError::Canceled)),
        "pre-cancel must return Err(Canceled), got {r:?}"
    );
    eprintln!("[cancel:pre] Err(Canceled) ✓");

    // --- 5) Cancel — mid-denoise (flip the flag from the progress callback on the 3rd step) ---
    let cancel = CancelFlag::new();
    let seen = Arc::new(AtomicUsize::new(0));
    let mut prog = {
        let cancel = cancel.clone();
        let seen = seen.clone();
        move |p: Progress| {
            if let Progress::Step { .. } = p {
                if seen.fetch_add(1, Ordering::Relaxed) >= 2 {
                    cancel.cancel();
                }
            }
        }
    };
    let mid = InstantIdRequest {
        cancel: cancel.clone(),
        ..base.clone()
    };
    let r = model.generate(&mid, &reference, &mut prog);
    assert!(
        matches!(r, Err(CandleError::Canceled)),
        "mid-denoise cancel must return Err(Canceled), got {r:?}"
    );
    eprintln!(
        "[cancel:mid] Err(Canceled) after {} steps ✓",
        seen.load(Ordering::Relaxed)
    );

    // --- Identity-recovery gate ---
    // InstantID's validated envelope is ArcFace-cosine ≈0.82 @1024²; >0.45 is a conservative pass bar
    // that still catches a broken inference path (random/mismatched faces score ≈0).
    eprintln!(
        "\n=== Phase 5 summary ===\n  identity cosine: {id_cos:.4}\n  angle    cosine: {ang_cos:.4}\n  pose     cosine: {}\n  outputs: {}",
        pose_cos.map(|c| format!("{c:.4}")).unwrap_or_else(|| "n/a".into()),
        out_dir.display()
    );
    assert!(
        id_cos > 0.45,
        "identity cosine too low ({id_cos}) — inference likely broken"
    );
    assert!(
        ang_cos > 0.45,
        "angle cosine too low ({ang_cos}) — inference likely broken"
    );
    if let Some(c) = pose_cos {
        assert!(
            c > 0.30,
            "pose cosine too low ({c}) — face control likely broken"
        );
    }
    eprintln!("Phase 5 PASS ✅");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED validate::real_weight_instantid");
}
