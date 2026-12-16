//! Z-Image Fun-ControlNet (strict-pose) real-weight GPU validation (sc-5489, epic 5480) — an
//! env-driven, `#[ignore]`d integration test that drives the REAL [`ZImageControl`] stack on the
//! deployed hardware (a `Tongyi-MAI/Z-Image-Turbo` snapshot + the
//! `alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1` checkpoint + a rendered pose skeleton). The
//! Z-Image sibling of the Qwen/Kolors strict-pose harnesses.
//!
//! **Gate.** A strict-pose ControlNet should make the generation *follow* the skeleton, so the metric
//! is a with-control vs no-control ablation: generate twice at one seed — **with** control
//! (`control_scale > 0`) and **without** (`control_scale = 0` → the VACE hints contribute zero, so the
//! forward reduces to the base Z-Image txt2img) — and assert the outputs differ meaningfully. Plus the
//! cancel contract. The "does it match the pose" judgement is the eyeball check on the written PPMs.
//! A PAG render at the mode's recommended scale checks the real route end to end: it must return the
//! PAG receipt of the schedule it ran (and an unset PAG none) and must change the image.
//!
//! Run (after deploying weights into a local dir):
//! ```text
//! set ZIMG_CTRL_BASE=...\Z-Image-Turbo          # tokenizer/ text_encoder/ transformer/ vae/
//! set ZIMG_CTRL_NET=...\Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors   # file or dir
//! set ZIMG_CTRL_POSE=...\skeleton.ppm           # a rendered OpenPose skeleton at the request size (P6)
//! set ZIMG_CTRL_OUT=...\out
//! cargo test -p candle-gen-z-image --features cuda --release control_validate::real_weight -- --ignored --nocapture
//! ```
//!
//! **Base mode (sc-8680).** A second `#[ignore]`d test, `real_weight_control_base`, drives the
//! **undistilled base** control path (shift-6.0, ~50-step, real CFG) — the candle sibling of the MLX base
//! control variant. Point `ZIMG_CTRL_BASE` at a `Tongyi-MAI/Z-Image` (non-Turbo) snapshot and
//! `ZIMG_CTRL_NET` at the base `Z-Image-Fun-Controlnet-Union-2.1` checkpoint (a **dir** exercises the
//! deterministic overlay resolution — it must pick the Union file, not a Tile-lite sibling), then run
//! `control_validate::real_weight_control_base -- --ignored --nocapture`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::{GenerationOutput, Image, PagConfig, Progress};
use candle_gen::testkit::{env_path, mean_abs_diff, read_ppm, write_ppm};

use crate::control::{ZImageControl, ZImageControlPaths, ZImageControlRequest};

#[test]
#[ignore = "real-weight GPU validation; set ZIMG_CTRL_BASE/ZIMG_CTRL_NET/ZIMG_CTRL_POSE/ZIMG_CTRL_OUT"]
fn real_weight_control() {
    run_control_validation(false, "turbo", 8, None, None);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED control_validate::real_weight_control");
}

/// Base-mode (sc-8680) real-weight validation: point `ZIMG_CTRL_BASE` at a `Tongyi-MAI/Z-Image`
/// (non-Turbo) snapshot and `ZIMG_CTRL_NET` at the base `Z-Image-Fun-Controlnet-Union-2.1` checkpoint
/// (a **dir** exercises the Union-vs-Tile-lite overlay resolution). Runs the undistilled shift-6.0
/// ~50-step CFG path (guidance 4.0 + a negative prompt) — the ablation gate + cancel contract are
/// identical.
#[test]
#[ignore = "real-weight GPU validation (base mode); set ZIMG_CTRL_BASE/ZIMG_CTRL_NET/ZIMG_CTRL_POSE/ZIMG_CTRL_OUT"]
fn real_weight_control_base() {
    run_control_validation(
        true,
        "base",
        50,
        Some(4.0),
        Some("blurry, low quality, deformed"),
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED control_validate::real_weight_control_base");
}

/// The shared control-validation harness (sc-8680): loads the model in the requested mode (`base`),
/// runs a with-control vs no-control (scale 0) ablation, checks the pre-/mid-denoise cancel contract,
/// and asserts the control path meaningfully changes the output. `steps`/`guidance`/`negative` tune the
/// per-mode request (Turbo ignores guidance/negative; base uses them).
fn run_control_validation(
    base: bool,
    tag: &str,
    steps: usize,
    guidance: Option<f32>,
    negative: Option<&str>,
) {
    let out_dir = env_path("ZIMG_CTRL_OUT");
    std::fs::create_dir_all(&out_dir).ok();

    let paths = ZImageControlPaths {
        snapshot: env_path("ZIMG_CTRL_BASE"),
        text_encoder: std::env::var_os("ZIMG_CTRL_TEXT_ENCODER")
            .map(std::path::PathBuf::from)
            .map(candle_gen::gen_core::WeightsSource::Dir),
        control: env_path("ZIMG_CTRL_NET"),
        adapters: Vec::new(),
        base,
    };
    let skeleton = read_ppm(&env_path("ZIMG_CTRL_POSE"));
    println!(
        "[{tag}] pose skeleton {}x{}; loading ZImageControl (base={base}) …",
        skeleton.width, skeleton.height
    );

    let t0 = std::time::Instant::now();
    let model = ZImageControl::load(&paths).expect("load ZImageControl");
    println!("[{tag}] loaded in {:?}", t0.elapsed());

    let req = ZImageControlRequest {
        prompt: "a person standing, full body, photorealistic, studio lighting, sharp focus".into(),
        width: skeleton.width,
        height: skeleton.height,
        steps,
        control_scale: 1.0,
        guidance,
        sampler: None,
        scheduler: None,
        scheduler_shift: None,
        negative_prompt: negative.map(str::to_string),
        seed: 12345,
        // Native VAE: this harness validates the pose-control pipeline, not the optional PiD SR (sc-8044).
        use_pid: false,
        memory: Default::default(),
        cancel: CancelFlag::new(),
        // Inert: this harness validates the pose-control pipeline. The per-step preview stream
        // (epic 16948, sc-16957) has its own real-weight harness, `tests/preview_real_weights.rs`.
        preview: candle_gen::gen_core::PreviewSink::default(),
        pag: None,
    };

    let mut noop = |_p: Progress| {};

    // With control (PAG unset: the report carries no PAG receipt).
    let t = std::time::Instant::now();
    let report = model
        .generate_with_report(&req, &skeleton, &mut noop)
        .expect("generate (control)");
    println!("[{tag}][control] {:?}", t.elapsed());
    assert_eq!(report.pag, None, "PAG unset must report no PAG receipt");
    let out_ctrl = single_image(report);
    write_ppm(
        &out_dir.join(format!("zimage_control_{tag}.ppm")),
        &out_ctrl,
    );

    // With control + PAG at the mode's recommended scale (Turbo 1.2 on [0, 0.75), base 1.5 on
    // [0, 1)): the real route returns the receipt of the schedule it ran and the extra perturbed
    // passes change the image. Before the adapter branch below, so the registered (adapter-set)
    // configuration runs it too.
    let pag_req = ZImageControlRequest {
        pag: Some(PagConfig {
            scale: crate::control::control_pag_capability(base).recommended_scale,
            ..Default::default()
        }),
        ..req.clone()
    };
    let resolved = model
        .validate_pag(&pag_req)
        .expect("recommended PAG resolves")
        .expect("recommended PAG is active");
    let t = std::time::Instant::now();
    let report = model
        .generate_with_report(&pag_req, &skeleton, &mut noop)
        .expect("generate (control + PAG)");
    println!("[{tag}][control+pag] {:?}", t.elapsed());
    let receipt = report
        .pag
        .clone()
        .expect("an active PAG render reports its receipt");
    assert_eq!(receipt, resolved.execution_report(steps as u32));
    assert!(receipt.active_steps > 0, "{receipt:?}");
    let out_pag = single_image(report);
    assert_eq!(
        (out_pag.width, out_pag.height),
        (out_ctrl.width, out_ctrl.height)
    );
    assert_ne!(
        out_pag.pixels, out_ctrl.pixels,
        "PAG must change the control render"
    );
    write_ppm(
        &out_dir.join(format!("zimage_control_{tag}_pag.ppm")),
        &out_pag,
    );
    if let Some(adapter) = std::env::var_os("ZIMG_CTRL_LORA") {
        drop(model);
        let adapted = ZImageControl::load(&ZImageControlPaths {
            snapshot: env_path("ZIMG_CTRL_BASE"),
            text_encoder: None,
            control: env_path("ZIMG_CTRL_NET"),
            adapters: vec![candle_gen::gen_core::AdapterSpec::new(
                adapter.into(),
                1.0,
                candle_gen::gen_core::AdapterKind::Lora,
            )],
            base,
        })
        .expect("load adapter-conditioned Z-Image strict control");
        let with_adapter = adapted
            .generate(&req, &skeleton, &mut noop)
            .expect("generate (control + LoRA)");
        assert_eq!(
            (with_adapter.width, with_adapter.height),
            (out_ctrl.width, out_ctrl.height)
        );
        assert_ne!(
            with_adapter.pixels, out_ctrl.pixels,
            "selected Z-Image control adapter must change output"
        );
        write_ppm(
            &out_dir.join(format!("zimage_control_{tag}_lora.ppm")),
            &with_adapter,
        );
        return;
    }

    // Without control (scale 0 → the VACE hints contribute zero → plain Z-Image at the same seed/prompt).
    let plain_req = ZImageControlRequest {
        control_scale: 0.0,
        ..req.clone()
    };
    let t = std::time::Instant::now();
    let out_plain = model
        .generate(&plain_req, &skeleton, &mut noop)
        .expect("generate (no control)");
    println!("[{tag}][no-control] {:?}", t.elapsed());
    write_ppm(
        &out_dir.join(format!("zimage_no_control_{tag}.ppm")),
        &out_plain,
    );

    let diff = mean_abs_diff(&out_ctrl, &out_plain);
    println!("=== Z-Image Fun-ControlNet validation ({tag}) ===");
    println!("  mean abs pixel diff (control vs no-control): {diff:.2}");
    println!("  outputs: {}", out_dir.display());

    // Pre-cancel.
    let cancelled = ZImageControlRequest {
        cancel: {
            let c = CancelFlag::new();
            c.cancel();
            c
        },
        ..req.clone()
    };
    let pre = model.generate(&cancelled, &skeleton, &mut noop);
    assert!(
        matches!(pre, Err(candle_gen::CandleError::Canceled)),
        "pre-cancel must return Canceled"
    );
    println!("[{tag}][cancel:pre] Err(Canceled) ✓");

    // Mid-denoise cancel on step 3.
    let mid = CancelFlag::new();
    let mid_req = ZImageControlRequest {
        cancel: mid.clone(),
        ..req.clone()
    };
    let seen = Arc::new(AtomicUsize::new(0));
    let seen_cb = seen.clone();
    let mut cancel_at_3 = move |p: Progress| {
        if let Progress::Step { current, .. } = p {
            seen_cb.store(current as usize, Ordering::SeqCst);
            if current >= 3 {
                mid.cancel();
            }
        }
    };
    let res = model.generate(&mid_req, &skeleton, &mut cancel_at_3);
    assert!(
        matches!(res, Err(candle_gen::CandleError::Canceled)),
        "mid-cancel must return Canceled"
    );
    let steps_seen = seen.load(Ordering::SeqCst);
    assert!(
        (3..=4).contains(&steps_seen),
        "mid-cancel should stop right after step 3 (saw {steps_seen})"
    );
    println!("[{tag}][cancel:mid] Err(Canceled) after {steps_seen} steps ✓");

    let after_cancel = model
        .generate(&req, &skeleton, &mut noop)
        .expect("warm render after mid-denoise cancellation");
    assert_eq!(
        after_cancel, out_ctrl,
        "mid-denoise cancellation poisoned the warm provider"
    );
    println!("[{tag}][cancel:cleanup] fixed-seed warm follow-up matched ✓");

    // The gate: the control path meaningfully changes the output (it actually conditions the image).
    assert!(
        diff > 5.0,
        "control vs no-control mean diff {diff:.2} too small — control may not be wired"
    );
    println!(
        "[{tag}] Z-Image Fun-ControlNet validation PASS ✅ (eyeball the PPMs for pose adherence)"
    );
}

/// The one image of a single-image control report.
fn single_image(report: candle_gen::gen_core::GenerationReport) -> Image {
    match report.output {
        Some(GenerationOutput::Images(mut images)) if images.len() == 1 => images.remove(0),
        other => panic!("a control render returns exactly one image, got {other:?}"),
    }
}
