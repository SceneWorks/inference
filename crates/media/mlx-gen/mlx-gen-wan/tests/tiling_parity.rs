//! sc-2808 / sc-19753 gate for the Wan z16 VAE **tiled** decode ([`WanVae::decode_tiled`],
//! non-causal `T→4T`, spatial ×8).
//!
//! ## Why this gate was rewritten (sc-19753)
//!
//! It used to assert that our tiled decode reproduces the `mlx_video` reference
//! `WanVAE.decode_tiled` bit-for-bit. That is **no longer the claim**, deliberately: the reference
//! hoists only the denormalize and runs the *whole* decoder per tile, so every spatial tile's
//! `middle.1` softmax self-attention attends over its own crop's `H·W` token set instead of the
//! frame's. sc-19753 moved the attention-bearing middle blocks into a dense head, which is a
//! knowing divergence from the reference. Pinning the old equality would have frozen the defect.
//!
//! So the golden is now load-bearing for two *different* claims, and both are checked below:
//!
//! 1. **The decoder port and the blend machinery are still exact.** Reconstructing the reference's
//!    own shape — tile the whole decoder — still matches the golden to `mean_rel ≈ 1.4e-7`. This
//!    keeps the original gate's full strength on everything except the policy that changed.
//! 2. **The new policy is closer to a dense decode than the reference's is.** On this fixture the
//!    bounded decode halves the divergence from a single-pass decode (`mean_rel` 0.34 → 0.18).
//!
//! Tiling is still **not** identical to a one-shot decode — each tile's causal conv sees zero-pad at
//! its boundary instead of neighbour data, and on the tiny **random**-weight fixture (no learned
//! smoothness) that residual dominates. That is why claim 2 is a *relative* improvement rather than
//! a tolerance; the absolute quality check remains `wan_tiled_close_to_single_pass_real`
//! (`#[ignore]`, real weights).
//!
//! Self-contained committed golden (`tools/dump_s2_tiling_fixtures.py`, the tiny `dim=4` z16 VAE +
//! the reference tiled IO). Runs on Metal in CI — no real weights. Shared geometry: `mlx_gen::tiling`.

use std::path::PathBuf;

use mlx_gen::tiling::{SpatialTiling, TemporalTiling, TilingConfig, VaeTiling};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, LatentDecoder};
use mlx_gen_wan::{WanSingleFrameDecoder, WanVae, WanVideoDecoder};
use mlx_rs::random;

/// The dump's tiling config (`dump_s2_tiling_fixtures.py`): spatial 64px/32, temporal 16f/8.
fn golden_cfg() -> TilingConfig {
    TilingConfig {
        spatial: Some(SpatialTiling {
            tile_px: 64,
            overlap_px: 32,
        }),
        temporal: Some(TemporalTiling {
            tile_frames: 16,
            overlap_frames: 8,
        }),
    }
}

fn diff(got: &[f32], exp: &[f32]) -> (f32, f64) {
    let mut max_abs = 0f32;
    let mut sum_abs = 0f64;
    let mut sum_ref = 0f64;
    for (g, e) in got.iter().zip(exp.iter()) {
        let d = (g - e).abs();
        max_abs = max_abs.max(d);
        sum_abs += d as f64;
        sum_ref += e.abs() as f64;
    }
    (max_abs, sum_abs / sum_ref.max(1e-9))
}

/// Load the committed tiny z16 VAE plus the reference's tiled input/output.
fn golden() -> (WanVae, mlx_rs::Array, mlx_rs::Array) {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/s2_tiling.safetensors"
    );
    let w = Weights::from_file(path)
        .unwrap_or_else(|e| panic!("read {path}: {e} (run tools/dump_s2_tiling_fixtures.py)"));
    let vae = WanVae::from_weights(&w).expect("build tiny WanVae");
    let tiled_in = w.require("tiled_in").expect("tiled_in").clone();
    let tiled_out = w.require("tiled_out").expect("tiled_out").clone();
    (vae, tiled_in, tiled_out)
}

/// The reference's own tiling shape: tile the **whole** decoder. Denormalization is a per-channel
/// affine, so denormalizing inside each tile (what [`WanVae::decode`] does) is algebraically the
/// same as the reference's hoisted denormalize — which makes this an exact reconstruction of the
/// pre-sc-19753 route from public API alone.
fn reference_shape_tiled(
    vae: &WanVae,
    latent: &mlx_rs::Array,
    cfg: &TilingConfig,
) -> mlx_rs::Array {
    let sh = latent.shape();
    let plan = cfg.plan(VaeTiling::WAN, sh[2], sh[3], sh[4]);
    mlx_gen::vae_tiling::tiled_decode(latent, &plan, [2, 3, 4], None, |tile| vae.decode(tile))
        .expect("reference-shape tiled decode")
}

/// Claim 1 — the **decoder port and the blend machinery** still reproduce the reference exactly.
///
/// sc-19753 changed which computation is tiled, not how the decoder computes or how tiles are
/// blended. Driving the reference's own shape through our decoder must therefore still land on the
/// golden within the same conv float-ordering envelope as the S2 single-pass decode gate. A real
/// port regression — a wrong layer, a wrong blend mask, a wrong tile offset — still fails here.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn reference_tiling_shape_still_matches_the_reference() {
    let (vae, tiled_in, exp) = golden();
    let cfg = golden_cfg();
    let sh = tiled_in.shape();
    assert!(
        cfg.needs_tiling(VaeTiling::WAN, sh[2], sh[3], sh[4]),
        "golden latent must actually tile"
    );
    let got = reference_shape_tiled(&vae, &tiled_in, &cfg);
    assert_eq!(got.shape(), exp.shape(), "tiled decode shape");

    let (max_abs, mean_rel) = diff(got.as_slice::<f32>(), exp.as_slice::<f32>());
    println!("[reference shape vs golden] max|Δ|={max_abs:.3e} mean_rel={mean_rel:.3e}");
    assert!(
        mean_rel < 1e-3,
        "the decoder port diverged from the reference: mean_rel={mean_rel:.3e} max|Δ|={max_abs:.3e}"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED tiling_parity::reference_tiling_shape_still_matches_the_reference");
}

/// Claim 2 — the sc-19753 policy is **closer to a dense decode** than the reference's policy.
///
/// This is the executed defect control for the middle-block attention. `reference_shape_tiled`
/// re-runs the exact route this story replaced; the shipped `decode_tiled` must track a single-pass
/// decode strictly better than it does, because the reference gives every spatial tile its own
/// attention token set while ours attends over the whole frame once.
///
/// A relative claim rather than a tolerance, because on this tiny random-weight fixture the causal
/// conv zero-pad seam residual dominates both numbers and is untouched by this story.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn bounded_decode_is_closer_to_dense_than_reference_tiling() {
    let (vae, tiled_in, _) = golden();
    let cfg = golden_cfg();
    let dense = vae.decode(&tiled_in).expect("single-pass decode");
    let reference = reference_shape_tiled(&vae, &tiled_in, &cfg);
    let bounded = vae
        .decode_tiled(&tiled_in, &cfg, None)
        .expect("bounded decode");
    assert_eq!(bounded.shape(), dense.shape());

    let (_, reference_rel) = diff(reference.as_slice::<f32>(), dense.as_slice::<f32>());
    let (_, bounded_rel) = diff(bounded.as_slice::<f32>(), dense.as_slice::<f32>());
    println!("[vs dense] reference={reference_rel:.3e} bounded={bounded_rel:.3e}");
    assert!(
        bounded_rel < reference_rel * 0.75,
        "keeping the middle-block attention whole must materially reduce the divergence from a \
         dense decode: bounded={bounded_rel:.3e} vs reference={reference_rel:.3e}"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED tiling_parity::bounded_decode_is_closer_to_dense_than_reference_tiling");
}

#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn wan_tiled_fallback_is_single_pass() {
    // When the config doesn't fire for the dims, decode_tiled must equal a single-pass decode.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/s2_vae.safetensors"
    );
    let w = Weights::from_file(path).expect("read s2_vae (run tools/dump_s2_fixtures.py)");
    let vae = WanVae::from_weights(&w).expect("build tiny WanVae");
    let dec_in = w.require("dec_in").expect("dec_in"); // [1,16,2,4,4] — below any real tile

    let untiled = vae.decode(dec_in).expect("single-pass");
    // Huge tiles → needs_tiling is false → fallback to the single pass.
    let big = TilingConfig::spatial_only(4096, 64);
    let got = vae.decode_tiled(dec_in, &big, None).expect("fallback");
    let (max_abs, mean_rel) = diff(got.as_slice::<f32>(), untiled.as_slice::<f32>());
    println!("[fallback] max|Δ|={max_abs:.3e} mean_rel={mean_rel:.3e}");
    assert!(
        mean_rel < 1e-6,
        "no-tiling fallback must equal single-pass decode"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED tiling_parity::wan_tiled_fallback_is_single_pass");
}

/// SC-18309 N1: the generic z16 video adapter is an exact identity around the historical VAE
/// decode, while the image adapter performs only the documented rank lift and leading-frame slice.
/// The checked-in tiny VAE makes this a real de-normalization/decoder/output-layout regression gate.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn wan_z16_adapters_are_byte_exact_to_legacy_routes() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/s2_vae.safetensors"
    );
    let w = Weights::from_file(path).unwrap();
    let vae = WanVae::from_weights(&w).unwrap();
    let video_latent = w.require("dec_in").unwrap();

    let legacy_video = vae.decode(video_latent).unwrap();
    let seam_video = WanVideoDecoder::new(&vae).decode(video_latent).unwrap();
    assert_eq!(seam_video.shape(), legacy_video.shape());
    assert_eq!(
        seam_video.reshape(&[-1]).unwrap().as_slice::<f32>(),
        legacy_video.reshape(&[-1]).unwrap().as_slice::<f32>()
    );

    let image_latent = video_latent
        .take_axis(mlx_rs::Array::from_int(0), 2)
        .unwrap();
    let lifted = image_latent.expand_dims(2).unwrap();
    let legacy_image = vae
        .decode(&lifted)
        .unwrap()
        .take_axis(mlx_rs::Array::from_slice(&[0i32], &[1]), 2)
        .unwrap();
    let seam_image = WanSingleFrameDecoder::new(&vae)
        .decode(&image_latent)
        .unwrap();
    assert_eq!(seam_image.shape(), legacy_image.shape());
    assert_eq!(
        seam_image.reshape(&[-1]).unwrap().as_slice::<f32>(),
        legacy_image.reshape(&[-1]).unwrap().as_slice::<f32>()
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED tiling_parity::wan_z16_adapters_are_byte_exact_to_legacy_routes");
}

/// Valid z16 video and still-image latents prove that both an actually-firing plan and an actually
/// non-firing monolithic fallback observe pre-cancellation before any decode work. The explicit
/// `needs_tiling` assertions prevent malformed shapes from making the route classification vacuous.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn wan_z16_valid_firing_and_fallback_routes_precancel() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/s2_tiling.safetensors"
    );
    let w = Weights::from_file(path).unwrap();
    let vae = WanVae::from_weights(&w).unwrap();
    let video = w.require("tiled_in").unwrap(); // [1,16,6,12,12]
    let video_shape = video.shape();
    let firing = golden_cfg();
    let fallback = TilingConfig::spatial_only(4096, 64);
    assert!(firing.needs_tiling(
        VaeTiling::WAN,
        video_shape[2],
        video_shape[3],
        video_shape[4]
    ));
    assert!(!fallback.needs_tiling(
        VaeTiling::WAN,
        video_shape[2],
        video_shape[3],
        video_shape[4]
    ));

    let image = video.take_axis(mlx_rs::Array::from_int(0), 2).unwrap(); // [1,16,12,12]
    let image_shape = image.shape();
    assert!(firing.needs_tiling(VaeTiling::WAN, 1, image_shape[2], image_shape[3]));
    assert!(!fallback.needs_tiling(VaeTiling::WAN, 1, image_shape[2], image_shape[3]));

    let cancel = CancelFlag::new();
    cancel.cancel();
    for cfg in [firing, fallback] {
        assert!(matches!(
            WanVideoDecoder::new(&vae).decode_tiled(video, &cfg, Some(&cancel)),
            Err(Error::Canceled)
        ));
        assert!(matches!(
            WanSingleFrameDecoder::new(&vae).decode_tiled(&image, &cfg, Some(&cancel)),
            Err(Error::Canceled)
        ));
        assert!(matches!(
            vae.decode_tiled(video, &cfg, Some(&cancel)),
            Err(Error::Canceled)
        ));
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED tiling_parity::wan_z16_valid_firing_and_fallback_routes_precancel");
}

/// Malformed-input dominance is independent of the valid firing/fallback proof above: cancellation
/// must still win before adapter rank checks or inherent VAE shape inspection.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn wan_z16_precancel_wins_before_malformed_input_validation() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/s2_tiling.safetensors"
    );
    let w = Weights::from_file(path).unwrap();
    let vae = WanVae::from_weights(&w).unwrap();
    let malformed = mlx_rs::Array::from_slice(&[1.0f32], &[1]);
    let cancel = CancelFlag::new();
    cancel.cancel();
    for cfg in [golden_cfg(), TilingConfig::spatial_only(4096, 64)] {
        assert!(matches!(
            WanVideoDecoder::new(&vae).decode_tiled(&malformed, &cfg, Some(&cancel)),
            Err(Error::Canceled)
        ));
        assert!(matches!(
            WanSingleFrameDecoder::new(&vae).decode_tiled(&malformed, &cfg, Some(&cancel)),
            Err(Error::Canceled)
        ));
        assert!(matches!(
            vae.decode_tiled(&malformed, &cfg, Some(&cancel)),
            Err(Error::Canceled)
        ));
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED tiling_parity::wan_z16_precancel_wins_before_malformed_input_validation");
}

/// Min/max/mean of a slice, plus the count of "flat" frames (per-frame range below `eps` — the
/// degenerate black-frame symptom from the bug report).
fn frame_health(v: &[f32], t: usize, h: usize, w: usize, eps: f32) -> (f32, f32, f32, usize) {
    let (mut mn, mut mx, mut s) = (f32::INFINITY, f32::NEG_INFINITY, 0f64);
    for &x in v {
        mn = mn.min(x);
        mx = mx.max(x);
        s += x as f64;
    }
    let mut flat = 0usize;
    for f in 0..t {
        let (mut fmn, mut fmx) = (f32::INFINITY, f32::NEG_INFINITY);
        for c in 0..3 {
            let base = (c * t + f) * h * w;
            for i in 0..h * w {
                let x = v[base + i];
                fmn = fmn.min(x);
                fmx = fmx.max(x);
            }
        }
        if fmx - fmn < eps {
            flat += 1;
        }
    }
    (mn, mx, (s / v.len() as f64) as f32, flat)
}

/// sc-5690 regression (CI, tiny VAE): a **combined** plan that tiles the temporal axis together with
/// (only) one spatial axis — the asymmetric shape the bug report blamed for flat output — must decode
/// through the public [`WanVae::decode_tiled`] to a finite, full-shape, non-degenerate video (no flat
/// frames). The exact blend equivalence is gated bit-for-bit by the `wan_causal3d` unit tests and the
/// reference golden above; this is the end-to-end sanity check on the real decode path.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn wan_combined_plan_decode_is_sane() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/s2_tiling.safetensors"
    );
    let w =
        Weights::from_file(path).expect("read s2_tiling (run tools/dump_s2_tiling_fixtures.py)");
    let vae = WanVae::from_weights(&w).expect("build tiny WanVae");
    let cfg = golden_cfg();
    // [t_tiles, h_tiles, w_tiles] for golden_cfg (8-latent spatial tile, 4-latent temporal tile).
    for (f, h, ww, label) in [
        (6, 8, 12, "asym t+w (h single)"), // temporal + one spatial; the bug-report class
        (6, 12, 8, "asym t+h (w single)"),
        (6, 12, 12, "symmetric t+h+w"),
    ] {
        let key = random::key(7).unwrap();
        let z = random::normal::<f32>(&[1, 16, f, h, ww], None, None, Some(&key)).unwrap();
        let plan = cfg.plan(VaeTiling::WAN, f, h, ww);
        assert!(
            plan.t.len() > 1 && (plan.h.len() > 1 || plan.w.len() > 1),
            "{label}: must tile temporal + ≥1 spatial axis (t={} h={} w={})",
            plan.t.len(),
            plan.h.len(),
            plan.w.len()
        );
        let single = vae.decode(&z).expect("single-pass");
        single.eval().unwrap();
        let got = vae
            .decode_tiled(&z, &cfg, None)
            .expect("combined tiled decode");
        got.eval().unwrap();
        assert_eq!(
            got.shape(),
            single.shape(),
            "{label}: combined decode shape"
        );
        let s = got.shape();
        let data = got.as_slice::<f32>();
        assert!(
            data.iter().all(|x| x.is_finite()),
            "{label}: combined decode produced non-finite values"
        );
        let (mn, mx, mean, flat) =
            frame_health(data, s[2] as usize, s[3] as usize, s[4] as usize, 1e-3);
        println!("[{label}] shape={s:?} min={mn:.3} max={mx:.3} mean={mean:.3} flat_frames={flat}");
        assert_eq!(
            flat, 0,
            "{label}: combined decode produced flat (degenerate) frames"
        );
        assert!(
            mx - mn > 0.1,
            "{label}: combined decode has no dynamic range (flat output)"
        );
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED tiling_parity::wan_combined_plan_decode_is_sane");
}

/// sc-5690 verification (real weights): the production `auto` path for a high-res long clip emits a
/// **combined spatial+temporal** plan (832×480 → 64-latent spatial tiles, 81 frames → temporal
/// tiles). On the real (smooth) z16 VAE that combined decode must produce a finite, full-shape video
/// with **no flat frames** — the wan/bernini high-res long-video case the bug report flagged. Reuses
/// the A14B converted z16 VAE (also the Bernini renderer's VAE). `#[ignore]` (needs `WAN_A14B_MODEL_DIR`).
///
/// ```text
/// WAN_A14B_MODEL_DIR=~/.cache/mlx-gen-models/wan2_2_t2v_a14b_mlx_bf16 \
///   cargo test -p mlx-gen-wan --test integration tiling_parity::wan_combined_auto_decode_not_flat_real \
///   -- --ignored --nocapture
/// ```
#[test]
#[ignore = "needs the converted Wan2.2-T2V-A14B vae.safetensors (WAN_A14B_MODEL_DIR)"]
fn wan_combined_auto_decode_not_flat_real() {
    let dir = match std::env::var_os("WAN_A14B_MODEL_DIR") {
        Some(s) => {
            let s = s.to_string_lossy();
            let s = s.strip_prefix("~/").map_or(s.to_string(), |rest| {
                format!("{}/{rest}", std::env::var("HOME").unwrap())
            });
            PathBuf::from(s)
        }
        None => {
            eprintln!("skip: set WAN_A14B_MODEL_DIR");
            crate::model_inference_device::record_model_inference_prerequisite_missing("required work unavailable in wan_combined_auto_decode_not_flat_real; see preceding skip diagnostic");
            return;
        }
    };
    let w = Weights::from_file(dir.join("vae.safetensors")).expect("real vae.safetensors");
    let vae = WanVae::from_weights(&w).expect("build real WanVae");

    // Bug-report geometry: latent [1,16,21,60,104] → 832×480 / 84-frame output. auto() trips both its
    // spatial (>512 px) and temporal (>65 f) thresholds → a combined plan (temporal + one spatial
    // axis; h = 60 latent ≤ the 64-latent tile stays single).
    let (f, h, ww) = (21, 60, 104);
    let cfg = TilingConfig::auto(480, 832, 81).expect("auto fires");
    let plan = cfg.plan(VaeTiling::WAN, f, h, ww);
    assert!(
        plan.t.len() > 1 && (plan.h.len() > 1 || plan.w.len() > 1),
        "auto must emit a combined plan (t={} h={} w={})",
        plan.t.len(),
        plan.h.len(),
        plan.w.len()
    );
    let key = random::key(7).unwrap();
    let z = random::normal::<f32>(&[1, 16, f, h, ww], None, None, Some(&key)).unwrap();
    let got = vae
        .decode_tiled(&z, &cfg, None)
        .expect("combined auto decode");
    got.eval().unwrap();
    let s = got.shape();
    assert_eq!(s, &[1, 3, 84, 480, 832], "combined auto decode shape");
    let data = got.as_slice::<f32>();
    assert!(
        data.iter().all(|x| x.is_finite()),
        "combined auto decode produced non-finite values"
    );
    let (mn, mx, mean, flat) =
        frame_health(data, s[2] as usize, s[3] as usize, s[4] as usize, 1e-3);
    println!("[combined auto real] shape={s:?} min={mn:.4} max={mx:.4} mean={mean:.4} flat_frames={flat}/{}", s[2]);
    assert_eq!(flat, 0, "combined auto decode produced flat frames");
    assert!(mx - mn > 0.5, "combined auto decode looks degenerate");
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED tiling_parity::wan_combined_auto_decode_not_flat_real"
    );
}

/// Real-weight equivalence: on the **converted A14B z16 VAE** (a smooth learned decoder), tiled
/// decode must match a single-pass decode within blend tolerance — the sc-2808 "tiled-vs-untiled"
/// check, only meaningful on real (non-random) weights. `#[ignore]` (needs the converted VAE).
///
/// ```text
/// WAN_A14B_MODEL_DIR=~/.cache/mlx-gen-models/wan2_2_t2v_a14b_mlx_bf16 \
///   cargo test -p mlx-gen-wan --test integration tiling_parity:: -- --ignored --nocapture
/// ```
#[test]
#[ignore = "needs the converted Wan2.2-T2V-A14B vae.safetensors (WAN_A14B_MODEL_DIR)"]
fn wan_tiled_close_to_single_pass_real() {
    let dir = match std::env::var_os("WAN_A14B_MODEL_DIR") {
        Some(s) => {
            let s = s.to_string_lossy();
            let s = s.strip_prefix("~/").map_or(s.to_string(), |rest| {
                format!("{}/{rest}", std::env::var("HOME").unwrap())
            });
            PathBuf::from(s)
        }
        None => {
            eprintln!("skip: set WAN_A14B_MODEL_DIR");
            crate::model_inference_device::record_model_inference_prerequisite_missing("required work unavailable in wan_tiled_close_to_single_pass_real; see preceding skip diagnostic");
            return;
        }
    };
    let w = Weights::from_file(dir.join("vae.safetensors")).expect("real vae.safetensors");
    let vae = WanVae::from_weights(&w).expect("build real WanVae");

    // Latent → 192×192 / 12-frame output: spatial 64px tile (8 latent) fires on h=w=24>8.
    let key = random::key(3).unwrap();
    let z = random::normal::<f32>(&[1, 16, 3, 24, 24], None, None, Some(&key)).unwrap();
    let untiled = vae.decode(&z).expect("single-pass");
    let got = vae.decode_tiled(&z, &golden_cfg(), None).expect("tiled");
    assert_eq!(got.shape(), untiled.shape());
    let (max_abs, mean_rel) = diff(got.as_slice::<f32>(), untiled.as_slice::<f32>());
    println!("[real tiled vs single-pass] max|Δ|={max_abs:.3e} mean_rel={mean_rel:.3e}");
    // Smooth learned decoder: seams blend to within a few %.
    assert!(
        mean_rel < 5e-2,
        "real tiled decode diverged from single-pass: mean_rel={mean_rel:.3e}"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED tiling_parity::wan_tiled_close_to_single_pass_real");
}
