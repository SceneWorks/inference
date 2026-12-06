//! SVD VAE parity vs diffusers `AutoencoderKLTemporalDecoder` (epic 3040 / sc-3372). Gates both
//! directions of `SvdVae` — `encode_mode` (the 2-D SD encoder + `quant_conv` + `mode()`) and
//! `decode` (the spatio-temporal decoder + `time_conv_out`) — against a golden dumped from the real
//! model (`tools/dump_svd_vae_golden.py`), in f32 so the gate isolates the math from fp16 rounding.
//! Needs the SVD checkpoint locally → `--ignored`.
//!
//! Run: `cargo test -p mlx-gen-svd --test integration vae_parity:: -- --ignored --nocapture`

use mlx_rs::ops::{abs, max as max_op, sqrt, square, subtract, sum};
use mlx_rs::{Array, Dtype};

use mlx_gen::weights::Weights;
use mlx_gen_svd::{SvdVae, VaeConfig};

const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/svd_vae_golden.safetensors"
);

/// Locate the SVD `vae/diffusion_pytorch_model.safetensors` (f32) in the HF cache.
fn vae_path() -> std::path::PathBuf {
    let cache = std::path::PathBuf::from(std::env::var("MLX_GEN_MODELS_ROOT").expect("set MLX_GEN_MODELS_ROOT to the explicit models root (holds models--*/snapshots); inference never self-fetches or derives a cache location (epic 13657)"));
    let snaps = cache
        .join("models--stabilityai--stable-video-diffusion-img2vid-xt")
        .join("snapshots");
    let snap = std::fs::read_dir(&snaps)
        .expect("svd snapshot dir")
        .next()
        .unwrap()
        .unwrap()
        .path();
    snap.join("vae/diffusion_pytorch_model.safetensors")
}

/// `(max|a−b|, peak-rel = max|a−b|/max|b|, relative-L2 = ‖a−b‖₂/‖b‖₂)`. The peak-rel is the headline
/// gate (matching the other SVD parity tests); the relative-L2 separates an outlier-driven peak
/// (tiny L2) from a structural gap (large L2).
fn errors(a: &Array, b: &Array) -> (f32, f32, f32) {
    let diff = abs(subtract(a, b).unwrap()).unwrap();
    let max_abs = max_op(&diff, None).unwrap().item::<f32>();
    let denom = max_op(abs(b).unwrap(), None).unwrap().item::<f32>();
    let l2_diff = sqrt(sum(square(&diff).unwrap(), None).unwrap())
        .unwrap()
        .item::<f32>();
    let l2_ref = sqrt(sum(square(b).unwrap(), None).unwrap())
        .unwrap()
        .item::<f32>();
    (
        max_abs,
        max_abs / denom.max(1e-6),
        l2_diff / l2_ref.max(1e-6),
    )
}

#[test]
#[ignore = "needs the SVD checkpoint in the HF cache"]
fn svd_vae_matches_diffusers() {
    let mut w = Weights::from_file(vae_path()).expect("svd vae weights");
    w.cast_all(Dtype::Float32).expect("cast f32");
    let vae = SvdVae::from_weights(&w, &VaeConfig::default()).expect("vae");

    let g = Weights::from_file(GOLDEN).expect("vae golden");
    let num_frames = g.require("num_frames").unwrap().item::<i32>();

    // --- encode: image NCHW [1,3,64,64] → NHWC; mode NHWC → compare to golden NCHW→NHWC. ---
    let image = g
        .require("image")
        .unwrap()
        .transpose_axes(&[0, 2, 3, 1])
        .unwrap();
    let mode = vae.encode_mode(&image).unwrap();
    let mode_want = g
        .require("encode_mode")
        .unwrap()
        .transpose_axes(&[0, 2, 3, 1])
        .unwrap();
    assert_eq!(mode.shape(), mode_want.shape(), "encode_mode shape");
    let (e_abs, e_rel, e_l2) = errors(&mode, &mode_want);
    println!("encode_mode parity: max|Δ| {e_abs}, peak-rel {e_rel}, rel-L2 {e_l2}");

    // --- decode: latent NCHW [F,4,8,8] → NHWC; frames NHWC → compare to golden NCHW→NHWC. ---
    let z = g
        .require("z")
        .unwrap()
        .transpose_axes(&[0, 2, 3, 1])
        .unwrap();
    let frames = vae.decode(&z, num_frames).unwrap();
    let frames_want = g
        .require("decode_frames")
        .unwrap()
        .transpose_axes(&[0, 2, 3, 1])
        .unwrap();
    assert_eq!(frames.shape(), frames_want.shape(), "decode_frames shape");
    let (d_abs, d_rel, d_l2) = errors(&frames, &frames_want);
    println!("decode parity: max|Δ| {d_abs}, peak-rel {d_rel}, rel-L2 {d_l2}");

    // f32 cross-backend accumulation over the conv/group-norm/sdpa stack — a numeric-ordering gap,
    // not a structural one. The N(0,1) input is worst-case for a conv VAE (max high-frequency content
    // → max accumulation divergence); a real image is far tamer. The encode peak (0.74%) sits on the
    // single largest latent value (|z|≈11), so rel-L2 (0.29%) is the better structural measure — and
    // the decoder, which reuses the *same* spatial resnet/attention blocks, lands at 0.11% rel-L2,
    // confirming the building blocks are exact. rel-L2 is the primary structural gate; peak-rel is a
    // loose ceiling for the outlier. The mode latent only feeds the diffusion as image conditioning.
    assert!(
        e_l2 < 5e-3,
        "encode_mode rel-L2 {e_l2} (peak-rel {e_rel}, max|Δ| {e_abs})"
    );
    assert!(
        e_rel < 1e-2,
        "encode_mode peak-rel {e_rel} (max|Δ| {e_abs})"
    );
    assert!(
        d_l2 < 2e-3,
        "decode rel-L2 {d_l2} (peak-rel {d_rel}, max|Δ| {d_abs})"
    );
    assert!(d_rel < 5e-3, "decode peak-rel {d_rel} (max|Δ| {d_abs})");
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED vae_parity::svd_vae_matches_diffusers");
}

/// Tiny synthetic SVD resident-vs-optimized parity proof (`SW-7441` AC2):
/// compares resident untiled SVD encode+decode against staged (encode → materialize → drop +
/// `clear_cache` → reload decoder) and spatially tiled decode (`LatentCodec::decode_tiled`).
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn resident_vs_optimized_staged_and_tiled_decode_parity() {
    use mlx_gen::codecs::LatentCodec;
    use mlx_gen::gen_core::tiling::TilingConfig;
    use mlx_gen::CancelFlag;
    use mlx_rs::ops::concatenate_axis;

    let cfg = VaeConfig {
        block_out_channels: vec![32, 32, 32, 32],
        layers_per_block: 1,
        scaling_factor: 0.18215,
    };
    let in_channels = 3i32;
    let out_channels = 3i32;
    let latent_channels = 4i32;
    let rnd = |shape: &[i32], seed: u64, scale: f32| -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..n)
            .map(|i| {
                (((i as u64).wrapping_mul(2_654_435_761).wrapping_add(seed)) as f32 * 1e-6).sin()
                    * scale
            })
            .collect();
        Array::from_slice(&data, shape)
    };
    let ones = |c: i32| Array::from_slice(&vec![1.0f32; c as usize], &[c]);
    let zeros = |c: i32| Array::from_slice(&vec![0.0f32; c as usize], &[c]);
    let mut w = Weights::empty();
    let put_gn = |w: &mut Weights, pfx: &str, c: i32| {
        w.insert(format!("{pfx}.weight"), ones(c));
        w.insert(format!("{pfx}.bias"), zeros(c));
    };
    let put_conv2 = |w: &mut Weights, pfx: &str, out_c: i32, in_c: i32, k: i32, seed: u64| {
        w.insert(
            format!("{pfx}.weight"),
            rnd(&[out_c, in_c, k, k], seed, 0.02),
        );
        w.insert(format!("{pfx}.bias"), zeros(out_c));
    };
    let put_tconv = |w: &mut Weights, pfx: &str, out_c: i32, in_c: i32, kd: i32, seed: u64| {
        w.insert(
            format!("{pfx}.weight"),
            rnd(&[out_c, in_c, kd, 1, 1], seed, 0.02),
        );
        w.insert(format!("{pfx}.bias"), zeros(out_c));
    };
    let put_lin = |w: &mut Weights, pfx: &str, c: i32, seed: u64| {
        w.insert(format!("{pfx}.weight"), rnd(&[c, c], seed, 0.02));
        w.insert(format!("{pfx}.bias"), zeros(c));
    };
    let put_spatial_res = |w: &mut Weights, pfx: &str, c: i32, seed: u64| {
        put_gn(w, &format!("{pfx}.norm1"), c);
        put_conv2(w, &format!("{pfx}.conv1"), c, c, 3, seed);
        put_gn(w, &format!("{pfx}.norm2"), c);
        put_conv2(w, &format!("{pfx}.conv2"), c, c, 3, seed + 1);
    };
    let put_st_res = |w: &mut Weights, pfx: &str, c: i32, seed: u64| {
        put_spatial_res(w, &format!("{pfx}.spatial_res_block"), c, seed);
        put_gn(w, &format!("{pfx}.temporal_res_block.norm1"), c);
        put_tconv(
            w,
            &format!("{pfx}.temporal_res_block.conv1"),
            c,
            c,
            3,
            seed + 2,
        );
        put_gn(w, &format!("{pfx}.temporal_res_block.norm2"), c);
        put_tconv(
            w,
            &format!("{pfx}.temporal_res_block.conv2"),
            c,
            c,
            3,
            seed + 3,
        );
        w.insert(
            format!("{pfx}.time_mixer.mix_factor"),
            Array::from_slice(&[0.0f32], &[1]),
        );
    };
    let put_attn = |w: &mut Weights, pfx: &str, c: i32, seed: u64| {
        put_gn(w, &format!("{pfx}.group_norm"), c);
        put_lin(w, &format!("{pfx}.to_q"), c, seed);
        put_lin(w, &format!("{pfx}.to_k"), c, seed + 1);
        put_lin(w, &format!("{pfx}.to_v"), c, seed + 2);
        put_lin(w, &format!("{pfx}.to_out.0"), c, seed + 3);
    };

    let c = 32i32;
    let moments = 2 * latent_channels;
    put_conv2(&mut w, "quant_conv", moments, moments, 1, 1);

    // Encoder
    put_conv2(&mut w, "encoder.conv_in", c, in_channels, 3, 10);
    for i in 0..4 {
        for j in 0..cfg.layers_per_block {
            put_spatial_res(
                &mut w,
                &format!("encoder.down_blocks.{i}.resnets.{j}"),
                c,
                100 + (i * 10 + j) as u64,
            );
        }
        if i < 3 {
            put_conv2(
                &mut w,
                &format!("encoder.down_blocks.{i}.downsamplers.0.conv"),
                c,
                c,
                3,
                200 + i as u64,
            );
        }
    }
    put_spatial_res(&mut w, "encoder.mid_block.resnets.0", c, 300);
    put_attn(&mut w, "encoder.mid_block.attentions.0", c, 310);
    put_spatial_res(&mut w, "encoder.mid_block.resnets.1", c, 320);
    put_gn(&mut w, "encoder.conv_norm_out", c);
    put_conv2(&mut w, "encoder.conv_out", moments, c, 3, 330);

    // TemporalDecoder
    put_conv2(&mut w, "decoder.conv_in", c, latent_channels, 3, 400);
    put_st_res(&mut w, "decoder.mid_block.resnets.0", c, 410);
    put_attn(&mut w, "decoder.mid_block.attentions.0", c, 420);
    put_st_res(&mut w, "decoder.mid_block.resnets.1", c, 430);
    for i in 0..4 {
        for j in 0..(cfg.layers_per_block + 1) {
            put_st_res(
                &mut w,
                &format!("decoder.up_blocks.{i}.resnets.{j}"),
                c,
                500 + (i * 20 + j * 5) as u64,
            );
        }
        if i < 3 {
            put_conv2(
                &mut w,
                &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
                c,
                c,
                3,
                700 + i as u64,
            );
        }
    }
    put_gn(&mut w, "decoder.conv_norm_out", c);
    put_conv2(&mut w, "decoder.conv_out", out_channels, c, 3, 750);
    put_tconv(
        &mut w,
        "decoder.time_conv_out",
        out_channels,
        out_channels,
        3,
        760,
    );

    // NHWC [1, 48, 48, 3]
    let image = rnd(&[1, 48, 48, 3], 900, 0.5);
    let cancel = CancelFlag::new();

    // Resident path
    let resident_vae = SvdVae::from_weights(&w, &cfg).unwrap();
    let lat_res = resident_vae.encode_mode(&image).unwrap();
    let lat_2f = concatenate_axis(&[&lat_res, &lat_res], 0).unwrap();
    let out_res = resident_vae.decode(&lat_2f, 2).unwrap();

    // Staged path: Phase 1 encode -> materialize -> drop + clear_cache
    let lat_staged = {
        let phase1_vae = SvdVae::from_weights(&w, &cfg).unwrap();
        let lat = phase1_vae.encode_mode(&image).unwrap();
        let lat_2f = concatenate_axis(&[&lat, &lat], 0).unwrap();
        mlx_gen::exec_policy::materialize(&lat_2f).unwrap();
        drop(phase1_vae);
        mlx_rs::memory::clear_cache();
        lat_2f
    };
    // Phase 2: reload decoder and verify both staged untiled (exact) and spatially tiled decode.
    let phase2_vae = SvdVae::from_weights(&w, &cfg).unwrap();
    let out_staged = phase2_vae.decode(&lat_staged, 2).unwrap();
    let (staged_abs, _, _) = errors(&out_res, &out_staged);
    assert_eq!(
        staged_abs, 0.0,
        "staged untiled decode must be bit-identical"
    );

    // `LatentCodec::decode_tiled` takes 5D BCFHW `[1, C, F, H, W]` BEFORE `scaling_factor`
    // division and returns `[1, 3, F, H, W]`.
    let lat_bcfhw = mlx_rs::ops::multiply(
        lat_staged
            .reshape(&[1, 2, 6, 6, 4])
            .unwrap()
            .transpose_axes(&[0, 4, 1, 2, 3])
            .unwrap(),
        Array::from_f32(cfg.scaling_factor),
    )
    .unwrap();
    let out_tiled_bcfhw = LatentCodec::decode_tiled(
        &phase2_vae,
        &lat_bcfhw,
        &TilingConfig::spatial_only(32, 16),
        Some(&cancel),
    )
    .unwrap();
    let out_tiled = out_tiled_bcfhw
        .transpose_axes(&[0, 2, 3, 4, 1])
        .unwrap()
        .reshape(&[2, 48, 48, 3])
        .unwrap();
    assert_eq!(out_tiled.shape(), out_res.shape());
    assert!(out_tiled.as_slice::<f32>().iter().all(|x| x.is_finite()));
    let (tiled_abs, _, _) = errors(&out_res, &out_tiled);
    assert!(
        tiled_abs < 5e-2,
        "MLX SVD resident vs staged+tiled decode max_diff={tiled_abs:.3e}"
    );

    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED vae_parity::resident_vs_optimized_staged_and_tiled_decode_parity");
}
