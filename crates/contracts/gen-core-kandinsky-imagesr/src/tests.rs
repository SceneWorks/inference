use std::path::Path;

use gen_core::media::Image;
use gen_core::runtime::{CancelFlag, LoadSpec, Progress, WeightsSource};
use gen_core::transform::{KandinskyImageSrOptions, TargetSize, TransformRequest};
use gen_core::Error;
use serde_json::json;

use crate::*;

const FROZEN_MODEL_INDEX_JSON: &str = r#"{
  "_class_name": "KandinskyImageSRPipeline",
  "_diffusers_version": "0.41.0",
  "transformer": ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"],
  "vae": ["diffusers", "AutoencoderKL"],
  "upscale_factors": [1, 2, 4],
  "one_step_t_by_factor": {"2": 0.15, "4": 0.244, "1": 0.05},
  "tile_size": 1024,
  "overlap": 0.25,
  "text_sequence_length": 4,
  "scale_factor": [1.0, 1.0, 1.0]
}"#;

const FROZEN_TRANSFORMER_JSON: &str = r#"{
  "_class_name": "KandinskyImageSRBakedTransformer3DModel",
  "_diffusers_version": "0.41.0",
  "attention_type": "regular",
  "axes_dims": [32, 48, 48],
  "baked_latent_size": 128,
  "baked_timesteps": [
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1,
    0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244,
    0.27, 0.278, 0.3, 0.312, 0.346, 0.38
  ],
  "ff_dim": 10240,
  "in_visual_dim": 16,
  "model_dim": 2560,
  "num_visual_blocks": 50,
  "out_visual_dim": 16,
  "patch_size": [1, 2, 2],
  "time_dim": 512,
  "visual_cond": false,
  "baked_visual_modulation": true
}"#;

const FROZEN_VAE_JSON: &str = r#"{
  "_class_name": "AutoencoderKL",
  "_diffusers_version": "0.41.0",
  "_name_or_path": "black-forest-labs/FLUX.1-schnell",
  "act_fn": "silu",
  "block_out_channels": [128, 256, 512, 512],
  "down_block_types": [
    "DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D"
  ],
  "force_upcast": true,
  "in_channels": 3,
  "latent_channels": 16,
  "latents_mean": null,
  "latents_std": null,
  "layers_per_block": 2,
  "mid_block_add_attention": true,
  "norm_num_groups": 32,
  "out_channels": 3,
  "sample_size": 1024,
  "scaling_factor": 0.3611,
  "shift_factor": 0.1159,
  "up_block_types": [
    "UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"
  ],
  "use_post_quant_conv": false,
  "use_quant_conv": false
}"#;

fn frozen_configs() -> (ModelIndexConfig, TransformerConfig, VaeConfig) {
    (
        ModelIndexConfig::from_json_str(FROZEN_MODEL_INDEX_JSON).unwrap(),
        TransformerConfig::from_json_str(FROZEN_TRANSFORMER_JSON).unwrap(),
        VaeConfig::from_json_str(FROZEN_VAE_JSON).unwrap(),
    )
}

fn small_configs(tile_size: u32) -> (ModelIndexConfig, TransformerConfig) {
    let mut mi = ModelIndexConfig::from_json_str(FROZEN_MODEL_INDEX_JSON).unwrap();
    mi.tile_size = tile_size;
    let mut tr = TransformerConfig::from_json_str(FROZEN_TRANSFORMER_JSON).unwrap();
    tr.baked_latent_size = Some((tile_size / VAE_SPATIAL_DOWNSAMPLE) as usize);
    (mi, tr)
}

fn gradient_image(width: u32, height: u32) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / width.max(1)) as u8;
            let g = ((y * 255) / height.max(1)) as u8;
            let b = (((x + y) * 127) / (width + height).max(1)) as u8;
            pixels.extend_from_slice(&[r, g, b]);
        }
    }
    Image {
        width,
        height,
        pixels,
    }
}

fn make_request(width: u32, height: u32, target: TargetSize) -> TransformRequest {
    TransformRequest {
        image: gradient_image(width, height),
        target,
        ..Default::default()
    }
}

fn write_valid_snapshot(root: &Path) {
    std::fs::create_dir_all(root.join(TRANSFORMER_SUBDIR)).unwrap();
    std::fs::create_dir_all(root.join(VAE_SUBDIR)).unwrap();
    std::fs::write(root.join(MODEL_INDEX_FILE), FROZEN_MODEL_INDEX_JSON).unwrap();
    std::fs::write(
        root.join(TRANSFORMER_SUBDIR).join(CONFIG_JSON_FILE),
        FROZEN_TRANSFORMER_JSON,
    )
    .unwrap();
    std::fs::write(
        root.join(TRANSFORMER_SUBDIR).join(WEIGHTS_SAFETENSORS_FILE),
        b"stub-transformer-weights",
    )
    .unwrap();
    std::fs::write(
        root.join(VAE_SUBDIR).join(CONFIG_JSON_FILE),
        FROZEN_VAE_JSON,
    )
    .unwrap();
    std::fs::write(
        root.join(VAE_SUBDIR).join(WEIGHTS_SAFETENSORS_FILE),
        b"stub-vae-weights",
    )
    .unwrap();
}

#[test]
fn frozen_constants_match_upstream_configs() {
    let (mi, tr, vae) = frozen_configs();
    assert_eq!(tr.in_visual_dim, IN_VISUAL_DIM);
    assert_eq!(tr.out_visual_dim, OUT_VISUAL_DIM);
    assert_eq!(tr.time_dim, TIME_DIM);
    assert_eq!(tr.patch_size, PATCH_SIZE);
    assert_eq!(tr.model_dim, MODEL_DIM);
    assert_eq!(tr.ff_dim, FF_DIM);
    assert_eq!(tr.num_visual_blocks, NUM_VISUAL_BLOCKS);
    assert_eq!(tr.axes_dims, AXES_DIMS);
    assert_eq!(tr.head_dim(), HEAD_DIM);
    assert_eq!(tr.num_heads(), NUM_HEADS);
    assert_eq!(tr.baked_latent_size, Some(BAKED_LATENT_SIZE));
    assert_eq!(tr.baked_timesteps.as_slice(), &BAKED_TIMESTEPS);
    assert_eq!(mi.tile_size, DEFAULT_TILE_SIZE);
    assert_eq!(mi.overlap, DEFAULT_OVERLAP);
    assert_eq!(vae.scaling_factor, VAE_SCALING_FACTOR);
    assert_eq!(vae.effective_shift_factor(), VAE_SHIFT_FACTOR);
    assert_eq!(vae.shift_factor, Some(0.1159));
    assert_eq!(vae.spatial_downsample_factor(), VAE_SPATIAL_DOWNSAMPLE);
    assert_eq!(RMS_NORM_EPS, f32::EPSILON);
    assert_eq!(LAYER_NORM_EPS, 1e-5);
}

#[test]
fn memory_estimators_and_bounds() {
    // 8192 x 8192 = 64 Mi px -> 1.0 GiB F32 RGB+weight canvas (16 B/px).
    assert_eq!(estimate_canvas_bytes(8192, 8192), Some(1_073_741_824));
    assert_eq!(MAX_OUTPUT_PIXELS, 8192 * 8192);
    assert_eq!(MAX_OUTPUT_DIMENSION, 16_384);

    // 2048x2048 output, tile=1024, batch=1:
    // canvas = 2048^2 * 16 = 67_108_864
    // tile_batch_buffers = 1 * 1024^2 * 24 = 25_165_824
    // window = 1024^2 * 4 = 4_194_304
    // rgb8 = 2048^2 * 3 = 12_582_912
    assert_eq!(
        estimate_working_memory_bytes(2048, 2048, 1024, 1),
        Some(67_108_864 + 25_165_824 + 4_194_304 + 12_582_912)
    );
    // Overflow returns None cleanly.
    assert_eq!(
        estimate_working_memory_bytes(u32::MAX, u32::MAX, u32::MAX, u32::MAX),
        None
    );
}

#[test]
fn all_27_creativity_mappings_resolve_to_exact_baked_timesteps() {
    let (mi, tr, _) = frozen_configs();
    let cases = [
        (1u32, CREATIVITY_TIMESTEPS_X1),
        (2u32, CREATIVITY_TIMESTEPS_X2),
        (4u32, CREATIVITY_TIMESTEPS_X4),
    ];
    for (factor, expected_table) in cases {
        for (creativity, &expected_t) in expected_table.iter().enumerate() {
            let mut req = make_request(64, 64, TargetSize::Scale(factor as f32));
            req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
                creativity: Some(creativity as u8),
                ..Default::default()
            });
            let plan = ImageSrPlan::from_request(&req, &mi, &tr).unwrap();
            assert_eq!(plan.upscale_factor, factor);
            assert_eq!(plan.creativity, Some(creativity as u8));
            assert_eq!(plan.timestep, expected_t);
            assert_eq!(tr.baked_timesteps[plan.timestep_index], expected_t);
        }
    }
}

#[test]
fn legacy_x1_creativity_table_selected_when_default_is_0_025() {
    let (mut mi, tr, _) = frozen_configs();
    mi.one_step_t_by_factor.insert("1".into(), 0.025);
    assert!(mi.uses_legacy_x1_creativity());

    for (creativity, &expected_t) in LEGACY_X1_CREATIVITY_TIMESTEPS.iter().enumerate() {
        let mut req = make_request(32, 32, TargetSize::Scale(1.0));
        req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
            creativity: Some(creativity as u8),
            ..Default::default()
        });
        let plan = ImageSrPlan::from_request(&req, &mi, &tr).unwrap();
        assert_eq!(plan.timestep, expected_t);
        assert_eq!(tr.baked_timesteps[plan.timestep_index], expected_t);
    }
}

#[test]
fn all_26_baked_timesteps_resolve_via_one_step_t_including_tolerance() {
    let (mi, tr, _) = frozen_configs();
    for (idx, &t) in BAKED_TIMESTEPS.iter().enumerate() {
        let mut req = make_request(64, 64, TargetSize::ModelDefault);
        req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
            one_step_t: Some(t),
            ..Default::default()
        });
        let plan = ImageSrPlan::from_request(&req, &mi, &tr).unwrap();
        assert_eq!(plan.upscale_factor, 2);
        assert_eq!(plan.timestep, t);
        assert_eq!(plan.timestep_index, idx);
        assert_eq!(plan.creativity, None);

        // Within 1e-6 tolerance snaps to exact baked timestep and index.
        let mut req_tol = make_request(64, 64, TargetSize::ModelDefault);
        req_tol.kandinsky_imagesr = Some(KandinskyImageSrOptions {
            one_step_t: Some(t + 5e-7),
            ..Default::default()
        });
        let plan_tol = ImageSrPlan::from_request(&req_tol, &mi, &tr).unwrap();
        assert_eq!(plan_tol.timestep, t);
        assert_eq!(plan_tol.timestep_index, idx);
    }
}

#[test]
fn plan_rejects_invalid_requests_and_allows_seed_and_batching() {
    let (mi, tr, _) = frozen_configs();

    // Non-baked timestep.
    let mut req = make_request(32, 32, TargetSize::ModelDefault);
    req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
        one_step_t: Some(0.12345),
        ..Default::default()
    });
    assert!(matches!(
        ImageSrPlan::from_request(&req, &mi, &tr),
        Err(Error::Unsupported(_))
    ));

    // Out-of-range / non-finite one_step_t.
    for bad_t in [0.0, -0.1, 1.0, 1.5, f32::NAN, f32::INFINITY] {
        let mut req = make_request(32, 32, TargetSize::ModelDefault);
        req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
            one_step_t: Some(bad_t),
            ..Default::default()
        });
        assert!(
            ImageSrPlan::from_request(&req, &mi, &tr).is_err(),
            "{bad_t}"
        );
    }

    // Mutually exclusive creativity + one_step_t.
    let mut req = make_request(32, 32, TargetSize::ModelDefault);
    req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
        creativity: Some(4),
        one_step_t: Some(0.15),
        ..Default::default()
    });
    assert!(ImageSrPlan::from_request(&req, &mi, &tr).is_err());

    // Creativity > 8.
    let mut req = make_request(32, 32, TargetSize::ModelDefault);
    req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
        creativity: Some(9),
        ..Default::default()
    });
    assert!(ImageSrPlan::from_request(&req, &mi, &tr).is_err());

    // Bad tile_size: 0, not divisible by factor, != baked_latent_size * 8.
    for bad_tile in [0, 512, 1025] {
        let mut req = make_request(32, 32, TargetSize::Scale(2.0));
        req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
            tile_size: Some(bad_tile),
            ..Default::default()
        });
        assert!(
            ImageSrPlan::from_request(&req, &mi, &tr).is_err(),
            "{bad_tile}"
        );
    }
    // Non-baked transformer checks divisibility by factor.
    let mut tr_unbaked = tr.clone();
    tr_unbaked.baked_latent_size = None;
    let mut req = make_request(32, 32, TargetSize::Scale(4.0));
    req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
        tile_size: Some(1026),
        ..Default::default()
    });
    assert!(ImageSrPlan::from_request(&req, &mi, &tr_unbaked).is_err());

    // Bad overlap (including high-overlap tile amplification attacks near 1.0).
    for bad_overlap in [-0.01, 0.51, 0.99999994, 1.0, 1.5, f32::NAN, f32::INFINITY] {
        let mut req = make_request(32, 32, TargetSize::ModelDefault);
        req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
            overlap: Some(bad_overlap),
            ..Default::default()
        });
        assert!(
            ImageSrPlan::from_request(&req, &mi, &tr).is_err(),
            "{bad_overlap}"
        );
    }

    // tile_batch_size == 0 rejected.
    let mut req = make_request(32, 32, TargetSize::ModelDefault);
    req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
        tile_batch_size: Some(0),
        ..Default::default()
    });
    assert!(ImageSrPlan::from_request(&req, &mi, &tr).is_err());

    // tile_batch_size >= 1 allowed for BOTH baked_visual_modulation=true and false.
    for baked_mod in [true, false] {
        let mut tr_mod = tr.clone();
        tr_mod.baked_visual_modulation = baked_mod;
        let mut req = make_request(32, 32, TargetSize::ModelDefault);
        req.kandinsky_imagesr = Some(KandinskyImageSrOptions {
            tile_batch_size: Some(4),
            ..Default::default()
        });
        let plan = ImageSrPlan::from_request(&req, &mi, &tr_mod).unwrap();
        assert_eq!(plan.tile_batch_size, 4);
    }

    // Unsupported TargetSize variants and scales.
    for bad_target in [
        TargetSize::Scale(0.5),
        TargetSize::Scale(1.5),
        TargetSize::Scale(3.0),
        TargetSize::Scale(8.0),
        TargetSize::Scale(0.0),
        TargetSize::Scale(-2.0),
        TargetSize::Scale(f32::NAN),
        TargetSize::MinEdge(1024),
        TargetSize::Resolution {
            width: 512,
            height: 512,
        },
    ] {
        let req = make_request(32, 32, bad_target);
        assert!(
            matches!(
                ImageSrPlan::from_request(&req, &mi, &tr),
                Err(Error::Unsupported(_))
            ),
            "{bad_target:?}"
        );
    }

    // Factor removed from bundle's upscale_factors is rejected.
    let mut mi_no_x4 = mi.clone();
    mi_no_x4.upscale_factors = vec![1, 2];
    let req = make_request(32, 32, TargetSize::Scale(4.0));
    assert!(matches!(
        ImageSrPlan::from_request(&req, &mi_no_x4, &tr),
        Err(Error::Unsupported(_))
    ));

    // Unsupported TransformRequest knobs rejected; seed ignored.
    let mut req_strength = make_request(32, 32, TargetSize::ModelDefault);
    req_strength.strength = Some(0.5);
    assert!(matches!(
        ImageSrPlan::from_request(&req_strength, &mi, &tr),
        Err(Error::Unsupported(_))
    ));

    let mut req_steps = make_request(32, 32, TargetSize::ModelDefault);
    req_steps.steps = Some(1);
    assert!(matches!(
        ImageSrPlan::from_request(&req_steps, &mi, &tr),
        Err(Error::Unsupported(_))
    ));

    let mut req_color_fix = make_request(32, 32, TargetSize::ModelDefault);
    req_color_fix.color_fix = Some(true);
    assert!(matches!(
        ImageSrPlan::from_request(&req_color_fix, &mi, &tr),
        Err(Error::Unsupported(_))
    ));

    let mut req_seed = make_request(32, 32, TargetSize::ModelDefault);
    req_seed.seed = Some(42);
    assert!(ImageSrPlan::from_request(&req_seed, &mi, &tr).is_ok());

    // Oversized output (> MAX_OUTPUT_DIMENSION and > MAX_OUTPUT_PIXELS).
    // Exceeds MAX_OUTPUT_DIMENSION (4097 * 4 = 16388 > 16384):
    let req_wide = TransformRequest {
        image: Image {
            width: 4097,
            height: 1,
            pixels: vec![0u8; 4097 * 3],
        },
        target: TargetSize::Scale(4.0),
        ..Default::default()
    };
    assert!(matches!(
        ImageSrPlan::from_request(&req_wide, &mi, &tr),
        Err(Error::Unsupported(_))
    ));

    // Exceeds MAX_OUTPUT_PIXELS (2049 * 4 = 8196 -> 8196 * 8196 = 67_174_416 > 67_108_864):
    let req_pixels = TransformRequest {
        image: Image {
            width: 2049,
            height: 2049,
            pixels: vec![0u8; 2049 * 2049 * 3],
        },
        target: TargetSize::Scale(4.0),
        ..Default::default()
    };
    assert!(matches!(
        ImageSrPlan::from_request(&req_pixels, &mi, &tr),
        Err(Error::Unsupported(_))
    ));

    // Empty / mismatched RGB buffer rejected.
    let bad_img = TransformRequest {
        image: Image {
            width: 4,
            height: 4,
            pixels: vec![0u8; 10],
        },
        ..Default::default()
    };
    assert!(ImageSrPlan::from_request(&bad_img, &mi, &tr).is_err());
    assert!(ImageSrPlan::from_request(&TransformRequest::default(), &mi, &tr).is_err());
}

#[test]
fn config_validators_reject_invalid_json_and_utf8() {
    assert!(ModelIndexConfig::from_json_bytes(&[0xff, 0xfe]).is_err());
    assert!(TransformerConfig::from_json_bytes(&[0xff, 0xfe]).is_err());
    assert!(VaeConfig::from_json_bytes(&[0xff, 0xfe]).is_err());

    let bad_attn = FROZEN_TRANSFORMER_JSON.replace("\"regular\"", "\"nabla\"");
    assert!(matches!(
        TransformerConfig::from_json_str(&bad_attn),
        Err(Error::Unsupported(_))
    ));

    let mut tr = TransformerConfig::from_json_str(FROZEN_TRANSFORMER_JSON).unwrap();
    tr.baked_timesteps.clear();
    assert!(tr.validate().is_err());

    let bad_quant_conv =
        FROZEN_VAE_JSON.replace("\"use_quant_conv\": false", "\"use_quant_conv\": true");
    assert!(matches!(
        VaeConfig::from_json_str(&bad_quant_conv),
        Err(Error::Unsupported(_))
    ));

    let bad_post_quant = FROZEN_VAE_JSON.replace(
        "\"use_post_quant_conv\": false",
        "\"use_post_quant_conv\": true",
    );
    assert!(matches!(
        VaeConfig::from_json_str(&bad_post_quant),
        Err(Error::Unsupported(_))
    ));

    let bad_latent_ch =
        FROZEN_VAE_JSON.replace("\"latent_channels\": 16", "\"latent_channels\": 4");
    assert!(matches!(
        VaeConfig::from_json_str(&bad_latent_ch),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn tile_positions_matches_upstream() {
    assert_eq!(tile_positions(100, 256, 192), vec![0]);
    assert_eq!(tile_positions(256, 256, 192), vec![0]);
    assert_eq!(tile_positions(257, 256, 192), vec![0, 1]);
    assert_eq!(tile_positions(448, 256, 192), vec![0, 192]);
    assert_eq!(tile_positions(449, 256, 192), vec![0, 192, 193]);
    assert_eq!(tile_positions(1024, 512, 384), vec![0, 384, 512]);
}

#[test]
fn pad_to_min_tile_handles_small_odd_rectangular_and_large() {
    // 3x2 (W=3, H=2) padded to min_tile=5 -> 5x5 with replicate right & bottom.
    let mut nchw = vec![0.0f32; 3 * 2 * 3];
    for c in 0..3 {
        for y in 0..2 {
            for x in 0..3 {
                nchw[(c * 2 + y) * 3 + x] = (c * 100 + y * 10 + x) as f32;
            }
        }
    }
    let (padded, ph, pw) = pad_to_min_tile_rgb_f32(&nchw, 2, 3, 5).unwrap();
    assert_eq!((ph, pw), (5, 5));
    for c in 0..3 {
        for y in 0..5 {
            for x in 0..5 {
                let sy = y.min(1);
                let sx = x.min(2);
                let got = padded[(c * 5 + y) * 5 + x];
                let want = (c * 100 + sy * 10 + sx) as f32;
                assert_eq!(got, want, "c={c} y={y} x={x}");
            }
        }
    }

    // Rectangular where only one side needs padding: H=7, W=3, min_tile=5 -> H=7, W=5.
    let rect = vec![0.5f32; 3 * 7 * 3];
    let (_, ph, pw) = pad_to_min_tile_rgb_f32(&rect, 7, 3, 5).unwrap();
    assert_eq!((ph, pw), (7, 5));

    // Already >= min_tile -> unchanged.
    let big = vec![0.25f32; 3 * 6 * 6];
    let (same, ph, pw) = pad_to_min_tile_rgb_f32(&big, 6, 6, 5).unwrap();
    assert_eq!((ph, pw), (6, 6));
    assert_eq!(same, big);
}

#[test]
fn bicubic_upsample_matches_keys_cubic_reference_and_clamps() {
    // Factor 1: identity with [0, 1] clamp.
    let src = vec![-0.2, 0.0, 0.5, 1.3];
    let out = bicubic_upsample_nchw(&src, 1, 1, 2, 2, 2, 2).unwrap();
    assert_eq!(out, vec![0.0, 0.0, 0.5, 1.0]);

    // Constant plane stays exact across x2 and x4.
    let constant = vec![0.37f32; 3 * 4 * 5];
    for factor in [2, 4] {
        let up = bicubic_upsample_nchw(&constant, 1, 3, 4, 5, 4 * factor, 5 * factor).unwrap();
        assert_eq!(up.len(), 3 * 4 * factor * 5 * factor);
        for &v in &up {
            assert!((v - 0.37).abs() < 1e-6, "got {v}");
        }
    }

    // Exact Keys cubic (a = -0.75) 1D check on 1x4 -> 1x8 (factor=2).
    // At dst=0: src = 0.5 * 0.5 - 0.5 = -0.25 => base = -1, t = 0.75.
    // Indices clamped to [0, 0, 0, 1], weights = [-0.03515625, 0.26171875, 0.87890625, -0.10546875].
    // For row = [0.0, 1.0, 0.0, 1.0]:
    // dst=0: 0 + 0 + 0 + (-0.10546875)*1.0 = -0.10546875 -> clamped to 0.0!
    // dst=1: src = 0.5 * 1.5 - 0.5 = 0.25 => base = 0, t = 0.25.
    // Indices clamped to [0, 0, 1, 2], weights = [-0.10546875, 0.87890625, 0.26171875, -0.03515625].
    // Value: 0 + 0 + 0.26171875*1.0 + 0 = 0.26171875!
    // dst=2: src = 0.5 * 2.5 - 0.5 = 0.75 => base = 0, t = 0.75.
    // Indices [0, 0, 1, 2], weights = [-0.03515625, 0.26171875, 0.87890625, -0.10546875].
    // Value: 0.87890625!
    // dst=3: src = 0.5 * 3.5 - 0.5 = 1.25 => base = 1, t = 0.25.
    // Indices [0, 1, 2, 3], weights = [-0.10546875, 0.87890625, 0.26171875, -0.03515625].
    // Value: 0 + 0.87890625 + 0 - 0.03515625 = 0.84375!
    let row = vec![0.0f32, 1.0, 0.0, 1.0];
    let up2 = bicubic_upsample_nchw(&row, 1, 1, 1, 4, 1, 8).unwrap();
    let expected = [
        0.0f32, 0.26171875, 0.87890625, 0.84375, 0.15625, 0.12109375, 0.73828125,
        1.0, // 1.10546875 clamped to 1.0!
    ];
    for (i, (&got, &want)) in up2.iter().zip(&expected).enumerate() {
        assert!((got - want).abs() < 1e-6, "dst={i}: got={got}, want={want}");
    }

    // Factor 4 check on 1x2 -> 1x8:
    // At dst=2: src = 0.25 * 2.5 - 0.5 = 0.125 => base=0, t=0.125, indices=[0,0,1,1].
    let pair = vec![0.2f32, 0.8];
    let up4 = bicubic_upsample_nchw(&pair, 1, 1, 1, 2, 1, 8).unwrap();
    assert_eq!(up4.len(), 8);
    // Symmetric around midpoint: up4[k] + up4[7-k] == 1.0 (since pair[0] + pair[1] == 1.0 and no clamping triggers).
    for k in 0..4 {
        assert!(
            ((up4[k] + up4[7 - k]) - 1.0).abs() < 1e-6,
            "symmetry broken at {k}: {} + {}",
            up4[k],
            up4[7 - k]
        );
    }
}

#[test]
fn boundary_aware_window_corners_edges_interior_and_single_tile() {
    // Single tile (all 4 boundaries true) -> strictly all 1.0, even for odd sizes.
    for (h, w) in [(16, 16), (17, 19)] {
        let win = boundary_aware_window(h, w, true, true, true, true);
        assert_eq!(win.len(), h * w);
        assert!(win.iter().all(|&v| v == 1.0));
    }

    // Interior tile (all false): zero at y=0 and x=0, peak 1.0 at center (h/2, w/2).
    let interior = boundary_aware_window(16, 16, false, false, false, false);
    assert_eq!(interior[0], 0.0);
    assert!((interior[8 * 16 + 8] - 1.0).abs() < 1e-6);

    // Top-left corner tile: top-left quadrant is all 1.0, bottom/right taper to 0.
    let tl = boundary_aware_window(16, 16, true, false, true, false);
    for y in 0..8 {
        for x in 0..8 {
            assert_eq!(tl[y * 16 + x], 1.0, "tl quadrant ({y},{x})");
        }
    }
    assert!(tl[15 * 16 + 15] < 0.05);

    // Bottom-right corner tile: bottom-right quadrant is all 1.0, top/left start at 0.
    let br = boundary_aware_window(16, 16, false, true, false, true);
    for y in 8..16 {
        for x in 8..16 {
            assert_eq!(br[y * 16 + x], 1.0, "br quadrant ({y},{x})");
        }
    }
    assert_eq!(br[0], 0.0);
}

#[test]
fn run_tiled_imagesr_seam_continuity_batch_equivalence_progress_and_shapes() {
    let (mi, tr) = small_configs(32);

    // 1. Multi-tile x1 with identity mock infer reproduces input cleanly across seams,
    //    and tile_batch_size=1 vs tile_batch_size=2 produce byte-identical outputs.
    let img = gradient_image(53, 47);
    let mut req_b1 = TransformRequest {
        image: img.clone(),
        target: TargetSize::Scale(1.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            tile_size: Some(32),
            overlap: Some(0.25),
            tile_batch_size: Some(1),
            ..Default::default()
        }),
        ..Default::default()
    };
    let plan_b1 = ImageSrPlan::from_request(&req_b1, &mi, &tr).unwrap();
    assert!(plan_b1.tile_count() >= 4, "must exercise multi-tile seams");

    let mut progress_b1 = Vec::new();
    let out_b1 = run_tiled_imagesr(
        &req_b1.image,
        &plan_b1,
        &req_b1.cancel,
        &mut |p| progress_b1.push(p),
        |tiles, _batch| Ok(tiles.to_vec()),
    )
    .unwrap();
    assert_eq!(out_b1.width, 53);
    assert_eq!(out_b1.height, 47);
    // Identity tile infer on x1: blended output matches input within <= 1 LSB (truncation).
    for (i, (&got, &want)) in out_b1.pixels.iter().zip(&img.pixels).enumerate() {
        let diff = got.abs_diff(want);
        assert!(
            diff <= 1,
            "seam discontinuity at byte {i}: got={got} want={want}"
        );
    }
    assert_eq!(progress_b1.len(), plan_b1.tile_count());
    assert_eq!(
        progress_b1.last().copied(),
        Some(Progress::Step {
            current: plan_b1.tile_count() as u32,
            total: plan_b1.tile_count() as u32,
        })
    );

    // Same request with tile_batch_size = 2.
    req_b1.kandinsky_imagesr.as_mut().unwrap().tile_batch_size = Some(2);
    let plan_b2 = ImageSrPlan::from_request(&req_b1, &mi, &tr).unwrap();
    let mut progress_b2 = Vec::new();
    let mut observed_batches = Vec::new();
    let out_b2 = run_tiled_imagesr(
        &req_b1.image,
        &plan_b2,
        &req_b1.cancel,
        &mut |p| progress_b2.push(p),
        |tiles, batch| {
            observed_batches.push(batch);
            Ok(tiles.to_vec())
        },
    )
    .unwrap();
    assert_eq!(
        out_b1, out_b2,
        "tile_batch_size=1 and 2 must be byte-identical"
    );
    assert_eq!(observed_batches.iter().sum::<usize>(), plan_b2.tile_count());
    assert!(observed_batches.contains(&2));
    assert_eq!(progress_b2.len(), plan_b2.chunk_count());
    assert_eq!(
        progress_b2.last().copied(),
        Some(Progress::Step {
            current: plan_b2.tile_count() as u32,
            total: plan_b2.tile_count() as u32,
        })
    );

    // 2. Exact scaled output dimensions on odd, rectangular, and small (< lq_tile) inputs for x1, x2, x4.
    for factor in [1u32, 2, 4] {
        for (w, h) in [(5, 7), (13, 3), (33, 19)] {
            let req = make_request(w, h, TargetSize::Scale(factor as f32));
            let plan = ImageSrPlan::from_request(&req, &mi, &tr).unwrap();
            let out = run_tiled_imagesr(&req.image, &plan, &req.cancel, &mut |_| {}, |tiles, _| {
                Ok(tiles.to_vec())
            })
            .unwrap();
            assert_eq!(out.width, w * factor);
            assert_eq!(out.height, h * factor);
            assert_eq!(out.pixels.len(), (w * factor * h * factor * 3) as usize);
        }
    }
}

#[test]
fn run_tiled_imagesr_cancellation_pre_mid_and_post_chunk() {
    let (mi, tr) = small_configs(32);
    let req = make_request(60, 60, TargetSize::Scale(1.0));
    let plan = ImageSrPlan::from_request(&req, &mi, &tr).unwrap();
    assert!(plan.tile_count() >= 4);

    // Pre-cancelled: backend never called.
    let cancel_pre = CancelFlag::new();
    cancel_pre.cancel();
    let mut calls = 0usize;
    let res = run_tiled_imagesr(&req.image, &plan, &cancel_pre, &mut |_| {}, |tiles, _| {
        calls += 1;
        Ok(tiles.to_vec())
    });
    assert!(matches!(res, Err(Error::Canceled)));
    assert_eq!(calls, 0);

    // Cancelled during chunk 1: returns Error::Canceled immediately after chunk 1 without running chunk 2.
    let cancel_mid = CancelFlag::new();
    let mut calls_mid = 0usize;
    let res_mid = run_tiled_imagesr(&req.image, &plan, &cancel_mid, &mut |_| {}, |tiles, _| {
        calls_mid += 1;
        cancel_mid.cancel();
        Ok(tiles.to_vec())
    });
    assert!(matches!(res_mid, Err(Error::Canceled)));
    assert_eq!(calls_mid, 1);
}

#[test]
fn rope_3d_cos_sin_matches_kandinsky5_formula() {
    // Full 1024px tile patch grid: 1 x 64 x 64 tokens, axes_dims = [32, 48, 48] -> half_dim = 64.
    let (cos, sin) =
        build_rope_3d_cos_sin(1, 64, 64, AXES_DIMS, [1.0, 1.0, 1.0], ROPE_MAX_PERIOD).unwrap();
    let half_dim = HEAD_DIM / 2;
    assert_eq!(cos.len(), 64 * 64 * half_dim);
    assert_eq!(sin.len(), 64 * 64 * half_dim);

    // Token (0, 0, 0) has all positions 0 => cos = 1.0, sin = 0.0 across all 64 half-dims.
    for k in 0..half_dim {
        assert_eq!(cos[k], 1.0);
        assert_eq!(sin[k], 0.0);
    }

    // Check specific token (t=1, h=3, w=5) on smaller grid with non-trivial scale_factor.
    let scale_factor = [2.0f32, 1.5, 0.5];
    let axes = [4, 6, 8];
    let (c, s) = build_rope_3d_cos_sin(2, 4, 6, axes, scale_factor, 10000.0).unwrap();
    let hd = (4 + 6 + 8) / 2;
    let (t_idx, h_idx, w_idx) = (1usize, 3usize, 5usize);
    let tok = (t_idx * 4 + h_idx) * 6 + w_idx;
    let c_row = &c[tok * hd..(tok + 1) * hd];
    let s_row = &s[tok * hd..(tok + 1) * hd];

    let check_axis = |offset: usize, half: usize, pos: usize, sf: f32| {
        let neg_log = -(10000.0f64.ln() as f32);
        for k in 0..half {
            let freq = (neg_log * (k as f32) / (half as f32)).exp();
            let arg = (pos as f32) * freq / sf;
            assert!((c_row[offset + k] - arg.cos()).abs() < 1e-6);
            assert!((s_row[offset + k] - arg.sin()).abs() < 1e-6);
        }
    };
    check_axis(0, 2, 1, 2.0);
    check_axis(2, 3, 3, 1.5);
    check_axis(5, 4, 5, 0.5);

    // Invalid RoPE inputs rejected.
    assert!(build_rope_3d_cos_sin(1, 2, 2, [3, 4, 4], [1.0, 1.0, 1.0], 10000.0).is_err());
    assert!(build_rope_3d_cos_sin(1, 2, 2, [4, 4, 4], [0.0, 1.0, 1.0], 10000.0).is_err());
    assert!(build_rope_3d_cos_sin(1, 2, 2, [4, 4, 4], [1.0, 1.0, 1.0], 0.0).is_err());
}

#[test]
fn resources_from_spec_dir_overrides_and_errors() {
    let dir = tempfile::tempdir().unwrap();
    write_valid_snapshot(dir.path());

    // 1. Standard snapshot directory load.
    let res = ImageSrResources::from_dir(dir.path()).unwrap();
    assert_eq!(res.root_dir.as_deref(), Some(dir.path()));
    assert_eq!(res.model_index.tile_size, 1024);
    assert_eq!(res.transformer.num_visual_blocks, 50);
    assert_eq!(res.vae.latent_channels, 16);

    // 2. Component path overrides (file overrides and directory overrides).
    let alt = tempfile::tempdir().unwrap();
    let alt_tr_weights = alt.path().join("custom_dit.safetensors");
    let alt_tr_cfg = alt.path().join("custom_dit_config.json");
    let alt_vae_dir = alt.path().join("alt_vae");
    let alt_mi = alt.path().join("custom_model_index.json");
    std::fs::create_dir_all(&alt_vae_dir).unwrap();
    std::fs::write(&alt_tr_weights, b"custom-dit").unwrap();
    std::fs::write(&alt_tr_cfg, FROZEN_TRANSFORMER_JSON).unwrap();
    std::fs::write(alt_vae_dir.join(CONFIG_JSON_FILE), FROZEN_VAE_JSON).unwrap();
    std::fs::write(alt_vae_dir.join(WEIGHTS_SAFETENSORS_FILE), b"custom-vae").unwrap();
    std::fs::write(&alt_mi, FROZEN_MODEL_INDEX_JSON).unwrap();

    let spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()))
        .with_component(COMPONENT_MODEL_INDEX, WeightsSource::File(alt_mi.clone()))
        .with_component(
            COMPONENT_TRANSFORMER,
            WeightsSource::File(alt_tr_weights.clone()),
        )
        .with_component(
            COMPONENT_TRANSFORMER_CONFIG,
            WeightsSource::File(alt_tr_cfg.clone()),
        )
        .with_component(COMPONENT_VAE, WeightsSource::Dir(alt_vae_dir.clone()));
    let overridden = ImageSrResources::from_spec(&spec).unwrap();
    assert_eq!(overridden.model_index_path, alt_mi);
    assert_eq!(overridden.transformer_weights_path, alt_tr_weights);
    assert_eq!(overridden.transformer_config_path, alt_tr_cfg);
    assert_eq!(
        overridden.vae_weights_path,
        alt_vae_dir.join(WEIGHTS_SAFETENSORS_FILE)
    );
    assert_eq!(
        overridden.vae_config_path,
        alt_vae_dir.join(CONFIG_JSON_FILE)
    );

    // 3. Single-file primary weights with explicit component overrides.
    let spec_file = LoadSpec::new(WeightsSource::File(alt_tr_weights.clone()))
        .with_component(COMPONENT_MODEL_INDEX, WeightsSource::File(alt_mi.clone()))
        .with_component(
            COMPONENT_TRANSFORMER_CONFIG,
            WeightsSource::File(alt_tr_cfg.clone()),
        )
        .with_component(COMPONENT_VAE, WeightsSource::Dir(alt_vae_dir.clone()));
    let from_file = ImageSrResources::from_spec(&spec_file).unwrap();
    assert_eq!(from_file.root_dir, None);
    assert_eq!(from_file.transformer_weights_path, alt_tr_weights);

    // 4. Unknown component key rejected with Unsupported.
    let bad_key = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()))
        .with_component("text_encoder", WeightsSource::Dir(dir.path().to_path_buf()));
    assert!(matches!(
        ImageSrResources::from_spec(&bad_key),
        Err(Error::Unsupported(_))
    ));

    // 5. Missing file returns actionable error naming the missing path.
    let missing = tempfile::tempdir().unwrap();
    write_valid_snapshot(missing.path());
    let missing_vae = missing
        .path()
        .join(VAE_SUBDIR)
        .join(WEIGHTS_SAFETENSORS_FILE);
    std::fs::remove_file(&missing_vae).unwrap();
    let err = ImageSrResources::from_dir(missing.path()).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("vae weights") && msg.contains(WEIGHTS_SAFETENSORS_FILE),
        "expected actionable error naming missing file, got: {msg}"
    );
}

#[test]
fn completed_execution_identity_resolved_and_unavailable() {
    let (mi, tr) = small_configs(32);
    let req = make_request(16, 12, TargetSize::Scale(2.0));
    let plan = ImageSrPlan::from_request(&req, &mi, &tr).unwrap();
    let out = gradient_image(32, 24);

    let resolved = completed_execution_identity(
        &plan,
        &out,
        "mlx",
        "mlx-runtime-test",
        json!({"device": "metal:0", "precision": "bf16"}),
    )
    .unwrap();
    let id = resolved.resolved().expect("must be resolved");
    assert_eq!(id.provider_id, MODEL_ID);
    assert_eq!(id.backend, "mlx");

    // Missing device yields Unavailable rather than Resolved.
    let unavail = completed_execution_identity(
        &plan,
        &out,
        "candle",
        "candle-runtime-test",
        json!({"precision": "bf16"}),
    )
    .unwrap();
    assert!(unavail.resolved().is_none());

    // Wrong output dimensions rejected.
    let wrong = gradient_image(16, 12);
    assert!(completed_execution_identity(
        &plan,
        &wrong,
        "mlx",
        "mlx-runtime-test",
        json!({"device": "metal:0"}),
    )
    .is_err());
}

#[test]
fn nchw_f32_to_rgb8_matches_upstream_truncation() {
    // 0.999 * 255.0 = 254.745 -> truncated to 254 (matches PyTorch `.to(torch.uint8)`).
    let img = nchw_f32_to_rgb8(&[0.999, 1.0, 0.0], 1, 1).unwrap();
    assert_eq!(img.pixels, vec![254, 255, 0]);
}

#[test]
fn zero_overlap_tiled_run_has_no_zero_weight_black_seam() {
    let (mi, tr) = small_configs(32);
    // 32x16 at 2x with tile_size=32 -> lq_tile=16, overlap=0.0 -> stride=16, lefts=[0, 16]
    // (output tile starts at x=0 and x=32, abutting with zero overlap).
    let mut req = make_request(32, 16, TargetSize::Scale(2.0));
    req.kandinsky_imagesr = Some(gen_core::KandinskyImageSrOptions {
        overlap: Some(0.0),
        tile_size: Some(32),
        ..Default::default()
    });
    let plan = ImageSrPlan::from_request(&req, &mi, &tr).unwrap();
    assert_eq!(plan.lefts, vec![0, 16]);
    assert_eq!(plan.tops, vec![0]);

    let white = Image {
        width: 32,
        height: 16,
        pixels: vec![255u8; 32 * 16 * 3],
    };
    let out = run_tiled_imagesr(
        &white,
        &plan,
        &CancelFlag::new(),
        &mut |_| {},
        |tiles, _batch| Ok(tiles.to_vec()),
    )
    .expect("zero-overlap identity run succeeds");
    assert_eq!((out.width, out.height), (64, 32));
    assert!(
        out.pixels.iter().all(|&b| b == 255),
        "zero-overlap abutting tiles must not leave zero-weight dark seam pixels"
    );
}

#[test]
fn small_positive_overlap_normalizes_tiny_positive_weights_without_darkening() {
    let (mi, tr) = small_configs(1024);
    // 1023x1023 at 2x with tile_size=1024 -> lq_tile=512, overlap=1/512 -> stride=511,
    // tops/lefts = [0, 511] (output tile starts at 0 and 1022). At (1022, 1022), the
    // accumulated Hanning weight is ~1.42e-9 (> 0.0, < 1e-6); normalizing by the actual
    // positive sum preserves all-white output without darkening.
    let mut req = make_request(1023, 1023, TargetSize::Scale(2.0));
    req.kandinsky_imagesr = Some(gen_core::KandinskyImageSrOptions {
        overlap: Some(1.0 / 512.0),
        tile_size: Some(1024),
        ..Default::default()
    });
    let plan = ImageSrPlan::from_request(&req, &mi, &tr).unwrap();
    assert_eq!(plan.tops, vec![0, 511]);
    assert_eq!(plan.lefts, vec![0, 511]);

    let white = Image {
        width: 1023,
        height: 1023,
        pixels: vec![255u8; 1023 * 1023 * 3],
    };
    let out = run_tiled_imagesr(
        &white,
        &plan,
        &CancelFlag::new(),
        &mut |_| {},
        |tiles, _batch| Ok(tiles.to_vec()),
    )
    .expect("small-positive-overlap identity run succeeds");
    assert_eq!((out.width, out.height), (2046, 2046));
    assert!(
        out.pixels.iter().all(|&b| b == 255),
        "small positive overlap corner must normalize by actual positive weight without darkening"
    );
}

#[test]
fn plan_rejects_tile_count_exceeding_max_tile_count_before_allocating() {
    // Even with a legal overlap (0.5), a tiny tile_size (32) over a large 2048x2048 output
    // would produce 127*127 = 16,129 tiles (> MAX_TILE_COUNT = 1024) and must be rejected.
    let (mi, tr) = small_configs(32);
    let mut req = make_request(1024, 1024, TargetSize::Scale(2.0));
    req.kandinsky_imagesr = Some(gen_core::KandinskyImageSrOptions {
        overlap: Some(MAX_OVERLAP),
        tile_size: Some(32),
        ..Default::default()
    });
    let err = ImageSrPlan::from_request(&req, &mi, &tr)
        .expect_err("plans exceeding MAX_TILE_COUNT must be rejected");
    assert!(
        err.to_string().contains("MAX_TILE_COUNT"),
        "expected MAX_TILE_COUNT error, got: {err}"
    );
}
