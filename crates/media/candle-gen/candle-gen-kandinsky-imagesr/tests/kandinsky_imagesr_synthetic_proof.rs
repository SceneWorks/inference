//! Synthetic tiny-model parity and pipeline proof for Candle Kandinsky ImageSR 2.0 (`SW-7279`).
//!
//! Runs on `candle-cpu` using a deterministic tiny baked 3D transformer + tiny FLUX-layout
//! 16-channel `AutoencoderKl2d` snapshot written to a temporary directory.

use std::collections::HashMap;
use std::path::Path;

use candle_gen::attention::{attention_budget_from_usize, AttentionPlan, ATTN_SCORES_BUDGET};
use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::{
    CancelFlag, Error, Image, KandinskyImageSrOptions, LoadSpec, Progress, TargetSize, Transform,
    TransformRequest, WeightsSource,
};
use candle_gen_kandinsky_imagesr::{
    KandinskyImageSRBakedTransformer3DModel, KandinskyImageSr, TransformerConfig,
};

fn det_tensor(dims: &[usize], seed: u64, scale: f32) -> Tensor {
    let n: usize = dims.iter().product();
    let mut state = seed | 1;
    let vals: Vec<f32> = (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect();
    Tensor::from_vec(vals, dims, &Device::Cpu).unwrap()
}

fn tiny_transformer_config(baked_visual_modulation: bool) -> TransformerConfig {
    TransformerConfig {
        class_name: Some("KandinskyImageSRBakedTransformer3DModel".into()),
        diffusers_version: Some("0.41.0".into()),
        attention_type: "regular".into(),
        axes_dims: [4, 6, 6],
        baked_latent_size: Some(4),
        baked_timesteps: vec![0.05, 0.15, 0.244],
        ff_dim: 64,
        in_visual_dim: 16,
        model_dim: 32,
        num_visual_blocks: 2,
        out_visual_dim: 16,
        patch_size: [1, 2, 2],
        time_dim: 16,
        visual_cond: false,
        baked_visual_modulation,
    }
}

fn build_tiny_transformer_tensors(
    cfg: &TransformerConfig,
    bake_from_unbaked: bool,
) -> HashMap<String, Tensor> {
    let mut map = HashMap::new();
    let nt = cfg.baked_timesteps.len();
    let d = cfg.model_dim;
    let ff = cfg.ff_dim;
    let hd = cfg.head_dim();
    let td = cfg.time_dim;
    let patch_in =
        cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2] * cfg.visual_embed_dim();
    let patch_out = cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2] * cfg.out_visual_dim;

    let time_embed_table = det_tensor(&[nt, td], 101, 0.5);
    map.insert("time_embed_table".into(), time_embed_table.clone());
    map.insert(
        "visual_embeddings.in_layer.weight".into(),
        det_tensor(&[d, patch_in], 102, 0.1),
    );
    map.insert(
        "visual_embeddings.in_layer.bias".into(),
        det_tensor(&[d], 103, 0.05),
    );

    let silu_time = candle_gen::candle_nn::ops::silu(&time_embed_table).unwrap();
    for i in 0..cfg.num_visual_blocks {
        let p = format!("visual_transformer_blocks.{i}");
        let base_seed = 1000 + (i as u64) * 100;

        let mod_w = det_tensor(&[9 * d, td], base_seed + 1, 0.1);
        let mod_b = det_tensor(&[9 * d], base_seed + 2, 0.05);
        if bake_from_unbaked {
            let full = silu_time
                .matmul(&mod_w.t().unwrap())
                .unwrap()
                .broadcast_add(&mod_b)
                .unwrap();
            let chunks = full.chunk(3, 1).unwrap();
            let baked = Tensor::cat(&[&chunks[0], &chunks[2]], 1).unwrap();
            map.insert(format!("{p}.visual_modulation_table"), baked);
        } else {
            map.insert(format!("{p}.visual_modulation.out_layer.weight"), mod_w);
            map.insert(format!("{p}.visual_modulation.out_layer.bias"), mod_b);
        }

        for (k, off) in [
            ("self_attention.to_query", 10),
            ("self_attention.to_key", 20),
            ("self_attention.to_value", 30),
            ("self_attention.out_layer", 40),
        ] {
            map.insert(
                format!("{p}.{k}.weight"),
                det_tensor(&[d, d], base_seed + off, 0.1),
            );
            map.insert(
                format!("{p}.{k}.bias"),
                det_tensor(&[d], base_seed + off + 1, 0.02),
            );
        }
        map.insert(
            format!("{p}.self_attention.query_norm.weight"),
            (det_tensor(&[hd], base_seed + 50, 0.05) + 1.0).unwrap(),
        );
        map.insert(
            format!("{p}.self_attention.key_norm.weight"),
            (det_tensor(&[hd], base_seed + 51, 0.05) + 1.0).unwrap(),
        );
        map.insert(
            format!("{p}.xattn_bias_table"),
            det_tensor(&[nt, d], base_seed + 60, 0.05),
        );
        map.insert(
            format!("{p}.feed_forward.in_layer.weight"),
            det_tensor(&[ff, d], base_seed + 70, 0.1),
        );
        map.insert(
            format!("{p}.feed_forward.out_layer.weight"),
            det_tensor(&[d, ff], base_seed + 71, 0.1),
        );
    }

    map.insert(
        "out_layer.modulation.out_layer.weight".into(),
        det_tensor(&[2 * d, td], 9001, 0.1),
    );
    map.insert(
        "out_layer.modulation.out_layer.bias".into(),
        det_tensor(&[2 * d], 9002, 0.05),
    );
    map.insert(
        "out_layer.out_layer.weight".into(),
        det_tensor(&[patch_out, d], 9003, 0.1),
    );
    map.insert(
        "out_layer.out_layer.bias".into(),
        det_tensor(&[patch_out], 9004, 0.02),
    );
    map
}

fn insert_norm(map: &mut HashMap<String, Tensor>, prefix: &str, ch: usize, seed: u64) {
    map.insert(
        format!("{prefix}.weight"),
        (det_tensor(&[ch], seed, 0.05) + 1.0).unwrap(),
    );
    map.insert(format!("{prefix}.bias"), det_tensor(&[ch], seed + 1, 0.02));
}

fn insert_conv(
    map: &mut HashMap<String, Tensor>,
    prefix: &str,
    out_c: usize,
    in_c: usize,
    k: usize,
    seed: u64,
) {
    map.insert(
        format!("{prefix}.weight"),
        det_tensor(&[out_c, in_c, k, k], seed, 0.08),
    );
    map.insert(
        format!("{prefix}.bias"),
        det_tensor(&[out_c], seed + 1, 0.02),
    );
}

fn insert_resnet(
    map: &mut HashMap<String, Tensor>,
    prefix: &str,
    in_c: usize,
    out_c: usize,
    seed: u64,
) {
    insert_norm(map, &format!("{prefix}.norm1"), in_c, seed);
    insert_conv(map, &format!("{prefix}.conv1"), out_c, in_c, 3, seed + 10);
    insert_norm(map, &format!("{prefix}.norm2"), out_c, seed + 20);
    insert_conv(map, &format!("{prefix}.conv2"), out_c, out_c, 3, seed + 30);
    if in_c != out_c {
        insert_conv(
            map,
            &format!("{prefix}.conv_shortcut"),
            out_c,
            in_c,
            1,
            seed + 40,
        );
    }
}

fn insert_mid(map: &mut HashMap<String, Tensor>, prefix: &str, ch: usize, seed: u64) {
    insert_resnet(map, &format!("{prefix}.resnets.0"), ch, ch, seed);
    insert_norm(
        map,
        &format!("{prefix}.attentions.0.group_norm"),
        ch,
        seed + 100,
    );
    for (idx, name) in ["to_q", "to_k", "to_v", "to_out.0"].iter().enumerate() {
        let s = seed + 110 + (idx as u64) * 5;
        map.insert(
            format!("{prefix}.attentions.0.{name}.weight"),
            det_tensor(&[ch, ch], s, 0.1),
        );
        map.insert(
            format!("{prefix}.attentions.0.{name}.bias"),
            det_tensor(&[ch], s + 1, 0.02),
        );
    }
    insert_resnet(map, &format!("{prefix}.resnets.1"), ch, ch, seed + 200);
}

fn build_tiny_flux_vae_tensors() -> HashMap<String, Tensor> {
    let mut map = HashMap::new();
    let channels = [4usize, 4, 4, 4];
    let layers_per_block = 1usize;
    let latent_ch = 16usize;

    // Encoder
    insert_conv(&mut map, "encoder.conv_in", channels[0], 3, 3, 20_000);
    let mut prev = channels[0];
    for (i, &out_c) in channels.iter().enumerate() {
        for j in 0..layers_per_block {
            let in_c = if j == 0 { prev } else { out_c };
            insert_resnet(
                &mut map,
                &format!("encoder.down_blocks.{i}.resnets.{j}"),
                in_c,
                out_c,
                21_000 + (i as u64) * 100 + (j as u64) * 50,
            );
        }
        if i + 1 < channels.len() {
            insert_conv(
                &mut map,
                &format!("encoder.down_blocks.{i}.downsamplers.0.conv"),
                out_c,
                out_c,
                3,
                22_000 + (i as u64) * 10,
            );
        }
        prev = out_c;
    }
    insert_mid(
        &mut map,
        "encoder.mid_block",
        *channels.last().unwrap(),
        23_000,
    );
    insert_norm(
        &mut map,
        "encoder.conv_norm_out",
        *channels.last().unwrap(),
        24_000,
    );
    insert_conv(
        &mut map,
        "encoder.conv_out",
        2 * latent_ch,
        *channels.last().unwrap(),
        3,
        24_100,
    );

    // Decoder
    let last_c = *channels.last().unwrap();
    insert_conv(&mut map, "decoder.conv_in", last_c, latent_ch, 3, 30_000);
    insert_mid(&mut map, "decoder.mid_block", last_c, 31_000);
    let rev: Vec<usize> = channels.iter().copied().rev().collect();
    let mut prev = last_c;
    for (i, &out_c) in rev.iter().enumerate() {
        for j in 0..(layers_per_block + 1) {
            let in_c = if j == 0 { prev } else { out_c };
            insert_resnet(
                &mut map,
                &format!("decoder.up_blocks.{i}.resnets.{j}"),
                in_c,
                out_c,
                32_000 + (i as u64) * 200 + (j as u64) * 60,
            );
        }
        if i + 1 < rev.len() {
            insert_conv(
                &mut map,
                &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
                out_c,
                out_c,
                3,
                33_000 + (i as u64) * 10,
            );
        }
        prev = out_c;
    }
    insert_norm(&mut map, "decoder.conv_norm_out", channels[0], 34_000);
    insert_conv(&mut map, "decoder.conv_out", 3, channels[0], 3, 34_100);
    map
}

fn write_tiny_snapshot(root: &Path, baked_visual_modulation: bool) {
    std::fs::create_dir_all(root.join("transformer")).unwrap();
    std::fs::create_dir_all(root.join("vae")).unwrap();

    let model_index = serde_json::json!({
        "_class_name": "KandinskyImageSRPipeline",
        "_diffusers_version": "0.41.0",
        "upscale_factors": [1, 2, 4],
        "one_step_t_by_factor": {"1": 0.05, "2": 0.15, "4": 0.244},
        "tile_size": 32,
        "overlap": 0.25,
        "text_sequence_length": 4,
        "scale_factor": [1.0, 1.0, 1.0]
    });
    std::fs::write(
        root.join("model_index.json"),
        serde_json::to_vec_pretty(&model_index).unwrap(),
    )
    .unwrap();

    let tf_cfg = tiny_transformer_config(baked_visual_modulation);
    std::fs::write(
        root.join("transformer/config.json"),
        serde_json::to_vec_pretty(&tf_cfg).unwrap(),
    )
    .unwrap();
    let tf_tensors = build_tiny_transformer_tensors(&tf_cfg, baked_visual_modulation);
    candle_gen::candle_core::safetensors::save(
        &tf_tensors,
        root.join("transformer/diffusion_pytorch_model.safetensors"),
    )
    .unwrap();

    let vae_cfg = serde_json::json!({
        "_class_name": "AutoencoderKL",
        "act_fn": "silu",
        "block_out_channels": [4, 4, 4, 4],
        "in_channels": 3,
        "latent_channels": 16,
        "layers_per_block": 1,
        "mid_block_add_attention": true,
        "norm_num_groups": 2,
        "out_channels": 3,
        "scaling_factor": 0.3611,
        "shift_factor": 0.1159,
        "use_post_quant_conv": false,
        "use_quant_conv": false
    });
    std::fs::write(
        root.join("vae/config.json"),
        serde_json::to_vec_pretty(&vae_cfg).unwrap(),
    )
    .unwrap();
    let vae_tensors = build_tiny_flux_vae_tensors();
    candle_gen::candle_core::safetensors::save(
        &vae_tensors,
        root.join("vae/diffusion_pytorch_model.safetensors"),
    )
    .unwrap();
}

fn synthetic_image(width: u32, height: u32) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 13 + y * 5 + 20) % 256) as u8;
            let g = ((x * 3 + y * 17 + 40) % 256) as u8;
            let b = ((x * 7 + y * 11 + 80) % 256) as u8;
            pixels.extend_from_slice(&[r, g, b]);
        }
    }
    Image {
        width,
        height,
        pixels,
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn synthetic_tiny_baked_transformer_and_pipeline_parity() {
    let tmp = tempfile::tempdir().unwrap();
    let baked_dir = tmp.path().join("baked");
    let unbaked_dir = tmp.path().join("unbaked");
    write_tiny_snapshot(&baked_dir, true);
    write_tiny_snapshot(&unbaked_dir, false);

    // 1. Direct transformer parity: baked_visual_modulation=true vs false on identical inputs.
    let baked_cfg = tiny_transformer_config(true);
    let unbaked_cfg = tiny_transformer_config(false);
    let baked_tf = KandinskyImageSRBakedTransformer3DModel::from_file(
        &baked_dir.join("transformer/diffusion_pytorch_model.safetensors"),
        &baked_cfg,
        [1.0, 1.0, 1.0],
        DType::F32,
        &Device::Cpu,
    )
    .unwrap();
    let unbaked_tf = KandinskyImageSRBakedTransformer3DModel::from_file(
        &unbaked_dir.join("transformer/diffusion_pytorch_model.safetensors"),
        &unbaked_cfg,
        [1.0, 1.0, 1.0],
        DType::F32,
        &Device::Cpu,
    )
    .unwrap();

    let cancel = CancelFlag::new();
    let plan =
        AttentionPlan::from(attention_budget_from_usize(ATTN_SCORES_BUDGET)).with_cancel(&cancel);
    let latent = det_tensor(&[2, 1, 4, 4, 16], 4242, 0.5);
    let out_baked = baked_tf.forward(&latent, 1, plan, &cancel).unwrap();
    let out_unbaked = unbaked_tf.forward(&latent, 1, plan, &cancel).unwrap();
    assert_eq!(out_baked.dims(), &[2, 1, 4, 4, 16]);
    assert_eq!(out_unbaked.dims(), &[2, 1, 4, 4, 16]);

    let a = out_baked.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = out_unbaked.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let mut max_diff = 0.0f32;
    for (&x, &y) in a.iter().zip(&b) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite transformer output"
        );
        max_diff = max_diff.max((x - y).abs());
    }
    assert!(
        max_diff < 1e-5,
        "baked vs unbaked visual modulation diverged: max_diff={max_diff}"
    );

    // 2. End-to-end KandinskyImageSr pipeline on CPU.
    let spec = LoadSpec::new(WeightsSource::Dir(baked_dir));
    let sr = KandinskyImageSr::load_on(&spec, &Device::Cpu).unwrap();

    // Exact output dimensions for 1x, 2x, 4x on an odd rectangular input.
    let img = synthetic_image(19, 13);
    for (scale, exp_w, exp_h) in [(1.0f32, 19u32, 13u32), (2.0, 38, 26), (4.0, 76, 52)] {
        let req = TransformRequest {
            image: img.clone(),
            target: TargetSize::Scale(scale),
            ..Default::default()
        };
        let mut steps = Vec::new();
        let completed = sr
            .apply_with_execution_report(&req, &mut |p| {
                if let Progress::Step { current, total } = p {
                    steps.push((current, total));
                }
            })
            .unwrap();
        assert_eq!(
            (completed.image.width, completed.image.height),
            (exp_w, exp_h)
        );
        assert!(!steps.is_empty());
        assert_eq!(steps.last().unwrap().0, steps.last().unwrap().1);
    }

    // tile_batch_size=1 vs tile_batch_size=2 parity on multi-tile 2x image (19x13 -> 4 tiles).
    let req_b1 = TransformRequest {
        image: img.clone(),
        target: TargetSize::Scale(2.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            creativity: Some(4),
            tile_batch_size: Some(1),
            ..Default::default()
        }),
        ..Default::default()
    };
    let req_b2 = TransformRequest {
        image: img.clone(),
        target: TargetSize::Scale(2.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            creativity: Some(4),
            tile_batch_size: Some(2),
            ..Default::default()
        }),
        ..Default::default()
    };
    let out_b1 = sr.apply(&req_b1, &mut |_| {}).unwrap();
    let out_b2 = sr.apply(&req_b2, &mut |_| {}).unwrap();
    assert_eq!(out_b1.width, out_b2.width);
    assert_eq!(out_b1.height, out_b2.height);
    let max_batch_px_diff = out_b1
        .pixels
        .iter()
        .zip(&out_b2.pixels)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0);
    assert!(
        max_batch_px_diff <= 1,
        "tile_batch_size=1 vs 2 diverged by {max_batch_px_diff} RGB8 levels"
    );

    // Raw one_step_t=0.15 vs creativity=4 parity at x2.
    let req_raw_t = TransformRequest {
        image: img.clone(),
        target: TargetSize::Scale(2.0),
        kandinsky_imagesr: Some(KandinskyImageSrOptions {
            one_step_t: Some(0.15),
            ..Default::default()
        }),
        ..Default::default()
    };
    let out_raw_t = sr.apply(&req_raw_t, &mut |_| {}).unwrap();
    assert_eq!(out_b1.pixels, out_raw_t.pixels);

    // Mid-run cancellation after first tile chunk.
    let req_cancel = TransformRequest {
        image: synthetic_image(30, 20),
        target: TargetSize::Scale(4.0),
        ..Default::default()
    };
    let cancel_flag = req_cancel.cancel.clone();
    let res = sr.apply(&req_cancel, &mut |p| {
        if let Progress::Step { current, total } = p {
            if current < total {
                cancel_flag.cancel();
            }
        }
    });
    assert!(
        matches!(res, Err(Error::Canceled)),
        "expected Error::Canceled, got {:?}",
        res.err()
    );

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED kandinsky_imagesr_synthetic_proof::synthetic_tiny_baked_transformer_and_pipeline_parity"
    );
}
