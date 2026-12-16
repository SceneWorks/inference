//! sc-5145: the **full Bernini** Generator (provider id `"bernini"`) — the registered pipeline that
//! finally strings the whole planner → renderer stack together, mirroring `BerniniPipeline.__call__`
//! (`pipeline.py` 887-1181).
//!
//! ```text
//!   preprocess (ViT + VAE on the sources, gen-target ViT grid)
//!     → 3 planner streams (cond / uncond / imgcond)            [build_stream]
//!     → MAR semantic-planning loop                             [crate::mar::sample_vit_embed]
//!     → 4 renderer prompt streams + T5 concat_with_zero_init   [crate::assembly]
//!     → ViT-conditioned dual-expert APG denoise                [crate::pipeline::denoise_bernini_wvitcfg]
//!     → z16 VAE decode → image (1 frame) / video
//! ```
//!
//! The planner (`BerniniPlanner`) is Qwen2.5-VL-7B (penultimate extractor) + `MLPConnector` +
//! `DiffLoss_FM` clip-diff head + the MAR mask token; the renderer is the existing
//! [`crate::pipeline`] dual-expert MoE + UMT5 + z16 VAE. Both load from one full-snapshot dir
//! ([`crate::convert::assemble_bernini_snapshot`]).
//!
//! **Three conditioning streams.** The reference runs its data pipeline three times with different
//! dropout (`bernini_process_sample`): `cond` keeps everything; `imgcond` drops the input visuals but
//! keeps the text; `uncond` drops the input visuals and swaps the text for the (qwen) negative prompt.
//! We realise that by building each stream's conversation with the matching visuals/text present — the
//! gen-target slot is always there, and `post_process_input_embeds` masks it before the loop.
//!
//! **Scope notes (surfaced, not silently narrowed).** Image sources (t2i / i2i / r2v / t2v) are
//! faithful end-to-end. Video sources (v2v / mv2v / ads2v / rv2v) reuse the renderer's first-approx
//! resize and assume the worker supplies frames at `target_fps` (16) for the ViT/VAE frame sampling
//! (`smart_video_nframes`) — the same simplification the renderer provider already documents. The
//! gen-target ViT grid (which sizes `n_query`, the MAR token count) is computed analytically from the
//! output geometry rather than by running the HF processor on a fake clip; `n_query` only has to be
//! self-consistent (≤ `num_mask_token`), it does not feed the renderer's latent geometry (that comes
//! from the output H/W/frames). The real-weight e2e is a coherence smoke (the established bar — full
//! trajectory pixel parity is cross-backend-chaos-limited; components/early-step are torch-validated in
//! the per-module parity suites).

use std::path::{Path, PathBuf};

use image::RgbImage;
use mlx_gen::exec_policy::materialize_all;
use mlx_rs::memory::clear_cache;
use mlx_rs::ops::concatenate_axis;
use mlx_rs::{random, Array, Dtype};

use mlx_gen::block_residency::BlockPlan;
use mlx_gen::gen_core::{
    FamilyDriverSpec, ModelBinding, NagConfig, ResidencyPhaseKind, ResidencyPhaseNode,
    RouteBindings, RouteRecord, TextEncoderDeclaration,
};
use mlx_gen::media::Image;
use mlx_gen::tiling::TilingConfig;
use mlx_gen::weights::Weights;
use mlx_gen::{
    Conditioning, Error, GenerationOutput, GenerationRequest, Generator, LoadPhase, LoadSpec,
    Modality, ModelDescriptor, Progress, Quant, Result, WeightsSource,
};

use mlx_gen_wan::config::WanModelConfig;
use mlx_gen_wan::pipeline::{align_dim, decode_to_frames, frames_to_images, latent_shape};
use mlx_gen_wan::text_encoder::{load_tokenizer, Umt5Encoder};
use mlx_gen_wan::{WanBlockStream, WanTransformer};

use crate::assembly::{concat_with_zero_init, format_mllm_inputs_embeds};
use crate::clip_diff::DiffLossFm;
use crate::config::BerniniKnobs;
use crate::connector::MlpConnector;
use crate::forward::{PackedForward, Trunk, VitGuidanceParams, VitMode};
use crate::mar::{
    handoff_streams, mar_schedule, planner_context, post_process_input_embeds, sample_vit_target,
    SampledStreams, StreamState, VitCfg,
};
use crate::pipeline::{
    denoise_bernini_wvit_nag, denoise_bernini_wvitcfg, BVitExpert, BVitNagExpert,
};
use crate::process::{
    build_attention_mask_4d, generate_unified_inputs, mrope_position_ids, MRopeConfig,
};
use crate::qwen2_5_vl::{Qwen25VlText, QwenVlTextConfig};
use crate::rope::assign_source_ids;
use crate::template::BerniniTemplate;
use crate::vae_features::{image_vae_latent, video_vae_latent};
use crate::vae_preprocess::{vae_transform_image, VAE_MAX_SIZE, VAE_MIN_SIZE, VAE_STRIDE};
use crate::vit_preprocess::{
    normalized_frame, pack_patches, preprocess_image, smart_resize, smart_video_nframes, FACTOR,
    IMAGE_MEAN, IMAGE_STD, MERGE_SIZE, PATCH_SIZE, TEMPORAL_PATCH_SIZE,
};
use crate::{decoded_output_geometry, ProviderVae, PROVIDER_VAE_STRIDE};
use gen_core_family::bernini_plan::{
    build_bernini_render_plan, BerniniBackendKind, BerniniEntrypoint, BerniniFullVitMode,
    BerniniOutputContract, BerniniRenderPlan,
};
use mlx_llm::models::qwen25_vision::{
    Qwen25VisionConfig as VisionConfig, Qwen25VisionModel as VisionTower,
};

pub const MODEL_ID: &str = "bernini";

/// Full-pipeline CLI defaults (`bernini/cli.py add_common_args` for the `BerniniPipeline` path). A
/// request's `guidance` overrides `omega_txt`; the rest are fixed until the worker surfaces them.
struct FullDefaults;
impl FullDefaults {
    const OMEGA_TGT: f32 = 0.5;
    const PLANNING_STEP: usize = 25;
    const VIT_TXT_CFG: f32 = 1.2;
    const VIT_IMG_CFG: f32 = 1.0;
    const VIT_DENOISING_STEP: usize = 5;
    const NORM_THRESHOLD: f32 = 50.0;
    /// Source-media ViT pixel budget (`preprocess_inputs` `vit_min/max_pixels`).
    const VIT_MIN_PIXELS: i64 = 3136;
    const VIT_MAX_PIXELS: i64 = 50176;
    const FPS: u32 = 16;
}

/// Planner knobs read from the `bernini_planner.json` sidecar (else the package-config defaults).
struct PlannerKnobs {
    max_sequence_length: i32,
    num_mask_token: i32,
    clip_diff_depth: usize,
    clip_diff_in_channels: i32,
    clip_diff_shift: f32,
}

impl PlannerKnobs {
    fn from_dir(root: &Path) -> Result<Self> {
        // Absent sidecar → defaults; present-but-corrupt → error (F-097), via the shared reader.
        let v =
            crate::config::read_knob_sidecar(&root.join(crate::convert::BERNINI_PLANNER_SIDECAR))?;
        let i = |k: &str, d: i64| v.get(k).and_then(serde_json::Value::as_i64).unwrap_or(d);
        let cd = v
            .get("clip_diff_cfg")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let cdi = |k: &str, d: i64| cd.get(k).and_then(serde_json::Value::as_i64).unwrap_or(d);
        let cdf = |k: &str, d: f64| cd.get(k).and_then(serde_json::Value::as_f64).unwrap_or(d);
        Ok(Self {
            max_sequence_length: i("max_sequence_length", 512) as i32,
            num_mask_token: i("num_mask_token", 4096) as i32,
            // The `vit_decoder` (`SimpleMLPAdaLN`) depth is fixed at 16 in the released checkpoint; the
            // sidecar carries z_channels / shift verbatim.
            clip_diff_depth: 16,
            clip_diff_in_channels: cdi("z_channels", 3584) as i32,
            clip_diff_shift: cdf("shift", 2.0) as f32,
        })
    }
}

/// Read the planner's MRoPE / token-id config from the Qwen2.5-VL `qwen2_5_vl_config.json`.
fn read_mrope_config(path: &Path) -> MRopeConfig {
    let d = MRopeConfig::default();
    let v: serde_json::Value = std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or(serde_json::Value::Null);
    // tokens_per_second / spatial_merge_size live in vision_config on Qwen2.5-VL.
    let vc = v.get("vision_config").unwrap_or(&v);
    let i = |o: &serde_json::Value, k: &str, dv: i64| {
        o.get(k).and_then(serde_json::Value::as_i64).unwrap_or(dv)
    };
    let f = |o: &serde_json::Value, k: &str, dv: f64| {
        o.get(k).and_then(serde_json::Value::as_f64).unwrap_or(dv)
    };
    MRopeConfig {
        spatial_merge_size: i(vc, "spatial_merge_size", d.spatial_merge_size),
        tokens_per_second: f(vc, "tokens_per_second", d.tokens_per_second),
        image_token_id: i(&v, "image_token_id", d.image_token_id),
        video_token_id: i(&v, "video_token_id", d.video_token_id),
        vision_start_token_id: i(&v, "vision_start_token_id", d.vision_start_token_id),
    }
}

/// The loaded Bernini semantic planner: Qwen2.5-VL backbone + vision tower + connector + clip-diff
/// head + MAR mask token + the host-side templating/MRoPE config.
struct BerniniPlanner {
    backbone: Qwen25VlText,
    vision: VisionTower,
    connector: MlpConnector,
    clip_diff: DiffLossFm,
    /// A single MAR mask token `[1, 1, 3584]` (`self.mask_tokens[:, :1]`, broadcast over the target).
    mask_token: Array,
    mrope: MRopeConfig,
    template: BerniniTemplate,
    knobs: PlannerKnobs,
}

impl BerniniPlanner {
    fn load(root: &Path, quant: Option<Quant>, cancel: &mlx_gen::CancelFlag) -> Result<Self> {
        let cfg_path = root.join("qwen2_5_vl_config.json");
        let qcfg = QwenVlTextConfig::from_config_json(&cfg_path)?;
        let vcfg = VisionConfig::from_config_json(&cfg_path).map_err(Error::from)?;

        let preflight = |component_id: &str, file: &str| -> Result<PathBuf> {
            let path = root.join(file);
            let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
            crate::weight_plan::compile_component_weight_plan(
                &crate::weight_plan::component_preflight_plan(component_id),
                component_id,
                &WeightsSource::File(path.clone()),
                quant,
                None,
                cancel,
                &mut hooks,
            )?;
            Ok(path)
        };

        let qw_path = preflight("mllm", "qwen2_5_vl.safetensors")?;
        let qw = Weights::from_file(qw_path)?;
        let mut backbone = Qwen25VlText::from_weights(&qw, qcfg, "model")?;
        let visual = qw.select_renamed(|key| key.starts_with("visual.").then(|| key.to_owned()));
        let vision = VisionTower::from_weights(&visual.into_language_weights(), "visual", vcfg)
            .map_err(Error::from)?;

        let cw_path = preflight("connector", "connector.safetensors")?;
        let cw = Weights::from_file(cw_path)?;
        // Kept dense (see the quant policy below) — small + the clip_diff runs the MAR flow loop.
        let connector = MlpConnector::from_weights(&cw, "")?;

        let knobs = PlannerKnobs::from_dir(root)?;
        let vw_path = preflight("vit_decoder", "vit_decoder.safetensors")?;
        let vw = Weights::from_file(vw_path)?;
        let clip_diff = DiffLossFm::from_weights(
            &vw,
            "net",
            knobs.clip_diff_depth,
            knobs.clip_diff_in_channels,
            knobs.clip_diff_shift,
        )?;

        let mw_path = preflight("mask_tokens", "mask_tokens.safetensors")?;
        let mw = Weights::from_file(mw_path)?;
        // `self.mask_tokens[:, :1]` — a single mask token, broadcast over the n_query target slots.
        let mask_token = mw
            .require("mask_tokens")?
            .take_axis(Array::from_slice(&[0i32], &[1]), 1)?;

        // Materialize at load, before the backbone `quantize`: left lazy, the first planner forward's
        // command buffers wait on the safetensors reads — past the GPU watchdog on a cold page cache
        // (sc-24245; see `mlx_gen_qwen_image::loader::load_transformer_with`). The Wan-side UMT5, VAE
        // and experts materialize inside their `mlx_gen_wan` constructors.
        for weights in [&qw, &cw, &vw, &mw] {
            weights.materialize_accessed()?;
        }

        // sc-5146 conservative quant policy: quantize the Qwen2.5-VL **LLM** linears — the planner
        // footprint that matters (~7B params, ~14GB bf16; all dims divisible by the group-64 quant
        // size). Everything else on the planner side stays DENSE *where quant is unsafe or not worth
        // it*: the **vision tower** (~0.6B) has group-64-misaligned linears (MLP intermediate 3420,
        // folded patch-embed 1176) so it cannot be affine-quantized at group 64; the **connector**
        // (~0.2GB) and **clip_diff** flow head (~1.6GB) are small and clip_diff runs ~75× through the
        // MAR planning loop with triple-CFG where 4-bit error would compound. The two heavy renderer
        // experts carry the dominant footprint (~56GB → ~28GB Q8 / ~14GB Q4) and are quantized
        // separately. `quantize` eval-frees the bf16 transient at load (sensenova/lens pattern).
        if let Some(q) = quant {
            backbone.quantize(q.bits())?;
        }
        mlx_gen::video_execution::policy(
            "bernini_planner_weights",
            crate::pipeline::planner_weight_policy(quant),
        );

        let template =
            BerniniTemplate::from_tokenizer_file(root.join("mllm").join("tokenizer.json"))?;
        Ok(Self {
            backbone,
            vision,
            connector,
            clip_diff,
            mask_token,
            mrope: read_mrope_config(&cfg_path),
            template,
            knobs,
        })
    }
}

/// One preprocessed source visual: its ViT features (planner conditioning) + grid + VAE latent
/// (renderer conditioning).
struct SourceVisual {
    /// `[merged, 3584]` planner ViT features.
    vit_feat: Array,
    /// `[t, h, w]` ViT grid (drives the token count + MRoPE).
    vit_grid: [i32; 3],
    /// `[16, T, H8, W8]` normalized VAE latent (the renderer source-conditioning latent).
    vae_latent: Array,
    /// Original source `(height, width)` (cosmetic, for the conversation's `image` message).
    hw: (i64, i64),
}

/// Convert a public RGB8 [`Image`] to an `image::RgbImage`.
fn to_rgb(img: &Image) -> Result<RgbImage> {
    RgbImage::from_raw(img.width, img.height, img.pixels.clone())
        .ok_or_else(|| Error::Msg("bernini: malformed RGB8 conditioning image".into()))
}

/// ViT-encode one image → `[merged, 3584]` + grid.
fn vit_encode_image(planner: &BerniniPlanner, rgb: &RgbImage) -> Result<(Array, [i32; 3])> {
    let (pixels, grid) = preprocess_image(
        rgb,
        FullDefaults::VIT_MIN_PIXELS,
        FullDefaults::VIT_MAX_PIXELS,
        IMAGE_MEAN,
        IMAGE_STD,
    )?;
    let feat = planner
        .vision
        .forward(&pixels, &[grid])
        .map_err(Error::from)?;
    Ok((feat, grid))
}

/// ViT-encode a stack of (already ViT-sampled) video frames → `[merged, 3584]` + grid. All frames are
/// `smart_resize`d to a common size (the HF video processor resizes the clip uniformly), normalized,
/// stacked `[F, 3, H, W]`, then `pack_patches` (temporal 2).
fn vit_encode_video(planner: &BerniniPlanner, frames: &[RgbImage]) -> Result<(Array, [i32; 3])> {
    let (h0, w0) = (frames[0].height() as i64, frames[0].width() as i64);
    let (rh, rw) = smart_resize(
        h0,
        w0,
        FACTOR,
        FullDefaults::VIT_MIN_PIXELS,
        FullDefaults::VIT_MAX_PIXELS,
    );
    let mut chw_t = Vec::with_capacity(frames.len());
    for f in frames {
        let resized = image::imageops::resize(
            f,
            rw as u32,
            rh as u32,
            image::imageops::FilterType::CatmullRom,
        );
        chw_t.push(normalized_frame(
            resized.as_raw(),
            rh,
            rw,
            IMAGE_MEAN,
            IMAGE_STD,
        ));
    }
    let refs: Vec<&Array> = chw_t.iter().collect();
    let frames_t = concatenate_axis(&refs, 0)?; // [F, 3, H, W]
    let (pixels, grid) = pack_patches(&frames_t, PATCH_SIZE, TEMPORAL_PATCH_SIZE, MERGE_SIZE)?;
    let feat = planner
        .vision
        .forward(&pixels, &[grid])
        .map_err(Error::from)?;
    Ok((feat, grid))
}

/// VAE-encode one image (`.mode()`, the Gaussian mean) → normalized `[16, T, H8, W8]`.
fn vae_encode_image(vae: &ProviderVae, rgb: &RgbImage) -> Result<Array> {
    let chw = vae_transform_image(rgb, VAE_MAX_SIZE, VAE_MIN_SIZE, VAE_STRIDE); // [3, H, W] in [-1,1]
    drop_batch(&image_vae_latent(vae, &chw)?)
}

/// VAE-encode a video clip (`.sample()`) → normalized `[16, T_lat, H8, W8]`. `eps` is generated for the
/// latent shape so the encode is deterministic given the seed.
fn vae_encode_video(
    vae: &ProviderVae,
    frames: &[RgbImage],
    z_dim: usize,
    key: &Array,
) -> Result<Array> {
    let mut chw_t = Vec::with_capacity(frames.len());
    for f in frames {
        let chw = vae_transform_image(f, VAE_MAX_SIZE, VAE_MIN_SIZE, VAE_STRIDE); // [3, H, W]
        chw_t.push(chw.expand_dims(1)?); // [3, 1, H, W]
    }
    let refs: Vec<&Array> = chw_t.iter().collect();
    let video = concatenate_axis(&refs, 1)?; // [3, T, H, W]
    let s = video.shape();
    let (t, h, w) = (s[1], s[2], s[3]);
    let t_lat = (t - 1) / 4 + 1; // z16 temporal stride 4
    let eps = random::normal::<f32>(
        &[1, z_dim as i32, t_lat, h / 8, w / 8],
        None,
        None,
        Some(key),
    )?;
    drop_batch(&video_vae_latent(vae, &video, &eps)?)
}

use crate::preprocess::drop_batch;

/// The gen-target ViT grid `[t, h, w]` (sizes `n_query`, the MAR token count). For an image target
/// (`frames == 1`) `t = 1`; for a video target the ViT samples `vit_fps` (= fps/8) frames from the
/// `num_frames` clip (assumed at `target_fps`), `t = vit_frames / temporal`. The spatial grid is the
/// `smart_resize` of the output H/W under the ViT pixel budget.
fn gen_target_grid(height: i64, width: i64, frames: usize, fps: u32) -> [i32; 3] {
    let (rh, rw) = smart_resize(
        height,
        width,
        FACTOR,
        FullDefaults::VIT_MIN_PIXELS,
        FullDefaults::VIT_MAX_PIXELS,
    );
    let gh = (rh / PATCH_SIZE) as i32;
    let gw = (rw / PATCH_SIZE) as i32;
    let t = if frames <= 1 {
        1
    } else {
        let vit_fps = (fps / 8).max(1) as f64;
        let vit_frames = smart_video_nframes(
            frames as i64,
            fps as f64,
            vit_fps,
            Some(TEMPORAL_PATCH_SIZE),
            None,
            Some(frames as i64),
            false,
        )
        .len() as i64;
        (vit_frames / TEMPORAL_PATCH_SIZE).max(1) as i32
    };
    [t, gh, gw]
}

/// Merged-token count of a ViT grid (`t·h·w / merge²`).
fn grid_tokens(grid: [i32; 3]) -> i64 {
    let m2 = (MERGE_SIZE * MERGE_SIZE) as i32;
    (grid[0] * grid[1] * grid[2] / m2) as i64
}

/// Build one planner stream's [`StreamState`] (cond / uncond / imgcond). `images`/`videos` are the
/// **present** input source visuals (empty for uncond/imgcond); `prompt` is the stream's text (raw for
/// cond/imgcond, negative for uncond). `gen_grid` is the gen-target ViT grid; `gen_is_video` selects
/// whether the gen slot is an image or a video. The gen-target ViT features are zeros (they are masked
/// by [`post_process_input_embeds`] before the loop).
#[allow(clippy::too_many_arguments)]
fn build_stream(
    planner: &BerniniPlanner,
    task: &str,
    prompt: &str,
    images: &[SourceVisual],
    videos: &[SourceVisual],
    gen_grid: [i32; 3],
    gen_is_video: bool,
    out_h: i64,
    out_w: i64,
) -> Result<(StreamState, i32)> {
    // Conversation: videos first, then images, then the text prompt + the gen-target slot.
    let image_hw: Vec<(i64, i64)> = images.iter().map(|s| s.hw).collect();
    let output_t = if gen_is_video {
        // any T > 1 selects the video gen path in `generate_unified_inputs`.
        2
    } else {
        1
    };
    let conv = generate_unified_inputs(prompt, &image_hw, videos.len(), output_t, out_h, out_w);

    // Per-type ViT grids in conversation order (input visuals first, gen target last). `image_grids`
    // are the image-type visuals (input images + gen if image), `video_grids` the video-type ones.
    let mut image_grids: Vec<[i32; 3]> = images.iter().map(|s| s.vit_grid).collect();
    let mut video_grids: Vec<[i32; 3]> = videos.iter().map(|s| s.vit_grid).collect();
    if gen_is_video {
        video_grids.push(gen_grid);
    } else {
        image_grids.push(gen_grid);
    }
    let image_token_nums: Vec<i64> = image_grids.iter().map(|&g| grid_tokens(g)).collect();
    let video_token_nums: Vec<i64> = video_grids.iter().map(|&g| grid_tokens(g)).collect();

    let tout =
        planner
            .template
            .encode_messages(&conv, &image_token_nums, &video_token_nums, task)?;
    let l = tout.input_ids.len();

    // visual_embeds: conversation order = [video feats, image feats, gen-target zeros].
    let h_vit = planner.knobs.clip_diff_in_channels;
    let gen_tokens = grid_tokens(gen_grid) as i32;
    let mut feats: Vec<Array> = Vec::new();
    for v in videos {
        feats.push(v.vit_feat.clone());
    }
    for im in images {
        feats.push(im.vit_feat.clone());
    }
    feats.push(Array::zeros::<f32>(&[gen_tokens, h_vit])?);
    let feat_refs: Vec<&Array> = feats.iter().collect();
    // Unify to the snapshot dtype (bf16): the ViT-tower feats are bf16, the gen-target placeholder
    // is f32; a mixed concat would promote the whole planner path to f32 (f32 activations through
    // bf16 weights). The converter always emits bf16, so this is the backbone's embedding dtype.
    let visual_embeds = concatenate_axis(&feat_refs, 0)?.as_dtype(Dtype::Bfloat16)?;

    // MRoPE position ids (`[3, L]`) + the flex 4-D mask.
    let to_i64 = |g: &[[i32; 3]]| -> Vec<[i64; 3]> {
        g.iter()
            .map(|&[a, b, c]| [a as i64, b as i64, c as i64])
            .collect()
    };
    let pos = mrope_position_ids(
        &tout.input_ids,
        &to_i64(&image_grids),
        &to_i64(&video_grids),
        &planner.mrope,
    )?;
    let mask = build_attention_mask_4d(&tout.token_type, &tout.token_segment_ids)?;

    // Visual slot masks (token_type 2 = input-vit, 3 = gen-output).
    let vin: Vec<bool> = tout.token_type.iter().map(|&t| t == 2).collect();
    let vout: Vec<bool> = tout.token_type.iter().map(|&t| t == 3).collect();

    let ids_i32: Vec<i32> = tout.input_ids.iter().map(|&x| x as i32).collect();
    let embeds = format_mllm_inputs_embeds(
        &planner.backbone,
        &ids_i32,
        Some(&visual_embeds),
        &vin,
        &vout,
    )?;
    // Keep the planner's activation dtype consistent (the f32 mask-multiply in post_process would
    // otherwise upcast); match the backbone embed dtype + cast the additive mask to it.
    let dtype = embeds.dtype();
    let embeds = post_process_input_embeds(&embeds, &vout, &planner.mask_token)?.as_dtype(dtype)?;
    let mask = mask.as_dtype(dtype)?;

    let gen_idx: Vec<i32> = (0..l).filter(|&i| vout[i]).map(|i| i as i32).collect();
    let n_query = gen_idx.len() as i32;
    Ok((
        StreamState {
            input_embeds: embeds,
            position_ids: pos,
            mask,
            gen_idx,
        },
        n_query,
    ))
}

/// Resolve the full-Bernini [`VitMode`] from the request's `video_mode` (a guidance-mode name
/// preferred) plus the conditioning + output kind. Defaults: video source ⇒ `v2v_apg`; video+image or
/// image-refs→video ⇒ `rv2v_wapg`; otherwise (t2i/i2i/t2v) ⇒ `vae_txt_vit_wapg`.
#[cfg(test)]
fn resolve_vit_mode(
    video_mode: Option<&str>,
    has_video: bool,
    has_image: bool,
    out_video: bool,
) -> VitMode {
    if let Some(s) = video_mode {
        if let Some(m) = VitMode::from_name(s) {
            return m;
        }
        if let Some(m) = task_to_vit_mode(s) {
            return m;
        }
    }
    match (has_video, has_image, out_video) {
        (true, _, _) => {
            if has_image {
                VitMode::Rv2vWapg
            } else {
                VitMode::V2vApg
            }
        }
        (false, true, true) => VitMode::Rv2vWapg, // r2v: image refs → video
        _ => VitMode::VaeTxtVitWapg,              // t2i / i2i / t2v
    }
}

/// Upstream task_type → full-pipeline guidance mode (fallback when `video_mode` is a task name).
#[cfg(test)]
fn task_to_vit_mode(task: &str) -> Option<VitMode> {
    Some(match task {
        "t2i" | "t2v" | "i2i" => VitMode::VaeTxtVitWapg,
        "v2v" | "mv2v" | "ads2v" => VitMode::V2vApg,
        "r2v" | "rv2v" => VitMode::Rv2vWapg,
        _ => return None,
    })
}

/// Primary typed route declaration for the full Bernini pipeline (`REG-1`, `AP5`).
pub fn route_full() -> RouteRecord {
    let mut route = crate::pipeline::route_renderer();
    route.route_id = MODEL_ID;
    route.modality = Modality::Both;
    route.structure.text_encoders.encoders = vec![
        TextEncoderDeclaration::new("qwen2_5_vl_7b", None),
        TextEncoderDeclaration::new("umt5_xxl", Some(512)),
    ];
    route.structure.conditioning.modules = vec!["mar_planner", "source_id_rotary_packing"];
    // NAG (SW-7522, SW-7521) through the shared Bernini declaration, as on the renderer; see the
    // crate docs for the negative of each planner stream.
    route.structure.denoiser = ModelBinding::family_driver(
        FamilyDriverSpec::new(crate::pipeline::bernini_stage2_driver_support("bernini"))
            .with_expert_switching()
            .with_nag(gen_core_family::wan_nag::bernini_nag_capability()),
    );
    route.structure.residency.lifetime_graph = vec![
        ResidencyPhaseNode::new(
            ResidencyPhaseKind::PromptEncode,
            ["qwen2_5_vl_7b", "umt5_xxl"],
            true,
        ),
        ResidencyPhaseNode::new(
            ResidencyPhaseKind::Denoise,
            ["wan2_2_high_noise_expert", "wan2_2_low_noise_expert"],
            false,
        ),
        ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["wan_z16_vae"], false),
    ];
    route.structure.weight_plan.plan = Some(crate::weight_plan::bernini_full_weight_plan());
    route.bindings = RouteBindings::generator(descriptor, |spec| load(spec).map_err(Into::into))
        .with_footprint(crate::pipeline::component_footprint)
        .with_memory_registration(crate::memory_strategy::FULL_MEMORY_REGISTRATION)
        .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
        .with_memory_execution_registration(crate::memory_strategy::FULL_MEMORY_EXECUTION);
    route
}

/// Stable identity + advertised capabilities for the full Bernini pipeline, computed from
/// `route_full`.
pub fn descriptor() -> ModelDescriptor {
    route_full().compute_descriptor()
}

/// The loaded full Bernini pipeline: the snapshot dir + the resolved renderer config/knobs.
pub struct Bernini {
    descriptor: ModelDescriptor,
    config: WanModelConfig,
    knobs: BerniniKnobs,
    root: PathBuf,
    quant: Option<Quant>,
    /// The contract this LOAD publishes, and the spec it was built from (sc-18609) — see the
    /// hand-written `Generator` impl below.
    memory_strategy: mlx_gen::gen_core::MemoryProviderContract,
    loaded_spec: LoadSpec,
}

/// Load the full Bernini pipeline from a combined snapshot dir
/// ([`crate::convert::assemble_bernini_snapshot`]): planner components + dual-expert renderer DiTs +
/// UMT5 / z16 VAE / tokenizer + the knob sidecars.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(Error::Msg(
                "bernini: expected a model directory (converted full-Bernini snapshot), not a single file"
                    .into(),
            ))
        }
    };
    let config = WanModelConfig::from_model_dir(&root)?;
    if !config.dual_model {
        return Err(Error::Msg(format!(
            "bernini: config.json is not a dual-expert renderer (model_type={}); expected the \
             assembled full-Bernini snapshot",
            config.model_type
        )));
    }
    let knobs = BerniniKnobs::from_dir(&root)?;
    let memory_strategy = crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec)?;
    Ok(Box::new(Bernini {
        descriptor: descriptor(),
        config,
        knobs,
        root,
        quant: spec.quantize,
        memory_strategy,
        loaded_spec: spec.clone(),
    }))
}

// The registration constant bridges the crate's rich `Result` into backend-neutral
// `gen_core::Result`.

// Hand-written for the same reason as `BerniniRenderer`'s (sc-18609): `mlx_gen::impl_generator!`
// emits no memory-strategy hooks, so the declared ladder would stay unreachable through the loaded
// generator. Audited independently of the renderer rather than inherited — the two variants differ in
// modality, in conditioning footprint, and in which snapshot files they load — and the audit found
// the same three hooks missing on both.
impl Bernini {
    fn generate_execution_attempt(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        self.generate_impl(req, on_progress).map_err(Into::into)
    }
}

impl Generator for Bernini {
    /// Every entry point attaches the NAG receipt the declared capability derives (as Candle does).
    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        let output = self.generate(req, on_progress)?;
        let mut report = mlx_gen::gen_core::GenerationReport::from_output(output);
        report.nag = gen_core_family::wan_nag::bernini_nag_report(
            &self.descriptor,
            req,
            self.render_plan(req)?.steps,
        )?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &mlx_gen::GenerationRequest,
        on_progress: &mut dyn FnMut(mlx_gen::Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_memory_execution(
        &self,
        req: &mlx_gen::GenerationRequest,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        _observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(mlx_gen::Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        mlx_gen::video_execution::complete(self.descriptor(), &req.cancel, || {
            let output = self.generate_execution_attempt(req, &mut |event| {
                mlx_gen::video_execution::without_capture(|| on_progress(event));
            })?;
            let mut report = mlx_gen::gen_core::GenerationReport::from_output(output);
            report.nag = gen_core_family::wan_nag::bernini_nag_report(
                &self.descriptor,
                req,
                self.render_plan(req)?.steps,
            )?;
            Ok(report)
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    /// SW-7522: the packed source rows ride beside the target, so the shared Bernini law prices
    /// them; the caller adds this to the peak it admits.
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> mlx_gen::gen_core::Result<Option<u64>> {
        gen_core_family::wan_nag::bernini_request_nag_workspace_bytes(
            &self.descriptor.capabilities,
            gen_core_family::wan_nag::BerniniSourceEncode::CappedSource,
            req,
        )
    }

    fn validate(&self, req: &GenerationRequest) -> mlx_gen::gen_core::Result<()> {
        self.validate_impl(req).map_err(Into::into)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        mlx_gen::video_execution::without_capture(|| {
            self.generate_execution_attempt(req, on_progress)
        })
    }

    fn memory_strategy_contract(&self) -> Option<&mlx_gen::gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &mlx_gen::gen_core::MemoryRunContext,
    ) -> mlx_gen::gen_core::MemorySafetyDecision {
        crate::memory_strategy::loaded_safety_check(
            MODEL_ID,
            &self.loaded_spec,
            &self.memory_strategy,
            context,
            self.config.num_layers,
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &mlx_gen::gen_core::MemoryRunContext,
        _plan: Option<&mlx_gen::gen_core::RenderPlan>,
    ) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::MemoryRunHandle<'_>>> {
        crate::memory_strategy::loaded_prepare_execution(
            MODEL_ID,
            &self.loaded_spec,
            &self.memory_strategy,
            context,
            self.config.num_layers,
        )
    }
}

fn vit_mode_from_plan(mode: BerniniFullVitMode) -> VitMode {
    match mode {
        BerniniFullVitMode::VaeTxtVit => VitMode::VaeTxtVit,
        BerniniFullVitMode::VaeTxtVitWapg => VitMode::VaeTxtVitWapg,
        BerniniFullVitMode::Rv2vWapg => VitMode::Rv2vWapg,
        BerniniFullVitMode::R2vWapg => VitMode::R2vWapg,
        BerniniFullVitMode::V2vApg => VitMode::V2vApg,
    }
}

impl Bernini {
    /// Build and validate the pre-load [`BerniniRenderPlan`] before loading weights (`DEC-3`).
    pub fn render_plan(&self, req: &GenerationRequest) -> Result<BerniniRenderPlan> {
        build_bernini_render_plan(
            &self.descriptor,
            BerniniEntrypoint::Full,
            BerniniBackendKind::Mlx,
            self.knobs.to_plan_knobs(),
            req,
        )
        .map_err(Into::into)
    }

    fn validate_impl(&self, req: &GenerationRequest) -> Result<()> {
        self.render_plan(req)?;
        // NAG on a planner context longer than the priced one refuses here, from the planner
        // sidecar, before any weight is read.
        if self.descriptor.capabilities.resolve_nag(req)?.is_some() {
            refuse_nag_beyond_priced_context(
                PlannerKnobs::from_dir(&self.root)?.max_sequence_length,
            )?;
        }
        Ok(())
    }

    fn generate_impl(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        let render_plan = self.render_plan(req)?;
        let full = self.resolve_full_request(req, &render_plan);
        // NAG (SW-7522, SW-7521): resolved through the declared capability, so an active request
        // already ran CFG off at validation. `None` (absent, `phi` 0 or `alpha` 0) is the unchanged
        // path: no extra planner stream, no extra encode.
        let nag = self.descriptor.capabilities.resolve_nag(req)?;

        // --- Stage 1: planner (loaded → 3 streams + MAR loop → freed) ---
        let planned = self.run_planner(req, &full, &render_plan, nag, on_progress)?;

        // --- Stage 2: T5 prompt encode + concat_with_zero_init for the 4 renderer streams ---
        // Under NAG the negative caption is the NAG negative, paired with the NAG planner stream; the
        // CFG negative caption is not encoded (the collapsed pass never reads a `wotxt_*` stream).
        let tokenizer = load_tokenizer(self.root.join("tokenizer.json"), self.config.text_len)?;
        let neg_caption = gen_core_family::wan_nag::bernini_negative_caption(nag, &full.neg);
        let (t5_pos, t5_neg) = self.encode_t5(&tokenizer, req, neg_caption, on_progress)?;
        // Residency discipline (sc-10840): the UMT5-XXL text encoder is now dropped (end of
        // `encode_t5`) and `t5_pos`/`t5_neg` are materialized — flush its freed pages before the
        // two ~28 GB expert loads, the same F-174/F-175 seam discipline applied at the planner drop.
        // Byte-identical.
        clear_cache();
        // F-135: T5 pos/neg materialized above; honor a cancel before the two ~28 GB expert loads.
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let renderer_streams =
            match (nag, &planned.nag_stream, &planned.cfg_streams) {
                (Some(config), Some(nag_stream), None) => RendererStreams::Nag {
                    positive: drop_stream_batch(concat_with_zero_init(
                        &t5_pos,
                        &planned.wtxt_wvit,
                        planned.max_seq,
                    )?)?,
                    negative: drop_stream_batch(concat_with_zero_init(
                        &t5_neg,
                        nag_stream,
                        planned.max_seq,
                    )?)?,
                    config,
                },
                (None, None, Some([wtxt_wovit, wotxt_wvit, wotxt_wovit])) => {
                    RendererStreams::Guided(renderer_streams(
                        &t5_pos,
                        &t5_neg,
                        [&planned.wtxt_wvit, wtxt_wovit, wotxt_wvit, wotxt_wovit],
                        planned.max_seq,
                    )?)
                }
                _ => return Err(Error::Msg(
                    "bernini: the NAG planner stream exists exactly when NAG resolved, the CFG \
                     streams exactly when it did not"
                        .into(),
                )),
            };

        // --- Stage 3: load both experts, ViT-conditioned APG denoise ---
        let key = random::key(full.seed)?;
        mlx_gen::video_execution::draw(0, "bernini_full_renderer_normal", full.seed);
        let lat = latent_shape(
            full.frames,
            full.height,
            full.width,
            self.config.vae_z_dim,
            PROVIDER_VAE_STRIDE,
        )?;
        let init_noise = random::normal::<f32>(&lat[..], None, None, Some(&key))?;
        let latents = self.denoise_experts(
            req,
            &full,
            &render_plan,
            &planned,
            &renderer_streams,
            &init_noise,
            on_progress,
        )?;

        // --- Stage 4: z16 VAE decode → image / video ---
        self.decode_full(req, &render_plan, lat, &latents, on_progress)
    }

    /// The request's geometry, step count, seed, negative prompt and full-Bernini guidance mode.
    fn resolve_full_request<'r>(
        &self,
        req: &GenerationRequest,
        plan: &'r BerniniRenderPlan,
    ) -> FullRequest<'r> {
        let cfg = &self.config;
        let frames = plan.frames;
        let out_video = frames > 1;
        // sc-12500 (F-040): `validate_impl` rejects any off-grid width/height, so the reference's
        // align-down is a no-op here — assert that instead of silently refitting the request
        // (1000×1000 used to render 992×992 with no diagnostic while candle errored).
        let width = align_dim(plan.width, cfg.patch_size.2, PROVIDER_VAE_STRIDE.2);
        let height = align_dim(plan.height, cfg.patch_size.1, PROVIDER_VAE_STRIDE.1);
        debug_assert_eq!(
            (width, height),
            (plan.width, plan.height),
            "bernini: off-grid request survived validate"
        );
        FullRequest {
            task: plan.canonical_task.as_str(),
            frames,
            out_video,
            width,
            height,
            steps: plan.steps,
            seed: plan.seed.unwrap_or(42),
            neg: req.negative_prompt.clone().unwrap_or_default(),
            mode: vit_mode_from_plan(
                plan.vit_mode
                    .expect("Full Bernini plan always resolves a VitMode"),
            ),
        }
    }

    /// Stage 1: load the planner, encode the source visuals, build the three planner streams, run
    /// the MAR planning loop, then free the planner (and its pages) before the renderer.
    fn run_planner(
        &self,
        req: &GenerationRequest,
        full: &FullRequest<'_>,
        render_plan: &BerniniRenderPlan,
        nag: Option<&NagConfig>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<PlannerStage> {
        // F-135: sc-9093 threaded cancel into the MAR loop, both denoise loops, and VAE decode, but
        // the heavy non-loop stages between them (planner ~15 GB load, per-source ViT/VAE encodes, T5
        // encode, two sequential ~28 GB expert loads) checked nothing. Each disk load / `eval` below
        // is materialized, so a check placed right after it is effective without a new eval.
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        // The conditioning phase the memory contract declares (`memory_strategy.rs`:
        // `MemoryPhase::Conditioning`) opens HERE, at the planner load — not at the first
        // `Progress::Step`, which the MAR loop only reaches once the ~15 GB planner is resident
        // (sc-22738). Everything up to and including the UMT5-XXL encode belongs to it: this
        // engine has no single "text encoder" component, so the shared `LoadPhase::TextEncoder`
        // boundary marks the whole conditioning stage, exactly as `residency::run_two_phase` uses
        // it for the engines that do. Bernini cannot adopt that driver: it loads, uses and frees
        // TWO conditioning components (planner, then UMT5) around a `clear_cache`, which the
        // two-phase order (one text component, then the heavy one) cannot express.
        on_progress(Progress::Loading(LoadPhase::TextEncoder));
        let planner = BerniniPlanner::load(&self.root, self.quant, &req.cancel)?;
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        // `validate_impl` already refused this from the sidecar; the loaded knobs are re-checked.
        if nag.is_some() {
            refuse_nag_beyond_priced_context(planner.knobs.max_sequence_length)?;
        }

        let (videos, images) = self.encode_sources(&planner, req, full.seed)?;
        let gen_grid = gen_target_grid(
            full.height as i64,
            full.width as i64,
            full.frames,
            render_plan.fps,
        );
        // Every planner stream (and the NAG negative) is built over these inputs.
        let inputs = PlannerStreamInputs::new(full, &images, &videos, gen_grid);
        let (cond, imgcond, uncond, n_query) = planner_streams(&planner, req, full, inputs)?;

        // MAR planning loop (seeded reveal order + per-step FM noise, injectable for parity).
        let vit_cfg = VitCfg {
            planning_step: FullDefaults::PLANNING_STEP,
            vit_denoising_step: FullDefaults::VIT_DENOISING_STEP,
            vit_txt_cfg: FullDefaults::VIT_TXT_CFG,
            vit_img_cfg: FullDefaults::VIT_IMG_CFG,
        };
        // One folded Progress::Step bar across both compute stages (F-038): the multi-minute MAR
        // planning loop (`planning_step` steps × 3 Qwen2.5-VL-7B forwards) occupies
        // `1..=planning_step`, the renderer denoise `planning_step+1..=total` — monotone, complete,
        // 1-based (the testkit progress contract).
        let planner_steps = vit_cfg.planning_step as u32;
        let total = render_plan.folded_progress_total as u32;
        let (planner, max_seq, target) = run_mar_planning(
            planner,
            [&cond, &uncond, &imgcond],
            &vit_cfg,
            n_query,
            full.seed,
            req,
            &mut |p| {
                on_progress(Progress::Step {
                    current: p as u32,
                    total,
                })
            },
        )?;

        let handoff = planner_handoff(&planner, inputs, [&cond, &uncond], target, nag, req)?;

        // VAE-encoded source latents carry into the renderer; free the planner before the renderer.
        let src_videos: Vec<Array> = videos.iter().map(|s| s.vae_latent.clone()).collect();
        let src_images: Vec<Array> = images.iter().map(|s| s.vae_latent.clone()).collect();
        drop(planner);
        // Component-residency discipline (epic 10834, sc-10840; the shared `Residency` seam's F-174/
        // F-175): the planner (Qwen2.5-VL-7B ~15 GB bf16 / ~7.5 GB Q8 + vision/connector/clip_diff) is
        // already dropped above — return its freed unified-memory pages to the OS NOW, before the T5
        // encode and the two ~28 GB expert loads, so the freed encoder does not linger in MLX's buffer
        // cache and inflate the resident set. The materialized streams + source latents are live
        // arrays, untouched by `clear_cache`, so this is byte-identical (a pure memory hint).
        clear_cache();
        Ok(PlannerStage {
            wtxt_wvit: handoff.wtxt_wvit,
            cfg_streams: handoff.cfg_streams,
            nag_stream: handoff.nag_stream,
            src_videos,
            src_images,
            max_seq,
            planner_steps,
            total,
            _retained: (videos, images, [cond, imgcond, uncond], handoff.retained),
        })
    }

    /// Preprocess the conditioning — videos first, then images (the conversation / source_id
    /// order): each source's planner ViT features + grid and its z16 VAE latent.
    fn encode_sources(
        &self,
        planner: &BerniniPlanner,
        req: &GenerationRequest,
        seed: u64,
    ) -> Result<(Vec<SourceVisual>, Vec<SourceVisual>)> {
        let mut videos: Vec<SourceVisual> = Vec::new();
        let mut images: Vec<SourceVisual> = Vec::new();
        let (videos_pix, images_pix) = collect_conditioning(req);
        let vae_path = self.root.join("vae.safetensors");
        let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::component_preflight_plan("vae"),
            "vae",
            &WeightsSource::File(vae_path.clone()),
            self.quant,
            None,
            &req.cancel,
            &mut hooks,
        )?;
        let vae_w = Weights::from_file(vae_path)?;
        let vae = ProviderVae::from_weights(&vae_w)?;
        for (vi, clip) in videos_pix.iter().enumerate() {
            let rgb: Vec<RgbImage> = clip.iter().map(to_rgb).collect::<Result<_>>()?;
            let vit_frames = sample_vit_frames(&rgb);
            let (vit_feat, vit_grid) = vit_encode_video(planner, &vit_frames)?;
            let key = random::key(seed.wrapping_add(0x51d_u64).wrapping_add(vi as u64))?;
            mlx_gen::video_execution::draw(
                0,
                "bernini_planner_or_conditioning_normal",
                seed.wrapping_add(0x51d_u64).wrapping_add(vi as u64),
            );
            let vae_latent = vae_encode_video(&vae, &rgb, self.config.vae_z_dim, &key)?;
            let hw = (rgb[0].height() as i64, rgb[0].width() as i64);
            videos.push(SourceVisual {
                vit_feat,
                vit_grid,
                vae_latent,
                hw,
            });
        }
        for img in &images_pix {
            let rgb = to_rgb(img)?;
            let (vit_feat, vit_grid) = vit_encode_image(planner, &rgb)?;
            let vae_latent = vae_encode_image(&vae, &rgb)?;
            images.push(SourceVisual {
                vit_feat,
                vit_grid,
                vae_latent,
                hw: (img.height as i64, img.width as i64),
            });
        }
        Ok((videos, images))
    }

    /// Encode the positive and negative prompts through UMT5-XXL, materialized, with the encoder
    /// dropped on return.
    fn encode_t5(
        &self,
        tokenizer: &mlx_gen::tokenizer::TextTokenizer,
        req: &GenerationRequest,
        neg: &str,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Array, Array)> {
        let t5_path = self.root.join("t5_encoder.safetensors");
        let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::component_preflight_plan("text_encoder"),
            "text_encoder",
            &WeightsSource::File(t5_path.clone()),
            self.quant,
            None,
            &req.cancel,
            &mut hooks,
        )?;
        let w = Weights::from_file(t5_path)?;
        let enc = Umt5Encoder::from_weights(&w, &self.config)?;
        // `encode` returns `[T, 4096]` (no batch); the planner streams are `[1, S, 4096]`, so add
        // the batch axis for the `concat_with_zero_init` sequence-axis concat.
        let (pos, neg) = mlx_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, mlx_gen::Error> {
                let pos = enc
                    .encode(tokenizer, &req.prompt)?
                    .expand_dims(0)?
                    .as_dtype(Dtype::Bfloat16)?;
                let neg = enc
                    .encode(tokenizer, neg)?
                    .expand_dims(0)?
                    .as_dtype(Dtype::Bfloat16)?;
                materialize_all([&pos, &neg])?;
                Ok((pos, neg))
            },
        )?;
        Ok((pos, neg))
    }

    /// Stage 3: load each expert (rungs 3 + 4), build the ViT-conditioned experts and run the APG
    /// denoise from `init_noise`. Both experts are dropped on return.
    #[allow(clippy::too_many_arguments)]
    fn denoise_experts(
        &self,
        req: &GenerationRequest,
        full: &FullRequest<'_>,
        render_plan: &BerniniRenderPlan,
        planned: &PlannerStage,
        renderer_streams: &RendererStreams<'_>,
        init_noise: &Array,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        let cfg = &self.config;
        let base_g = VitGuidanceParams {
            omega_txt: render_plan.omega_txt,
            omega_img: render_plan.omega_img,
            omega_vid: render_plan.omega_vid,
            omega_tgt: render_plan.omega_tgt.unwrap_or(FullDefaults::OMEGA_TGT),
            eta: render_plan.eta,
            norm_threshold: FullDefaults::NORM_THRESHOLD,
        };
        let (trained_sources, video_srcs, image_srcs) = self.source_ids(render_plan, planned);

        // ── Ladder rungs 3 + 4 (sc-15528) ────────────────────────────────────────────────────
        // Rung 4 is per-request: when a window is selected the expert's block stack is NEVER
        // materialized (`from_weights_deferred` holds zero blocks) and the stream rebuilds
        // `plan.window()` blocks at a time. On a DUAL-expert config that is the whole point --
        // sc-16354's finding is that a naive per-expert window leaves the idle expert's 40 blocks
        // resident, and a stack that was never materialized has no idle half to pay for. Both
        // experts are deferred here, so the bound is over the full 80-block trunk, not one expert.
        let window = crate::memory_strategy::transformer_window_size(req)?;
        let attn_budget = crate::memory_strategy::attention_budget(req);
        mlx_gen::video_execution::policy(
            "bernini_experts",
            serde_json::json!({"window":window,"attention_budget":format!("{attn_budget:?}")}),
        );
        let plan = window
            .map(|size| BlockPlan::new(cfg.num_layers, size))
            .transpose()?;
        // The denoise phase (`MemoryPhase::Denoise`) opens at the expert loads, not at the first
        // renderer `Progress::Step` — which fires only once BOTH ~28 GB experts are resident
        // (sc-22738).
        on_progress(Progress::Loading(LoadPhase::Renderer));
        let _denoise_cleanup =
            mlx_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(clear_cache);
        let ((low_dit, low_stream), (high_dit, high_stream)) =
            crate::pipeline::stage_dual_experts_cancelable(
                &req.cancel,
                || {
                    self.load_expert(
                        "low_noise_model.safetensors",
                        window.is_some(),
                        attn_budget,
                        &req.cancel,
                    )
                },
                || {
                    self.load_expert(
                        "high_noise_model.safetensors",
                        window.is_some(),
                        attn_budget,
                        &req.cancel,
                    )
                },
                clear_cache,
            )?;
        let low_trunk = Trunk::for_load(&low_dit, low_stream.as_ref(), plan.as_ref(), &req.cancel);
        let high_trunk =
            Trunk::for_load(&high_dit, high_stream.as_ref(), plan.as_ref(), &req.cancel);
        let pf = PackedForward::new(
            cfg.dim / cfg.num_heads,
            cfg.out_dim,
            cfg.patch_size,
            trained_sources,
            self.knobs.interpolate_src_id,
        );
        let boundary = render_plan.switch_dit_boundary * cfg.num_train_timesteps as f32;
        // Renderer denoise steps continue the folded bar after the planner stage (1-based `i`
        // from `denoise_bernini_wvitcfg`): `planning_step+1 ..= total`.
        let mut on_step = |i: usize| {
            on_progress(Progress::Step {
                current: planned.planner_steps + i as u32,
                total: planned.total,
            })
        };
        match renderer_streams {
            RendererStreams::Guided(renderer_streams) => {
                let streams4 = [
                    &renderer_streams[0],
                    &renderer_streams[1],
                    &renderer_streams[2],
                    &renderer_streams[3],
                ];
                let low = BVitExpert::build(low_trunk, streams4)?;
                req.cancel.check_or(|| Error::Canceled)?;
                let high = BVitExpert::build(high_trunk, streams4)?;
                req.cancel.check_or(|| Error::Canceled)?;
                denoise_bernini_wvitcfg(
                    &pf,
                    full.mode,
                    &low,
                    &high,
                    boundary,
                    cfg.num_train_timesteps,
                    full.steps,
                    render_plan.shift as f32,
                    init_noise,
                    &image_srcs,
                    &video_srcs,
                    &base_g,
                    render_plan.omega_scale,
                    &req.cancel,
                    &mut on_step,
                )
            }
            RendererStreams::Nag {
                positive,
                negative,
                config,
            } => {
                let low = BVitNagExpert::build(low_trunk, positive, negative)?;
                req.cancel.check_or(|| Error::Canceled)?;
                let high = BVitNagExpert::build(high_trunk, positive, negative)?;
                req.cancel.check_or(|| Error::Canceled)?;
                denoise_bernini_wvit_nag(
                    &pf,
                    full.mode,
                    &low,
                    &high,
                    boundary,
                    cfg.num_train_timesteps,
                    full.steps,
                    render_plan.shift as f32,
                    init_noise,
                    &image_srcs,
                    &video_srcs,
                    &base_g,
                    render_plan.omega_scale,
                    config,
                    &req.cancel,
                    &mut on_step,
                )
            }
        }
    }

    /// Source ids (videos first, then images — mirrors `PackedForward::build_combos`/packing_vae).
    /// ADS2V is trained with its mandatory source-video/reference-video/first-image triplet; extra
    /// images interpolate over that three-source range. Keep this execution schedule in lockstep
    /// with the request receipt used for admission evidence.
    #[allow(clippy::type_complexity)]
    fn source_ids(
        &self,
        render_plan: &BerniniRenderPlan,
        planned: &PlannerStage,
    ) -> (f64, Vec<(Array, f64)>, Vec<(Array, f64)>) {
        let (nv, ni) = (planned.src_videos.len(), planned.src_images.len());
        let trained_sources = render_plan.trained_sources;
        let sids = assign_source_ids(nv + ni, trained_sources, self.knobs.interpolate_src_id);
        let video_srcs: Vec<(Array, f64)> = planned
            .src_videos
            .iter()
            .enumerate()
            .map(|(k, v)| (v.clone(), sids[k]))
            .collect();
        let image_srcs: Vec<(Array, f64)> = planned
            .src_images
            .iter()
            .enumerate()
            .map(|(j, im)| (im.clone(), sids[nv + j]))
            .collect();
        (trained_sources, video_srcs, image_srcs)
    }

    /// Load one expert and (if quantizing) quantize it before the next loads, so only one expert's
    /// bf16 transient is resident at a time (sc-5360 — `WanTransformer::quantize` eval-frees the
    /// bf16 dequant). Without quant this just loads bf16. A rung-4 request defers the block stack.
    fn load_expert(
        &self,
        name: &str,
        windowed: bool,
        attn_budget: mlx_gen::attention::AttentionBudget,
        cancel: &mlx_gen::CancelFlag,
    ) -> Result<(WanTransformer, Option<WanBlockStream>)> {
        let guard = mlx_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(clear_cache);
        cancel.check_or(|| Error::Canceled)?;
        let cfg = &self.config;
        let component_id = if name.starts_with("low_") {
            "low_noise_model"
        } else {
            "high_noise_model"
        };
        let path = self.root.join(name);
        let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::expert_preflight_plan(component_id, cfg.num_layers),
            component_id,
            &WeightsSource::File(path.clone()),
            self.quant,
            None,
            cancel,
            &mut hooks,
        )?;
        cancel.check_or(|| Error::Canceled)?;
        let w = Weights::from_file_cancelable(&path, cancel)?;
        cancel.check_or(|| Error::Canceled)?;
        mlx_gen::video_execution::policy(
            "bernini_expert_weights",
            crate::pipeline::expert_weight_policy(cfg, self.quant),
        );
        let loaded = if windowed {
            let dit = WanTransformer::from_weights_deferred(&w, cfg)?;
            cancel.check_or(|| Error::Canceled)?;
            // No adapters can reach here (`supports_lora: false`), and the stream refuses an
            // adapted load anyway -- Wan MERGES deltas at load, so a streamed block re-read from
            // the snapshot would silently carry none of them.
            let mut stream = WanBlockStream::new(WeightsSource::File(path), cfg.clone(), &[])?;
            if let Some(q) = self.quant {
                // Replayed per materialized block so the streamed weights are byte-identical to
                // the resident ones. A pre-packed tier takes this through `cfg.quantization`
                // inside the block constructor instead, exactly as the resident path does.
                stream.set_quant_bits(q.bits());
            }
            stream.set_attention_budget(attn_budget);
            (dit, Some(stream))
        } else {
            let mut dit = WanTransformer::from_weights(&w, cfg)?;
            drop(w);
            cancel.check_or(|| Error::Canceled)?;
            if let Some(q) = self.quant {
                dit.quantize(q.bits(), None)?;
                cancel.check_or(|| Error::Canceled)?;
            }
            dit.set_attention_budget(attn_budget);
            (dit, None)
        };
        guard.commit();
        Ok(loaded)
    }

    /// Stage 4: the z16 VAE decode → one image, or a video.
    fn decode_full(
        &self,
        req: &GenerationRequest,
        render_plan: &BerniniRenderPlan,
        lat: [i32; 4],
        latents: &Array,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        on_progress(Progress::Decoding);
        let (out_frames, out_height, out_width) = decoded_output_geometry(lat[1], lat[2], lat[3])?;
        // Ladder rung 2 (sc-15528): an explicit request geometry REPLACES the shipped `auto`
        // heuristic. Note what the A/B is here -- `auto` already tiles a large decode, so rung 2 is
        // "this tile edge" versus "the heuristic's tile edge", not "tiled" versus "untiled". A
        // harness that compared against an untiled decode would be measuring a composition that
        // never shipped.
        let tiling = match crate::memory_strategy::decode_tiling(req)? {
            Some(explicit) => Some(explicit),
            None => TilingConfig::auto(out_height, out_width, out_frames),
        };
        let frames_u8 = {
            let vae_path = self.root.join("vae.safetensors");
            let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
            crate::weight_plan::compile_component_weight_plan(
                &crate::weight_plan::component_preflight_plan("vae"),
                "vae",
                &WeightsSource::File(vae_path.clone()),
                self.quant,
                None,
                &req.cancel,
                &mut hooks,
            )?;
            let w = Weights::from_file(vae_path)?;
            let vae = ProviderVae::from_weights(&w)?;
            decode_to_frames(&vae, latents, tiling.as_ref(), Some(&req.cancel))?
        };
        let images_out = frames_to_images(&frames_u8)?;

        match render_plan.output_contract {
            BerniniOutputContract::Images { .. } => {
                let first = images_out
                    .into_iter()
                    .next()
                    .ok_or_else(|| Error::Msg("bernini: VAE decode produced no frames".into()))?;
                Ok(GenerationOutput::Images(vec![first]))
            }
            BerniniOutputContract::Video { fps, .. } => Ok(GenerationOutput::Video {
                frames: images_out,
                fps,
                audio: None,
            }),
        }
    }
}

/// The full-Bernini request's resolved geometry and knobs (sc-27336).
struct FullRequest<'r> {
    task: &'r str,
    frames: usize,
    out_video: bool,
    width: u32,
    height: u32,
    steps: usize,
    seed: u64,
    neg: String,
    mode: VitMode,
}

/// What the planner stage hands the renderer: the bf16 planner streams, the source latents, the
/// planner's max sequence length and the folded progress bar's span. `_retained` keeps the
/// planner-phase activations alive to the end of the request, exactly as the inline body held
/// them (only the planner itself is freed before the renderer).
struct PlannerStage {
    /// `wtxt_wvit`: the stream every mode reads.
    wtxt_wvit: Array,
    /// `[wtxt_wovit, wotxt_wvit, wotxt_wovit]`, present exactly when NAG is off.
    cfg_streams: Option<[Array; 3]>,
    /// The NAG negative of `wtxt_wvit`: the planner context of the NAG negative caption over the
    /// same visuals and plan, present exactly when NAG is active (SW-7522).
    nag_stream: Option<Array>,
    src_videos: Vec<Array>,
    src_images: Vec<Array>,
    max_seq: i32,
    planner_steps: u32,
    total: u32,
    #[allow(clippy::type_complexity)]
    _retained: (
        Vec<SourceVisual>,
        Vec<SourceVisual>,
        [StreamState; 3],
        PlannerRetained,
    ),
}

/// Everything a planner stream is built over except its caption: the task, the present source
/// visuals and the gen target. One request builds every stream from one value: cond and the NAG
/// negative (SW-7522) over it, imgcond and uncond over its [`Self::text_only`], so a stream's
/// visuals cannot drift from cond's.
#[derive(Clone, Copy)]
struct PlannerStreamInputs<'a> {
    task: &'a str,
    images: &'a [SourceVisual],
    videos: &'a [SourceVisual],
    gen_grid: [i32; 3],
    gen_is_video: bool,
    out_h: i64,
    out_w: i64,
}

impl<'a> PlannerStreamInputs<'a> {
    fn new(
        full: &FullRequest<'a>,
        images: &'a [SourceVisual],
        videos: &'a [SourceVisual],
        gen_grid: [i32; 3],
    ) -> Self {
        Self {
            task: full.task,
            images,
            videos,
            gen_grid,
            gen_is_video: full.out_video,
            out_h: full.height as i64,
            out_w: full.width as i64,
        }
    }

    /// The same inputs without the source visuals (the imgcond and uncond streams).
    fn text_only(self) -> Self {
        Self {
            images: &[],
            videos: &[],
            ..self
        }
    }

    /// The stream with `caption` over these inputs ([`build_stream`]).
    fn stream(&self, planner: &BerniniPlanner, caption: &str) -> Result<(StreamState, i32)> {
        build_stream(
            planner,
            self.task,
            caption,
            self.images,
            self.videos,
            self.gen_grid,
            self.gen_is_video,
            self.out_h,
            self.out_w,
        )
    }
}

/// The three planner streams — cond (full), imgcond (text, no input visuals), uncond (negative
/// text, no visuals) — and the gen target's ViT query count.
fn planner_streams(
    planner: &BerniniPlanner,
    req: &GenerationRequest,
    full: &FullRequest<'_>,
    inputs: PlannerStreamInputs<'_>,
) -> Result<(StreamState, StreamState, StreamState, i32)> {
    let [cond_caption, imgcond_caption, uncond_caption] =
        gen_core_family::wan_nag::bernini_planner_captions(&req.prompt, &full.neg);
    let (cond, n_query) = inputs.stream(planner, cond_caption)?;
    let (imgcond, _) = inputs.text_only().stream(planner, imgcond_caption)?;
    let (uncond, _) = inputs.text_only().stream(planner, uncond_caption)?;
    Ok((cond, imgcond, uncond, n_query))
}

/// The MAR planning loop over `[cond, uncond, imgcond]`: the seeded reveal order and per-step FM
/// noise, `sample_vit_target`, then the materialized finished plan. Hands the planner back with
/// its max sequence length.
fn run_mar_planning(
    mut planner: BerniniPlanner,
    [cond, uncond, imgcond]: [&StreamState; 3],
    vit_cfg: &VitCfg,
    n_query: i32,
    seed: u64,
    req: &GenerationRequest,
    on_step: &mut dyn FnMut(usize),
) -> Result<(BerniniPlanner, i32, Array)> {
    if n_query > planner.knobs.num_mask_token {
        return Err(Error::Msg(format!(
            "bernini: gen-target needs {n_query} ViT tokens but the planner has only {} mask \
             tokens — lower the resolution/frames",
            planner.knobs.num_mask_token
        )));
    }
    let max_seq = planner.knobs.max_sequence_length.max(1);
    let order = seeded_permutation(n_query, seed)?;
    let step_noise = seeded_step_noise(
        n_query,
        vit_cfg.planning_step,
        &order,
        planner.knobs.clip_diff_in_channels,
        seed,
    )?;
    let target = sample_vit_target(
        &planner.backbone,
        &planner.connector,
        &mut planner.clip_diff,
        cond,
        uncond,
        imgcond,
        vit_cfg,
        &order,
        &step_noise,
        &req.cancel,
        on_step,
        &planner.mask_token,
    )?;
    Ok((planner, max_seq, target))
}

/// The renderer contexts the full route reads from the finished plan `target`: without NAG the
/// four handoff streams (`[wtxt_wvit, wtxt_wovit, wotxt_wvit, wotxt_wovit]`, the unchanged path);
/// under NAG (SW-7522) only `wtxt_wvit` (cond's context) and its NAG negative (the NAG caption
/// over the same stream inputs and plan, through the same [`planner_context`] derivation). The
/// uncond handoff forward and the other three streams are never computed under NAG.
fn planner_handoff(
    planner: &BerniniPlanner,
    inputs: PlannerStreamInputs<'_>,
    [cond, uncond]: [&StreamState; 2],
    target: Array,
    nag: Option<&NagConfig>,
    req: &GenerationRequest,
) -> Result<PlannerHandoff> {
    let bf16 = |a: &Array| a.as_dtype(Dtype::Bfloat16);
    let handoff = match nag {
        None => {
            let streams =
                handoff_streams(&planner.backbone, &planner.connector, cond, uncond, target)?;
            materialize_all([
                &streams.wtxt_wvit,
                &streams.wtxt_wovit,
                &streams.wotxt_wvit,
                &streams.wotxt_wovit,
            ])?;
            PlannerHandoff {
                wtxt_wvit: bf16(&streams.wtxt_wvit)?,
                cfg_streams: Some([
                    bf16(&streams.wtxt_wovit)?,
                    bf16(&streams.wotxt_wvit)?,
                    bf16(&streams.wotxt_wovit)?,
                ]),
                nag_stream: None,
                retained: (Some(streams), None),
            }
        }
        Some(config) => {
            let (nag_stream, _) = inputs.stream(planner, &config.negative_prompt)?;
            let context = |stream: &StreamState| {
                planner_context(&planner.backbone, &planner.connector, stream, &target)
            };
            let positive = context(cond)?;
            let negative = context(&nag_stream)?.as_dtype(Dtype::Bfloat16)?;
            materialize_all([&positive, &negative])?;
            PlannerHandoff {
                wtxt_wvit: bf16(&positive)?,
                cfg_streams: None,
                nag_stream: Some(negative),
                retained: (None, Some(target)),
            }
        }
    };
    // F-135: streams (and thus the per-source ViT/VAE encodes feeding them) are now materialized.
    if req.cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    Ok(handoff)
}

/// What [`planner_handoff`] derives from the finished plan.
struct PlannerHandoff {
    wtxt_wvit: Array,
    cfg_streams: Option<[Array; 3]>,
    nag_stream: Option<Array>,
    retained: PlannerRetained,
}

/// The planner-phase handoff activations a request keeps alive to its end: the sampled streams
/// without NAG, the finished plan under NAG.
type PlannerRetained = (Option<SampledStreams>, Option<Array>);

/// The four renderer streams: the wtxt streams prepend the positive T5, the wotxt streams the
/// negative T5. The renderer's `embed_text` consumes a 2-D `[S, text_dim]` context (it
/// pads/reshapes the batch axis itself), so the leading batch dim `concat_with_zero_init` carries
/// is dropped.
fn renderer_streams(
    t5_pos: &Array,
    t5_neg: &Array,
    [s_wtxt_wvit, s_wtxt_wovit, s_wotxt_wvit, s_wotxt_wovit]: [&Array; 4],
    max_seq: i32,
) -> Result<[Array; 4]> {
    Ok([
        drop_stream_batch(concat_with_zero_init(t5_pos, s_wtxt_wvit, max_seq)?)?,
        drop_stream_batch(concat_with_zero_init(t5_pos, s_wtxt_wovit, max_seq)?)?,
        drop_stream_batch(concat_with_zero_init(t5_neg, s_wotxt_wvit, max_seq)?)?,
        drop_stream_batch(concat_with_zero_init(t5_neg, s_wotxt_wovit, max_seq)?)?,
    ])
}

/// Drop the leading batch axis of a `[1, S, W]` prompt-embed stream (see [`renderer_streams`]).
fn drop_stream_batch(a: Array) -> Result<Array> {
    let s = a.shape().to_vec();
    Ok(a.reshape(&[s[1], s[2]])?)
}

/// The renderer prompt-embed streams one full-Bernini request denoises with: the four guidance
/// streams, or under NAG (SW-7522) the positive `wtxt_wvit` stream and its NAG negative.
enum RendererStreams<'r> {
    Guided([Array; 4]),
    Nag {
        positive: Array,
        negative: Array,
        config: &'r NagConfig,
    },
}

/// NAG prices the Wan text cross-attention at `WAN_TEXT_TOKENS` rows per branch
/// (`gen_core_family::wan_nag::BERNINI_NAG_WORKSPACE`). A planner whose `max_sequence_length`
/// exceeds it would bind a longer context than the reservation covers, so NAG on it refuses typed
/// instead of running unpriced. The shipped planner uses 512.
pub(crate) fn refuse_nag_beyond_priced_context(max_sequence_length: i32) -> Result<()> {
    let priced = gen_core_family::wan_nag::BERNINI_NAG_WORKSPACE.max_text_tokens;
    if i64::from(max_sequence_length) > i64::from(priced) {
        return Err(Error::Unsupported(format!(
            "bernini: NAG prices the text cross-attention at {priced} rows per branch, but this \
             planner's max_sequence_length is {max_sequence_length}"
        )));
    }
    Ok(())
}

/// Reject empty / non-`1+4k` conditioning video clips before the full pipeline dereferences
/// `frames[0]` (F-022). The full path does `rgb[0].height()` (generate_impl) and the MAR sampler
/// reads `frames[0]`, and the WanVae temporally packs the clip (`T = 1 + 4·k`), so an empty or
/// mis-counted clip from a malformed worker payload would panic / shape-mismatch deep inside
/// generate_impl instead of erroring cleanly. Mirrors the renderer's `encode_videoclip` guard
/// (preprocess.rs:35-47). Free fn so it is unit-testable without loading the full Bernini weights.
#[cfg(test)]
fn validate_conditioning_video_clips(req: &GenerationRequest) -> Result<()> {
    for c in &req.conditioning {
        if let Conditioning::VideoClip { frames, .. } = c {
            if frames.is_empty() {
                return Err(Error::Msg("bernini: empty conditioning video clip".into()));
            }
            if frames.len() % 4 != 1 {
                return Err(Error::Msg(format!(
                    "bernini: conditioning video-clip frame count must be 1 + 4·k (got {})",
                    frames.len()
                )));
            }
        }
    }
    Ok(())
}

/// Refuse the [`Conditioning::VideoClip`] knobs Bernini does not implement (sc-20264).
///
/// Bernini consumes a `VideoClip` as a **source clip to condition on**: `collect_conditioning` /
/// `generate_impl` VAE-encode `frames` and hand the latents to the MAR sampler as conditioning
/// tokens. Neither of the variant's two numeric fields has a mechanism here:
///
/// * `strength` is the `1 − strength` denoise mask of the LTX in-context append path. Bernini's
///   conditioning enters through the guidance mode (`omega_vid` / `omega_img` / `omega_txt`) and the
///   ViT/VAE conditioning stack, not through a per-clip denoise mask there is anything to weight.
/// * `frame_idx` is the output latent frame the clip is appended at. Bernini conditions on the clip
///   as a whole and renders its own `req.frames`-length timeline from scratch — the clip is never
///   spliced in at an offset.
///
/// Until sc-20264 both were read off the request and thrown away — every construction site binds
/// `Conditioning::VideoClip { frames, .. }`. The sc-19571 rule is that a control either works or is
/// refused with a clear error, so this is the refusal, and it fires **only on a non-default value**:
/// the contract defaults (`strength = 1.0`, `frame_idx = 0`) pass through unchanged, which is every
/// request SceneWorks builds today.
///
/// Checked over **every** clip, not the first: Bernini's multi-video modes carry several, so
/// guarding only clip one would leave the rest silently dropped.
///
/// Shared by BOTH providers this crate registers — `bernini` (here) and `bernini_renderer`
/// (`pipeline.rs`) — since they take the same conditioning through the same encode path.
///
/// Typed [`Error::Unsupported`], not [`Error::Msg`]: the worker classifies `Unsupported` as a
/// user-facing invalid-payload refusal and `Msg` as an opaque internal engine failure.
#[cfg(test)]
pub(crate) fn reject_unimplemented_video_clip_knobs(
    id: &str,
    req: &GenerationRequest,
) -> Result<()> {
    for clip in req.video_clips() {
        if clip.strength != 1.0 {
            return Err(Error::Unsupported(format!(
                "{id} does not implement VideoClip strength (got {}); remove it or leave it at the \
                 default 1.0 — Bernini conditions through its guidance mode and has no per-clip \
                 denoise mask to weight",
                clip.strength
            )));
        }
        if clip.frame_idx != 0 {
            return Err(Error::Unsupported(format!(
                "{id} does not implement VideoClip frame_idx (got {}); remove it or leave it at \
                 the default 0 — Bernini conditions on the clip as a whole and renders its own \
                 timeline, so there is no position to splice it at",
                clip.frame_idx
            )));
        }
    }
    Ok(())
}

/// Collect the conditioning into video clips + reference images, preserving order (videos then images).
fn collect_conditioning(req: &GenerationRequest) -> (Vec<Vec<Image>>, Vec<Image>) {
    let mut videos: Vec<Vec<Image>> = Vec::new();
    let mut images: Vec<Image> = Vec::new();
    for c in &req.conditioning {
        match c {
            Conditioning::VideoClip { frames, .. } => videos.push(frames.clone()),
            Conditioning::Reference { image, .. } => images.push(image.clone()),
            Conditioning::MultiReference { images: imgs } => images.extend(imgs.clone()),
            _ => {}
        }
    }
    (videos, images)
}

/// Sub-sample a decoded clip to the ViT frame set (`smart_video_nframes`, assuming `target_fps`).
fn sample_vit_frames(frames: &[RgbImage]) -> Vec<RgbImage> {
    let fps = FullDefaults::FPS as f64;
    let vit_fps = (FullDefaults::FPS / 8).max(1) as f64;
    let idx = smart_video_nframes(
        frames.len() as i64,
        fps,
        vit_fps,
        Some(TEMPORAL_PATCH_SIZE),
        None,
        Some(frames.len() as i64),
        false,
    );
    idx.iter()
        .map(|&i| frames[(i as usize).min(frames.len() - 1)].clone())
        .collect()
}

/// A deterministic reveal permutation of `[0, n)` from the seed (argsort of seeded normal noise on the
/// host — bit-stable, and injectable in tests for torch parity).
fn seeded_permutation(n: i32, seed: u64) -> Result<Vec<i32>> {
    let key = random::key(seed.wrapping_add(0x4d_a4))?;
    mlx_gen::video_execution::draw(
        0,
        "bernini_planner_or_conditioning_normal",
        seed.wrapping_add(0x4d_a4),
    );
    let noise = random::normal::<f32>(&[n], None, None, Some(&key))?;
    let vals = noise.as_slice::<f32>().to_vec();
    let mut idx: Vec<i32> = (0..n).collect();
    // F-097: `total_cmp` gives a total order (NaN-safe, bit-stable) — `partial_cmp().unwrap()` would
    // panic if the seeded noise ever produced a NaN. Behaviour-identical for the finite values here.
    idx.sort_by(|&a, &b| vals[a as usize].total_cmp(&vals[b as usize]));
    Ok(idx)
}

/// Per-step base FM noise for the MAR loop — one `[revealed, in]` tensor per planning step (the
/// reference's `torch.randn(n_revealed, in)`, tiled ×3 inside `DiffLossFm::sample`).
fn seeded_step_noise(
    n_query: i32,
    planning_step: usize,
    order: &[i32],
    in_channels: i32,
    seed: u64,
) -> Result<Vec<Array>> {
    let schedule = mar_schedule(n_query, planning_step, order);
    let mut out = Vec::with_capacity(planning_step);
    for (s, revealed) in schedule.iter().enumerate() {
        let np = (revealed.len() as i32).max(1);
        let key = random::key(seed.wrapping_add(0x9e_37).wrapping_add(s as u64))?;
        mlx_gen::video_execution::draw(
            0,
            "bernini_planner_or_conditioning_normal",
            seed.wrapping_add(0x9e_37).wrapping_add(s as u64),
        );
        out.push(random::normal::<f32>(
            &[np, in_channels],
            None,
            None,
            Some(&key),
        )?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core_family::bernini_plan::{BerniniCanonicalBranch, BerniniStageSpec};

    /// Component residency (epic 10834, sc-10840): Bernini is structurally always-staged —
    /// `generate_impl` drops the planner and the T5 encoder
    /// (each + `clear_cache()`) before loading the two co-resident MoE experts, so peak unified memory
    /// is already bounded to the dominant expert phase (which the footprint reports as the DiT split).
    #[test]
    fn declares_unconditional_staged_residency_without_a_selectable_control() {
        let capabilities = descriptor().capabilities;
        assert!(!capabilities.supports_sequential_offload);
        assert!(capabilities.unconditionally_engages_staged_residency);
        assert_eq!(
            capabilities.staged_residency_availability(),
            mlx_gen::StagedResidencyAvailability::UnconditionallyEngaged,
        );
    }

    /// Guidance-mode resolution: an explicit guidance-mode name wins, then a task-type name, then the
    /// conditioning/output defaults (t2i/t2v → vae_txt_vit_wapg; video src → v2v_apg; refs→video and
    /// video+image → rv2v_wapg).
    #[test]
    fn vit_mode_resolution() {
        // explicit guidance-mode name
        assert_eq!(
            resolve_vit_mode(Some("vae_txt_vit_wapg"), false, false, false),
            VitMode::VaeTxtVitWapg
        );
        assert_eq!(
            resolve_vit_mode(Some("rv2v_wapg"), true, true, true),
            VitMode::Rv2vWapg
        );
        // task-name fallback
        assert_eq!(
            resolve_vit_mode(Some("t2i"), false, false, false),
            VitMode::VaeTxtVitWapg
        );
        assert_eq!(
            resolve_vit_mode(Some("v2v"), true, false, true),
            VitMode::V2vApg
        );
        assert_eq!(
            resolve_vit_mode(Some("r2v"), false, true, true),
            VitMode::Rv2vWapg
        );
        // conditioning/output-driven defaults
        assert_eq!(
            resolve_vit_mode(None, false, false, false),
            VitMode::VaeTxtVitWapg
        ); // t2i
        assert_eq!(resolve_vit_mode(None, true, false, true), VitMode::V2vApg); // v2v
        assert_eq!(resolve_vit_mode(None, true, true, true), VitMode::Rv2vWapg); // rv2v
        assert_eq!(resolve_vit_mode(None, false, true, true), VitMode::Rv2vWapg); // r2v (refs→video)
        assert_eq!(
            resolve_vit_mode(None, false, true, false),
            VitMode::VaeTxtVitWapg
        ); // i2i
    }

    /// F-022: empty / non-`1+4k` conditioning video clips must be rejected up front with a clean
    /// `Error`, not dereferenced as `frames[0]` deep in the full pipeline on a malformed worker payload.
    #[test]
    fn rejects_empty_and_miscounted_conditioning_video_clips() {
        let clip = |n: usize| Conditioning::VideoClip {
            frames: vec![
                Image {
                    width: 2,
                    height: 2,
                    pixels: vec![0u8; 2 * 2 * 3],
                };
                n
            ],
            frame_idx: 0,
            strength: 1.0,
        };
        let req = |conds: Vec<Conditioning>| GenerationRequest {
            conditioning: conds,
            ..Default::default()
        };
        // empty clip → clean error (the panic this guards), not a frames[0] index.
        assert!(validate_conditioning_video_clips(&req(vec![clip(0)])).is_err());
        // 3 frames (not 1 + 4·k) → error.
        assert!(validate_conditioning_video_clips(&req(vec![clip(3)])).is_err());
        // valid temporal counts (1 + 4·k) → ok.
        assert!(validate_conditioning_video_clips(&req(vec![clip(1)])).is_ok());
        assert!(validate_conditioning_video_clips(&req(vec![clip(5)])).is_ok());
        // no conditioning → ok.
        assert!(validate_conditioning_video_clips(&req(vec![])).is_ok());
        // a bad clip among several valid ones is still caught.
        assert!(validate_conditioning_video_clips(&req(vec![clip(5), clip(0)])).is_err());
    }

    /// sc-20264 — `VideoClip.strength` and `frame_idx` were silently dropped (every construction
    /// site binds `VideoClip { frames, .. }`). Each is now a typed `Unsupported` naming the field
    /// and the model, on BOTH ids this crate registers.
    ///
    /// Non-default values throughout: at the contract defaults the refusal must not fire, which the
    /// companion test pins.
    #[test]
    fn non_default_video_clip_knobs_are_refused_by_name() {
        let clip = |frame_idx: i32, strength: f32| Conditioning::VideoClip {
            frames: vec![Image {
                width: 2,
                height: 2,
                pixels: vec![0u8; 2 * 2 * 3],
            }],
            frame_idx,
            strength,
        };
        let req = |c: Conditioning| GenerationRequest {
            conditioning: vec![c],
            ..Default::default()
        };
        for id in [MODEL_ID, crate::pipeline::MODEL_ID] {
            for (conditioning, field) in [(clip(0, 0.6), "strength"), (clip(4, 1.0), "frame_idx")] {
                let err = reject_unimplemented_video_clip_knobs(id, &req(conditioning))
                    .expect_err("a non-default knob must be refused");
                assert!(
                    matches!(err, Error::Unsupported(_)),
                    "{id}/{field}: typed Unsupported, got {err:?}"
                );
                let msg = err.to_string();
                assert!(msg.contains(field), "{id}/{field}: names the field: {msg}");
                assert!(msg.contains(id), "{id}/{field}: names the model: {msg}");
            }
        }

        // Every clip is inspected, not just the first — the multi-video modes carry several.
        let two_clips = GenerationRequest {
            conditioning: vec![clip(0, 1.0), clip(7, 1.0)],
            ..Default::default()
        };
        let err = reject_unimplemented_video_clip_knobs(MODEL_ID, &two_clips)
            .expect_err("clip two's frame_idx must be refused");
        assert!(err.to_string().contains("frame_idx"), "got: {err}");
    }

    /// A weights-free snapshot root both MLX bernini ids will `load` from.
    ///
    /// Unlike candle, neither MLX `load` is lazy past its config: each reads `config.json` and
    /// rejects a non-dual-expert model before constructing the Generator, so a bare `/nonexistent`
    /// dir silently resolves to the 5B preset and fails. A dir holding only the two-key dual-expert
    /// `config.json` is enough — `BerniniKnobs::from_dir` treats an absent sidecar as defaults, and
    /// no safetensors is touched until `generate`. That makes the registered `Generator` drivable
    /// through `validate` here with no weights at all.
    fn weightless_snapshot_root() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.json"),
            br#"{"model_type": "t2v", "dim": 5120, "dual_model": true}"#,
        )
        .expect("write config.json");
        dir
    }

    /// sc-20264 (adversarial-review follow-up) — the refusal is pinned **through
    /// `Generator::validate`**, not by calling the helper.
    ///
    /// A helper-only test leaves the wiring unbound: deleting the
    /// `reject_unimplemented_video_clip_knobs(...)` line from either provider's validate body keeps
    /// every helper assertion green while the knobs go back to being silently dropped. Both MLX
    /// bernini ids are drivable weights-free off [`weightless_snapshot_root`], so this pins the real
    /// registered `Generator` the way the candle sibling does.
    #[test]
    fn generator_validate_refuses_non_default_video_clip_knobs_on_both_ids() {
        let root = weightless_snapshot_root();
        let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()));
        let registry = crate::provider_registry().unwrap();
        // 5 frames: `1 + 4·k`, so the clip clears the shape guards that run first and the refusal
        // is what the request actually trips.
        let clip = |frame_idx: i32, strength: f32| Conditioning::VideoClip {
            frames: (0..5)
                .map(|_| Image {
                    width: 16,
                    height: 16,
                    pixels: vec![0u8; 16 * 16 * 3],
                })
                .collect(),
            frame_idx,
            strength,
        };
        let req = |c: Conditioning| GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            width: 256,
            height: 256,
            frames: Some(5),
            conditioning: vec![c],
            ..Default::default()
        };
        for id in [MODEL_ID, crate::pipeline::MODEL_ID] {
            let g = registry
                .load(id, &spec)
                .unwrap_or_else(|e| panic!("{id}: weights-free load: {e}"));
            for (conditioning, field) in [(clip(0, 0.6), "strength"), (clip(4, 1.0), "frame_idx")] {
                let err = g
                    .validate(&req(conditioning))
                    .expect_err("a non-default knob must be refused at validate");
                assert!(
                    matches!(err, mlx_gen::gen_core::Error::Unsupported(_)),
                    "{id}/{field}: typed Unsupported, got {err:?}"
                );
                let msg = err.to_string();
                assert!(msg.contains(field), "{id}/{field}: names the field: {msg}");
                assert!(msg.contains(id), "{id}/{field}: names the model: {msg}");
            }
            // The contract defaults must NOT be refused by this check — whatever else validate
            // decides about the request, it must not be these fields.
            if let Err(e) = g.validate(&req(clip(0, 1.0))) {
                let msg = e.to_string();
                assert!(
                    !msg.contains("does not implement VideoClip"),
                    "{id}: default knobs must pass the refusal: {msg}"
                );
            }
        }
    }

    /// sc-20264 — the refusal fires only on a value a caller actually set. The contract defaults
    /// (`strength = 1.0`, `frame_idx = 0`) — every request SceneWorks builds today — pass through,
    /// as does a request carrying no clip at all.
    #[test]
    fn default_video_clip_knobs_still_pass_unchanged() {
        let default_clip = Conditioning::VideoClip {
            frames: vec![Image {
                width: 2,
                height: 2,
                pixels: vec![0u8; 2 * 2 * 3],
            }],
            frame_idx: 0,
            strength: 1.0,
        };
        for id in [MODEL_ID, crate::pipeline::MODEL_ID] {
            assert!(reject_unimplemented_video_clip_knobs(
                id,
                &GenerationRequest {
                    conditioning: vec![default_clip.clone()],
                    ..Default::default()
                }
            )
            .is_ok());
            assert!(
                reject_unimplemented_video_clip_knobs(id, &GenerationRequest::default()).is_ok()
            );
        }
    }

    /// `grid_tokens` = t·h·w / merge².
    #[test]
    fn grid_token_count() {
        assert_eq!(grid_tokens([1, 12, 20]), 60);
        assert_eq!(grid_tokens([5, 12, 20]), 300);
    }

    /// The gen-target ViT grid: image targets are single-frame (`t = 1`); video targets sample
    /// `vit_fps` frames so `t > 1`; the spatial grid is the `smart_resize` of the output H/W.
    #[test]
    fn gen_target_grid_image_vs_video() {
        let img = gen_target_grid(480, 832, 1, 16);
        assert_eq!(img[0], 1, "image target is single-frame");
        assert_eq!(
            [img[1], img[2]],
            [12, 20],
            "480x832 → 12x20 merged-patch grid"
        );
        let vid = gen_target_grid(480, 832, 81, 16);
        assert!(vid[0] > 1, "video target spans multiple temporal patches");
        assert_eq!([vid[1], vid[2]], [12, 20], "same spatial grid as the image");
    }

    /// The seeded reveal permutation is deterministic for a seed and a valid permutation of `[0, n)`.
    #[test]
    fn seeded_permutation_is_a_permutation() {
        let n = 60;
        let a = seeded_permutation(n, 42).unwrap();
        let b = seeded_permutation(n, 42).unwrap();
        assert_eq!(a, b, "deterministic for a fixed seed");
        let c = seeded_permutation(n, 7).unwrap();
        assert_ne!(a, c, "different seeds → different order");
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>(), "covers [0, n) once");
    }

    /// Per-step FM noise: one tensor per planning step, each `[revealed, in_channels]`.
    #[test]
    fn step_noise_shapes_match_schedule() {
        let n = 60;
        let steps = 25;
        let order = seeded_permutation(n, 42).unwrap();
        let noise = seeded_step_noise(n, steps, &order, 3584, 42).unwrap();
        assert_eq!(noise.len(), steps);
        let schedule = mar_schedule(n, steps, &order);
        for (s, arr) in noise.iter().enumerate() {
            let np = (schedule[s].len() as i32).max(1);
            assert_eq!(arr.shape(), &[np, 3584], "step {s} noise shape");
        }
    }

    /// sc-22738 — the conditioning phase opens **before the planner load**, on the production
    /// `Generator::generate` entry point, for both the still and the video route.
    ///
    /// Bernini used to emit no `Progress::Loading(_)` at all: the first event a caller saw was the
    /// MAR loop's `Progress::Step`, which fires only once the ~15 GB planner is already resident,
    /// so the conditioning phase its memory contract declares had no observable start. Driving the
    /// registered generator off [`weightless_snapshot_root`] pins exactly that ordering — the
    /// boundary is recorded, then the planner load fails because there are no weights. Deleting
    /// the emit, or moving it below the load, leaves this with an empty log.
    ///
    /// The renderer boundary cannot be reached without the ~56 GB dual-expert stack; it is asserted
    /// in `tests/conformance.rs`, with the rest of the real-weight progress contract.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn the_conditioning_phase_opens_before_the_planner_load_on_both_routes() {
        let root = weightless_snapshot_root();
        let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()));
        let generator = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .expect("weights-free load");

        for frames in [1u32, 49] {
            let req = GenerationRequest {
                prompt: "a cat walking across a sunny garden".into(),
                width: 256,
                height: 256,
                frames: Some(frames),
                steps: Some(1),
                ..Default::default()
            };
            let mut events: Vec<Progress> = Vec::new();
            let error = generator
                .generate(&req, &mut |p| events.push(p))
                .expect_err("no weights: the planner load must fail");
            assert!(
                !matches!(error, mlx_gen::gen_core::Error::Unsupported(_)),
                "frames={frames}: the request must reach generate_impl, not bounce off validate: \
                 {error}"
            );
            assert_eq!(
                events.len(),
                1,
                "frames={frames}: expected exactly the conditioning boundary, got {events:?}"
            );
            assert!(
                matches!(events[0], Progress::Loading(LoadPhase::TextEncoder)),
                "frames={frames}: got {:?}",
                events[0]
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED bernini::tests::the_conditioning_phase_opens_before_the_planner_load_on_both_routes");
    }

    #[test]
    fn bernini_mlx_full_pre_load_plan_pins_mar_stages_branches_seeds_and_outputs() {
        let root = weightless_snapshot_root();
        let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();

        let still_req = GenerationRequest {
            prompt: "a portrait on film".into(),
            width: 512,
            height: 512,
            frames: Some(1),
            steps: Some(10),
            seed: Some(19),
            ..Default::default()
        };
        g.validate(&still_req).unwrap();
        let still_plan = build_bernini_render_plan(
            g.descriptor(),
            BerniniEntrypoint::Full,
            BerniniBackendKind::Mlx,
            BerniniKnobs::default().to_plan_knobs(),
            &still_req,
        )
        .unwrap();
        assert_eq!(still_plan.branch, BerniniCanonicalBranch::T2i);
        assert_eq!(still_plan.folded_progress_total, 25 + 10);
        assert_eq!(
            still_plan.output_contract,
            BerniniOutputContract::Images { expected_count: 1 }
        );
        assert_eq!(still_plan.stages.len(), 4);
        assert!(matches!(
            still_plan.stages[0],
            BerniniStageSpec::MarPlannerLoop {
                planning_steps: 25,
                ..
            }
        ));
        assert!(matches!(
            still_plan.stages[1],
            BerniniStageSpec::DropPlanner {
                flush_device_cache: true
            }
        ));
        assert!(matches!(
            still_plan.stages[2],
            BerniniStageSpec::DualWan22A14bExpertsHighToLow {
                boundary_timestep,
                omega_scale_once_on_low,
                ..
            } if boundary_timestep == 875.0 && omega_scale_once_on_low == 0.8
        ));
        assert_eq!(
            still_plan.seed_scheme.permutation_scheme,
            "mlx-random-key(seed+0x4da4)-argsort"
        );
        assert_eq!(
            still_plan.seed_scheme.planner_step_noise_scheme,
            "mlx-random-key(seed+0x9e37+step)-normal"
        );
        let decoded: BerniniRenderPlan =
            serde_json::from_str(&serde_json::to_string(&still_plan).unwrap()).unwrap();
        assert_eq!(decoded, still_plan);

        // `ads2v` video plan keeps `trained_sources = 3.0` and Video on `1+4*k` grid.
        let ads2v_req = GenerationRequest {
            prompt: "product reveal".into(),
            width: 512,
            height: 512,
            frames: Some(9),
            fps: Some(16),
            video_mode: Some("ads2v".into()),
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 4,
                    height: 4,
                    pixels: vec![0; 48],
                },
                strength: None,
            }],
            ..Default::default()
        };
        g.validate(&ads2v_req).unwrap();
        let ads2v_plan = build_bernini_render_plan(
            g.descriptor(),
            BerniniEntrypoint::Full,
            BerniniBackendKind::Mlx,
            BerniniKnobs::default().to_plan_knobs(),
            &ads2v_req,
        )
        .unwrap();
        assert_eq!(ads2v_plan.branch, BerniniCanonicalBranch::Ads2v);
        assert_eq!(ads2v_plan.trained_sources, 3.0);
        assert_eq!(
            ads2v_plan.output_contract,
            BerniniOutputContract::Video {
                fps: 16,
                latent_frames: 3
            }
        );
        assert!(g.validate(&GenerationRequest::default()).is_err());
    }

    #[test]
    fn bernini_mlx_seed_schemes_match_0x4da4_and_0x9e37_directly() {
        let seed = 123u64;
        let n = 12i32;
        let order = seeded_permutation(n, seed).unwrap();

        let key = random::key(seed.wrapping_add(0x4d_a4)).unwrap();
        let vals = random::normal::<f32>(&[n], None, None, Some(&key))
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        let mut expected_order: Vec<i32> = (0..n).collect();
        expected_order.sort_by(|&a, &b| vals[a as usize].total_cmp(&vals[b as usize]));
        assert_eq!(order, expected_order);

        let noise = seeded_step_noise(n, 4, &order, 8, seed).unwrap();
        let schedule = mar_schedule(n, 4, &order);
        for (s, revealed) in schedule.iter().enumerate() {
            let np = (revealed.len() as i32).max(1);
            let k_s = random::key(seed.wrapping_add(0x9e_37).wrapping_add(s as u64)).unwrap();
            let want = random::normal::<f32>(&[np, 8], None, None, Some(&k_s)).unwrap();
            mlx_rs::transforms::eval([&noise[s], &want]).unwrap();
            assert_eq!(noise[s].as_slice::<f32>(), want.as_slice::<f32>());
        }
    }
}
