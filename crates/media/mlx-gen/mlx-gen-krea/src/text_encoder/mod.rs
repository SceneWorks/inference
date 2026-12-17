//! Krea 2's **Qwen3-VL-4B-Instruct** condition encoder (text path only — the vision tower is unused
//! for text-to-image). A 36-layer decoder-only LM; the hidden states at the 12 evenly-spaced indices
//! `text_encoder_select_layers = [2,5,…,35]` are **stacked** (not aggregated here) into
//! `[B, L, 12, 2560]` — the exact contract the DiT's `TextFusionTransformer` consumes (sc-7568). The
//! learned aggregation lives in the DiT, NOT here: this module just runs Qwen3-VL-4B and collects the
//! 12 layers.
//!
//! Mirrors the `mlx-gen-ideogram` / `mlx-gen-flux2` Qwen3 assembly over the shared `mlx-gen` core
//! primitives (`TextRope`, `TokenEmbedding`, `AdaptableLinear`, `rms_norm`, masked SDPA). GQA
//! (32 query / 8 kv heads), bias-less q/k/v/o, **per-head q/k RMSNorm**, HF half-split RoPE
//! (θ = 5e6), SwiGLU MLP, pre-norm residual blocks, causal mask. The text-only path uses plain 1-D
//! RoPE: Qwen3-VL's interleaved MRoPE sections all index the same sequential text position when there
//! are no image tokens, so it reduces exactly to standard RoPE. Weights live under `language_model.*`.

pub mod encoder;
pub mod tokenizer;

pub use encoder::KreaTextEncoder;
pub use tokenizer::KreaTokenizer;

use std::path::Path;

use mlx_rs::Array;

use mlx_gen::media::Image;
use mlx_gen::{Error, Result};
use mlx_llm::core_llm::vision_preprocess::{Qwen35ImageProcessor, ResampleFilter};
use mlx_llm::models::{Qwen3VLVisionConfig as VisionConfig, Qwen3VLVisionModel as VisionTower};

/// The Krea 2 Qwen3-VL-**4B** vision-tower config (epic 10871 P2.1, sc-10879), read from the real
/// `text_encoder/config.json` `vision_config` (sc-10875): a narrower/shallower trunk than boogu's 8B
/// (`hidden 1024` vs 1152, `depth 24` vs 27) projecting to the 4B LM width (`out_hidden 2560`), with
/// deepstack taps at `[5,11,17]` (vs boogu's `[8,16,24]`). Feeds the shared `mlx_llm::models::Qwen3VLVisionModel`
/// so the parity-critical tower is not duplicated. `out_hidden_size` MUST equal the LM `hidden_size`
/// (2560) so the merged image embeds splice straight into the token stream.
pub fn krea_vision_config() -> VisionConfig {
    let contract = crate::model::VISION_ENCODER_CONTRACT;
    VisionConfig {
        hidden_size: contract.hidden_size as i32,
        num_heads: contract.num_attention_heads as i32,
        intermediate_size: contract.intermediate_size as i32,
        depth: contract.num_hidden_layers,
        out_hidden_size: contract.output_width as i32,
        norm_eps: contract.normalization_eps.get() as f32,
        rope_theta: contract.rope_theta.get() as f32,
        patch_size: contract.patch_size as i32,
        temporal_patch_size: contract.temporal_patch_size as i32,
        spatial_merge_size: contract.spatial_merge_size as i32,
        in_channels: contract.in_channels as i32,
        num_position_embeddings: contract
            .num_position_embeddings
            .expect("Qwen3-VL contract requires learned position embeddings")
            as i32,
        deepstack_visual_indexes: contract.deepstack_visual_indexes.to_vec(),
    }
}

/// The vision-tower output for a grounded edit, computed ONCE per request and reused across the
/// positive/negative CFG branches (F-073): per-reference merged image embeds `[nⱼ, hidden]`, the
/// deepstack features (one stack per reference), the `[t, h, w]` patch grids, and the merged-token
/// counts that drive the chat template. The vision forward is the expensive, text-independent half of
/// the grounded encode — only the instruction text differs between pos and neg, so running the tower
/// twice was pure waste.
pub struct GroundedVision {
    pub embeds: Vec<Array>,
    pub deepstack: Vec<Vec<Array>>,
    pub grids: Vec<[i32; 3]>,
    pub counts: Vec<usize>,
}

/// Run the Qwen3-VL [`VisionTower`] over EVERY edit source (epic 10871 P1.3/P2.3, F-071) — preprocess
/// each reference (its own smart-resize / grid), forward it through the tower, and collect the per-image
/// embeds / deepstack / grid + merged-token count. Split out from [`encode_grounded_from_vision`] so a
/// CFG edit runs the tower ONCE and grounds both the positive and negative instruction on the shared
/// output (F-073). At least one source is required.
pub fn run_vision(vision: &VisionTower, sources: &[&Image]) -> Result<GroundedVision> {
    if sources.is_empty() {
        return Err(Error::Msg(
            "krea grounded: at least one source image is required".into(),
        ));
    }
    let processor = edit_image_processor();
    let mut embeds = Vec::with_capacity(sources.len());
    let mut deepstack = Vec::with_capacity(sources.len());
    let mut grids = Vec::with_capacity(sources.len());
    let mut counts = Vec::with_capacity(sources.len());
    for &src in sources {
        let (rows, img_grids) = processor
            .image_patches(&src.pixels, src.width as usize, src.height as usize)
            .map_err(|e| Error::Msg(format!("krea grounded: {e}")))?;
        let grid = img_grids[0];
        let pixels = Array::from_slice(&rows.values, &[rows.rows as i32, rows.features as i32]);
        // Merged image embeds `[nⱼ, hidden]` + deepstack (one per `deepstack_visual_indexes` entry).
        let out = vision
            .forward_with_deepstack(&pixels, &[grid])
            .map_err(Error::from)?;
        counts.push(out.pooler_output.shape()[0] as usize);
        embeds.push(out.pooler_output);
        deepstack.push(out.deepstack_features);
        grids.push(grid);
    }
    Ok(GroundedVision {
        embeds,
        deepstack,
        grids,
        counts,
    })
}

/// The image processor every edit source is preprocessed with.
fn edit_image_processor() -> Qwen35ImageProcessor {
    Qwen35ImageProcessor::default().with_resample(ResampleFilter::CatmullRom)
}

/// Merged vision tokens (`<|image_pad|>` placeholders) the grounded edit emits for a `width` x
/// `height` source, without its pixels: the patch grid of [`run_vision`]'s smart-resize, merged by
/// the tower's `spatial_merge_size` (the row count of the tower's `pooler_output`).
pub fn reference_vision_tokens(width: usize, height: usize) -> Result<usize> {
    let processor = edit_image_processor();
    let (resized_h, resized_w) = processor
        .smart_resize(height, width)
        .map_err(|e| Error::Msg(format!("krea grounded: {e}")))?;
    let cell = processor.patch_size * krea_vision_config().spatial_merge_size as usize;
    Ok((resized_h / cell) * (resized_w / cell))
}

/// Build the DiT-consumable grounded `context` `[1, s - prefix_tokens, num_select, hidden]` for one
/// `instruction`, reusing a pre-computed [`GroundedVision`] (epic 10871 P2.3, F-071/F-073): render the
/// chat template with one `<|image_pad|>` block per reference (`counts`), then run the multi-image
/// [`KreaTextEncoder::forward_with_images`] so BOTH edit sources reach the grounded encode. Used
/// downstream with `mask = None`, exactly like the text-only [`KreaTextEncoder::forward`] output.
pub fn encode_grounded_from_vision(
    gv: &GroundedVision,
    tok: &KreaTokenizer,
    te: &KreaTextEncoder,
    instruction: &str,
) -> Result<Array> {
    let (ids, mask) = tok.encode_with_images(instruction, &gv.counts)?;
    te.forward_with_images(&ids, &mask, &gv.embeds, &gv.deepstack, &gv.grids)
}

/// Image-grounded (edit) condition encoding for one or more references (epic 10871 P2.1, F-071): the
/// full orchestration behind the Qwen3-VL "dual conditioning" text half — run the [`VisionTower`] over
/// every source, build the grounded template ids (`<|image_pad|>`×merged-count per image), and run
/// [`KreaTextEncoder::forward_with_images`]. Returns the DiT-consumable `context`
/// `[1, s - prefix_tokens, num_select, hidden]`. Mirrors boogu's `encode_image_instruction`. Callers
/// that build both a positive and a negative grounded context should instead call [`run_vision`] once
/// and [`encode_grounded_from_vision`] per instruction to avoid a redundant tower forward (F-073).
pub fn encode_grounded(
    vision: &VisionTower,
    tok: &KreaTokenizer,
    te: &KreaTextEncoder,
    sources: &[&Image],
    instruction: &str,
) -> Result<Array> {
    let gv = run_vision(vision, sources)?;
    encode_grounded_from_vision(&gv, tok, te, instruction)
}

/// Qwen3-VL-4B text-tower architecture (verified from the published `text_encoder/config.json`:
/// `qwen3_vl_text`, hidden 2560, 36 layers, GQA 32/8, head_dim 128, FFN 9728, eps 1e-6) + the Krea
/// conditioning policy (which hidden-state layers to stack, how many template-prefix tokens to drop).
#[derive(Debug, Clone, PartialEq)]
pub struct KreaTeConfig {
    pub hidden_size: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub intermediate_size: i32,
    pub rms_norm_eps: f32,
    /// `rope_theta` is null in the published `text_config`; the effective default for `qwen3_vl_text`
    /// is **5e6** (the `rope_parameters.rope_theta` transformers fills in).
    pub rope_theta: f32,
    /// HF `output_hidden_states` indices the pipeline stacks (`model_index.json`
    /// `text_encoder_select_layers`): `hidden_states[i]` = the LM state after running `i` layers.
    pub select_hidden: Vec<usize>,
    /// Leading template-prefix tokens dropped from the conditioning (`Qwen3VLConditioner`'s
    /// `prompt_template_encode_start_idx`); the system-instruction prefix tokenizes to this many.
    pub prefix_tokens: usize,
    /// The `<|image_pad|>` token id — the placeholder positions the image-grounded path (epic 10871 P2)
    /// replaces with vision-tower features. Qwen3-VL's `image_token_id` = 151655.
    pub image_token_id: i32,
    /// Qwen3-VL interleaved-MRoPE section widths `[T, H, W]` over `head_dim/2` (`text_config
    /// .rope_parameters.mrope_section`); summing to `head_dim/2 = 64`. Plain 1-D RoPE for a text-only
    /// prompt reduces to `[64,0,0]` (all axes index the same sequential position); with image tokens the
    /// H/W sections carry the 2-D grid position (see the encoder's grounded forward).
    pub mrope_section: [i32; 3],
}

impl KreaTeConfig {
    pub fn qwen3_vl_4b() -> Self {
        Self {
            hidden_size: 2560,
            num_layers: 36,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            intermediate_size: 9728,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            select_hidden: vec![2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35],
            prefix_tokens: 34,
            image_token_id: 151655,
            mrope_section: [24, 20, 20],
        }
    }

    /// Parse `<root>/text_encoder/config.json` (`text_config`) + `<root>/model_index.json`
    /// (`text_encoder_select_layers`). Architecture scalars are required; only the published
    /// checkpoint's explicitly-null rope-theta keeps the Qwen3-VL default.
    pub fn from_snapshot(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        let path = root.join("text_encoder").join("config.json");
        let text = mlx_gen::gen_core::__model_input_choose!(
            std::fs::read_to_string(&path),
            mlx_gen::gen_core::model_input_proof::read_configuration_to_string_for(
                &path,
                "mlx-gen-krea::text_encoder::KreaTeConfig::from_snapshot/architecture",
            )
        )
        .map_err(|e| Error::Msg(format!("krea te: read {}: {e}", path.display())))?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| Error::Msg(format!("krea te: parse {}: {e}", path.display())))?;
        let tc = v.get("text_config").unwrap_or(&v);
        let d = Self::qwen3_vl_4b();
        let required_i32 = |k: &str| -> Result<i32> {
            tc.get(k)
                .and_then(serde_json::Value::as_i64)
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    Error::Msg(format!(
                        "krea te: {} missing required integer {k}",
                        path.display()
                    ))
                })
        };
        let required_f32 = |k: &str| -> Result<f32> {
            tc.get(k)
                .and_then(serde_json::Value::as_f64)
                .map(|n| n as f32)
                .ok_or_else(|| {
                    Error::Msg(format!(
                        "krea te: {} missing required number {k}",
                        path.display()
                    ))
                })
        };

        let mut cfg = Self {
            hidden_size: required_i32("hidden_size")?,
            num_layers: required_i32("num_hidden_layers")?,
            num_heads: required_i32("num_attention_heads")?,
            num_kv_heads: required_i32("num_key_value_heads")?,
            head_dim: required_i32("head_dim")?,
            intermediate_size: required_i32("intermediate_size")?,
            rms_norm_eps: required_f32("rms_norm_eps")?,
            // `text_config.rope_theta` is null on disk; honor `rope_parameters`/`rope_scaling` if set,
            // else the qwen3_vl_text default (5e6).
            rope_theta: tc
                .get("rope_parameters")
                .or_else(|| tc.get("rope_scaling"))
                .and_then(|r| r.get("rope_theta"))
                .or_else(|| tc.get("rope_theta"))
                .and_then(serde_json::Value::as_f64)
                .map(|n| n as f32)
                .unwrap_or(d.rope_theta),
            select_hidden: d.select_hidden.clone(),
            prefix_tokens: d.prefix_tokens,
            // `image_token_id` is top-level (not under `text_config`); `mrope_section` lives in
            // `text_config.rope_parameters` (or the legacy `rope_scaling`). Fall back to the 4B defaults.
            image_token_id: v
                .get("image_token_id")
                .and_then(serde_json::Value::as_i64)
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    Error::Msg(format!(
                        "krea te: {} missing required integer image_token_id",
                        path.display()
                    ))
                })?,
            mrope_section: tc
                .get("rope_parameters")
                .or_else(|| tc.get("rope_scaling"))
                .and_then(|r| r.get("mrope_section"))
                .and_then(|a| a.as_array())
                .and_then(|a| {
                    let sec: Vec<i32> = a
                        .iter()
                        .filter_map(|x| x.as_i64().map(|n| n as i32))
                        .collect();
                    <[i32; 3]>::try_from(sec).ok()
                })
                .ok_or_else(|| {
                    Error::Msg(format!(
                        "krea te: {} missing required three-value mrope_section",
                        path.display()
                    ))
                })?,
        };

        // `text_encoder_select_layers` lives in the pipeline manifest.
        if let Ok(t) = mlx_gen::gen_core::__model_input_choose!(
            std::fs::read_to_string(root.join("model_index.json")),
            mlx_gen::gen_core::model_input_proof::read_configuration_to_string_for(
                root.join("model_index.json"),
                "mlx-gen-krea::text_encoder::KreaTeConfig::from_snapshot/select_layers_manifest",
            )
        ) {
            if let Ok(mv) = serde_json::from_str::<serde_json::Value>(&t) {
                if let Some(arr) = mv
                    .get("text_encoder_select_layers")
                    .and_then(|a| a.as_array())
                {
                    let sel: Vec<usize> = arr
                        .iter()
                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                        .collect();
                    if !sel.is_empty() {
                        cfg.select_hidden = sel;
                    }
                }
            }
        }
        Ok(cfg)
    }
}

#[cfg(test)]
mod vision_contract_tests {
    #[test]
    fn runtime_vision_config_consumes_the_provider_behavior_contract() {
        let config = super::krea_vision_config();
        let contract = crate::model::VISION_ENCODER_CONTRACT;
        assert_eq!(config.rope_theta, contract.rope_theta.get() as f32);
        assert_eq!(config.norm_eps, contract.normalization_eps.get() as f32);
    }

    #[test]
    fn reference_vision_tokens_follow_the_preprocess_grid() {
        use super::{edit_image_processor, krea_vision_config, reference_vision_tokens};
        assert_eq!(reference_vision_tokens(2048, 2048).unwrap(), 4096);
        assert_eq!(reference_vision_tokens(1024, 1024).unwrap(), 1024);
        assert_eq!(reference_vision_tokens(512, 512).unwrap(), 256);
        let merge = krea_vision_config().spatial_merge_size;
        // Off-grid, upscaled and wide sources: the count is the merged grid the preprocess returns.
        for (width, height) in [(1000, 700), (96, 64), (3000, 200)] {
            let pixels = vec![0u8; width * height * 3];
            let (_, grids) = edit_image_processor()
                .image_patches(&pixels, width, height)
                .unwrap();
            let [t, h, w] = grids[0];
            assert_eq!(
                reference_vision_tokens(width, height).unwrap(),
                (t * (h / merge) * (w / merge)) as usize,
                "{width}x{height}"
            );
        }
        assert!(reference_vision_tokens(0, 64).is_err());
    }
}
