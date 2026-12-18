//! Image-grounded Krea 2 editing uses the shared Qwen3-VL vision tower with
//! the 4B configuration and the `visual.*` tensors in its selected text encoder.

use std::path::Path;

use candle_gen::candle_core::{Device, Tensor};
use candle_gen::gen_core::WeightsSource;
use candle_gen::{CandleError, Result};
use candle_llm::models::qwen35_vision::Qwen35VisionWeights as VisionWeights;
pub use candle_llm::models::qwen35_vision::{
    Qwen35VisionConfig as VisionConfig, Qwen35VisionModel as VisionTower, VISION_DTYPE,
};

/// Preprocess one RGB8 image (HWC, `[0, 255]`) into `(pixel_values [seq, 1536], grid_thw [1, gh, gw])`
/// via the shared `core-llm` Qwen3.5/Qwen3-VL image processor.
pub fn preprocess_image(
    pixels_hwc: &[u8],
    height: usize,
    width: usize,
    device: &Device,
) -> Result<(Tensor, [i32; 3])> {
    let (rows, grids) = edit_image_processor()
        .image_patches(pixels_hwc, width, height)
        .map_err(|e| CandleError::Msg(e.to_string()))?;
    let tensor = Tensor::from_vec(rows.values, (rows.rows, rows.features), device)?;
    Ok((tensor, grids[0]))
}

/// The image processor every edit reference is preprocessed with.
fn edit_image_processor() -> candle_llm::image::Qwen35ImageProcessor {
    candle_llm::image::Qwen35ImageProcessor::default()
}

/// Merged vision tokens (`<|image_pad|>` placeholders) the grounded edit emits for a `width` x
/// `height` reference, without its pixels: the patch grid of [`preprocess_image`]'s smart-resize,
/// merged by the tower's `spatial_merge_size` ([`merged_token_count`]).
pub fn reference_vision_tokens(width: usize, height: usize) -> Result<usize> {
    let processor = edit_image_processor();
    let (resized_h, resized_w) = processor
        .smart_resize(height, width)
        .map_err(|e| CandleError::Msg(e.to_string()))?;
    let patch = processor.patch_size;
    Ok(merged_token_count(
        [1, (resized_h / patch) as i32, (resized_w / patch) as i32],
        krea_vision_config().spatial_merge_size,
    ))
}

/// Standard Qwen3-VL vision/image token ids (shared across Qwen3-VL checkpoints; confirmed for Krea in
/// sc-10875): the `<|image_pad|>` placeholder the merged vision embeds are spliced over.
pub const IMAGE_TOKEN_ID: u32 = 151655;
/// `<|vision_start|>` — opens a reference image's vision block in the edit template.
pub const VISION_START_ID: u32 = 151652;
/// `<|vision_end|>` — closes it.
pub const VISION_END_ID: u32 = 151653;

/// Krea 2 Raw's Qwen3-VL-**4B** `vision_config` (verbatim from the real `text_encoder/config.json`,
/// sc-10875). Distinct from the reference [`VisionConfig::qwen3_vl`] (8B) in exactly four fields: `hidden_size`
/// 1024 (vs 1152), `depth` 24 (vs 27), `out_hidden_size` 2560 (vs 4096), `deepstack_visual_indexes`
/// `[5, 11, 17]` (vs `[8, 16, 24]`). Everything else (heads 16, patch 16, merge 2, temporal 2,
/// position-embeddings 2304, in-channels 3) matches.
pub fn krea_vision_config() -> VisionConfig {
    let contract = crate::VISION_ENCODER_CONTRACT;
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

/// Open the vision tower from the validated Krea text-encoder source. Only the
/// `visual.*` tensors are materialized, at the shared tower's compute precision.
pub fn load_vision_tower(root: impl AsRef<Path>, device: &Device) -> Result<VisionTower> {
    let root = root.as_ref();
    let selected = crate::ENCODER_CONTRACT
        .validate_source_against_base(&WeightsSource::Dir(root.join("text_encoder")), root)
        .map_err(candle_gen::CandleError::from)?;
    selected
        .validate_vision(&crate::VISION_ENCODER_CONTRACT, &crate::ENCODER_CONTRACT)
        .map_err(candle_gen::CandleError::from)?;
    selected.read_unchanged(|source| load_vision_tower_from_source(source, device))
}

pub(crate) fn load_vision_tower_from_source(
    source: &WeightsSource,
    device: &Device,
) -> Result<VisionTower> {
    let w = match source {
        WeightsSource::Dir(path) => VisionWeights::from_dir(path, device),
        WeightsSource::File(path) => VisionWeights::from_file(path, device),
    }
    .map_err(CandleError::from)?;
    VisionTower::from_mapped_weights(&w, "visual", krea_vision_config()).map_err(CandleError::from)
}

/// Preprocess one RGB8 image + run the tower → `(image_embeds [n, 2560], deepstack [3×[n, 2560]],
/// grid_thw [1, gh, gw])`. `n` = the merged token count `(gh/2)·(gw/2)` = the number of `<|image_pad|>`
/// placeholders the tokenizer must emit for this reference. All f32 (the DiT casts to bf16 downstream).
pub fn encode_image(
    tower: &VisionTower,
    pixels_hwc: &[u8],
    height: usize,
    width: usize,
    device: &Device,
) -> Result<(Tensor, Vec<Tensor>, [i32; 3])> {
    let (pixel_values, grid) = preprocess_image(pixels_hwc, height, width, device)?;
    let out = tower
        .forward_with_deepstack(&pixel_values, &[grid])
        .map_err(CandleError::from)?;
    Ok((out.pooler_output, out.deepstack_features, grid))
}

/// The number of merged vision tokens (`<|image_pad|>` placeholders) a `grid_thw` produces: `t · (h/m) ·
/// (w/m)` with merge `m = spatial_merge_size`.
pub fn merged_token_count(grid: [i32; 3], merge: i32) -> usize {
    (grid[0] * (grid[1] / merge) * (grid[2] / merge)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn krea_4b_config_matches_extracted_values() {
        let c = krea_vision_config();
        assert_eq!(c.hidden_size, 1024);
        assert_eq!(c.depth, 24);
        assert_eq!(c.num_heads, 16);
        assert_eq!(c.out_hidden_size, 2560);
        assert_eq!(c.deepstack_visual_indexes, vec![5, 11, 17]);
        assert_eq!(
            c.rope_theta as f64,
            crate::VISION_ENCODER_CONTRACT.rope_theta.get()
        );
        assert!(
            (c.norm_eps as f64 - crate::VISION_ENCODER_CONTRACT.normalization_eps.get()).abs()
                < 1e-12
        );
        // head_dim = 1024/16 = 64.
        assert_eq!(c.head_dim(), 64);
    }

    #[test]
    fn krea_4b_differs_from_qwen3_vl_8b_in_four_fields() {
        let k = krea_vision_config();
        let b = VisionConfig::qwen3_vl();
        assert_ne!(k.hidden_size, b.hidden_size);
        assert_ne!(k.depth, b.depth);
        assert_ne!(k.out_hidden_size, b.out_hidden_size);
        assert_ne!(k.deepstack_visual_indexes, b.deepstack_visual_indexes);
        // Shared geometry.
        assert_eq!(k.num_heads, b.num_heads);
        assert_eq!(k.patch_size, b.patch_size);
        assert_eq!(k.spatial_merge_size, b.spatial_merge_size);
        assert_eq!(k.num_position_embeddings, b.num_position_embeddings);
    }

    #[test]
    fn merged_token_count_is_grid_over_merge_squared() {
        // 512² → grid [1, 32, 32] → merged (32/2)·(32/2) = 256.
        assert_eq!(merged_token_count([1, 32, 32], 2), 256);
        assert_eq!(merged_token_count([1, 4, 2], 2), 2);
    }

    #[test]
    fn reference_vision_tokens_follow_the_preprocess_grid() {
        assert_eq!(reference_vision_tokens(2048, 2048).unwrap(), 4096);
        assert_eq!(reference_vision_tokens(1024, 1024).unwrap(), 1024);
        assert_eq!(reference_vision_tokens(512, 512).unwrap(), 256);
        let merge = krea_vision_config().spatial_merge_size;
        // Off-grid, upscaled and wide sources: the count is the grid the preprocess returns.
        for (width, height) in [(1000, 700), (96, 64), (3000, 200)] {
            let pixels = vec![0u8; width * height * 3];
            let (_, grids) = edit_image_processor()
                .image_patches(&pixels, width, height)
                .unwrap();
            assert_eq!(
                reference_vision_tokens(width, height).unwrap(),
                merged_token_count(grids[0], merge),
                "{width}x{height}"
            );
        }
        assert!(reference_vision_tokens(0, 64).is_err());
    }

    #[test]
    fn qwen3_vision_behavior_defaults_are_accepted_but_explicit_conflicts_fail() {
        let write_fixture = || {
            let fixture = tempfile::tempdir().unwrap();
            let component = fixture.path().join("text_encoder");
            gen_core_testkit::write_multimodal_encoder_contract_fixture(
                &component,
                crate::ENCODER_CONTRACT,
                crate::VISION_ENCODER_CONTRACT,
            )
            .unwrap();
            (fixture, component)
        };

        let (_fixture, component) = write_fixture();
        let config_path = component.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["vision_config"]
            .as_object_mut()
            .unwrap()
            .remove("rope_theta");
        config["vision_config"]
            .as_object_mut()
            .unwrap()
            .remove("layer_norm_eps");
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        crate::ENCODER_CONTRACT
            .validate_source(&WeightsSource::Dir(component))
            .unwrap()
            .validate_vision(&crate::VISION_ENCODER_CONTRACT, &crate::ENCODER_CONTRACT)
            .expect("omission must resolve to the exact Qwen3-VL runtime defaults");

        for (field, value) in [("rope_theta", 9_999.0), ("layer_norm_eps", 1e-5)] {
            let (_fixture, component) = write_fixture();
            let config_path = component.join("config.json");
            let mut config: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
            config["vision_config"][field] = serde_json::json!(value);
            std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
            let error = crate::ENCODER_CONTRACT
                .validate_source(&WeightsSource::Dir(component))
                .unwrap()
                .validate_vision(&crate::VISION_ENCODER_CONTRACT, &crate::ENCODER_CONTRACT)
                .unwrap_err()
                .to_string();
            assert!(error.contains(field), "{error}");
        }
    }
}
