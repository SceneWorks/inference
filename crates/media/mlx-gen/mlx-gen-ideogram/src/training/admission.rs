//! Request admission precedes the first device weight load. Cache sizes follow the actual
//! framed text, original reference geometry and target-cache setting. The DiT stays fully
//! resident even when autograd checkpoints its blocks.
use super::*;
use crate::config::{Ideogram4DitConfig, Ideogram4TextEncoderConfig};
use mlx_gen::train::h3_image::{train_step_bytes, DitGeometry, DitWeightBytes, TrainStepShape};

fn dimensions(path: &Path) -> Result<(u64, u32, u32)> {
    let (w, h) = image::image_dimensions(path)
        .map_err(|e| Error::Msg(format!("reading {} dimensions: {e}", path.display())))?;
    Ok((u64::from(w) * u64::from(h), w, h))
}

#[derive(Default)]
struct Shape {
    text_total: u64,
    text_max: u64,
    ref_rows: u64,
    conditioning_max: u64,
    pixels_max: u64,
    source_pixels_max: u64,
}

pub(super) fn check(
    snapshot: &DevSnapshot,
    req: &TrainingRequest,
    plan: &contract::TrainingPlan,
    texts: &[Vec<i32>],
    previews: &[(String, Vec<i32>)],
    empty: usize,
) -> Result<()> {
    let mut shape = Shape::default();
    for count in texts
        .iter()
        .map(Vec::len)
        .chain(previews.iter().map(|(_, ids)| ids.len()))
        .chain([empty])
    {
        shape.text_total = shape.text_total.saturating_add(count as u64);
        shape.text_max = shape.text_max.max(count as u64);
    }
    shape.conditioning_max = empty as u64;
    let mut preview_refs = 0;
    for (i, (text, item)) in texts.iter().zip(&req.items).enumerate() {
        req.cancel.check_or(|| Error::Canceled)?;
        let (area, _, _) = dimensions(&item.image_path)?;
        shape.source_pixels_max = shape.source_pixels_max.max(area);
        let mut rows = 0;
        if let Some(path) = item.reference_image_paths.first() {
            let (area, w, h) = dimensions(path)?;
            shape.source_pixels_max = shape.source_pixels_max.max(area);
            let geometry = family::plan_geometry((0, 0), &[(w, h)])?;
            let (w, h) = geometry.generation_size;
            let area = u64::from(w) * u64::from(h);
            shape.pixels_max = shape.pixels_max.max(area);
            rows = geometry.reference_tokens as u64;
            plan.recipe
                .conditioning_padding(text.len(), rows as usize)?;
            shape.ref_rows = shape.ref_rows.saturating_add(rows);
        }
        if i == 0 {
            preview_refs = rows;
        }
        shape.conditioning_max = shape.conditioning_max.max(text.len() as u64 + rows);
    }
    let preview_rows = previews
        .iter()
        .map(|(_, ids)| ids.len() as u64 + preview_refs)
        .max();
    let phases = estimate(req, plan, snapshot.footprint()?, shape, preview_rows)?;
    let limit = mlx_rs::memory::get_memory_limit() as u64;
    let total = mlx_gen::memory::recommended_working_set_bytes()
        .map_or(limit, |recommended| recommended.min(limit));
    let mut budget = mlx_gen::memory::training_budget(total);
    budget.committed_bytes = mlx_rs::memory::get_active_memory() as u64;
    let (phase, bytes) = phases.into_iter().max_by_key(|(_, bytes)| *bytes).unwrap();
    if !budget.fits(bytes) {
        return Err(Error::Unsupported(format!(
            "Dev training needs an estimated {bytes} additional bytes in {phase}; the available MLX budget is {} bytes", budget.effective_bytes()
        )));
    }
    Ok(())
}

fn estimate(
    req: &TrainingRequest,
    plan: &contract::TrainingPlan,
    footprint: gen_core::PerComponentBytes,
    shape: Shape,
    preview_rows: Option<u64>,
) -> Result<[(&'static str, u64); 4]> {
    let cfg = &req.config;
    let dit = Ideogram4DitConfig::v4();
    let text = Ideogram4TextEncoderConfig::qwen3_vl_8b();
    let target_pixels = u64::from(cfg.resolution).pow(2);
    let image_rows = target_pixels / u64::from(family::OUTPUT_GRID).pow(2);
    let rows = image_rows + shape.conditioning_max;
    let geometry = DitGeometry {
        layers: dit.num_layers as u64,
        hidden: dit.emb_dim as u64,
        heads: dit.num_heads as u64,
        head_dim: dit.head_dim as u64,
        ffn: dit.mlp_dim as u64,
        patch_dim: dit.in_channels as u64,
    };
    // Bound shared envelope arithmetic before passing it native sequence dimensions.
    rows.checked_mul(rows)
        .and_then(|n| n.checked_mul(geometry.heads * (geometry.layers + 8) * 4))
        .ok_or_else(|| {
            Error::Unsupported(
                "Dev training attention allocation overflows native memory size".into(),
            )
        })?;
    let factors = plan
        .targets
        .iter()
        .map(|t| (t.input + t.output) as u64)
        .sum::<u64>()
        * u64::from(cfg.rank);
    let step = train_step_bytes(
        &geometry,
        &DitWeightBytes {
            trunk: footprint.dit,
            ..Default::default()
        },
        &TrainStepShape {
            text_rows: shape.conditioning_max,
            reference_rows: 0,
            image_rows,
            width: 2,
            trainable_elements: factors,
            // AdamW's two moments, optimizer intermediates and the optional persistent EMA.
            optimizer_state_per_element: 4 + u64::from(plan.recipe.ema_decay.is_some()),
            checkpointed: cfg.gradient_checkpointing,
            resident_blocks: true,
            // Composable autograd does not evaluate and discard query tiles during the trace.
            attention_heads_per_chunk: geometry.heads,
            refiner_layers: 0,
            lokr_delta_block_max: 0,
            lokr_delta_total: 0,
        },
    );
    let text_cache = shape
        .text_total
        .saturating_mul(dit.llm_features_dim as u64 * 4);
    let latent_cache =
        shape
            .ref_rows
            .saturating_mul(512 * 4)
            .saturating_add(if cfg.cache_latents {
                image_rows
                    .saturating_mul(req.items.len() as u64)
                    .saturating_mul(geometry.patch_dim * 4)
            } else {
                0
            });
    let cache = text_cache.saturating_add(latent_cache);
    let text_work = shape
        .text_max
        .saturating_mul((dit.llm_features_dim as u64 + 3 * text.intermediate_size as u64) * 4)
        .saturating_add(
            shape
                .text_max
                .pow(2)
                .saturating_mul(text.num_heads as u64 * 4),
        );
    // The VAE holds full-resolution residual, assembled output, normalization operands and
    // convolution work. Above 1024² it limits convolutions to 512px halo tiles.
    let codec_work = |pixels: u64| {
        let conv_pixels = if pixels > 1024 * 1024 {
            u64::from(crate::memory_strategy::DECODE_TILE_EDGE + 2).pow(2)
        } else {
            pixels
        };
        pixels
            .saturating_mul(128 * 8)
            .saturating_add(conv_pixels.saturating_mul(128 * 2 * 16))
    };
    let codec = footprint
        .vae
        .saturating_add(codec_work(target_pixels.max(shape.pixels_max)))
        .saturating_add(shape.source_pixels_max.saturating_mul(16));
    let preparation = cache.saturating_add(codec);
    // PEFT explicitly promotes the input and performs both matmuls/sums in FP32, in addition
    // to the frozen BF16 block saved by train_step_bytes. Each resident block keeps these for
    // backward; checkpointing reconstructs them in one block at a time.
    let mut layers = vec![0u64; geometry.layers as usize];
    let mut global = 0u64;
    for target in &plan.targets {
        let elements_per_row = (target.input + target.output) as u64 + u64::from(cfg.rank);
        let bytes_per_row = elements_per_row * 4;
        if let Some((layer, _)) = step::block_leaf(target) {
            layers[layer] = layers[layer].saturating_add(rows.saturating_mul(bytes_per_row));
        } else {
            let target_rows = match target.path.as_str() {
                "llm_cond_proj" => shape.text_max,
                "ref_latent_proj" => shape.conditioning_max,
                "input_proj" | "final_layer.linear" => image_rows,
                _ => 1, // the global timestep and AdaLN projections each see a single row
            };
            global = global.saturating_add(target_rows.saturating_mul(bytes_per_row));
        }
    }
    let promoted = if cfg.gradient_checkpointing {
        layers.into_iter().max().unwrap_or(0)
    } else {
        layers.into_iter().fold(0u64, u64::saturating_add)
    }
    .saturating_add(global);
    let mut training = cache.saturating_add(step.total()).saturating_add(promoted);
    if !cfg.cache_latents {
        training = training.saturating_add(footprint.vae).max(
            preparation
                .saturating_add(footprint.dit)
                .saturating_add(step.adapter_state),
        );
    }
    let preview = preview_rows.map_or(0, |cond| {
        let seq = image_rows + cond;
        // Preview shares the resident DiT and adapter state; VAE encoding/decoding and DiT
        // activations are sequential within the render. A guided preview keeps both prompt bundles.
        let dit_work = seq
            .saturating_mul(geometry.hidden * 2 * 20 + geometry.ffn * 2 * 4)
            .saturating_add(
                (geometry.heads.saturating_mul(seq.saturating_mul(seq)))
                    .min(mlx_gen::attention::CONSTRAINED_ATTN_SCORES_BUDGET)
                    .saturating_mul(6),
            );
        cache
            .saturating_add(footprint.dit)
            .saturating_add(step.adapter_state)
            .saturating_add(footprint.vae)
            .saturating_add(dit_work.max(codec_work(target_pixels.max(shape.pixels_max))))
    });
    Ok([
        (
            "text encoding",
            footprint
                .text_encoder
                .saturating_add(text_cache)
                .saturating_add(text_work),
        ),
        ("VAE encoding", preparation),
        ("backward and optimizer update", training),
        ("preview", preview),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn whole_dit_optimizer_and_cache_are_charged_across_their_actual_phases() {
        let mut req = TrainingRequest {
            items: vec![gen_core::TrainingItem::captioned(
                "target".into(),
                "caption".into(),
            )],
            config: contract::default_training_config(),
            output_dir: "unused".into(),
            file_name: "adapter.safetensors".into(),
            trigger_words: vec![],
            cancel: Default::default(),
        };
        let plan = contract::validate_request("mlx", &req).unwrap();
        let facts = gen_core::PerComponentBytes {
            text_encoder: 8 << 30,
            dit: 18 << 30,
            vae: 1 << 28,
        };
        let shape = || Shape {
            text_total: 80,
            text_max: 40,
            conditioning_max: 40,
            ..Default::default()
        };
        let before = estimate(&req, &plan, facts, shape(), None).unwrap();
        // Official 238 projection A/B count at rank 256, FP32. AdamW, gradients, EMA and
        // accumulation coexist with the frozen DiT even under autograd checkpointing.
        assert!(before[2].1 >= facts.dit + 3_048_210_432 * 6);
        assert!(before[0].1 >= facts.text_encoder + 80 * 53248 * 4);
        req.config.gradient_checkpointing = false;
        let after = estimate(&req, &plan, facts, shape(), Some(40)).unwrap();
        assert!(after[2].1 > before[2].1);
        assert!(after[3].1 > facts.dit + facts.vae);
    }
}
