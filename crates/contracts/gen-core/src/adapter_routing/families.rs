//! Pure-data family [`AdapterAliasTable`] definitions shared across MLX and Candle (`WGT-3`).
//!
//! Each family's external adapter dialects (PEFT/diffusers prefixes, Kohya flattened keys,
//! BFL/ComfyUI fused row-slices, and native→canonical renames) live here as declarative data so
//! both backends resolve the exact same aliases to canonical [`crate::weight_plan::WeightPlan`]
//! weight/module targets without per-family hand-written string parsers.

use crate::weight_plan::KeyMatcher;

use super::{AdapterAliasRule, AdapterAliasTable, AdapterRowSlice, FusedAdapterOutput};

/// Standard PEFT/diffusers wrapper prefixes stripped longest-first on DiT routes.
pub const STANDARD_DIT_PREFIXES: &[&str] = &[
    "base_model.model.transformer.",
    "base_model.model.diffusion_model.",
    "base_model.model.",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
];

/// Foreign text-encoder matchers rejected up front on denoiser-only adapter surfaces.
pub fn foreign_text_encoder_matchers() -> Vec<KeyMatcher> {
    vec![
        KeyMatcher::prefix("lora_te"),
        KeyMatcher::contains("text_encoder"),
    ]
}

/// Standard DiT alias table (PEFT prefixes + foreign text-encoder rejection + Kohya flattened
/// lookup prefixes such as `lora_transformer_` and/or `lora_unet_`).
///
/// Used by `z_image`, `qwen_image`, `qwen_image_2_1`, `iris`, `anima`, `chroma`, `ideogram`,
/// `scail2`, `moss_image`, `flux3`, and similar canonical-diffusers DiT families.
pub fn standard_dit_alias_table(
    table_id: impl Into<String>,
    kohya_prefixes: &[&str],
) -> AdapterAliasTable {
    let rules = kohya_prefixes
        .iter()
        .map(|&prefix| AdapterAliasRule::KohyaFlattened {
            prefix: prefix.to_string(),
            allow_original_sd_sdxl: false,
        })
        .collect();
    AdapterAliasTable::new(table_id)
        .with_strip_prefixes(STANDARD_DIT_PREFIXES.iter().copied())
        .with_reject_foreign(foreign_text_encoder_matchers())
        .with_rules(rules)
}

/// FLUX.1 canonical diffusers + BFL/ComfyUI fused→split alias table (`WGT-3`).
///
/// `ff_in` / `ff_out` parameterize the feed-forward leaf spelling (`"net.0.proj"` / `"net.2"` for
/// canonical diffusers/Candle, `"linear1"` / `"linear2"` for MLX's `FluxTransformer`); `dim` is
/// the FLUX.1 hidden dimension (`3072`) used to partition fused `single_blocks.{i}.linear1`
/// (`[DIM, DIM, DIM, 4*DIM]`).
pub fn flux1_bfl_alias_table(
    table_id: impl Into<String>,
    ff_in: &str,
    ff_out: &str,
    dim: usize,
) -> AdapterAliasTable {
    let single_dims = vec![dim, dim, dim, 4 * dim];
    let mut rules = Vec::new();

    // Double blocks: BFL/ComfyUI fused QKV (both kohya-flattened and dotted forms) + plain renames.
    for (stream, dst) in [
        ("img", ["to_q", "to_k", "to_v"]),
        ("txt", ["add_q_proj", "add_k_proj", "add_v_proj"]),
    ] {
        let outputs: Vec<FusedAdapterOutput> = (0..3)
            .map(|idx| {
                FusedAdapterOutput::sliced(
                    format!("transformer_blocks.{{i}}.attn.{}", dst[idx]),
                    AdapterRowSlice::EqualChunk {
                        count: 3,
                        index: idx,
                    },
                    Some(AdapterRowSlice::EqualChunkIfDivisible {
                        count: 3,
                        index: idx,
                    }),
                )
            })
            .collect();
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_double_blocks_{{i}}_{stream}_attn_qkv"),
            outputs: outputs.clone(),
        });
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("double_blocks.{{i}}.{stream}_attn.qkv"),
            outputs,
        });
    }

    for (flat_leaf, dotted_leaf, target_leaf) in [
        (
            "img_attn_proj",
            "img_attn.proj",
            "attn.to_out.0".to_string(),
        ),
        (
            "txt_attn_proj",
            "txt_attn.proj",
            "attn.to_add_out".to_string(),
        ),
        ("img_mlp_0", "img_mlp.0", format!("ff.{ff_in}")),
        ("img_mlp_2", "img_mlp.2", format!("ff.{ff_out}")),
        ("txt_mlp_0", "txt_mlp.0", format!("ff_context.{ff_in}")),
        ("txt_mlp_2", "txt_mlp.2", format!("ff_context.{ff_out}")),
        ("img_mod_lin", "img_mod.lin", "norm1.linear".to_string()),
        (
            "txt_mod_lin",
            "txt_mod.lin",
            "norm1_context.linear".to_string(),
        ),
    ] {
        let outputs = vec![FusedAdapterOutput::rename(format!(
            "transformer_blocks.{{i}}.{target_leaf}"
        ))];
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_double_blocks_{{i}}_{flat_leaf}"),
            outputs: outputs.clone(),
        });
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("double_blocks.{{i}}.{dotted_leaf}"),
            outputs,
        });
    }

    // Single blocks: fused `linear1` → 4-way split (`attn.to_{q,k,v}` + `proj_mlp`).
    let single_dst = ["attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp"];
    let single_outputs: Vec<FusedAdapterOutput> = (0..4)
        .map(|idx| {
            FusedAdapterOutput::sliced(
                format!("single_transformer_blocks.{{i}}.{}", single_dst[idx]),
                AdapterRowSlice::Dims {
                    dims: single_dims.clone(),
                    index: idx,
                },
                Some(AdapterRowSlice::EqualChunkIfDivisible {
                    count: 4,
                    index: idx,
                }),
            )
        })
        .collect();
    rules.push(AdapterAliasRule::IndexedBlockAlias {
        source_template: "lora_unet_single_blocks_{i}_linear1".into(),
        outputs: single_outputs.clone(),
    });
    rules.push(AdapterAliasRule::IndexedBlockAlias {
        source_template: "single_blocks.{i}.linear1".into(),
        outputs: single_outputs,
    });

    for (flat_leaf, dotted_leaf, target_leaf) in [
        ("linear2", "linear2", "proj_out"),
        ("modulation_lin", "modulation.lin", "norm.linear"),
    ] {
        let outputs = vec![FusedAdapterOutput::rename(format!(
            "single_transformer_blocks.{{i}}.{target_leaf}"
        ))];
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_single_blocks_{{i}}_{flat_leaf}"),
            outputs: outputs.clone(),
        });
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("single_blocks.{{i}}.{dotted_leaf}"),
            outputs,
        });
    }

    // Standard diffusers kohya fallback after BFL-specific patterns.
    rules.push(AdapterAliasRule::KohyaFlattened {
        prefix: "lora_unet_".into(),
        allow_original_sd_sdxl: false,
    });
    rules.push(AdapterAliasRule::KohyaFlattened {
        prefix: "lora_transformer_".into(),
        allow_original_sd_sdxl: false,
    });

    AdapterAliasTable::new(table_id)
        .with_strip_prefixes(STANDARD_DIT_PREFIXES.iter().copied())
        .with_reject_foreign(foreign_text_encoder_matchers())
        .with_rules(rules)
}

/// Canonical diffusers FLUX.1 alias table (`ff.net.0.proj` / `ff.net.2`, hidden dim 3072).
pub fn flux1_canonical_alias_table() -> AdapterAliasTable {
    flux1_bfl_alias_table("flux1-canonical-v1", "net.0.proj", "net.2", 3072)
}

/// MLX FLUX.1 alias table (`ff.linear1` / `ff.linear2`, hidden dim 3072).
pub fn flux1_mlx_alias_table() -> AdapterAliasTable {
    flux1_bfl_alias_table("flux1-mlx-v1", "linear1", "linear2", 3072)
}

/// FLUX.2 BFL/ComfyUI + diffusers alias table (`WGT-3`).
///
/// `attn_to_out` is `"to_out.0"` on canonical diffusers/Candle and `"to_out"` on MLX's
/// `Flux2Transformer`; `time_embed_prefix` is `"time_guidance_embed.timestep_embedder"` on
/// Candle and `"time_guidance_embed"` on MLX.
pub fn flux2_bfl_alias_table(
    table_id: impl Into<String>,
    attn_to_out: &str,
    time_embed_prefix: &str,
) -> AdapterAliasTable {
    let mut rules = Vec::new();

    // Globals.
    for (bfl, target) in [
        ("img_in", "x_embedder".to_string()),
        ("txt_in", "context_embedder".to_string()),
        ("time_in.in_layer", format!("{time_embed_prefix}.linear_1")),
        ("time_in.out_layer", format!("{time_embed_prefix}.linear_2")),
        (
            "double_stream_modulation_img.lin",
            "double_stream_modulation_img.linear".to_string(),
        ),
        (
            "double_stream_modulation_txt.lin",
            "double_stream_modulation_txt.linear".to_string(),
        ),
        (
            "single_stream_modulation.lin",
            "single_stream_modulation.linear".to_string(),
        ),
        ("final_layer.linear", "proj_out".to_string()),
    ] {
        rules.push(AdapterAliasRule::ReplaceExact {
            from: bfl.into(),
            to: target.clone(),
        });
        rules.push(AdapterAliasRule::ReplaceExact {
            from: format!("lora_unet_{}", bfl.replace('.', "_")),
            to: target,
        });
    }

    // Double blocks: fused qkv → split + renames.
    for (stream, dst) in [
        ("img", ["to_q", "to_k", "to_v"]),
        ("txt", ["add_q_proj", "add_k_proj", "add_v_proj"]),
    ] {
        let outputs: Vec<FusedAdapterOutput> = (0..3)
            .map(|idx| {
                FusedAdapterOutput::sliced(
                    format!("transformer_blocks.{{i}}.attn.{}", dst[idx]),
                    AdapterRowSlice::EqualChunk {
                        count: 3,
                        index: idx,
                    },
                    Some(AdapterRowSlice::EqualChunkIfDivisible {
                        count: 3,
                        index: idx,
                    }),
                )
            })
            .collect();
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("double_blocks.{{i}}.{stream}_attn.qkv"),
            outputs: outputs.clone(),
        });
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_double_blocks_{{i}}_{stream}_attn_qkv"),
            outputs,
        });
    }

    for (dotted_leaf, flat_leaf, target_leaf) in [
        (
            "img_attn.proj",
            "img_attn_proj",
            format!("attn.{attn_to_out}"),
        ),
        (
            "txt_attn.proj",
            "txt_attn_proj",
            "attn.to_add_out".to_string(),
        ),
        ("img_mlp.0", "img_mlp_0", "ff.linear_in".to_string()),
        ("img_mlp.2", "img_mlp_2", "ff.linear_out".to_string()),
        ("txt_mlp.0", "txt_mlp_0", "ff_context.linear_in".to_string()),
        (
            "txt_mlp.2",
            "txt_mlp_2",
            "ff_context.linear_out".to_string(),
        ),
    ] {
        let outputs = vec![FusedAdapterOutput::rename(format!(
            "transformer_blocks.{{i}}.{target_leaf}"
        ))];
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("double_blocks.{{i}}.{dotted_leaf}"),
            outputs: outputs.clone(),
        });
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_double_blocks_{{i}}_{flat_leaf}"),
            outputs,
        });
    }

    // Single blocks: `linear1` → fused `attn.to_qkv_mlp_proj`, `linear2` → `attn.to_out`.
    for (leaf, target_leaf) in [
        ("linear1", "attn.to_qkv_mlp_proj"),
        ("linear2", "attn.to_out"),
    ] {
        let outputs = vec![FusedAdapterOutput::rename(format!(
            "single_transformer_blocks.{{i}}.{target_leaf}"
        ))];
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("single_blocks.{{i}}.{leaf}"),
            outputs: outputs.clone(),
        });
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_single_blocks_{{i}}_{leaf}"),
            outputs,
        });
    }

    rules.push(AdapterAliasRule::KohyaFlattened {
        prefix: "lora_unet_".into(),
        allow_original_sd_sdxl: false,
    });
    rules.push(AdapterAliasRule::KohyaFlattened {
        prefix: "lora_transformer_".into(),
        allow_original_sd_sdxl: false,
    });

    AdapterAliasTable::new(table_id)
        .with_strip_prefixes(STANDARD_DIT_PREFIXES.iter().copied())
        .with_reject_foreign(foreign_text_encoder_matchers())
        .with_rules(rules)
}

/// Canonical diffusers FLUX.2 alias table (`to_out.0`, `time_guidance_embed.timestep_embedder`).
pub fn flux2_canonical_alias_table() -> AdapterAliasTable {
    flux2_bfl_alias_table(
        "flux2-canonical-v1",
        "to_out.0",
        "time_guidance_embed.timestep_embedder",
    )
}

/// MLX FLUX.2 alias table (`to_out`, `time_guidance_embed`).
pub fn flux2_mlx_alias_table() -> AdapterAliasTable {
    flux2_bfl_alias_table("flux2-mlx-v1", "to_out", "time_guidance_embed")
}

/// SDXL / Kolors UNet alias table (PEFT `base_model.model.unet.` + Kohya `lora_unet_` with
/// original-SD / A1111 → diffusers translation).
pub fn sdxl_alias_table() -> AdapterAliasTable {
    AdapterAliasTable::new("sdxl-unet-v1")
        .with_strip_prefixes(["base_model.model.unet.", "base_model.model.", "unet."])
        .with_reject_foreign(foreign_text_encoder_matchers())
        .with_rules(vec![AdapterAliasRule::KohyaFlattened {
            prefix: "lora_unet_".into(),
            allow_original_sd_sdxl: true,
        }])
}

/// Krea 2 alias table (PEFT + Kohya `lora_transformer_` + ai-toolkit native→diffusers renames).
pub fn krea_alias_table() -> AdapterAliasTable {
    AdapterAliasTable::new("krea2-canonical-v1")
        .with_strip_prefixes([
            "base_model.model.transformer.",
            "base_model.model.",
            "diffusion_model.",
            "transformer.",
        ])
        .with_reject_foreign(foreign_text_encoder_matchers())
        .with_rules(vec![
            AdapterAliasRule::KohyaFlattened {
                prefix: "lora_transformer_".into(),
                allow_original_sd_sdxl: false,
            },
            AdapterAliasRule::KohyaFlattened {
                prefix: "lora_unet_".into(),
                allow_original_sd_sdxl: false,
            },
            // Global / head / embed native projections.
            AdapterAliasRule::ReplaceExact {
                from: "first".into(),
                to: "img_in".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "tmlp.0".into(),
                to: "time_embed.linear_1".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "tmlp.2".into(),
                to: "time_embed.linear_2".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "tproj.1".into(),
                to: "time_mod_proj".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "txtmlp.1".into(),
                to: "txt_in.linear_1".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "txtmlp.3".into(),
                to: "txt_in.linear_2".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "last.linear".into(),
                to: "final_layer.linear".into(),
            },
            // Block container prefixes.
            AdapterAliasRule::ReplacePrefix {
                from: "blocks.".into(),
                to: "transformer_blocks.".into(),
            },
            AdapterAliasRule::ReplacePrefix {
                from: "txtfusion.".into(),
                to: "text_fusion.".into(),
            },
            // FFN & attention leaf renames.
            AdapterAliasRule::ReplaceSegment {
                from: ".mlp.".into(),
                to: ".ff.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn.wq".into(),
                to: ".attn.to_q".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn.wk".into(),
                to: ".attn.to_k".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn.wv".into(),
                to: ".attn.to_v".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn.wo".into(),
                to: ".attn.to_out.0".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn.gate".into(),
                to: ".attn.to_gate".into(),
            },
        ])
}

/// Wan canonical diffusers alias table (Candle Wan, Wan-VACE, Bernini).
/// Translates native Wan (`self_attn`/`cross_attn`, `q/k/v/o`, `ffn.0/2`, VACE
/// `before_proj`/`after_proj`, global embedders) to canonical diffusers naming.
pub fn wan_diffusers_alias_table() -> AdapterAliasTable {
    AdapterAliasTable::new("wan-diffusers-v1")
        .with_strip_prefixes([
            "base_model.model.diffusion_model.",
            "base_model.model.",
            "model.diffusion_model.",
            "diffusion_model.",
            "transformer.",
            "model.",
        ])
        .with_reject_foreign(foreign_text_encoder_matchers())
        .with_rules(vec![
            AdapterAliasRule::KohyaFlattened {
                prefix: "lora_unet_".into(),
                allow_original_sd_sdxl: false,
            },
            // VACE hint projections.
            AdapterAliasRule::ReplaceSegment {
                from: ".before_proj.".into(),
                to: ".proj_in.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: ".before_proj".into(),
                to: ".proj_in".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".after_proj.".into(),
                to: ".proj_out.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: ".after_proj".into(),
                to: ".proj_out".into(),
            },
            // Attention containers.
            AdapterAliasRule::ReplaceSegment {
                from: ".self_attn.".into(),
                to: ".attn1.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".cross_attn.".into(),
                to: ".attn2.".into(),
            },
            // Attention leaf projections (both infix and suffix forms).
            AdapterAliasRule::ReplaceSegment {
                from: ".attn1.q.".into(),
                to: ".attn1.to_q.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn1.k.".into(),
                to: ".attn1.to_k.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn1.v.".into(),
                to: ".attn1.to_v.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn1.o.".into(),
                to: ".attn1.to_out.0.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn2.q.".into(),
                to: ".attn2.to_q.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn2.k.".into(),
                to: ".attn2.to_k.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn2.v.".into(),
                to: ".attn2.to_v.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".attn2.o.".into(),
                to: ".attn2.to_out.0.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: ".q".into(),
                to: ".to_q".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: ".k".into(),
                to: ".to_k".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: ".v".into(),
                to: ".to_v".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: ".o".into(),
                to: ".to_out.0".into(),
            },
            // FFN Sequential indices → diffusers FeedForward.
            AdapterAliasRule::ReplaceSegment {
                from: ".ffn.0.".into(),
                to: ".ffn.net.0.proj.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: ".ffn.0".into(),
                to: ".ffn.net.0.proj".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".ffn.2.".into(),
                to: ".ffn.net.2.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: ".ffn.2".into(),
                to: ".ffn.net.2".into(),
            },
            // Global modules.
            AdapterAliasRule::ReplaceSegment {
                from: "time_projection.1.".into(),
                to: "condition_embedder.time_proj.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "time_projection.1".into(),
                to: "condition_embedder.time_proj".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: "head.head.".into(),
                to: "proj_out.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "head.head".into(),
                to: "proj_out".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: "text_embedding.0.".into(),
                to: "condition_embedder.text_embedder.linear_1.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "text_embedding.0".into(),
                to: "condition_embedder.text_embedder.linear_1".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: "text_embedding.2.".into(),
                to: "condition_embedder.text_embedder.linear_2.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "text_embedding.2".into(),
                to: "condition_embedder.text_embedder.linear_2".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: "time_embedding.0.".into(),
                to: "condition_embedder.time_embedder.linear_1.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "time_embedding.0".into(),
                to: "condition_embedder.time_embedder.linear_1".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: "time_embedding.2.".into(),
                to: "condition_embedder.time_embedder.linear_2.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "time_embedding.2".into(),
                to: "condition_embedder.time_embedder.linear_2".into(),
            },
        ])
}

/// MLX Wan converted-native alias table (`mlx-gen-wan` `WanTransformer` & `mlx-gen-krea-realtime`).
pub fn wan_mlx_native_alias_table() -> AdapterAliasTable {
    AdapterAliasTable::new("wan-mlx-native-v1")
        .with_strip_prefixes([
            "base_model.model.diffusion_model.",
            "base_model.model.",
            "model.diffusion_model.",
            "diffusion_model.",
            "transformer.",
            "model.",
        ])
        .with_reject_foreign(foreign_text_encoder_matchers())
        .with_rules(vec![
            AdapterAliasRule::ReplaceSegment {
                from: ".ffn.0.".into(),
                to: ".ffn.fc1.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: ".ffn.0".into(),
                to: ".ffn.fc1".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".ffn.2.".into(),
                to: ".ffn.fc2.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: ".ffn.2".into(),
                to: ".ffn.fc2".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: "text_embedding.0.".into(),
                to: "text_embedding_0.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "text_embedding.0".into(),
                to: "text_embedding_0".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: "text_embedding.2.".into(),
                to: "text_embedding_1.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "text_embedding.2".into(),
                to: "text_embedding_1".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: "time_embedding.0.".into(),
                to: "time_embedding_0.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "time_embedding.0".into(),
                to: "time_embedding_0".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: "time_embedding.2.".into(),
                to: "time_embedding_1.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "time_embedding.2".into(),
                to: "time_embedding_1".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: "time_projection.1.".into(),
                to: "time_projection.".into(),
            },
            AdapterAliasRule::ReplaceSuffix {
                from: "time_projection.1".into(),
                to: "time_projection".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "patch_embedding".into(),
                to: "patch_embedding_proj".into(),
            },
            AdapterAliasRule::ReplacePrefix {
                from: "patch_embedding.".into(),
                to: "patch_embedding_proj.".into(),
            },
        ])
}

/// LTX canonical diffusers alias table (Candle `ltx_2_3_distilled`, `ltx_2_5_distilled`).
pub fn ltx_candle_alias_table() -> AdapterAliasTable {
    AdapterAliasTable::new("ltx-candle-v1")
        .with_strip_prefixes([
            "base_model.model.diffusion_model.",
            "base_model.model.",
            "model.diffusion_model.",
            "diffusion_model.",
            "transformer.",
            "model.",
        ])
        .with_reject_foreign(foreign_text_encoder_matchers())
}

/// MLX LTX-2.3 alias table (renames `to_out.0` → `to_out`, `ff.net.0.proj` → `ff.proj_in`, etc.).
pub fn ltx23_mlx_alias_table() -> AdapterAliasTable {
    AdapterAliasTable::new("ltx23-mlx-v1")
        .with_strip_prefixes([
            "base_model.model.diffusion_model.",
            "base_model.model.",
            "model.diffusion_model.",
            "diffusion_model.",
            "transformer.",
            "model.",
        ])
        .with_reject_foreign(foreign_text_encoder_matchers())
        .with_rules(vec![
            AdapterAliasRule::ReplaceSuffix {
                from: ".to_out.0".into(),
                to: ".to_out".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".to_out.0.".into(),
                to: ".to_out.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".ff.net.0.proj.".into(),
                to: ".ff.proj_in.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".ff.net.0.proj".into(),
                to: ".ff.proj_in".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".ff.net.2.".into(),
                to: ".ff.proj_out.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".ff.net.2".into(),
                to: ".ff.proj_out".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".audio_ff.net.0.proj.".into(),
                to: ".audio_ff.proj_in.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".audio_ff.net.0.proj".into(),
                to: ".audio_ff.proj_in".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".audio_ff.net.2.".into(),
                to: ".audio_ff.proj_out.".into(),
            },
            AdapterAliasRule::ReplaceSegment {
                from: ".audio_ff.net.2".into(),
                to: ".audio_ff.proj_out".into(),
            },
        ])
}

/// MLX LTX-2.5 alias table (`ltx23_mlx_alias_table` + `timestep_embedder.linear_{1,2}` → `linear{1,2}`).
pub fn ltx25_mlx_alias_table() -> AdapterAliasTable {
    let mut table = ltx23_mlx_alias_table();
    table.table_id = "ltx25-mlx-v1".into();
    table.rules.push(AdapterAliasRule::ReplaceSegment {
        from: ".emb.timestep_embedder.linear_1".into(),
        to: ".emb.timestep_embedder.linear1".into(),
    });
    table.rules.push(AdapterAliasRule::ReplaceSegment {
        from: ".emb.timestep_embedder.linear_2".into(),
        to: ".emb.timestep_embedder.linear2".into(),
    });
    table
}

/// MiniMax-H3 canonical diffusers + ComfyUI fused-QKV / SwiGLU-half-swap alias table (`WGT-3`).
pub fn minimax_h3_alias_table() -> AdapterAliasTable {
    let qkv_outputs = |prefix: &str| -> Vec<FusedAdapterOutput> {
        ["to_q", "to_k", "to_v"]
            .into_iter()
            .enumerate()
            .map(|(idx, leaf)| {
                FusedAdapterOutput::sliced(
                    format!("{prefix}.{{i}}.attn.{leaf}"),
                    AdapterRowSlice::EqualChunk {
                        count: 3,
                        index: idx,
                    },
                    Some(AdapterRowSlice::EqualChunkIfDivisible {
                        count: 3,
                        index: idx,
                    }),
                )
                .with_alpha_divisor(3)
            })
            .collect()
    };

    AdapterAliasTable::new("minimax-h3-canonical-v1")
        .with_strip_prefixes([
            "base_model.model.diffusion_model.",
            "base_model.model.",
            "model.diffusion_model.",
            "diffusion_model.",
            "transformer.",
            "model.",
        ])
        .with_reject_foreign(foreign_text_encoder_matchers())
        .with_rules(vec![
            // Native top-level projections (`gen_core_h3::h3_adapter_memory::NATIVE_TOP_LEVEL`).
            AdapterAliasRule::ReplaceExact {
                from: "condition_proj".into(),
                to: "context_embedder".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "video_patch_proj".into(),
                to: "proj_in".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "time_embedder.proj_in".into(),
                to: "time_embedder.linear_1".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "time_embedder.proj_out".into(),
                to: "time_embedder.linear_2".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "final_layer.adaln_proj.linear".into(),
                to: "norm_out.linear".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "patch_embed.proj".into(),
                to: "x_embedder.proj".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "txt_in.proj".into(),
                to: "context_embedder".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "time_in.mlp.0".into(),
                to: "time_embedder.linear_1".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "time_in.mlp.2".into(),
                to: "time_embedder.linear_2".into(),
            },
            AdapterAliasRule::ReplaceExact {
                from: "final_layer.adaLN_modulation.1".into(),
                to: "norm_out.linear".into(),
            },
            // ComfyUI DiT blocks (`blocks.{i}.*` → `transformer_blocks.{i}.*`).
            AdapterAliasRule::IndexedBlockAlias {
                source_template: "blocks.{i}.attn.qkv_proj".into(),
                outputs: qkv_outputs("transformer_blocks"),
            },
            AdapterAliasRule::IndexedBlockAlias {
                source_template: "blocks.{i}.attn.out_proj".into(),
                outputs: vec![FusedAdapterOutput::rename(
                    "transformer_blocks.{i}.attn.to_out.0",
                )],
            },
            AdapterAliasRule::IndexedBlockAlias {
                source_template: "blocks.{i}.mlp.fc1".into(),
                outputs: vec![
                    FusedAdapterOutput::rename("transformer_blocks.{i}.ff.net.0.proj")
                        .with_half_swap(),
                ],
            },
            AdapterAliasRule::IndexedBlockAlias {
                source_template: "blocks.{i}.mlp.fc2".into(),
                outputs: vec![FusedAdapterOutput::rename(
                    "transformer_blocks.{i}.ff.net.2",
                )],
            },
            // ComfyUI token refiner blocks.
            AdapterAliasRule::IndexedBlockAlias {
                source_template: "token_refiner.refiner_blocks.{i}.attn.qkv_proj".into(),
                outputs: qkv_outputs("token_refiner.refiner_blocks"),
            },
            AdapterAliasRule::IndexedBlockAlias {
                source_template: "token_refiner.refiner_blocks.{i}.attn.out_proj".into(),
                outputs: vec![FusedAdapterOutput::rename(
                    "token_refiner.refiner_blocks.{i}.attn.to_out.0",
                )],
            },
            AdapterAliasRule::IndexedBlockAlias {
                source_template: "token_refiner.refiner_blocks.{i}.mlp.fc1".into(),
                outputs: vec![FusedAdapterOutput::rename(
                    "token_refiner.refiner_blocks.{i}.ff.net.0.proj",
                )
                .with_half_swap()],
            },
            AdapterAliasRule::IndexedBlockAlias {
                source_template: "token_refiner.refiner_blocks.{i}.mlp.fc2".into(),
                outputs: vec![FusedAdapterOutput::rename(
                    "token_refiner.refiner_blocks.{i}.ff.net.2",
                )],
            },
            AdapterAliasRule::KohyaFlattened {
                prefix: "lora_unet_".into(),
                allow_original_sd_sdxl: false,
            },
        ])
}

/// SD3.5 canonical diffusers + MMDiT-native (`lora_unet_joint_blocks_*`) fused-QKV alias table (`WGT-3`).
pub fn sd3_alias_table() -> AdapterAliasTable {
    let mut rules = Vec::new();

    for (stream, qkv_dst, proj_dst, ff_prefix, norm_prefix) in [
        (
            "x_block",
            ["to_q", "to_k", "to_v"],
            "to_out.0",
            "ff",
            "norm1",
        ),
        (
            "context_block",
            ["add_q_proj", "add_k_proj", "add_v_proj"],
            "to_add_out",
            "ff_context",
            "norm1_context",
        ),
    ] {
        let qkv_outputs: Vec<FusedAdapterOutput> = (0..3)
            .map(|idx| {
                FusedAdapterOutput::sliced(
                    format!("transformer_blocks.{{i}}.attn.{}", qkv_dst[idx]),
                    AdapterRowSlice::EqualChunk {
                        count: 3,
                        index: idx,
                    },
                    None,
                )
            })
            .collect();
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_joint_blocks_{{i}}_{stream}_attn_qkv"),
            outputs: qkv_outputs,
        });
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_joint_blocks_{{i}}_{stream}_attn_proj"),
            outputs: vec![FusedAdapterOutput::rename(format!(
                "transformer_blocks.{{i}}.attn.{proj_dst}"
            ))],
        });
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_joint_blocks_{{i}}_{stream}_mlp_fc1"),
            outputs: vec![FusedAdapterOutput::rename(format!(
                "transformer_blocks.{{i}}.{ff_prefix}.net.0.proj"
            ))],
        });
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_joint_blocks_{{i}}_{stream}_mlp_fc2"),
            outputs: vec![FusedAdapterOutput::rename(format!(
                "transformer_blocks.{{i}}.{ff_prefix}.net.2"
            ))],
        });
        rules.push(AdapterAliasRule::IndexedBlockAlias {
            source_template: format!("lora_unet_joint_blocks_{{i}}_{stream}_adaLN_modulation_1"),
            outputs: vec![FusedAdapterOutput::rename(format!(
                "transformer_blocks.{{i}}.{norm_prefix}.linear"
            ))],
        });
    }

    for (native, target) in [
        ("lora_unet_final_layer_linear", "proj_out"),
        (
            "lora_unet_final_layer_adaLN_modulation_1",
            "norm_out.linear",
        ),
        ("lora_unet_context_embedder", "context_embedder"),
        ("lora_unet_x_embedder_proj", "pos_embed.proj"),
        (
            "lora_unet_t_embedder_mlp_0",
            "time_text_embed.timestep_embedder.linear_1",
        ),
        (
            "lora_unet_t_embedder_mlp_2",
            "time_text_embed.timestep_embedder.linear_2",
        ),
        (
            "lora_unet_y_embedder_mlp_0",
            "time_text_embed.text_embedder.linear_1",
        ),
        (
            "lora_unet_y_embedder_mlp_2",
            "time_text_embed.text_embedder.linear_2",
        ),
    ] {
        rules.push(AdapterAliasRule::FusedRowSplit {
            source_stem: native.into(),
            outputs: vec![FusedAdapterOutput::rename(target)],
        });
    }

    rules.push(AdapterAliasRule::KohyaFlattened {
        prefix: "lora_transformer_".into(),
        allow_original_sd_sdxl: false,
    });
    rules.push(AdapterAliasRule::KohyaFlattened {
        prefix: "lora_unet_".into(),
        allow_original_sd_sdxl: false,
    });

    AdapterAliasTable::new("sd3-canonical-v1")
        .with_strip_prefixes(STANDARD_DIT_PREFIXES.iter().copied())
        .with_reject_foreign(foreign_text_encoder_matchers())
        .with_rules(rules)
}

/// Z-Image canonical diffusers + Kohya (`lora_transformer_` / `lora_unet_`) alias table.
pub fn z_image_alias_table() -> AdapterAliasTable {
    standard_dit_alias_table("z-image-canonical-v1", &["lora_transformer_", "lora_unet_"])
}

/// Qwen-Image canonical diffusers + Kohya alias table.
pub fn qwen_image_alias_table() -> AdapterAliasTable {
    standard_dit_alias_table(
        "qwen-image-canonical-v1",
        &["lora_unet_", "lora_transformer_"],
    )
}

/// Qwen-Image 2.1 canonical diffusers + Kohya alias table.
pub fn qwen_image_2_1_alias_table() -> AdapterAliasTable {
    standard_dit_alias_table(
        "qwen-image-2-1-canonical-v1",
        &["lora_unet_", "lora_transformer_"],
    )
}

/// Iris 3B canonical diffusers + Kohya alias table.
pub fn iris_alias_table() -> AdapterAliasTable {
    standard_dit_alias_table("iris-canonical-v1", &["lora_transformer_", "lora_unet_"])
}

/// Anima canonical diffusers + Kohya alias table.
pub fn anima_alias_table() -> AdapterAliasTable {
    standard_dit_alias_table("anima-canonical-v1", &["lora_unet_", "lora_transformer_"])
}

/// Chroma canonical diffusers + BFL/Kohya alias table (Chroma shares FLUX.1 double/single block
/// naming).
pub fn chroma_alias_table() -> AdapterAliasTable {
    flux1_bfl_alias_table("chroma-canonical-v1", "net.0.proj", "net.2", 3072)
}

/// Ideogram 4 canonical diffusers + Kohya alias table (includes `"model."` after
/// `"model.diffusion_model."` for ai-toolkit / sd-scripts exports).
pub fn ideogram_alias_table() -> AdapterAliasTable {
    let mut table = standard_dit_alias_table(
        "ideogram-canonical-v1",
        &["lora_transformer_", "lora_unet_"],
    );
    table.strip_prefixes.push("model.".into());
    table
}

/// SCAIL-2 canonical native DiT alias table (`blocks.{i}.self_attn.{q,k,v,o}`, `blocks.{i}.ffn.{0,2}`).
pub fn scail2_alias_table() -> AdapterAliasTable {
    standard_dit_alias_table("scail2-canonical-v1", &["lora_unet_", "lora_transformer_"])
}

/// MOSS-Image canonical diffusers + Kohya alias table.
pub fn moss_image_alias_table() -> AdapterAliasTable {
    standard_dit_alias_table(
        "moss-image-canonical-v1",
        &["lora_transformer_", "lora_unet_"],
    )
}

/// FLUX.3 canonical diffusers + Kohya alias table.
pub fn flux3_alias_table() -> AdapterAliasTable {
    standard_dit_alias_table("flux3-canonical-v1", &["lora_transformer_", "lora_unet_"])
}

/// Bernini (Wan-based renderer) canonical diffusers alias table.
pub fn bernini_alias_table() -> AdapterAliasTable {
    let mut table = wan_diffusers_alias_table();
    table.table_id = "bernini-canonical-v1".into();
    table
}

/// Stable Audio 3 DiT + registered conditioner canonical alias table (`WGT-3`, `SW-7018`).
///
/// Canonical SA3 module stems live under `model.` (DiT) and `conditioner.` (registered
/// conditioner stack). PEFT checkpoints wrap them with `base_model.model.`, while `pretransform.`
/// (SAME autoencoder) and `t5gemma` / `text_encoder` / `lora_te` are rejected as foreign.
pub fn stable_audio_3_alias_table() -> AdapterAliasTable {
    let mut reject = foreign_text_encoder_matchers();
    reject.push(KeyMatcher::prefix("pretransform."));
    reject.push(KeyMatcher::contains("t5gemma"));
    AdapterAliasTable::new("stable-audio-3-canonical-v1")
        .with_strip_prefixes(["base_model.model."])
        .with_reject_foreign(reject)
        .with_rules(vec![AdapterAliasRule::KohyaFlattened {
            prefix: "lora_transformer_".into(),
            allow_original_sd_sdxl: false,
        }])
}
