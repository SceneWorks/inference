//! Pure SDXL LDM/A1111 single-file key conversion and fused header-inventory helpers shared by MLX
//! and candle.

use std::collections::{BTreeMap, BTreeSet};

use gen_core::weight_plan::{ComponentHeaderInventory, HeaderInventory};
use gen_core::weightsmeta::SafetensorsTensorHeader;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdxlComponent {
    Unet,
    ClipL,
    ClipBigG,
    Vae,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorRemap {
    Rename(SdxlComponent, String),
    SplitQkv(SdxlComponent, [String; 3]),
    Transpose(SdxlComponent, String),
    Squeeze(SdxlComponent, String),
}

fn index_after(key: &str, prefix: &str) -> Option<usize> {
    key.strip_prefix(prefix)?.split('.').next()?.parse().ok()
}

fn resnet(mut key: String) -> String {
    for (from, to) in [
        ("in_layers.0", "norm1"),
        ("in_layers.2", "conv1"),
        ("out_layers.0", "norm2"),
        ("out_layers.3", "conv2"),
        ("emb_layers.1", "time_emb_proj"),
        ("skip_connection", "conv_shortcut"),
    ] {
        key = key.replace(from, to);
    }
    key
}

fn unet(key: &str) -> Option<String> {
    for (from, to) in [
        ("time_embed.0.", "time_embedding.linear_1."),
        ("time_embed.2.", "time_embedding.linear_2."),
        ("input_blocks.0.0.", "conv_in."),
        ("out.0.", "conv_norm_out."),
        ("out.2.", "conv_out."),
        ("label_emb.0.0.", "add_embedding.linear_1."),
        ("label_emb.0.2.", "add_embedding.linear_2."),
    ] {
        if let Some(rest) = key.strip_prefix(from) {
            return Some(format!("{to}{rest}"));
        }
    }
    if let Some(i) = index_after(key, "input_blocks.") {
        if i == 0 {
            return None;
        }
        let block = (i - 1) / 3;
        let layer = (i - 1) % 3;
        let prefix = format!("input_blocks.{i}.");
        if let Some(rest) = key.strip_prefix(&(prefix.clone() + "0.op.")) {
            return Some(format!("down_blocks.{block}.downsamplers.0.conv.{rest}"));
        }
        if let Some(rest) = key.strip_prefix(&(prefix.clone() + "0.")) {
            return Some(resnet(format!(
                "down_blocks.{block}.resnets.{layer}.{rest}"
            )));
        }
        if let Some(rest) = key.strip_prefix(&(prefix + "1.")) {
            return Some(format!("down_blocks.{block}.attentions.{layer}.{rest}"));
        }
    }
    if let Some(i) = index_after(key, "middle_block.") {
        let rest = key.strip_prefix(&format!("middle_block.{i}."))?;
        return Some(if i % 2 == 0 {
            resnet(format!("mid_block.resnets.{}.{rest}", i.saturating_sub(1)))
        } else {
            format!("mid_block.attentions.{}.{rest}", i - 1)
        });
    }
    if let Some(i) = index_after(key, "output_blocks.") {
        let block = i / 3;
        let layer = i % 3;
        let prefix = format!("output_blocks.{i}.");
        if let Some(rest) = key.strip_prefix(&(prefix.clone() + "0.")) {
            return Some(resnet(format!("up_blocks.{block}.resnets.{layer}.{rest}")));
        }
        for slot in [1, 2] {
            if let Some(rest) = key.strip_prefix(&format!("{prefix}{slot}.conv.")) {
                return Some(format!("up_blocks.{block}.upsamplers.0.conv.{rest}"));
            }
        }
        if let Some(rest) = key.strip_prefix(&(prefix + "1.")) {
            return Some(format!("up_blocks.{block}.attentions.{layer}.{rest}"));
        }
    }
    None
}

fn vae_resnet(key: String) -> String {
    key.replace("nin_shortcut", "conv_shortcut")
}

fn vae_attn(mut key: String) -> String {
    for (from, to) in [
        (".norm.", ".group_norm."),
        (".q.", ".to_q."),
        (".k.", ".to_k."),
        (".v.", ".to_v."),
        (".proj_out.", ".to_out.0."),
    ] {
        key = key.replace(from, to);
    }
    key
}

fn vae(key: &str) -> Option<String> {
    for (from, to) in [
        ("encoder.conv_in.", "encoder.conv_in."),
        ("encoder.conv_out.", "encoder.conv_out."),
        ("encoder.norm_out.", "encoder.conv_norm_out."),
        ("decoder.conv_in.", "decoder.conv_in."),
        ("decoder.conv_out.", "decoder.conv_out."),
        ("decoder.norm_out.", "decoder.conv_norm_out."),
        ("quant_conv.", "quant_conv."),
        ("post_quant_conv.", "post_quant_conv."),
    ] {
        if let Some(rest) = key.strip_prefix(from) {
            return Some(format!("{to}{rest}"));
        }
    }
    for side in ["encoder", "decoder"] {
        for block in [1, 2] {
            if let Some(rest) = key.strip_prefix(&format!("{side}.mid.block_{block}.")) {
                return Some(vae_resnet(format!(
                    "{side}.mid_block.resnets.{}.{rest}",
                    block - 1
                )));
            }
        }
        if let Some(rest) = key.strip_prefix(&format!("{side}.mid.attn_1.")) {
            return Some(vae_attn(format!("{side}.mid_block.attentions.0.{rest}")));
        }
    }
    if let Some(i) = index_after(key, "encoder.down.") {
        let prefix = format!("encoder.down.{i}.");
        if let Some(rest) = key.strip_prefix(&(prefix.clone() + "downsample.conv.")) {
            return Some(format!(
                "encoder.down_blocks.{i}.downsamplers.0.conv.{rest}"
            ));
        }
        if let Some(rest) = key.strip_prefix(&(prefix + "block.")) {
            return Some(vae_resnet(format!(
                "encoder.down_blocks.{i}.resnets.{rest}"
            )));
        }
    }
    if let Some(source) = index_after(key, "decoder.up.") {
        let target = 3usize.checked_sub(source)?;
        let prefix = format!("decoder.up.{source}.");
        if let Some(rest) = key.strip_prefix(&(prefix.clone() + "upsample.conv.")) {
            return Some(format!(
                "decoder.up_blocks.{target}.upsamplers.0.conv.{rest}"
            ));
        }
        if let Some(rest) = key.strip_prefix(&(prefix + "block.")) {
            return Some(vae_resnet(format!(
                "decoder.up_blocks.{target}.resnets.{rest}"
            )));
        }
    }
    None
}

fn openclip(key: &str) -> Option<String> {
    for (from, to) in [
        (
            "positional_embedding",
            "text_model.embeddings.position_embedding.weight",
        ),
        (
            "token_embedding.weight",
            "text_model.embeddings.token_embedding.weight",
        ),
        ("ln_final.weight", "text_model.final_layer_norm.weight"),
        ("ln_final.bias", "text_model.final_layer_norm.bias"),
    ] {
        if key == from {
            return Some(to.into());
        }
    }
    let rest = key.strip_prefix("transformer.")?;
    Some(
        rest.replace("resblocks.", "text_model.encoder.layers.")
            .replace("ln_1", "layer_norm1")
            .replace("ln_2", "layer_norm2")
            .replace(".mlp.c_fc.", ".mlp.fc1.")
            .replace(".mlp.c_proj.", ".mlp.fc2.")
            .replace(".attn", ".self_attn"),
    )
}

/// Convert one fused checkpoint key. Metadata, EMA, and unsupported keys return `None`.
pub fn remap_sdxl_ldm_key(key: &str) -> Option<TensorRemap> {
    if let Some(inner) = key.strip_prefix("model.diffusion_model.") {
        return unet(inner).map(|k| TensorRemap::Rename(SdxlComponent::Unet, k));
    }
    if let Some(inner) = key.strip_prefix("conditioner.embedders.0.transformer.") {
        return Some(TensorRemap::Rename(SdxlComponent::ClipL, inner.into()));
    }
    if let Some(inner) = key.strip_prefix("conditioner.embedders.1.model.") {
        if inner == "text_projection" {
            return Some(TensorRemap::Transpose(
                SdxlComponent::ClipBigG,
                "text_projection.weight".into(),
            ));
        }
        for suffix in [".in_proj_weight", ".in_proj_bias"] {
            if let Some(base) = inner.strip_suffix(suffix) {
                let base = openclip(base)?;
                let leaf = if suffix.ends_with("weight") {
                    "weight"
                } else {
                    "bias"
                };
                return Some(TensorRemap::SplitQkv(
                    SdxlComponent::ClipBigG,
                    [
                        format!("{base}.q_proj.{leaf}"),
                        format!("{base}.k_proj.{leaf}"),
                        format!("{base}.v_proj.{leaf}"),
                    ],
                ));
            }
        }
        return openclip(inner).map(|k| TensorRemap::Rename(SdxlComponent::ClipBigG, k));
    }
    if let Some(inner) = key.strip_prefix("first_stage_model.") {
        return vae(inner).map(|k| {
            if k.contains(".attentions.") && k.ends_with(".weight") {
                TensorRemap::Squeeze(SdxlComponent::Vae, k)
            } else {
                TensorRemap::Rename(SdxlComponent::Vae, k)
            }
        });
    }
    None
}

/// Companion suffixes that can accompany an OpenCLIP `...in_proj_weight` tensor under the dotted
/// `...in_proj.<suffix>` stem in fused SDXL LDM checkpoints.
const OPENCLIP_IN_PROJ_COMPANION_SUFFIXES: [&str; 5] = [
    ".in_proj.comfy_quant",
    ".in_proj.weight_scale",
    ".in_proj.scale_weight",
    ".in_proj.input_scale",
    ".in_proj.scale_input",
];

/// Canonical `(component_id, physical_prefix)` partitions of a fused SDXL LDM/A1111 safetensors
/// checkpoint.
pub const FUSED_LDM_COMPONENT_PREFIXES: [(&str, &str); 4] = [
    ("unet", "model.diffusion_model."),
    ("text_encoder", "conditioner.embedders.0.transformer."),
    ("text_encoder_2", "conditioner.embedders.1.model."),
    ("vae", "first_stage_model."),
];

/// Normalize OpenCLIP `...in_proj_weight` header names to `...in_proj.weight` whenever any dotted
/// `.in_proj.{comfy_quant,weight_scale,scale_weight,input_scale,scale_input}` companion exists.
///
/// Shared by both MLX and Candle fused SDXL preflight so descriptor-backed FP8, metadata-scoped
/// FP8, and bare-`.weight_scale` / legacy-`.scale_weight` FP8 checkpoints all pair their companion
/// tensors with the `in_proj` weight matrix cleanly before `compile_weight_plan`.
pub fn normalize_openclip_in_proj_weight_headers(headers: &mut [SafetensorsTensorHeader]) {
    let present: BTreeSet<String> = headers.iter().map(|h| h.name.clone()).collect();
    for h in headers.iter_mut() {
        let Some(stem) = h.name.strip_suffix(".in_proj_weight") else {
            continue;
        };
        let normalized = format!("{stem}.in_proj.weight");
        if present.contains(&normalized) {
            continue;
        }
        if OPENCLIP_IN_PROJ_COMPANION_SUFFIXES
            .iter()
            .any(|suffix| present.contains(&format!("{stem}{suffix}")))
        {
            h.name = normalized;
        }
    }
}

/// Partition one fused SDXL LDM [`ComponentHeaderInventory`] into per-component inventories
/// (`unet`, `text_encoder`, `text_encoder_2`, `vae`), normalizing OpenCLIP `...in_proj_weight`
/// headers and scoping `__metadata__._quantization_metadata` entries per component prefix.
///
/// Components with no matching metadata layer omit `_quantization_metadata` so UNet-only FP8
/// metadata never fails `vae` or text-encoder compilation. Malformed metadata JSON or unresolvable
/// layer names are preserved on `unet` so `compile_weight_plan` still fails closed.
pub fn partition_fused_ldm_inventory(raw: &ComponentHeaderInventory) -> HeaderInventory {
    let mut comp_headers_by_id: Vec<(&str, &str, Vec<SafetensorsTensorHeader>)> =
        Vec::with_capacity(FUSED_LDM_COMPONENT_PREFIXES.len());
    for (component_id, prefix) in FUSED_LDM_COMPONENT_PREFIXES {
        let mut comp_headers: Vec<_> = raw
            .headers
            .iter()
            .filter(|h| h.name.starts_with(prefix))
            .cloned()
            .collect();
        if component_id == "text_encoder_2" {
            normalize_openclip_in_proj_weight_headers(&mut comp_headers);
        }
        comp_headers_by_id.push((component_id, prefix, comp_headers));
    }

    let scoped_metadata =
        scope_quantization_metadata(raw.quantization_metadata.as_deref(), &comp_headers_by_id);

    let mut inventory = HeaderInventory::new();
    for (idx, (component_id, prefix, comp_headers)) in comp_headers_by_id.into_iter().enumerate() {
        let comp_descriptors: BTreeMap<String, Vec<u8>> = raw
            .comfy_descriptors
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut comp_inv =
            ComponentHeaderInventory::from_headers(component_id, raw.dialect, comp_headers)
                .with_comfy_descriptors(comp_descriptors)
                .with_artifact_seals(raw.artifact_seals.clone());
        comp_inv.lexical_paths = raw.lexical_paths.clone();
        if let Some(meta) = scoped_metadata[idx].clone() {
            comp_inv = comp_inv.with_quantization_metadata(meta);
        }
        inventory.insert(comp_inv);
    }
    inventory
}

fn scope_quantization_metadata(
    raw_metadata: Option<&str>,
    components: &[(&str, &str, Vec<SafetensorsTensorHeader>)],
) -> Vec<Option<String>> {
    let mut out = vec![None; components.len()];
    let Some(meta_str) = raw_metadata else {
        return out;
    };
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(meta_str) else {
        // Preserve malformed JSON on `unet` so `compile_weight_plan` fails closed with the
        // standard `QuantizationMetadata` diagnostic.
        if !out.is_empty() {
            out[0] = Some(meta_str.to_owned());
        }
        return out;
    };
    let Some(obj) = parsed.as_object() else {
        if !out.is_empty() {
            out[0] = Some(meta_str.to_owned());
        }
        return out;
    };
    let Some(layers) = obj.get("layers").and_then(serde_json::Value::as_object) else {
        if !out.is_empty() {
            out[0] = Some(meta_str.to_owned());
        }
        return out;
    };
    if layers.is_empty() {
        if !out.is_empty() {
            out[0] = Some(meta_str.to_owned());
        }
        return out;
    }

    let comp_names: Vec<BTreeSet<&str>> = components
        .iter()
        .map(|(_, _, hdrs)| hdrs.iter().map(|h| h.name.as_str()).collect())
        .collect();
    let mut per_comp_layers: Vec<serde_json::Map<String, serde_json::Value>> =
        vec![serde_json::Map::new(); components.len()];

    for (layer_name, layer_val) in layers {
        // 1. Direct prefix match (`model.diffusion_model.*`, `first_stage_model.*`, etc.).
        let direct = components
            .iter()
            .position(|(_, prefix, _)| layer_name.starts_with(*prefix));
        let target_idx = if let Some(idx) = direct {
            Some(idx)
        } else {
            // 2. Relative layer name (e.g. UNet-only `input_blocks.0.0`): resolve against each
            //    component's normalized `{prefix}{layer}.weight` set.
            let matches: Vec<usize> = components
                .iter()
                .enumerate()
                .filter_map(|(idx, (_, prefix, _))| {
                    let candidate = format!("{prefix}{layer_name}.weight");
                    comp_names[idx].contains(candidate.as_str()).then_some(idx)
                })
                .collect();
            match matches.as_slice() {
                [only] => Some(*only),
                _ => None,
            }
        };
        // Route unmatched/ambiguous layer names to `unet` (index 0) so `compile_weight_plan`
        // refuses them fail-closed instead of silently dropping them.
        let dest = target_idx.unwrap_or(0);
        if dest < per_comp_layers.len() {
            per_comp_layers[dest].insert(layer_name.clone(), layer_val.clone());
        }
    }

    for (idx, comp_layers) in per_comp_layers.into_iter().enumerate() {
        if comp_layers.is_empty() {
            continue;
        }
        let mut scoped_obj = obj.clone();
        scoped_obj.insert("layers".into(), serde_json::Value::Object(comp_layers));
        if let Ok(serialized) = serde_json::to_string(&serde_json::Value::Object(scoped_obj)) {
            out[idx] = Some(serialized);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_non_default_unet_and_vae_blocks() {
        assert_eq!(
            remap_sdxl_ldm_key("model.diffusion_model.input_blocks.7.0.out_layers.3.weight"),
            Some(TensorRemap::Rename(
                SdxlComponent::Unet,
                "down_blocks.2.resnets.0.conv2.weight".into()
            ))
        );
        assert_eq!(
            remap_sdxl_ldm_key("first_stage_model.decoder.up.1.block.2.nin_shortcut.weight"),
            Some(TensorRemap::Rename(
                SdxlComponent::Vae,
                "decoder.up_blocks.2.resnets.2.conv_shortcut.weight".into()
            ))
        );
    }

    #[test]
    fn maps_openclip_qkv_split() {
        assert_eq!(
            remap_sdxl_ldm_key(
                "conditioner.embedders.1.model.transformer.resblocks.9.attn.in_proj_weight"
            ),
            Some(TensorRemap::SplitQkv(
                SdxlComponent::ClipBigG,
                [
                    "text_model.encoder.layers.9.self_attn.q_proj.weight".into(),
                    "text_model.encoder.layers.9.self_attn.k_proj.weight".into(),
                    "text_model.encoder.layers.9.self_attn.v_proj.weight".into(),
                ]
            ))
        );
    }
}
