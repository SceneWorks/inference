//! ComfyUI single-file → candle in-memory remap seam (epic 10451 Phase 2, sc-10668).
//!
//! SceneWorks lets a user point at an existing ComfyUI `models/` tree and generate
//! from the weights in place — no copy, no re-download (Phase 1 did this for LoRAs).
//! Phase 2 does it for **base** models. A ComfyUI Z-Image install ships the three
//! components as separate files or a fused checkpoint with component prefixes:
//!
//! * `unet/z_image_turbo_bf16.safetensors` — the DiT, 453 tensors, ComfyUI-native
//!   keys (fused `attention.qkv`, `q_norm`/`k_norm`, `attention.out`).
//! * `text_encoders/qwen_3_4b.safetensors` — the Qwen3 text encoder in **standard
//!   HF** layout, which [`crate::pipeline`]'s `ZImageTextEncoder` already loads
//!   verbatim (no remap).
//! * `vae/ae.safetensors` — the VAE in **BFL/ldm** ("flux autoencoder") layout,
//!   which the diffusers-format `AutoEncoderKL` the pipeline uses does **not**
//!   accept.
//!
//! Dense bf16, plain E4M3 fp8, and scalar-companion scaled-fp8 tensors normalize
//! to the pipeline compute dtype before these key transforms.
//!
//! This module is the two key-schema remaps that make the DiT and VAE loadable via
//! `VarBuilder::from_tensors` (the same in-memory tensor path
//! [`crate::pipeline::Pipeline::transformer_vb_with_adapters`] already uses for
//! LoRA merge). The key transforms themselves are quant-agnostic.
//!
//! Header-only classification (which file is which family/component) is done
//! upstream by SceneWorks (`sceneworks-core::base_weights`, sc-10662); this module
//! is handed the files already identified as a Z-Image DiT and VAE.

#[cfg(test)]
use std::collections::HashMap;
use std::path::PathBuf;

#[cfg(test)]
use candle_gen::candle_core::Tensor;
use candle_gen::candle_core::{DType, Device};
use candle_gen::{CandleError, Result};

/// The four external inputs for an in-place ComfyUI Z-Image load (sc-10668): the
/// three separate ComfyUI component files (read in place, never copied) plus the
/// directory holding our shipped `tokenizer/tokenizer.json` — the one tiny file a
/// ComfyUI tree does not ship (ComfyUI stores weights only; the tokenizer,
/// scheduler, and geometry are otherwise compiled into the loader).
///
/// The DiT and VAE are key-remapped in memory ([`remap_dit_comfyui_to_diffusers`],
/// [`remap_vae_ldm_to_diffusers`]) at component-load; the Qwen3 text encoder loads
/// verbatim.
#[derive(Clone, Debug)]
pub(crate) struct ComfyuiSources {
    pub weights: ComfyuiWeights,
    /// Directory containing `tokenizer/tokenizer.json` (our shipped Z-Image snapshot).
    pub tokenizer_dir: PathBuf,
}

impl ComfyuiSources {
    pub(crate) fn separate(
        transformer_file: candle_gen::gen_core::PinnedWeightsFile,
        text_encoder_file: Option<candle_gen::gen_core::PinnedWeightsFile>,
        vae_file: candle_gen::gen_core::PinnedWeightsFile,
        tokenizer_dir: PathBuf,
    ) -> candle_gen::gen_core::Result<Self> {
        Ok(Self {
            weights: ComfyuiWeights::Separate(Box::new(SeparateComfyuiWeights {
                transformer_file,
                text_encoder_file,
                vae_file,
            })),
            tokenizer_dir,
        })
    }

    pub(crate) fn combined(
        checkpoint_file: candle_gen::gen_core::PinnedWeightsFile,
        tokenizer_dir: PathBuf,
    ) -> candle_gen::gen_core::Result<Self> {
        Ok(Self {
            weights: ComfyuiWeights::Combined(Box::new(checkpoint_file)),
            tokenizer_dir,
        })
    }

    pub(crate) fn ensure_unchanged(&self) -> Result<()> {
        match &self.weights {
            ComfyuiWeights::Separate(files) => {
                files
                    .transformer_file
                    .ensure_unchanged()
                    .map_err(CandleError::from)?;
                if let Some(text_encoder) = &files.text_encoder_file {
                    text_encoder.ensure_unchanged().map_err(CandleError::from)?;
                }
                files.vae_file.ensure_unchanged().map_err(CandleError::from)
            }
            ComfyuiWeights::Combined(file) => file.ensure_unchanged().map_err(Into::into),
        }
    }

    /// Lexical file source and fused-checkpoint flag for one ComfyUI component (`SW-6992`, `M1`),
    /// preserving the symlink extension for header-only `WeightPlan` compilation before `builder()`.
    pub(crate) fn component_source(
        &self,
        component: CombinedComponent,
    ) -> Result<(candle_gen::gen_core::WeightsSource, bool)> {
        match &self.weights {
            ComfyuiWeights::Combined(file) => Ok((
                candle_gen::gen_core::WeightsSource::File(file.loader_path().to_path_buf()),
                true,
            )),
            ComfyuiWeights::Separate(files) => {
                let pin = match component {
                    CombinedComponent::Transformer => &files.transformer_file,
                    CombinedComponent::TextEncoder => {
                        files.text_encoder_file.as_ref().ok_or_else(|| {
                            CandleError::Msg("Z-Image text encoder provided externally".into())
                        })?
                    }
                    CombinedComponent::Vae => &files.vae_file,
                };
                Ok((
                    candle_gen::gen_core::WeightsSource::File(pin.loader_path().to_path_buf()),
                    false,
                ))
            }
        }
    }

    pub(crate) fn builder(
        &self,
        component: CombinedComponent,
        dtype: DType,
        dev: &Device,
    ) -> Result<candle_gen::candle_nn::VarBuilder<'static>> {
        self.ensure_unchanged()?;
        let (pin, combined) = match &self.weights {
            ComfyuiWeights::Combined(file) => (file.as_ref(), true),
            ComfyuiWeights::Separate(files) => (
                match component {
                    CombinedComponent::Transformer => &files.transformer_file,
                    CombinedComponent::TextEncoder => {
                        files.text_encoder_file.as_ref().ok_or_else(|| {
                            CandleError::Msg("Z-Image text encoder provided externally".into())
                        })?
                    }
                    CombinedComponent::Vae => &files.vae_file,
                },
                false,
            ),
        };
        pin.read_unchanged(|path|{
            let mut seen=[false;3];
            let builder=candle_gen::loader::remap_file_var_builder(path,dtype,dev,|name,shape|{
                let key=if combined{
                    if name=="scaled_fp8"{return Ok(Vec::new());}
                    let (role,key)=combined_component_key(name).ok_or_else(||CandleError::Msg(format!("z-image combined checkpoint tensor {name:?} has no component mapping")))?;
                    if key.is_empty(){return Err(CandleError::Msg(format!("empty component tensor name {name}")));}
                    seen[role as usize]=true;
                    if role!=component{return Ok(Vec::new());}
                    key
                }else{name};
                use candle_gen::loader::SourceView;
                Ok(match component {
                    CombinedComponent::Transformer=>{
                        if let Some(prefix)=key.strip_suffix(".attention.qkv.weight"){
                            if shape!=[3*DIT_DIM,DIT_DIM]{return Err(CandleError::Msg(format!("{key}: invalid fused QKV shape {shape:?}")));}
                            ["to_q","to_k","to_v"].iter().enumerate().map(|(i,leaf)|SourceView::Rows{name:format!("{prefix}.attention.{leaf}.weight"),first:i*DIT_DIM,rows:DIT_DIM}).collect()
                        } else if key.ends_with(".attention.qkv.bias"){return Err(CandleError::Msg(format!("unexpected fused attention bias {key}")));}
                        else {vec![SourceView::Whole(remap_dit_key(key))]}
                    }
                    CombinedComponent::TextEncoder=>vec![SourceView::Whole(key.to_owned())],
                    CombinedComponent::Vae=>{
                        let name=remap_vae_key(key)?;
                        if is_vae_attn_proj_weight(&name){
                            match shape { [rows,cols,1,1]|[rows,cols]=>vec![SourceView::Matrix{name,rows:*rows,cols:*cols}],_=>return Err(CandleError::Msg(format!("{key}: unexpected VAE projection shape {shape:?}"))) }
                        }else{vec![SourceView::Whole(name)]}
                    }
                })
            })?;
            if combined && !seen.into_iter().all(|v|v){return Err(CandleError::Msg("z-image combined checkpoint is missing a component".into()));}
            Ok(builder)
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) enum ComfyuiWeights {
    Separate(Box<SeparateComfyuiWeights>),
    Combined(Box<candle_gen::gen_core::PinnedWeightsFile>),
}

#[derive(Clone, Debug)]
pub(crate) struct SeparateComfyuiWeights {
    transformer_file: candle_gen::gen_core::PinnedWeightsFile,
    text_encoder_file: Option<candle_gen::gen_core::PinnedWeightsFile>,
    vae_file: candle_gen::gen_core::PinnedWeightsFile,
}

#[cfg(test)]
pub(crate) struct ComponentMaps {
    pub transformer: HashMap<String, Tensor>,
    pub text_encoder: HashMap<String, Tensor>,
    pub vae: HashMap<String, Tensor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CombinedComponent {
    Transformer,
    TextEncoder,
    Vae,
}

pub(crate) const COMBINED_TEXT_ENCODER_PREFIXES: &[&str] = &[
    "conditioner.embedders.0.transformer.",
    "text_encoders.qwen3_4b.transformer.",
    "text_encoders.qwen_3_4b.transformer.",
    "text_encoder.",
];

/// Classify one fused-checkpoint key through the exact prefix inventory used by the real loader.
/// Memory phase facts call this same seam, so accounting cannot assign a tensor to a different phase
/// than [`split_combined_checkpoint`] later loads it into.
pub(crate) fn combined_component_key(key: &str) -> Option<(CombinedComponent, &str)> {
    if let Some(rest) = key
        .strip_prefix("model.diffusion_model.")
        .or_else(|| key.strip_prefix("transformer."))
    {
        Some((CombinedComponent::Transformer, rest))
    } else if let Some(rest) = COMBINED_TEXT_ENCODER_PREFIXES
        .iter()
        .find_map(|prefix| key.strip_prefix(prefix))
    {
        Some((CombinedComponent::TextEncoder, rest))
    } else {
        key.strip_prefix("first_stage_model.")
            .or_else(|| key.strip_prefix("vae."))
            .map(|rest| (CombinedComponent::Vae, rest))
    }
}

/// Split a fused community checkpoint into the three Z-Image component maps.
///
/// Both diffusers-style component prefixes and the common LDM/ComfyUI fused
/// prefixes are accepted. Unprefixed tensors are intentionally rejected: in a
/// fused file their ownership is ambiguous and guessing can silently assemble a
/// model from the wrong family.
#[cfg(test)]
pub(crate) fn split_combined_checkpoint(src: HashMap<String, Tensor>) -> Result<ComponentMaps> {
    let mut transformer = HashMap::new();
    let mut text_encoder = HashMap::new();
    let mut vae = HashMap::new();
    for (key, tensor) in src {
        let Some((component, mapped)) = combined_component_key(&key) else {
            return Err(CandleError::Msg(format!(
                "z-image combined checkpoint tensor {key:?} has no component mapping"
            )));
        };
        let (component_name, map) = match component {
            CombinedComponent::Transformer => ("transformer", &mut transformer),
            CombinedComponent::TextEncoder => ("text encoder", &mut text_encoder),
            CombinedComponent::Vae => ("VAE", &mut vae),
        };
        if mapped.is_empty() {
            return Err(CandleError::Msg(format!(
                "z-image combined checkpoint tensor {key:?} maps to an empty {component_name} key"
            )));
        }
        if map.insert(mapped.to_owned(), tensor).is_some() {
            return Err(CandleError::Msg(format!(
                "z-image combined checkpoint tensor {key:?} collides at {component_name} key {mapped:?}"
            )));
        }
    }
    for (name, map) in [
        ("transformer", &transformer),
        ("text encoder", &text_encoder),
        ("VAE", &vae),
    ] {
        if map.is_empty() {
            return Err(CandleError::Msg(format!(
                "z-image combined checkpoint is missing the {name} component"
            )));
        }
    }
    Ok(ComponentMaps {
        transformer,
        text_encoder,
        vae,
    })
}

/// Normalize dense, plain-fp8, and companion-scaled-fp8 tensors to the
/// requested compute dtype. Supported scale spellings are ComfyUI
/// `.scale_weight` and inline `.weight_scale`; activation-scale companions are
/// consumed but never applied.
#[cfg(test)]
pub(crate) fn normalize_fp8_map(
    mut src: HashMap<String, Tensor>,
    dtype: DType,
    what: &str,
) -> Result<HashMap<String, Tensor>> {
    let keys: Vec<String> = src.keys().cloned().collect();
    let mut out = HashMap::with_capacity(src.len());
    for key in keys {
        if key == "scaled_fp8"
            || key.ends_with(".scale_weight")
            || key.ends_with(".weight_scale")
            || key.ends_with(".scale_input")
            || key.ends_with(".input_scale")
        {
            continue;
        }
        let tensor = src
            .remove(&key)
            .ok_or_else(|| CandleError::Msg(format!("{what}: missing tensor {key:?}")))?;
        if tensor.dtype().is_int() {
            out.insert(key, tensor);
            continue;
        }
        let scale = if tensor.dtype() == DType::F8E4M3 {
            let base = key.strip_suffix(".weight").unwrap_or(&key);
            src.get(&format!("{base}.scale_weight"))
                .or_else(|| src.get(&format!("{base}.weight_scale")))
        } else {
            None
        };
        let value = match scale {
            Some(scale) => {
                let values = scale
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                if values.len() != 1 {
                    return Err(CandleError::Msg(format!(
                        "{what}: scale companion for {key:?} must contain one scalar, got {} values",
                        values.len()
                    )));
                }
                tensor
                    .to_dtype(DType::F32)?
                    .affine(values[0] as f64, 0.0)?
                    .to_dtype(dtype)?
            }
            None => tensor.to_dtype(dtype)?,
        };
        out.insert(key, value);
    }
    Ok(out)
}

/// Z-Image DiT hidden size (`Config::z_image_turbo().dim`). The fused attention
/// projection is `[3 * DIM, DIM]`; each split slice is `[DIM, DIM]`.
const DIT_DIM: usize = 3840;

/// The VAE has four resolution levels (`block_out_channels = [128,256,512,512]`).
/// The diffusers decoder numbers its `up_blocks` in the reverse order of the ldm
/// `decoder.up.*` (candle `z_image::vae` Decoder: "up_blocks order is reversed from
/// encoder down_blocks"), so `up.i` → `up_blocks.(N-1-i)`.
const VAE_LEVELS: usize = 4;

// ---------------------------------------------------------------------------
// DiT: ComfyUI-native → diffusers/candle `ZImageTransformer2DModel` keys
// ---------------------------------------------------------------------------

/// Remap a ComfyUI Z-Image DiT tensor map to the key schema
/// `candle_transformers::models::z_image::transformer::ZImageTransformer2DModel`
/// reads. Two transforms, everything else a pass-through:
///
/// 1. **Split** the fused `{blk}.attention.qkv.weight` `[3·DIM, DIM]` into
///    `{blk}.attention.{to_q,to_k,to_v}.weight` `[DIM, DIM]` each (row-split, q/k/v
///    order). This is the entire 453→521 tensor-count difference (+2 per block ×
///    34 blocks); nothing is synthesized or dropped.
/// 2. **Rename** the leaf names the two schemas spell differently:
///    `attention.q_norm`→`attention.norm_q`, `attention.k_norm`→`attention.norm_k`,
///    `attention.out`→`attention.to_out.0`; and the single-aspect head wrappers
///    `x_embedder`→`all_x_embedder.2-1`, `final_layer`→`all_final_layer.2-1`.
///
/// The block prefixes (`noise_refiner.N`, `context_refiner.N`, `layers.N`), the
/// SwiGLU `feed_forward.w{1,2,3}`, the pre/post norms, `adaLN_modulation`,
/// `cap_embedder`, `t_embedder`, and the pad tokens already match and pass through.
///
/// Errors if a fused `qkv` weight is not `[3·DIM, DIM]` — a shape we do not
/// recognize is a wrong-file/wrong-family signal, surfaced rather than mis-split
/// (no silent fallback).
#[cfg(test)]
pub fn remap_dit_comfyui_to_diffusers(
    src: HashMap<String, Tensor>,
) -> Result<HashMap<String, Tensor>> {
    let mut out = HashMap::with_capacity(src.len() + 128);
    for (key, tensor) in src {
        if let Some(prefix) = key.strip_suffix(".attention.qkv.weight") {
            let (q, k, v) = split_fused_qkv(&key, &tensor)?;
            out.insert(format!("{prefix}.attention.to_q.weight"), q);
            out.insert(format!("{prefix}.attention.to_k.weight"), k);
            out.insert(format!("{prefix}.attention.to_v.weight"), v);
            continue;
        }
        if key.ends_with(".attention.qkv.bias") {
            // Z-Image-Turbo attention is bias-free; a qkv bias would need the same
            // 3-way split. Reject rather than silently mishandle it.
            return Err(CandleError::Msg(format!(
                "z-image ComfyUI remap: unexpected fused attention bias {key:?} \
                 (Z-Image-Turbo attention is bias-free)"
            )));
        }
        out.insert(remap_dit_key(&key), tensor);
    }
    Ok(out)
}

/// Row-split a fused `[3·DIM, DIM]` projection into its q, k, v thirds.
#[cfg(test)]
fn split_fused_qkv(key: &str, qkv: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let dims = qkv.dims();
    if dims != [3 * DIT_DIM, DIT_DIM] {
        return Err(CandleError::Msg(format!(
            "z-image ComfyUI remap: fused {key:?} has shape {dims:?}, expected [{}, {DIT_DIM}]",
            3 * DIT_DIM
        )));
    }
    let q = qkv.narrow(0, 0, DIT_DIM)?.contiguous()?;
    let k = qkv.narrow(0, DIT_DIM, DIT_DIM)?.contiguous()?;
    let v = qkv.narrow(0, 2 * DIT_DIM, DIT_DIM)?.contiguous()?;
    Ok((q, k, v))
}

/// The non-qkv leaf-name renames. Applied to a single key; returns the diffusers
/// spelling (or the key unchanged when no rule matches).
fn remap_dit_key(key: &str) -> String {
    // Per-block attention leaf renames (substring — the block prefix is arbitrary).
    if let Some(rest) = key.strip_suffix(".attention.q_norm.weight") {
        return format!("{rest}.attention.norm_q.weight");
    }
    if let Some(rest) = key.strip_suffix(".attention.k_norm.weight") {
        return format!("{rest}.attention.norm_k.weight");
    }
    if let Some((head, tail)) = split_once_infix(key, ".attention.out.") {
        return format!("{head}.attention.to_out.0.{tail}");
    }
    // Single-aspect head wrappers: ComfyUI collapses the multi-aspect
    // `all_*.<patch>-<f_patch>` path to the bare name; candle keeps `2-1`.
    if let Some(tail) = key.strip_prefix("x_embedder.") {
        return format!("all_x_embedder.2-1.{tail}");
    }
    if let Some(tail) = key.strip_prefix("final_layer.") {
        return format!("all_final_layer.2-1.{tail}");
    }
    key.to_string()
}

// ---------------------------------------------------------------------------
// VAE: BFL/ldm ("flux autoencoder") → diffusers `AutoEncoderKL` keys
// ---------------------------------------------------------------------------

/// Remap a ComfyUI Z-Image VAE tensor map (BFL/ldm "flux autoencoder" layout) to
/// the diffusers `AutoencoderKL` schema `candle_transformers::models::z_image::vae`
/// reads. Z-Image aliases the FLUX.1 latent space, so `vae/ae.safetensors` is the
/// FLUX ldm autoencoder; the diffusers loader wants a different naming.
///
/// Structural renames (values are byte-identical — this is a pure key/shape map):
/// * `{enc,dec}.conv_in`/`conv_out` pass through; `norm_out`→`conv_norm_out`.
/// * `encoder.down.{i}.block.{j}` → `encoder.down_blocks.{i}.resnets.{j}`;
///   `.downsample.conv` → `.downsamplers.0.conv`.
/// * `decoder.up.{i}.block.{j}` → `decoder.up_blocks.{N-1-i}.resnets.{j}` (the
///   **reversed** up-block index); `.upsample.conv` → `.upsamplers.0.conv`.
/// * `{enc,dec}.mid.block_1/block_2` → `mid_block.resnets.0/1`.
/// * `nin_shortcut` → `conv_shortcut`.
/// * mid attention `mid.attn_1`: `norm`→`group_norm`; `q/k/v`→`to_q/to_k/to_v`;
///   `proj_out`→`to_out.0`. The ldm attention projections are Conv2d 1×1
///   (`[C, C, 1, 1]`); diffusers attention is `Linear` (`[C, C]`), so their
///   **weights are squeezed** `[C,C,1,1]→[C,C]` (biases pass through).
///
/// Errors on an attention weight whose trailing dims are not `1×1` (an unexpected
/// VAE shape — surfaced, not reshaped blindly).
#[cfg(test)]
pub fn remap_vae_ldm_to_diffusers(src: HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>> {
    let mut out = HashMap::with_capacity(src.len());
    for (key, tensor) in src {
        let new_key = remap_vae_key(&key)?;
        // Squeeze the ldm 1×1-conv attention projection weights to diffusers Linear.
        let tensor = if is_vae_attn_proj_weight(&new_key) {
            squeeze_conv1x1_to_linear(&key, &tensor)?
        } else {
            tensor
        };
        out.insert(new_key, tensor);
    }
    Ok(out)
}

/// Map one ldm VAE key to its diffusers spelling. Splits on the fixed prefixes so
/// the per-level index arithmetic (and the decoder reversal) is explicit.
fn remap_vae_key(key: &str) -> Result<String> {
    for stem in ["encoder", "decoder"] {
        let Some(rest) = key.strip_prefix(&format!("{stem}.")) else {
            continue;
        };
        // Level blocks: `down.{i}.…` (encoder) / `up.{i}.…` (decoder).
        let level_word = if stem == "encoder" { "down" } else { "up" };
        if let Some(after) = rest.strip_prefix(&format!("{level_word}.")) {
            return remap_vae_level(stem, level_word, after);
        }
        // Mid block.
        if let Some(after) = rest.strip_prefix("mid.") {
            return Ok(format!("{stem}.mid_block.{}", remap_vae_mid(after)));
        }
        // Top-level conv_in / conv_out pass through; norm_out → conv_norm_out.
        if let Some(tail) = rest.strip_prefix("norm_out.") {
            return Ok(format!("{stem}.conv_norm_out.{tail}"));
        }
        return Ok(key.to_string());
    }
    Ok(key.to_string())
}

/// `down.{i}.…` / `up.{i}.…` → `{down_blocks|up_blocks}.{idx}.…`, applying the
/// decoder up-block index reversal and `block.j`→`resnets.j`,
/// `downsample/upsample.conv`→`downsamplers/upsamplers.0.conv`,
/// `nin_shortcut`→`conv_shortcut`.
fn remap_vae_level(stem: &str, level_word: &str, after: &str) -> Result<String> {
    let (idx_str, tail) = after.split_once('.').ok_or_else(|| {
        CandleError::Msg(format!(
            "z-image ComfyUI VAE remap: malformed level key {after:?}"
        ))
    })?;
    let idx: usize = idx_str.parse().map_err(|_| {
        CandleError::Msg(format!(
            "z-image ComfyUI VAE remap: bad level index in {after:?}"
        ))
    })?;
    let (blocks_word, sampler_word, block_idx) = if level_word == "down" {
        ("down_blocks", "downsamplers", idx)
    } else {
        // Decoder up-blocks are numbered in reverse of the ldm `up.*`.
        ("up_blocks", "upsamplers", VAE_LEVELS - 1 - idx)
    };
    if let Some(rest) = tail.strip_prefix("block.") {
        let (j, leaf) = rest.split_once('.').ok_or_else(|| {
            CandleError::Msg(format!(
                "z-image ComfyUI VAE remap: malformed block key {tail:?}"
            ))
        })?;
        let leaf = leaf.replacen("nin_shortcut.", "conv_shortcut.", 1);
        return Ok(format!(
            "{stem}.{blocks_word}.{block_idx}.resnets.{j}.{leaf}"
        ));
    }
    if let Some(rest) = tail
        .strip_prefix("downsample.")
        .or_else(|| tail.strip_prefix("upsample."))
    {
        // ldm `.downsample.conv.*` / `.upsample.conv.*` → `.{sampler}.0.conv.*`.
        let rest = rest.strip_prefix("conv.").unwrap_or(rest);
        return Ok(format!(
            "{stem}.{blocks_word}.{block_idx}.{sampler_word}.0.conv.{rest}"
        ));
    }
    Err(CandleError::Msg(format!(
        "z-image ComfyUI VAE remap: unrecognized level sub-key {tail:?}"
    )))
}

/// `mid.…` sub-key → diffusers `mid_block.…`.
fn remap_vae_mid(after: &str) -> String {
    if let Some(tail) = after.strip_prefix("block_1.") {
        return format!("resnets.0.{tail}");
    }
    if let Some(tail) = after.strip_prefix("block_2.") {
        return format!("resnets.1.{tail}");
    }
    if let Some(tail) = after.strip_prefix("attn_1.") {
        let mapped = if let Some(t) = tail.strip_prefix("norm.") {
            format!("group_norm.{t}")
        } else if let Some(t) = tail.strip_prefix("q.") {
            format!("to_q.{t}")
        } else if let Some(t) = tail.strip_prefix("k.") {
            format!("to_k.{t}")
        } else if let Some(t) = tail.strip_prefix("v.") {
            format!("to_v.{t}")
        } else if let Some(t) = tail.strip_prefix("proj_out.") {
            format!("to_out.0.{t}")
        } else {
            tail.to_string()
        };
        return format!("attentions.0.{mapped}");
    }
    after.to_string()
}

/// True for the four diffusers mid-attention projection **weights** whose ldm
/// source is a 1×1 conv that must be squeezed to a Linear.
fn is_vae_attn_proj_weight(diffusers_key: &str) -> bool {
    diffusers_key.contains(".attentions.0.")
        && (diffusers_key.ends_with(".to_q.weight")
            || diffusers_key.ends_with(".to_k.weight")
            || diffusers_key.ends_with(".to_v.weight")
            || diffusers_key.ends_with(".to_out.0.weight"))
}

/// `[C, C, 1, 1]` conv weight → `[C, C]` Linear weight. Errors if the trailing
/// spatial dims are not 1×1.
#[cfg(test)]
fn squeeze_conv1x1_to_linear(key: &str, w: &Tensor) -> Result<Tensor> {
    let dims = w.dims();
    match dims {
        [o, i, 1, 1] => Ok(w.reshape((*o, *i))?),
        // Already a Linear (a diffusers-format VAE slipped through) — leave it.
        [_, _] => Ok(w.clone()),
        _ => Err(CandleError::Msg(format!(
            "z-image ComfyUI VAE remap: attention weight {key:?} has shape {dims:?}, \
             expected [C, C, 1, 1] (ldm 1×1 conv) or [C, C] (diffusers Linear)"
        ))),
    }
}

/// `split_once` on a substring: returns the text before and after the first
/// occurrence of `infix`, or `None` when absent.
fn split_once_infix<'a>(s: &'a str, infix: &str) -> Option<(&'a str, &'a str)> {
    let idx = s.find(infix)?;
    Some((&s[..idx], &s[idx + infix.len()..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::{DType, Device, Tensor};

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn combined_fp8_native_projection_owners() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        use candle_gen::candle_core::DeviceLocation;
        use candle_gen::gen_core::{LoadSpec, WeightsSource};
        use candle_gen::quant::{DenseLinear, QLinear};
        use safetensors::tensor::{serialize_to_file, Dtype, TensorView};

        // Shipping physical keys and widths: SeeSee21/Z-Image-Turbo-AIO at
        // c9cab2ab0d2403d3795e8f23a36c3510e312ae72, z-image-turbo-fp8-aio.safetensors.
        // Header SHA-256: 203c881eeb7b4493049abf3f65092b6f331317c54d68b9f5d931bab8de9a508e.
        // The plain case has no companion scales. The scaled case adds explicit scalar controls.
        const QKV: &str = "model.diffusion_model.layers.0.attention.qkv.weight";
        const Q_PROJ: &str =
            "text_encoders.qwen3_4b.transformer.model.layers.0.self_attn.q_proj.weight";
        const TEXT_ATTENTION: &str = "model.layers.0.self_attn";
        const VAE: &str = "decoder.conv_in.weight";
        const TEXT_HIDDEN: usize = 2560;
        const TEXT_QUERIES: usize = 4096;
        const PROBES: usize = 4;

        fn codes(bands: &[u8], rows: usize, cols: usize) -> Vec<u8> {
            let mut data = vec![0_u8; bands.len() * rows * cols];
            for (band, &value) in bands.iter().enumerate() {
                for row in 0..rows {
                    let column = (row / 2 + band) % PROBES;
                    let code = if row.is_multiple_of(2) {
                        value
                    } else {
                        value | 0x80
                    };
                    data[(band * rows + row) * cols + column] = code;
                }
            }
            data
        }

        fn one_hot(width: usize, device: &Device) -> candle_gen::candle_core::Result<Tensor> {
            let mut data = vec![0_f32; PROBES * width];
            for i in 0..PROBES {
                data[i * width + i] = 1.0;
            }
            Tensor::from_vec(data, (PROBES, width), device)?.to_dtype(DType::BF16)
        }

        fn assert_native(linear: &QLinear, rows: usize, cols: usize, device: &Device) {
            let QLinear::Dense(DenseLinear::Linear(linear)) = linear else {
                panic!("projection constructor lost its native Candle Linear");
            };
            let operand = linear.native_weight().expect("retained source operand");
            assert_eq!(operand.format_id(), "fp8-e4m3-scalar-v1");
            assert_eq!(operand.dims(), (rows, cols));
            assert!(operand.device().same_device(device));
        }

        fn assert_product(
            output: Tensor,
            device: &Device,
            rows: usize,
            band: usize,
            coefficient: f32,
        ) -> candle_gen::candle_core::Result<()> {
            assert_eq!(output.dims(), &[PROBES, rows]);
            assert_eq!(output.dtype(), DType::BF16);
            assert!(output.device().same_device(device));
            // Independent coefficient oracle. Each input is a basis vector, so the
            // selected dyadic coefficient is exactly representable, including in BF16.
            let output = output
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (i, value) in output.into_iter().enumerate() {
                let row = i % rows;
                let selected = ((row / 2 + band) % PROBES) * rows + row;
                let expected = if i != selected {
                    0.0
                } else if row.is_multiple_of(2) {
                    coefficient
                } else {
                    -coefficient
                };
                assert_eq!(value, expected, "band {band}, element {i}");
            }
            Ok(())
        }

        let device = Device::new_cuda(0)?;
        assert_eq!(device.location(), DeviceLocation::Cuda { gpu_id: 0 });
        let temp = tempfile::tempdir()?;
        let qkv = codes(&[0x38, 0x40, 0x44], DIT_DIM, DIT_DIM);
        let text = codes(&[0x48], TEXT_QUERIES, TEXT_HIDDEN);
        let dit_input = one_hot(DIT_DIM, &device)?;
        let text_input = one_hot(TEXT_HIDDEN, &device)?;
        for (name, scales) in [("plain", None), ("scaled", Some((0.5_f32, 2.0_f32)))] {
            eprintln!("Checking {name} combined FP8 source");
            let path = temp.path().join(format!("{name}.safetensors"));
            let (dit_scale, text_scale) = scales.unwrap_or((1.0, 1.0));
            let ds = dit_scale.to_le_bytes();
            let ts = text_scale.to_le_bytes();
            let mut entries = vec![
                (
                    QKV,
                    TensorView::new(Dtype::F8_E4M3, vec![3 * DIT_DIM, DIT_DIM], &qkv)?,
                ),
                (
                    Q_PROJ,
                    TensorView::new(Dtype::F8_E4M3, vec![TEXT_QUERIES, TEXT_HIDDEN], &text)?,
                ),
                (
                    "vae.decoder.conv_in.weight",
                    TensorView::new(Dtype::BF16, vec![1], &[0, 0])?,
                ),
            ];
            if scales.is_some() {
                entries.extend([
                    ("model.diffusion_model.layers.0.attention.qkv.scale_weight",
                     TensorView::new(Dtype::F32, vec![], &ds)?),
                    ("text_encoders.qwen3_4b.transformer.model.layers.0.self_attn.q_proj.weight_scale",
                     TensorView::new(Dtype::F32, vec![], &ts)?),
                ]);
            }
            serialize_to_file(entries, None, &path)?;
            let spec = LoadSpec::new(WeightsSource::File(path.clone()));
            let source = ComfyuiSources::combined(spec.file_pin_for(&path)?, temp.path().into())?;
            let dit = source.builder(CombinedComponent::Transformer, DType::BF16, &device)?;
            let te = source.builder(CombinedComponent::TextEncoder, DType::BF16, &device)?;
            let vae = source.builder(CombinedComponent::Vae, DType::BF16, &device)?;
            assert!(vae.contains_tensor(VAE));
            assert!(!dit.contains_tensor(VAE) && !te.contains_tensor(VAE));
            let dit_projection = "layers.0.attention.to_q.weight";
            let text_projection = "model.layers.0.self_attn.q_proj.weight";
            assert!(dit.contains_tensor(dit_projection) && te.contains_tensor(text_projection));
            assert!(!dit.contains_tensor(text_projection) && !te.contains_tensor(dit_projection));
            assert!(!vae.contains_tensor(dit_projection) && !vae.contains_tensor(text_projection));

            let attention = dit.pp("layers.0.attention");
            assert!(!attention.contains_tensor("qkv.weight"));
            for (band, key) in ["to_q", "to_k", "to_v"].into_iter().enumerate() {
                let proj = crate::dit::combined_fp8_attention_projection(&attention, key)?;
                assert_native(
                    proj.base_qlinear().expect("shared projection storage"),
                    DIT_DIM,
                    DIT_DIM,
                    &device,
                );
                let actual = __model_proof_output!(proj.forward(&dit_input))?;
                assert_product(
                    actual,
                    &device,
                    DIT_DIM,
                    band,
                    (band + 1) as f32 * dit_scale,
                )?;
            }
            let proj =
                crate::text_encoder::combined_fp8_qwen3_q_projection(&te.pp(TEXT_ATTENTION))?;
            assert_native(&proj, TEXT_QUERIES, TEXT_HIDDEN, &device);
            let actual = __model_proof_output!(proj.forward(&text_input))?;
            assert_product(actual, &device, TEXT_QUERIES, 0, 4.0 * text_scale)?;
            device.synchronize()?;
            source.ensure_unchanged()?;
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED comfyui::tests::combined_fp8_native_projection_owners");
        Ok(())
    }

    fn w(dims: &[usize]) -> Tensor {
        Tensor::zeros(dims, DType::F32, &Device::Cpu).unwrap()
    }

    // --- DiT ------------------------------------------------------------------

    #[test]
    fn dit_splits_fused_qkv_into_thirds() {
        let mut src = HashMap::new();
        // A recognizable fused qkv: rows 0..DIM = 1s (q), DIM..2DIM = 2s (k), rest = 3s (v).
        let q = Tensor::full(1f32, (DIT_DIM, DIT_DIM), &Device::Cpu).unwrap();
        let k = Tensor::full(2f32, (DIT_DIM, DIT_DIM), &Device::Cpu).unwrap();
        let v = Tensor::full(3f32, (DIT_DIM, DIT_DIM), &Device::Cpu).unwrap();
        let qkv = Tensor::cat(&[&q, &k, &v], 0).unwrap();
        src.insert("layers.0.attention.qkv.weight".to_string(), qkv);

        let out = remap_dit_comfyui_to_diffusers(src).unwrap();
        assert!(!out.contains_key("layers.0.attention.qkv.weight"));
        for (name, expect) in [("to_q", 1f32), ("to_k", 2f32), ("to_v", 3f32)] {
            let t = out
                .get(&format!("layers.0.attention.{name}.weight"))
                .unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(t.dims(), &[DIT_DIM, DIT_DIM]);
            assert_eq!(
                t.flatten_all().unwrap().to_vec1::<f32>().unwrap()[0],
                expect
            );
        }
    }

    #[test]
    fn dit_renames_norms_out_and_head_wrappers() {
        let mut src = HashMap::new();
        src.insert("layers.3.attention.q_norm.weight".into(), w(&[128]));
        src.insert("layers.3.attention.k_norm.weight".into(), w(&[128]));
        src.insert(
            "noise_refiner.1.attention.out.weight".into(),
            w(&[DIT_DIM, DIT_DIM]),
        );
        src.insert("x_embedder.weight".into(), w(&[DIT_DIM, 64]));
        src.insert("x_embedder.bias".into(), w(&[DIT_DIM]));
        src.insert("final_layer.linear.weight".into(), w(&[64, DIT_DIM]));
        src.insert(
            "final_layer.adaLN_modulation.1.weight".into(),
            w(&[DIT_DIM, 256]),
        );
        // Pass-throughs.
        src.insert(
            "layers.3.feed_forward.w1.weight".into(),
            w(&[10240, DIT_DIM]),
        );
        src.insert("cap_embedder.0.weight".into(), w(&[2560]));

        let out = remap_dit_comfyui_to_diffusers(src).unwrap();
        assert!(out.contains_key("layers.3.attention.norm_q.weight"));
        assert!(out.contains_key("layers.3.attention.norm_k.weight"));
        assert!(out.contains_key("noise_refiner.1.attention.to_out.0.weight"));
        assert!(out.contains_key("all_x_embedder.2-1.weight"));
        assert!(out.contains_key("all_x_embedder.2-1.bias"));
        assert!(out.contains_key("all_final_layer.2-1.linear.weight"));
        assert!(out.contains_key("all_final_layer.2-1.adaLN_modulation.1.weight"));
        // Unchanged keys stay put.
        assert!(out.contains_key("layers.3.feed_forward.w1.weight"));
        assert!(out.contains_key("cap_embedder.0.weight"));
    }

    #[test]
    fn dit_rejects_wrongly_shaped_qkv() {
        let mut src = HashMap::new();
        src.insert("layers.0.attention.qkv.weight".into(), w(&[100, 100]));
        assert!(remap_dit_comfyui_to_diffusers(src).is_err());
    }

    #[test]
    fn combined_checkpoint_splits_both_prefix_families() {
        let mut src = HashMap::new();
        src.insert("model.diffusion_model.layers.0.weight".into(), w(&[2, 2]));
        src.insert(
            "text_encoders.qwen3_4b.transformer.model.embed_tokens.weight".into(),
            w(&[2, 2]),
        );
        src.insert(
            "first_stage_model.decoder.conv_in.weight".into(),
            w(&[2, 2]),
        );
        let maps = split_combined_checkpoint(src).unwrap();
        assert!(maps.transformer.contains_key("layers.0.weight"));
        assert!(maps.text_encoder.contains_key("model.embed_tokens.weight"));
        assert!(maps.vae.contains_key("decoder.conv_in.weight"));
    }

    #[test]
    fn combined_checkpoint_rejects_unmapped_and_colliding_keys() {
        let mut unmapped = HashMap::new();
        unmapped.insert("foreign.tensor".into(), w(&[1]));
        let error = match split_combined_checkpoint(unmapped) {
            Ok(_) => panic!("foreign keys must fail closed"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("no component mapping"), "got: {error}");

        let mut colliding = HashMap::new();
        colliding.insert("model.diffusion_model.layers.0.weight".into(), w(&[1]));
        colliding.insert("transformer.layers.0.weight".into(), w(&[1]));
        let error = match split_combined_checkpoint(colliding) {
            Ok(_) => panic!("two aliases may not map onto one tensor"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("collides"), "got: {error}");
    }

    #[test]
    fn fp8_normalization_applies_scalar_scale_and_drops_companions() {
        let mut src = HashMap::new();
        src.insert(
            "layers.0.weight".into(),
            Tensor::full(2f32, (2, 2), &Device::Cpu)
                .unwrap()
                .to_dtype(DType::F8E4M3)
                .unwrap(),
        );
        src.insert(
            "layers.0.scale_weight".into(),
            Tensor::new(3f32, &Device::Cpu).unwrap(),
        );
        src.insert(
            "layers.0.scale_input".into(),
            Tensor::new(0.5f32, &Device::Cpu).unwrap(),
        );
        let out = normalize_fp8_map(src, DType::BF16, "test").unwrap();
        assert_eq!(out.len(), 1);
        let values = out["layers.0.weight"]
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(values.iter().all(|&value| value == 6.0));

        let mut src = HashMap::new();
        src.insert(
            "cap_pad_token".into(),
            Tensor::full(2f32, (2, 2), &Device::Cpu)
                .unwrap()
                .to_dtype(DType::F8E4M3)
                .unwrap(),
        );
        src.insert(
            "cap_pad_token.scale_weight".into(),
            Tensor::new(3f32, &Device::Cpu).unwrap(),
        );
        let out = normalize_fp8_map(src, DType::BF16, "test").unwrap();
        let values = out["cap_pad_token"]
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(values.iter().all(|&value| value == 6.0));
    }

    // --- VAE ------------------------------------------------------------------

    #[test]
    fn vae_encoder_down_blocks_map_without_reversal() {
        assert_eq!(
            remap_vae_key("encoder.down.0.block.0.conv1.weight").unwrap(),
            "encoder.down_blocks.0.resnets.0.conv1.weight"
        );
        assert_eq!(
            remap_vae_key("encoder.down.2.block.1.nin_shortcut.weight").unwrap(),
            "encoder.down_blocks.2.resnets.1.conv_shortcut.weight"
        );
        assert_eq!(
            remap_vae_key("encoder.down.1.downsample.conv.weight").unwrap(),
            "encoder.down_blocks.1.downsamplers.0.conv.weight"
        );
    }

    #[test]
    fn vae_decoder_up_blocks_are_reversed() {
        // ldm up.0 (highest res, last decode) → diffusers up_blocks.3.
        assert_eq!(
            remap_vae_key("decoder.up.0.block.2.conv2.weight").unwrap(),
            "decoder.up_blocks.3.resnets.2.conv2.weight"
        );
        // ldm up.3 (lowest res, first decode) → diffusers up_blocks.0.
        assert_eq!(
            remap_vae_key("decoder.up.3.upsample.conv.weight").unwrap(),
            "decoder.up_blocks.0.upsamplers.0.conv.weight"
        );
    }

    #[test]
    fn vae_mid_block_and_attention_names() {
        assert_eq!(
            remap_vae_key("encoder.mid.block_1.conv1.weight").unwrap(),
            "encoder.mid_block.resnets.0.conv1.weight"
        );
        assert_eq!(
            remap_vae_key("decoder.mid.block_2.norm2.bias").unwrap(),
            "decoder.mid_block.resnets.1.norm2.bias"
        );
        assert_eq!(
            remap_vae_key("decoder.mid.attn_1.norm.weight").unwrap(),
            "decoder.mid_block.attentions.0.group_norm.weight"
        );
        assert_eq!(
            remap_vae_key("decoder.mid.attn_1.q.weight").unwrap(),
            "decoder.mid_block.attentions.0.to_q.weight"
        );
        assert_eq!(
            remap_vae_key("decoder.mid.attn_1.proj_out.bias").unwrap(),
            "decoder.mid_block.attentions.0.to_out.0.bias"
        );
    }

    #[test]
    fn vae_top_level_conv_and_norm() {
        assert_eq!(
            remap_vae_key("encoder.conv_in.weight").unwrap(),
            "encoder.conv_in.weight"
        );
        assert_eq!(
            remap_vae_key("decoder.conv_out.bias").unwrap(),
            "decoder.conv_out.bias"
        );
        assert_eq!(
            remap_vae_key("encoder.norm_out.weight").unwrap(),
            "encoder.conv_norm_out.weight"
        );
    }

    #[test]
    fn vae_squeezes_conv1x1_attention_weight_to_linear() {
        let mut src = HashMap::new();
        src.insert("decoder.mid.attn_1.q.weight".into(), w(&[512, 512, 1, 1]));
        src.insert("decoder.mid.attn_1.q.bias".into(), w(&[512]));
        src.insert("decoder.mid.attn_1.norm.weight".into(), w(&[512]));

        let out = remap_vae_ldm_to_diffusers(src).unwrap();
        let q = out
            .get("decoder.mid_block.attentions.0.to_q.weight")
            .unwrap();
        assert_eq!(q.dims(), &[512, 512], "1×1 conv weight squeezed to Linear");
        // Bias and group_norm are not reshaped.
        assert_eq!(
            out.get("decoder.mid_block.attentions.0.to_q.bias")
                .unwrap()
                .dims(),
            &[512]
        );
        assert_eq!(
            out.get("decoder.mid_block.attentions.0.group_norm.weight")
                .unwrap()
                .dims(),
            &[512]
        );
    }
}
