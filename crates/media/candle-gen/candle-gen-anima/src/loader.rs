//! Assemble the Anima components from the on-disk `split_files/` layout — the candle transcription of
//! `mlx-gen-anima`'s `loader.rs`.
//!
//! The DiT safetensors bundles BOTH the Cosmos DiT (`{prefix}.*`) and the `AnimaTextConditioner`
//! (`{prefix}.llm_adapter.*`). We detect the root `{prefix}` from the checkpoint keys and build both
//! from the same mmap'd VarBuilder with their respective sub-prefixes.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use candle_gen::candle_core::safetensors as cst;
use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::weightsmeta::Dtype;
use candle_gen::gen_core::{safetensors_path_tensor_headers, AdapterSpec, Quant, WeightsSource};
use candle_gen::{CandleError, Result};

use crate::adapters::{
    apply_anima_adapters_with_report, install_anima_residuals_with_report, AnimaAdapterReport,
};
use crate::conditioner::AnimaTextConditioner;
use crate::config::{ConditionerConfig, DitConfig, Qwen3Config, Variant};
use crate::text_encoder::AnimaQwen3;
use crate::tokenizer::AnimaTokenizers;
use crate::transformer::CosmosDiT;
use crate::vae::{load_vae, QwenVae};

/// A key that unambiguously fixes the DiT root prefix (present in every Anima DiT file). The root is
/// `net` for the base cut, `model.diffusion_model` for turbo/aesthetic — so we DETECT it. A hardcoded
/// `net.` would silently drop the 134.7M-param conditioner (`{prefix}.llm_adapter.*`) for two of the
/// three variants (the exact bug in HuggingFace's own `convert_anima_to_diffusers.py`).
const PREFIX_ANCHOR: &str = ".x_embedder.proj.1.weight";

pub(crate) const TEXT_ENCODER_FILE: &str = "text_encoders/qwen_3_06b_base.safetensors";
pub(crate) const VAE_FILE: &str = "vae/qwen_image_vae.safetensors";

/// The compute dtype for the DiT / conditioner / text encoder: bf16 on the GPU backends (the native
/// checkpoint dtype), f32 on CPU (bf16 CPU kernels are slow/unsupported, and f32 is the parity lane).
pub fn compute_dtype() -> DType {
    #[cfg(any(feature = "cuda", feature = "metal"))]
    {
        DType::BF16
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        DType::F32
    }
}

/// Detect the DiT root prefix (`net` or `model.diffusion_model`) from a safetensors file's keys — port
/// of `detect_dit_prefix`. Errors (never assumes) if no anchor key is present.
pub fn detect_dit_prefix(dit_path: &Path) -> Result<String> {
    // Header-only read (capped, no mmap): the tensor names without any weight data.
    safetensors_path_tensor_headers(dit_path)?
        .into_iter()
        .map(|header| header.name)
        .find(|k| k.ends_with(PREFIX_ANCHOR))
        .map(|k| k[..k.len() - PREFIX_ANCHOR.len()].to_string())
        .ok_or_else(|| {
            CandleError::Msg(format!(
                "anima: no DiT root prefix found in {} (no key ending in {PREFIX_ANCHOR})",
                dit_path.display()
            ))
        })
}

/// Resolve the physical Q4/Q8 tier stored in `variant`'s DiT file. The header supplies both the
/// packed-code and scale shapes, so a caller cannot relabel Q4 bytes as Q8 (or vice versa) through a
/// `LoadSpec`. No tensor data is materialized.
pub fn dit_quant_tier(source: &WeightsSource, variant: Variant) -> Result<Option<Quant>> {
    let root = resolve_split_files(source)?;
    let dit_path = dit_path_for(source, &root, variant);
    if !dit_path.is_file() {
        return Err(CandleError::Msg(format!(
            "anima: DiT file not found: {}",
            dit_path.display()
        )));
    }
    dit_path_quant_tier(&dit_path)
}

/// Header-only physical packed-tier detection. Every packed affine triple must agree on the bit
/// width and match the exact U32/F32/F32 group-64 representation consumed by Anima's loader. A
/// companion `config.json` may attest that representation, but cannot redefine it.
fn dit_path_quant_tier(dit_path: &Path) -> Result<Option<Quant>> {
    // Header-only read (capped, no mmap): tensor metadata without any weight data.
    let headers = safetensors_path_tensor_headers(dit_path)?
        .into_iter()
        .map(|header| (header.name.clone(), header))
        .collect::<HashMap<_, _>>();
    let config_path = dit_path.with_file_name("config.json");
    #[cfg(feature = "model-inference-proof")]
    let mut config_consumed = false;
    let (packed_config, declared_widths) = if config_path.is_file() {
        let text = std::fs::read_to_string(&config_path).map_err(|error| {
            CandleError::Msg(format!(
                "anima: cannot read packed config {}: {error}",
                config_path.display()
            ))
        })?;
        let config = serde_json::from_str::<serde_json::Value>(&text).map_err(|error| {
            CandleError::Msg(format!(
                "anima: cannot parse packed config {}: {error}",
                config_path.display()
            ))
        })?;
        #[cfg(feature = "model-inference-proof")]
        {
            config_consumed = true;
        }
        // A Candle-native GGML tier's width declaration (`bits` plus any `overrides`, SW-7285).
        let widths = candle_gen::quant::stored_ggml::StoredGgmlWidths::from_config(&config)
            .map_err(|error| {
                CandleError::Msg(format!("anima: {}: {error}", config_path.display()))
            })?;
        (
            candle_gen::quant::PackedConfig::from_config(&config),
            widths,
        )
    } else {
        (None, None)
    };
    let group_size = packed_config
        .map(|config| usize::try_from(config.group_size))
        .transpose()
        .map_err(|_| {
            CandleError::Msg(format!(
                "anima: packed config has invalid group size in {}",
                config_path.display()
            ))
        })?
        .unwrap_or(candle_gen::quant::MLX_GROUP_SIZE);
    if group_size != candle_gen::quant::MLX_GROUP_SIZE {
        return Err(CandleError::Msg(format!(
            "anima: packed config group size {group_size} does not match the required group size {} in {}",
            candle_gen::quant::MLX_GROUP_SIZE,
            config_path.display()
        )));
    }

    let tensor_names = headers.keys().cloned().collect::<HashSet<_>>();
    let mut tier = None;
    for key in &tensor_names {
        let Some(base) = key.strip_suffix(".scales") else {
            continue;
        };
        let weight_key = format!("{base}.weight");
        let biases_key = format!("{base}.biases");
        let weight = headers.get(&weight_key).ok_or_else(|| {
            CandleError::Msg(format!(
                "anima: packed scale `{key}` has no companion `{weight_key}` in {}",
                dit_path.display()
            ))
        })?;
        let scales = &headers[key];
        let biases = headers.get(&biases_key).ok_or_else(|| {
            CandleError::Msg(format!(
                "anima: packed scale `{key}` has no companion `{biases_key}` in {}",
                dit_path.display()
            ))
        })?;
        let weight_shape = &weight.shape;
        let scales_shape = &scales.shape;
        let biases_shape = &biases.shape;
        if weight_shape.len() != 2
            || scales_shape.len() != 2
            || biases_shape.len() != 2
            || weight_shape[0] != scales_shape[0]
            || biases_shape != scales_shape
            || scales_shape[1] == 0
            || weight.dtype != Dtype::U32
            || scales.dtype != Dtype::F32
            || biases.dtype != Dtype::F32
        {
            return Err(CandleError::Msg(format!(
                "anima: malformed packed affine triple `{base}` (expected U32 weight plus shape-matched F32 scales/biases) in {}",
                dit_path.display()
            )));
        }
        let input = scales_shape[1].checked_mul(group_size).ok_or_else(|| {
            CandleError::Msg(format!(
                "anima: packed pair `{base}` input width overflows in {}",
                dit_path.display()
            ))
        })?;
        let encoded = weight_shape[1].checked_mul(32).ok_or_else(|| {
            CandleError::Msg(format!(
                "anima: packed pair `{base}` code width overflows in {}",
                dit_path.display()
            ))
        })?;
        if input == 0 || !encoded.is_multiple_of(input) {
            return Err(CandleError::Msg(format!(
                "anima: packed pair `{base}` has inconsistent code/scale shapes in {}",
                dit_path.display()
            )));
        }
        let observed = match encoded / input {
            4 => Quant::Q4,
            8 => Quant::Q8,
            bits => {
                return Err(CandleError::Msg(format!(
                    "anima: packed pair `{base}` declares unsupported Q{bits} width in {}",
                    dit_path.display()
                )));
            }
        };
        if let Some(config) = packed_config {
            let configured = match config.bits {
                4 => Quant::Q4,
                8 => Quant::Q8,
                bits => {
                    return Err(CandleError::Msg(format!(
                        "anima: packed config declares unsupported Q{bits} width in {}",
                        config_path.display()
                    )));
                }
            };
            if configured != observed {
                return Err(CandleError::Msg(format!(
                    "anima: packed config {:?} disagrees with physical {:?} codes in {}",
                    configured,
                    observed,
                    dit_path.display()
                )));
            }
        }
        if let Some(previous) = tier.replace(observed) {
            if previous != observed {
                return Err(CandleError::Msg(format!(
                    "anima: packed DiT mixes {:?} and {:?} tensors in {}",
                    previous,
                    observed,
                    dit_path.display()
                )));
            }
        }
    }
    // A Candle-native GGML tier (SW-7285) stores a packed projection as ONE `{base}.weight` of GGML
    // blocks (`U8 [out, in / 32, block_bytes]`). Under a stored-GGML marker every block is admitted
    // against its declaration (`bits` plus any `overrides`, the shared rule) and is the declared
    // tier; without one its block type is its physical width, and it must agree with the config
    // and every other packed tensor exactly like an affine triple.
    if let Some(widths) = &declared_widths {
        widths.admit_headers(headers.values()).map_err(|error| {
            CandleError::Msg(format!("anima: packed DiT {}: {error}", dit_path.display()))
        })?;
    }
    for key in &tensor_names {
        let Some(base) = key.strip_suffix(".weight") else {
            continue;
        };
        let Some((dtype, ..)) =
            candle_gen::quant::stored_ggml::stored_header_geometry(&headers[key])
        else {
            continue;
        };
        if tensor_names.contains(&format!("{base}.scales"))
            || tensor_names.contains(&format!("{base}.biases"))
        {
            return Err(CandleError::Msg(format!(
                "anima: `{base}` is stored as GGML blocks and also carries affine sidecars — a tier \
                 stores a projection one way, never both, in {}",
                dit_path.display()
            )));
        }
        let physical = candle_gen::quant::stored_ggml::stored_ggml_bits(dtype);
        let observed = match declared_widths.as_ref().map(|w| w.bits()).or(physical) {
            Some(4) => Quant::Q4,
            Some(8) => Quant::Q8,
            _ => {
                return Err(CandleError::Msg(format!(
                    "anima: stored `{base}` uses unsupported {dtype:?} blocks in {}",
                    dit_path.display()
                )));
            }
        };
        if let Some(config) = packed_config {
            if i64::from(config.bits) != i64::from(observed.bits()) {
                return Err(CandleError::Msg(format!(
                    "anima: packed config Q{} disagrees with physical {observed:?} blocks in {}",
                    config.bits,
                    dit_path.display()
                )));
            }
        }
        if let Some(previous) = tier.replace(observed) {
            if previous != observed {
                return Err(CandleError::Msg(format!(
                    "anima: packed DiT mixes {previous:?} and {observed:?} tensors in {}",
                    dit_path.display()
                )));
            }
        }
    }
    for key in &tensor_names {
        if let Some(base) = key.strip_suffix(".biases") {
            if !tensor_names.contains(&format!("{base}.weight"))
                || !tensor_names.contains(&format!("{base}.scales"))
            {
                return Err(CandleError::Msg(format!(
                    "anima: orphan packed bias `{key}` in {}",
                    dit_path.display()
                )));
            }
        }
        if let Some(base) = key.strip_suffix(".weight") {
            if headers[key].dtype == Dtype::U32
                && (!tensor_names.contains(&format!("{base}.scales"))
                    || !tensor_names.contains(&format!("{base}.biases")))
            {
                return Err(CandleError::Msg(format!(
                    "anima: packed weight `{key}` is missing its scales/biases sidecars in {}",
                    dit_path.display()
                )));
            }
        }
    }
    if packed_config.is_some() && tier.is_none() {
        return Err(CandleError::Msg(format!(
            "anima: packed config {} has no valid packed affine triples in {}",
            config_path.display(),
            dit_path.display()
        )));
    }
    #[cfg(feature = "model-inference-proof")]
    if config_consumed {
        candle_gen::gen_core::model_input_proof::record_reader_paths(
            "candle-gen-anima::loader::dit_path_quant_tier/configuration",
            candle_gen::gen_core::model_input_proof::InputRole::Configuration,
            &[&config_path],
        );
    }
    Ok(tier)
}

/// Compatibility discriminator for loader branches that only need dense versus packed. Tier identity
/// still comes from [`dit_quant_tier`] at admission.
pub(crate) fn dit_is_packed(source: &WeightsSource, variant: Variant) -> Result<bool> {
    Ok(dit_quant_tier(source, variant)?.is_some())
}

/// Resolve the `split_files/` directory holding `diffusion_models/`, `text_encoders/`, `vae/`.
pub(crate) fn resolve_split_files(source: &WeightsSource) -> Result<PathBuf> {
    match source {
        WeightsSource::Dir(p) => {
            if p.join("diffusion_models").is_dir() {
                Ok(p.clone())
            } else if p.join("split_files").join("diffusion_models").is_dir() {
                Ok(p.join("split_files"))
            } else {
                Err(CandleError::Msg(format!(
                    "anima: {} is not an Anima split_files dir (no diffusion_models/ or \
                     split_files/diffusion_models/)",
                    p.display()
                )))
            }
        }
        WeightsSource::File(dit) => dit
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .ok_or_else(|| {
                CandleError::Msg(format!(
                    "anima: cannot resolve split_files/ from DiT file {}",
                    dit.display()
                ))
            }),
    }
}

/// Resolve the exact DiT checkpoint named by a File source; directory sources select the variant's
/// canonical checkpoint. Sibling text and VAE files still come from `split_files`.
pub(crate) fn dit_path_for(source: &WeightsSource, root: &Path, variant: Variant) -> PathBuf {
    match source {
        WeightsSource::File(file) => file.clone(),
        WeightsSource::Dir(_) => root.join("diffusion_models").join(variant.dit_filename()),
    }
}

/// Load every tensor of the Anima DiT single-file checkpoint into a CPU key→`Tensor` map (native
/// dtype) for the adapter-merge path — the fold runs on CPU in f32, then the merged map is cast to the
/// compute dtype + moved to the device. Only taken when adapters are present (it gives up the mmap the
/// adapter-free path keeps, so the plain model pays nothing).
fn load_dit_map(path: &Path) -> Result<HashMap<String, Tensor>> {
    Ok(cst::load(path, &Device::Cpu)?)
}

/// The assembled Anima components for one variant.
pub struct AnimaComponents {
    pub dit: CosmosDiT,
    pub conditioner: AnimaTextConditioner,
    pub text_encoder: AnimaQwen3,
    pub vae: QwenVae,
    pub tokenizers: AnimaTokenizers,
    /// Observed merge or additive installation outcomes for the selected adapter stack.
    pub adapter_report: Option<AnimaAdapterReport>,
    /// The compute dtype the DiT / conditioner / text encoder run at (bf16 on GPU, f32 on CPU).
    pub dtype: DType,
}

/// The conditioning half of an Anima request.  It deliberately owns the Qwen3 encoder and the
/// bundled conditioner, but not the DiT or VAE, so a staged request can release it before the
/// denoise/decode phase without changing the prompt, seed, schedule, or compute dtype.
pub struct AnimaConditioningComponents {
    pub conditioner: AnimaTextConditioner,
    pub text_encoder: AnimaQwen3,
    pub tokenizers: AnimaTokenizers,
    pub dtype: DType,
}

/// The denoise/decode half of an Anima request.  Kept separate from
/// [`AnimaConditioningComponents`] for the request-scoped Candle residency path.
pub struct AnimaRenderComponents {
    pub dit: CosmosDiT,
    pub vae: QwenVae,
    pub dtype: DType,
}

impl AnimaComponents {
    /// Load all components for `variant`. `adapters` are LoRA/LoKr `.safetensors` baked onto the DiT +
    /// bundled conditioner at load (stacked, mixed) — empty for the plain model.
    pub fn load(
        source: &WeightsSource,
        variant: Variant,
        device: &Device,
        adapters: &[AdapterSpec],
    ) -> Result<Self> {
        let root = resolve_split_files(source)?;
        let dit_path = dit_path_for(source, &root, variant);
        if !dit_path.is_file() {
            return Err(CandleError::Msg(format!(
                "anima: DiT file not found: {}",
                dit_path.display()
            )));
        }
        let dtype = compute_dtype();

        // The DiT file carries both the Cosmos DiT and the bundled conditioner. Detect the root prefix
        // (`net` or `model.diffusion_model`), then build both from ONE VarBuilder.
        let prefix = detect_dit_prefix(&dit_path)?;
        // Encoded checkpoints keep their base operators and install forward-time residuals.
        // Dense weights retain the existing CPU coefficient fold.
        let mut adapter_report = None;
        let (dit_vb, packed_with_adapters) = if adapters.is_empty() {
            let source = WeightsSource::File(dit_path.clone());
            let (_receipt, vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
                &crate::weight_plan::transformer_load_plan(),
                "transformer",
                &source,
                None,
                None,
                &candle_gen::gen_core::CancelFlag::new(),
                &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
                |_compiled| {
                    candle_gen::mmap_var_builder(std::slice::from_ref(&dit_path), dtype, device)
                },
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |v, receipt| Ok((receipt, v)),
            )?;
            (vb, false)
        } else {
            use candle_gen::loader::{mmap_safetensors, MappedWeights};
            let mapped = MappedWeights::new(
                mmap_safetensors(&dit_path)?,
                std::slice::from_ref(&dit_path),
                device,
            )?;
            match mapped {
                MappedWeights::Checkpoint(source) => (
                    VarBuilder::from_backend(Box::new(source), dtype, device.clone()),
                    true,
                ),
                MappedWeights::Plain(plain) if dit_path_quant_tier(&dit_path)?.is_some() => (
                    VarBuilder::from_backend(Box::new(plain), dtype, device.clone()),
                    true,
                ),
                MappedWeights::Plain(_) => {
                    // Dense tier + adapters: fold every LoRA/LoKr delta into the base weights at the
                    // safetensors-key level (merge, don't residual — the DiT is chaos-sensitive), then build
                    // from the merged map. The 448 DiT + 60 conditioner targets both fold into
                    // `{prefix}.{path}.weight`; a target that fails to route hard-errors (no silent partial —
                    // sc-10274).
                    let mut base = load_dit_map(&dit_path)?;
                    adapter_report = Some(apply_anima_adapters_with_report(
                        &mut base, &prefix, adapters,
                    )?);
                    // Unify to the compute dtype + device (the fold ran in f32 on CPU) and build.
                    let merged: HashMap<String, Tensor> = base
                        .into_iter()
                        .map(|(k, v)| Ok((k, v.to_dtype(dtype)?.to_device(device)?)))
                        .collect::<Result<_>>()?;
                    (VarBuilder::from_tensors(merged, dtype, device), false)
                }
            }
        };
        let mut dit = CosmosDiT::new(&dit_vb.pp(&prefix), DitConfig::anima())?;
        let mut conditioner = AnimaTextConditioner::new(
            &dit_vb.pp(&prefix).pp("llm_adapter"),
            ConditionerConfig::anima(),
        )?;
        // Packed tier + adapters: install the LoRA(s) as forward-time residuals over the packed DiT +
        // dense conditioner. (The dense-tier fold above already baked adapters into the weights, and the
        // plain model has none.) LoKr/LoHa on a packed tier hard-errors here — sc-10713.
        if packed_with_adapters {
            adapter_report = Some(install_anima_residuals_with_report(
                &mut dit,
                &mut conditioner,
                adapters,
            )?);
        }

        let te_path = root.join(TEXT_ENCODER_FILE);
        let te_source = WeightsSource::File(te_path.clone());
        let (_te_receipt, te_vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &crate::weight_plan::text_encoder_load_plan(),
            "text_encoder",
            &te_source,
            None,
            None,
            &candle_gen::gen_core::CancelFlag::new(),
            &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
            |_compiled| candle_gen::mmap_var_builder(std::slice::from_ref(&te_path), dtype, device),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |v, receipt| Ok((receipt, v)),
        )?;
        let text_encoder = AnimaQwen3::new(&te_vb.pp("model"), &Qwen3Config::anima())?;

        let vae = load_vae(root.join(VAE_FILE), device)?;
        let tokenizers = AnimaTokenizers::load()?;

        Ok(Self {
            dit,
            conditioner,
            text_encoder,
            vae,
            tokenizers,
            adapter_report,
            dtype,
        })
    }
}

impl AnimaConditioningComponents {
    /// Load only the components needed to turn prompts into immutable DiT conditioning.  Staged
    /// residency intentionally refuses adapters at the caller: a packed adapter residual spans
    /// both this conditioner and the DiT, and splitting it would otherwise risk a partial overlay.
    pub fn load(source: &WeightsSource, variant: Variant, device: &Device) -> Result<Self> {
        let root = resolve_split_files(source)?;
        let dit_path = dit_path_for(source, &root, variant);
        if !dit_path.is_file() {
            return Err(CandleError::Msg(format!(
                "anima: DiT file not found: {}",
                dit_path.display()
            )));
        }
        let dtype = compute_dtype();
        let prefix = detect_dit_prefix(&dit_path)?;
        let dit_source = WeightsSource::File(dit_path.clone());
        let (_dit_receipt, dit_vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &crate::weight_plan::transformer_load_plan(),
            "transformer",
            &dit_source,
            None,
            None,
            &candle_gen::gen_core::CancelFlag::new(),
            &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
            |_compiled| {
                candle_gen::mmap_var_builder(std::slice::from_ref(&dit_path), dtype, device)
            },
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |v, receipt| Ok((receipt, v)),
        )?;
        let conditioner = AnimaTextConditioner::new(
            &dit_vb.pp(&prefix).pp("llm_adapter"),
            ConditionerConfig::anima(),
        )?;
        let te_path = root.join(TEXT_ENCODER_FILE);
        let te_source = WeightsSource::File(te_path.clone());
        let (_te_receipt, te_vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &crate::weight_plan::text_encoder_load_plan(),
            "text_encoder",
            &te_source,
            None,
            None,
            &candle_gen::gen_core::CancelFlag::new(),
            &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
            |_compiled| candle_gen::mmap_var_builder(std::slice::from_ref(&te_path), dtype, device),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |v, receipt| Ok((receipt, v)),
        )?;
        Ok(Self {
            conditioner,
            text_encoder: AnimaQwen3::new(&te_vb.pp("model"), &Qwen3Config::anima())?,
            tokenizers: AnimaTokenizers::load()?,
            dtype,
        })
    }
}

impl AnimaRenderComponents {
    /// Load only the DiT and VAE for an adapter-free staged request.  Adapter-bearing requests
    /// remain resident because their exact load-time overlay spans the split boundary.
    pub fn load(source: &WeightsSource, variant: Variant, device: &Device) -> Result<Self> {
        let root = resolve_split_files(source)?;
        let dit_path = dit_path_for(source, &root, variant);
        if !dit_path.is_file() {
            return Err(CandleError::Msg(format!(
                "anima: DiT file not found: {}",
                dit_path.display()
            )));
        }
        let dtype = compute_dtype();
        let prefix = detect_dit_prefix(&dit_path)?;
        let dit_source = WeightsSource::File(dit_path.clone());
        let (_dit_receipt, dit_vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &crate::weight_plan::transformer_load_plan(),
            "transformer",
            &dit_source,
            None,
            None,
            &candle_gen::gen_core::CancelFlag::new(),
            &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
            |_compiled| {
                candle_gen::mmap_var_builder(std::slice::from_ref(&dit_path), dtype, device)
            },
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |v, receipt| Ok((receipt, v)),
        )?;
        Ok(Self {
            dit: CosmosDiT::new(&dit_vb.pp(&prefix), DitConfig::anima())?,
            vae: load_vae(root.join(VAE_FILE), device)?,
            dtype,
        })
    }

    /// Load a block-streamed DiT (`CandleBlockStack`) and VAE for a staged R4 request.
    pub fn load_streamed(
        source: &WeightsSource,
        variant: Variant,
        device: &Device,
        window_size: usize,
    ) -> Result<Self> {
        let root = resolve_split_files(source)?;
        let dit_path = dit_path_for(source, &root, variant);
        if !dit_path.is_file() {
            return Err(CandleError::Msg(format!(
                "anima: DiT file not found: {}",
                dit_path.display()
            )));
        }
        let dtype = compute_dtype();
        let prefix = detect_dit_prefix(&dit_path)?;
        Ok(Self {
            dit: CosmosDiT::new_streamed(
                dit_path,
                prefix,
                DitConfig::anima(),
                dtype,
                device,
                window_size,
            )?,
            vae: load_vae(root.join(VAE_FILE), device)?,
            dtype,
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn explicit_dit_file_is_preserved() {
        let root = std::path::PathBuf::from("split_files");
        let custom = root.join("diffusion_models/custom-finetune.safetensors");
        assert_eq!(
            dit_path_for(&WeightsSource::File(custom.clone()), &root, Variant::Base),
            custom
        );
        assert_eq!(
            dit_path_for(&WeightsSource::Dir(root.clone()), &root, Variant::Base),
            root.join("diffusion_models")
                .join(Variant::Base.dit_filename())
        );
    }

    use super::*;
    use candle_gen::candle_core::Tensor;
    use std::collections::HashMap;

    /// Write a one-tensor safetensors whose only key is `{root}.x_embedder.proj.1.weight`, then assert
    /// `detect_dit_prefix` recovers `{root}` — covering **both** shipped DiT roots (`net` for the base
    /// cut, `model.diffusion_model` for turbo/aesthetic). A hardcoded `net.` would mis-detect the second.
    fn write_anchor(dir: &std::path::Path, root: &str) -> PathBuf {
        let path = dir.join(format!("{}.safetensors", root.replace('.', "_")));
        let mut m = HashMap::new();
        m.insert(
            format!("{root}.x_embedder.proj.1.weight"),
            Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap(),
        );
        candle_gen::candle_core::safetensors::save(&m, &path).unwrap();
        path
    }

    #[allow(clippy::too_many_arguments)]
    fn write_packed_fixture(
        root: &Path,
        name: &str,
        columns: usize,
        config_bits: Option<u8>,
        group_size: usize,
        weight_dtype: DType,
        scales_dtype: DType,
        biases: Option<(DType, usize)>,
    ) -> PathBuf {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("anima.safetensors");
        let mut tensors = HashMap::new();
        tensors.insert(
            "net.x_embedder.proj.1.weight".to_owned(),
            Tensor::zeros((2, columns), weight_dtype, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "net.x_embedder.proj.1.scales".to_owned(),
            Tensor::zeros((2, 1), scales_dtype, &Device::Cpu).unwrap(),
        );
        if let Some((dtype, bias_columns)) = biases {
            tensors.insert(
                "net.x_embedder.proj.1.biases".to_owned(),
                Tensor::zeros((2, bias_columns), dtype, &Device::Cpu).unwrap(),
            );
        }
        candle_gen::candle_core::safetensors::save(&tensors, &path).unwrap();
        if let Some(bits) = config_bits {
            std::fs::write(
                dir.join("config.json"),
                format!(r#"{{"quantization":{{"bits":{bits},"group_size":{group_size}}}}}"#),
            )
            .unwrap();
        }
        path
    }

    #[test]
    fn detect_dit_prefix_covers_both_roots() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();

        for root in ["net", "model.diffusion_model"] {
            let path = write_anchor(&dir, root);
            assert_eq!(
                detect_dit_prefix(&path).unwrap(),
                root,
                "prefix must be detected, not hardcoded, for root {root:?}"
            );
        }

        // A file with no anchor key errors (never assumes a prefix).
        let mut m = HashMap::new();
        m.insert(
            "something.else.weight".to_string(),
            Tensor::zeros((1,), DType::F32, &Device::Cpu).unwrap(),
        );
        let bad = dir.join("noanchor.safetensors");
        candle_gen::candle_core::safetensors::save(&m, &bad).unwrap();
        assert!(detect_dit_prefix(&bad).is_err(), "no anchor key ⇒ error");
    }

    #[test]
    fn packed_header_derives_exact_bit_width_and_rejects_config_lies() {
        let temp = tempfile::tempdir().unwrap();
        let write_packed = |name: &str, columns: usize, config_bits: Option<u8>| {
            write_packed_fixture(
                temp.path(),
                name,
                columns,
                config_bits,
                64,
                DType::U32,
                DType::F32,
                Some((DType::F32, 1)),
            )
        };
        assert_eq!(
            dit_path_quant_tier(&write_packed("q4", 8, Some(4))).unwrap(),
            Some(Quant::Q4)
        );
        assert_eq!(
            dit_path_quant_tier(&write_packed("q8", 16, Some(8))).unwrap(),
            Some(Quant::Q8)
        );
        assert!(
            dit_path_quant_tier(&write_packed("lying-config", 8, Some(8))).is_err(),
            "config Q8 must not relabel physical Q4 codes"
        );
    }

    /// SW-7285: a Candle-native GGML DiT (stored `U8 [out, in / 32, block_bytes]` blocks, the
    /// `storage: "ggml"` marker) resolves to the tier its block type encodes; a config that lies about
    /// it, a both-forms projection, and a mixed-width file are refused. Header-only.
    #[test]
    fn stored_ggml_header_derives_its_tier_and_rejects_lies() {
        let temp = tempfile::tempdir().unwrap();
        let write =
            |name: &str, blocks: &[(&str, usize)], config_bits: Option<u8>, scales: bool| {
                let dir = temp.path().join(name);
                std::fs::create_dir_all(&dir).unwrap();
                let path = dir.join("anima.safetensors");
                let mut tensors = HashMap::new();
                for (base, block) in blocks {
                    tensors.insert(
                        format!("{base}.weight"),
                        Tensor::zeros((2, 2, *block), DType::U8, &Device::Cpu).unwrap(),
                    );
                    if scales {
                        tensors.insert(
                            format!("{base}.scales"),
                            Tensor::zeros((2, 1), DType::F32, &Device::Cpu).unwrap(),
                        );
                    }
                }
                candle_gen::candle_core::safetensors::save(&tensors, &path).unwrap();
                if let Some(bits) = config_bits {
                    std::fs::write(
                        dir.join("config.json"),
                        format!(r#"{{"quantization":{{"bits":{bits},"storage":"ggml"}}}}"#),
                    )
                    .unwrap();
                }
                path
            };
        let q = "net.x_embedder.proj.1";
        let o = "net.blocks.0.mlp.fc1";
        assert_eq!(
            dit_path_quant_tier(&write("q4", &[(q, 20)], Some(4), false)).unwrap(),
            Some(Quant::Q4)
        );
        assert_eq!(
            dit_path_quant_tier(&write("q8", &[(q, 34), (o, 34)], Some(8), false)).unwrap(),
            Some(Quant::Q8)
        );
        assert_eq!(
            dit_path_quant_tier(&write("no-config", &[(q, 34)], None, false)).unwrap(),
            Some(Quant::Q8),
            "the blocks alone are physical evidence"
        );
        assert!(dit_path_quant_tier(&write("lie", &[(q, 20)], Some(8), false)).is_err());
        assert!(dit_path_quant_tier(&write("mixed", &[(q, 20), (o, 34)], None, false)).is_err());
        assert!(dit_path_quant_tier(&write("both", &[(q, 20)], Some(4), true)).is_err());

        // SW-7285 review: the mixed file under a q4 marker that declares `fc1` as a `--keep-q8`
        // override is the q4 tier; a miscounted declaration is refused.
        let declared = |count: usize| {
            let path = write("declared", &[(q, 20), (o, 34)], Some(4), false);
            std::fs::write(
                path.with_file_name("config.json"),
                format!(
                    r#"{{"quantization":{{"bits":4,"storage":"ggml","overrides":[
                        {{"pattern":"mlp\\.fc1$","bits":8,"count":{count}}}]}}}}"#
                ),
            )
            .unwrap();
            dit_path_quant_tier(&path)
        };
        assert_eq!(declared(1).unwrap(), Some(Quant::Q4));
        assert!(declared(2).is_err());
    }

    #[test]
    fn packed_header_rejects_non_production_groups_and_malformed_triples() {
        let temp = tempfile::tempdir().unwrap();
        let malformed = |name, group, weight_dtype, scales_dtype, biases| {
            write_packed_fixture(
                temp.path(),
                name,
                8,
                Some(4),
                group,
                weight_dtype,
                scales_dtype,
                biases,
            )
        };
        assert!(dit_path_quant_tier(&malformed(
            "group32",
            32,
            DType::U32,
            DType::F32,
            Some((DType::F32, 1)),
        ))
        .is_err());
        assert!(dit_path_quant_tier(&malformed(
            "dense-weight",
            64,
            DType::F32,
            DType::F32,
            Some((DType::F32, 1)),
        ))
        .is_err());
        assert!(dit_path_quant_tier(&malformed(
            "missing-biases",
            64,
            DType::U32,
            DType::F32,
            None,
        ))
        .is_err());
        assert!(dit_path_quant_tier(&malformed(
            "bias-shape",
            64,
            DType::U32,
            DType::F32,
            Some((DType::F32, 2)),
        ))
        .is_err());
        assert!(dit_path_quant_tier(&malformed(
            "bias-dtype",
            64,
            DType::U32,
            DType::F32,
            Some((DType::BF16, 1)),
        ))
        .is_err());
    }
}
