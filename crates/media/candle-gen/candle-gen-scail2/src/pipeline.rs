//! SCAIL-2 provider: capability surface, registration, snapshot/config resolution, and the
//! [`Generator`] entrypoint — the candle (Windows/CUDA) sibling of `mlx-gen-scail2`'s pipeline.
//!
//! [`Generator::generate`] maps the [`GenerationRequest`] conditioning onto the SCAIL-2 inputs and runs
//! the live `crate::generate` denoise pipeline: the primary **reference character** is a
//! [`Conditioning::Reference`] image paired with its color-coded [`Conditioning::Mask`]; the **driving
//! video + per-frame color masks** are a `ControlClip`; `video_mode == "replacement"` toggles the
//! cross-identity `replace_flag` (else animation). Inference adapters (`spec.adapters`) — LoRA / LoKr /
//! LoHa, the lightx2v lightning diff-patch, and the Bias-Aware DPO refinement LoRA — are folded into the
//! dense DiT before build ([`crate::adapters`], sc-6838). Multiple characters use the existing ordered
//! conditioning carrier: each [`Conditioning::Reference`] must be followed by its color-coded
//! [`Conditioning::Mask`]. The first pair is the primary character and later pairs reach
//! [`crate::generate::Scail2Job::additional`] in caller order. The generic
//! [`Conditioning::MultiReference`] image vector is advertised for routing but is deliberately refused:
//! it cannot carry the mandatory per-character masks.
//!
//! [`Conditioning::Reference`]: gen_core::Conditioning::Reference
//! [`Conditioning::Mask`]: gen_core::Conditioning::Mask
//! [`Conditioning::MultiReference`]: gen_core::Conditioning::MultiReference

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{
    safetensors as cst, DType, Device, Error as CoreError, Result as CoreResult, Shape, Tensor,
};
use candle_gen::candle_nn::var_builder::{Rename, SimpleBackend};
use candle_gen::candle_nn::{Init, VarBuilder};
use candle_gen::gen_core::{
    self, AdapterSpec, Capabilities, ConditioningKind, GenerationOutput, GenerationRequest,
    Generator, Image, LoadSpec, Modality, ModelDescriptor, Progress, Quant, ReplacementMode,
    SizeFloor, WeightsSource,
};
use candle_gen::{CandleError, Result as CResult};
use candle_gen_wan::config::{TextEncoderConfig, Vae16Config, MAX_AREA_14B};
use candle_gen_wan::scheduler::Sampler;
use candle_gen_wan::text_encoder::Umt5Encoder;
use cst::Load;

use crate::clip::{ClipVisionConfig, ScailClip};
use crate::config::Scail2Config;
use crate::generate::{align, Components, Scail2Job, DIM_ALIGN};
use crate::model::Scail2Dit;
use crate::ProviderVae;

use gen_core_family::scail2::{SEGMENT_LEN, SEGMENT_OVERLAP};
/// Upstream `generate()` sampler defaults: 40 steps, shift 5.0, guide 5.0, 16 fps.
const DEFAULT_STEPS: u32 = 40;
const DEFAULT_SHIFT: f32 = 5.0;
const DEFAULT_GUIDANCE: f32 = 5.0;
const DEFAULT_FPS: u32 = 16;

#[cfg(test)]
use gen_core::generator::SCAIL2_MAX_CHARACTERS as MAX_REFERENCE_CHARACTERS;

/// SceneWorks/engine model id (matches `mlx-gen-scail2` so a consumer resolves the same engine across
/// backends). A still image is `num_frames == 1`.
pub const MODEL_ID: &str = "scail2_14b";

/// The exact files in one self-contained `SceneWorks/scail2-mlx` tier. The MLX and candle providers
/// consume these same bytes; q4/q8 remain MLX-only because their DiT is MLX-packed, while the dense
/// bf16 tier is backend-shared.
pub const SHARED_TIER_FILES: &[&str] = &[
    "config.json",
    "dit.safetensors",
    "t5_encoder.safetensors",
    "tokenizer.json",
    "clip.safetensors",
    "vae.safetensors",
];

/// On-disk SCAIL-2 layouts accepted by the candle provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SnapshotLayout {
    /// Flat, self-contained tier from `SceneWorks/scail2-mlx` (the Model Manager package).
    SharedMlxTier,
    /// Original candle-only component tree retained for explicit/manual overrides.
    LegacyComponents,
}

/// Classify a SCAIL-2 snapshot without loading tensor bytes. Completeness fails closed: a partial
/// shared tier is not mistaken for the legacy layout, and a legacy tree must contain every component
/// the provider opens.
pub fn snapshot_layout(root: &Path) -> gen_core::Result<SnapshotLayout> {
    if SHARED_TIER_FILES
        .iter()
        .all(|file| root.join(file).is_file())
    {
        return Ok(SnapshotLayout::SharedMlxTier);
    }
    let legacy_dirs = ["transformer", "text_encoder", "vae", "clip"];
    if legacy_dirs.iter().all(|sub| root.join(sub).is_dir())
        && root.join("tokenizer/tokenizer.json").is_file()
    {
        return Ok(SnapshotLayout::LegacyComponents);
    }
    let missing_shared: Vec<&str> = SHARED_TIER_FILES
        .iter()
        .copied()
        .filter(|file| !root.join(file).is_file())
        .collect();
    let mut missing_legacy: Vec<String> = legacy_dirs
        .iter()
        .filter(|sub| !root.join(sub).is_dir())
        .map(|sub| format!("{sub}/"))
        .collect();
    if !root.join("tokenizer/tokenizer.json").is_file() {
        missing_legacy.push("tokenizer/tokenizer.json".to_owned());
    }
    Err(gen_core::Error::Msg(format!(
        "scail2: incomplete snapshot at {}: shared SceneWorks/scail2-mlx tier is missing [{}]; \
         legacy candle layout is missing [{}]",
        root.display(),
        missing_shared.join(", "),
        missing_legacy.join(", ")
    )))
}

/// Primary typed route declaration for Candle SCAIL-2 (`REG-1`, `AP5`).
pub(crate) fn route() -> candle_gen::gen_core::RouteRecord {
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = candle_gen::gen_core::RouteBindings::generator(descriptor, load)
        .with_video_plan(candle_gen::gen_core::VideoPlanRegistration {
            provider_id: MODEL_ID,
            compile: compile_video_plan,
        })
        .with_snapshot_architecture(crate::memory_strategy::snapshot_architecture_facts)
        .with_memory_runtime_facts(crate::memory_strategy::runtime_facts);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(crate::memory_strategy::MEMORY_REGISTRATION)
            .with_memory_execution_registration(crate::memory_strategy::MEMORY_EXECUTION);
    }

    candle_gen::gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "scail2",
        backend: "candle",
        modality: Modality::Video,
        mac_only: false,
        structure: candle_gen::gen_core::RouteStructure {
            text_encoders: candle_gen::gen_core::TextEncoderSurface {
                encoders: vec![candle_gen::gen_core::TextEncoderDeclaration::new(
                    "umt5_xxl", None,
                )],
                ..Default::default()
            },
            conditioning: candle_gen::gen_core::ConditioningSurface {
                kinds: vec![
                    ConditioningKind::Reference,
                    ConditioningKind::Mask,
                    ConditioningKind::ControlClip,
                ],
                pass0_requirement:
                    candle_gen::gen_core::Pass0ConditioningRequirement::RequiresReference,
                supports_negative_prompt: true,
                modules: vec!["scail_clip"],
                ..Default::default()
            },
            sampling: candle_gen::gen_core::SamplingSurface {
                samplers: vec!["uni_pc", "dpmpp_2m", "unipc", "dpm++"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: candle_gen::gen_core::ModelBinding::family_model(
                candle_gen::gen_core::FamilyModelSpec::new("scail2_14b_dit")
                    .with_nag(scail2_nag_capability()),
            ),
            latent_codec: candle_gen::gen_core::LatentCodecDeclaration {
                codec_id: Some("wan_z16_video_vae"),
                output_latent_space: Some(&candle_gen::gen_core::WAN_Z16_VIDEO_LATENT_SPACE),
                tiling_law: Some(&candle_gen::gen_core::WAN_VAE16_CAUSAL_TILING_LAW),
                ..Default::default()
            },
            adapters: candle_gen::gen_core::AdapterSurface::lora_and_lokr(
                candle_gen::gen_core::AdapterInstallPolicy::FusedMerge,
            )
            .with_routing(candle_gen::gen_core::CanonicalAdapterRouting::new(
                "scail2-candle",
                "transformer",
                candle_gen::gen_core::adapter_routing::families::scail2_alias_table(),
                true,
            )),
            residency: candle_gen::gen_core::ResidencySurface {
                lifetime_graph: vec![
                    candle_gen::gen_core::ResidencyPhaseNode::new(
                        candle_gen::gen_core::ResidencyPhaseKind::ConditioningEncode,
                        ["umt5_xxl", "scail_clip", "wan_z16_video_vae"],
                        false,
                    ),
                    candle_gen::gen_core::ResidencyPhaseNode::new(
                        candle_gen::gen_core::ResidencyPhaseKind::Denoise,
                        ["scail2_14b_dit"],
                        false,
                    ),
                    candle_gen::gen_core::ResidencyPhaseNode::new(
                        candle_gen::gen_core::ResidencyPhaseKind::Decode,
                        ["wan_z16_video_vae"],
                        false,
                    ),
                ],
                ..Default::default()
            },
            weight_plan: candle_gen::gen_core::WeightPlanDeclaration {
                source_kind: candle_gen::gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                plan: Some(crate::weight_plan::scail2_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(crate::memory_strategy::memory_contract_spec()),
            ..Default::default()
        },
        limits: candle_gen::gen_core::ProductLimits {
            min_size: 32,
            max_size: 1280,
            size_floor: SizeFloor::ResolvedDownstreamExplicitGrid {
                multiple: DIM_ALIGN,
            },
            supported_steps: candle_gen::gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: candle_gen::gen_core::SeedAndBatchSemantics {
            seed_scheme: candle_gen::gen_core::SeedScheme::DeterministicOffset,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: candle_gen::gen_core::RouteDefaults {
            steps: Some(DEFAULT_STEPS),
            guidance: Some(DEFAULT_GUIDANCE),
            sampler: Some("uni_pc"),
            ..Default::default()
        },
        bindings,
    }
}

/// Stable identity + advertised capabilities for SCAIL-2 — computed from `route`.
pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// Load all `.safetensors` in the snapshot subdir `sub` as one f32 mmapped [`VarBuilder`]
/// through the declarative 10-stage [`WeightPlan`](candle_gen::gen_core::weight_plan::WeightPlan) lifecycle.
fn component_vb(root: &Path, device: &Device, sub: &str) -> CResult<VarBuilder<'static>> {
    let dir = root.join(sub);
    if !dir.is_dir() {
        return candle_gen::component_vb(root, sub, DType::F32, device, "scail2");
    }
    let plan = crate::weight_plan::component_load_plan(sub);
    let source = candle_gen::gen_core::WeightsSource::Dir(dir);
    let cancel = candle_gen::gen_core::CancelFlag::default();
    let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let (vb, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &plan,
        sub,
        &source,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| candle_gen::component_vb(root, sub, DType::F32, device, "scail2"),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |vb, receipt| Ok((vb, receipt)),
    )?;
    Ok(vb)
}

/// A safetensors backend that performs precision widening on the CPU before the final device
/// transfer. Candle's stock mmap backend does these operations in the opposite order
/// (`load(name, target_device)?.to_dtype(dtype)`), which turns one bf16 SCAIL tensor into a bf16 CUDA
/// staging allocation followed by its f32 resident allocation. The CUDA caching allocator retains
/// the freed staging blocks; across the 14B DiT that is roughly 28 GiB of avoidable device pressure.
///
/// This backend remains bounded: it maps the checkpoint, materializes one requested tensor on CPU,
/// casts that tensor on CPU, uploads the final f32 bytes, and drops the host tensor when `get` returns.
/// It therefore does not need the whole 47.2 GB shared package in host memory at once.
struct CpuCastMmap {
    tensors: candle_gen::loader::MappedWeights,
}

impl CpuCastMmap {
    fn load_cpu(&self, name: &str, dtype: DType) -> CoreResult<Tensor> {
        if let candle_gen::loader::MappedWeights::Checkpoint(src) = &self.tensors {
            if src.reader().planned(name).is_some() {
                return src.get_unchecked(name, dtype, &Device::Cpu);
            }
        }
        let tensor = self.tensors.mmap().load(name, &Device::Cpu)?;
        let tensor = if tensor.dtype() == dtype {
            tensor
        } else {
            tensor.to_dtype(dtype)?
        };
        debug_assert!(tensor.device().is_cpu());
        Ok(tensor)
    }
}

impl SimpleBackend for CpuCastMmap {
    fn tensor_info(
        &self,
        name: &str,
    ) -> CoreResult<Option<candle_gen::candle_nn::var_builder::TensorInfo>> {
        match &self.tensors {
            candle_gen::loader::MappedWeights::Checkpoint(src) => src.tensor_info(name),
            candle_gen::loader::MappedWeights::Plain(st) => SimpleBackend::tensor_info(st, name),
        }
    }
    fn native_linear_weight(
        &self,
        name: &str,
        shape: Option<(usize, usize)>,
        dtype: DType,
        dev: &Device,
    ) -> CoreResult<Option<std::sync::Arc<dyn candle_gen::candle_nn::linear::NativeLinearWeight>>>
    {
        match &self.tensors {
            candle_gen::loader::MappedWeights::Checkpoint(src) => {
                src.native_linear_weight(name, shape, dtype, dev)
            }
            _ => Ok(None),
        }
    }
    fn get(
        &self,
        shape: Shape,
        name: &str,
        _: Init,
        dtype: DType,
        device: &Device,
    ) -> CoreResult<Tensor> {
        let tensor = self.load_cpu(name, dtype)?;
        if tensor.shape() != &shape {
            return Err(CoreError::Msg(format!(
                "scail2: shape mismatch for {name}: expected {shape:?}, got {:?}",
                tensor.shape()
            )));
        }
        tensor.to_device(device)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, device: &Device) -> CoreResult<Tensor> {
        self.load_cpu(name, dtype)?.to_device(device)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.mmap().get(name).is_ok()
    }
}

/// Build a bounded mmap var-builder whose source tensors are always cast on CPU before upload.
fn cpu_cast_mmap_var_builder(
    files: &[PathBuf],
    dtype: DType,
    device: &Device,
) -> CResult<VarBuilder<'static>> {
    let tensors = candle_gen::mmap_safetensors_multi(files)?;
    let tensors = candle_gen::loader::MappedWeights::new(tensors, files, device)?;
    let backend = Box::new(CpuCastMmap { tensors });
    Ok(VarBuilder::from_backend(backend, dtype, device.clone()))
}

/// Widen the shared convolutional VAE's tensors on the host before its whole-model key remap.
fn cpu_f32_tensor_map(files: &[PathBuf]) -> CResult<HashMap<String, Tensor>> {
    let tensors = candle_gen::mmap_safetensors_multi(files)?;
    let mut out = HashMap::new();
    for (name, view) in tensors.tensors() {
        let tensor = view.load(&Device::Cpu)?;
        let tensor = if tensor.dtype() == DType::F32 {
            tensor
        } else {
            tensor.to_dtype(DType::F32)?
        };
        debug_assert!(tensor.device().is_cpu());
        out.insert(name, tensor);
    }
    Ok(out)
}

/// Translate the candle/Hugging Face UMT5 key requested by [`Umt5Encoder`] to the normalized key in
/// the shared MLX tier's `t5_encoder.safetensors`. This is a pure key projection: tensor bytes and
/// shapes are unchanged.
fn shared_umt5_key(key: &str) -> String {
    if key == "shared.weight" {
        return "token_embedding.weight".to_owned();
    }
    if key == "encoder.final_layer_norm.weight" {
        return "norm.weight".to_owned();
    }
    let Some(rest) = key.strip_prefix("encoder.block.") else {
        return key.to_owned();
    };
    let Some((block, leaf)) = rest.split_once('.') else {
        return key.to_owned();
    };
    let mapped = match leaf {
        "layer.0.layer_norm.weight" => "norm1.weight",
        "layer.0.SelfAttention.q.weight" => "attn.q.weight",
        "layer.0.SelfAttention.k.weight" => "attn.k.weight",
        "layer.0.SelfAttention.v.weight" => "attn.v.weight",
        "layer.0.SelfAttention.o.weight" => "attn.o.weight",
        "layer.0.SelfAttention.relative_attention_bias.weight" => "pos_embedding.embedding.weight",
        "layer.1.layer_norm.weight" => "norm2.weight",
        "layer.1.DenseReluDense.wi_0.weight" => "ffn.gate_proj.weight",
        "layer.1.DenseReluDense.wi_1.weight" => "ffn.fc1.weight",
        "layer.1.DenseReluDense.wo.weight" => "ffn.fc2.weight",
        _ => return key.to_owned(),
    };
    format!("blocks.{block}.{mapped}")
}

fn shared_umt5_vb(root: &Path, device: &Device) -> CResult<VarBuilder<'static>> {
    let file = root.join("t5_encoder.safetensors");
    let inner = cpu_cast_mmap_var_builder(std::slice::from_ref(&file), DType::F32, device)?;
    let renamer: Box<dyn Fn(&str) -> String + Send + Sync> = Box::new(shared_umt5_key);
    Ok(VarBuilder::from_backend(
        Box::new(Rename::new(inner, renamer)),
        DType::F32,
        device.clone(),
    ))
}

fn shared_vae_vb(root: &Path, device: &Device) -> CResult<VarBuilder<'static>> {
    let map = cpu_f32_tensor_map(&[root.join("vae.safetensors")])?;
    let map = candle_gen::remap_vae_wan_mlx_to_diffusers(map)?;
    Ok(VarBuilder::from_tensors(map, DType::F32, device))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackedProjectionSchema {
    output: usize,
    input: usize,
}

/// Every MLX-packed SCAIL2 projection, including its logical dense matrix shape. The packed
/// triple alone is not enough to prove this: `QLinear` infers its bit width from the triple and
/// intentionally does not compare the inferred matrix dimensions with its caller's schema.
fn expected_packed_dit_projections(cfg: &Scail2Config) -> BTreeMap<String, PackedProjectionSchema> {
    gen_core::generator::scail2_fit::packed_projection_shapes(cfg.num_layers, cfg.dim, cfg.ffn_dim)
        .map(|(name, [output, input])| (name, PackedProjectionSchema { output, input }))
        .collect()
}

/// Validate the published SCAIL2 packed-DiT *format* from safetensors headers only. This runs
/// before constructing a VarBuilder, so an incomplete or mixed payload cannot fall through to a
/// dense U32 read and it never stages full weights. The manifest and every triple must agree on
/// the exact raw SCAIL2 block namespace and the hosted group-64 Q4/Q8 representation.
fn validate_shared_packed_dit(root: &Path, cfg: &Scail2Config) -> CResult<()> {
    use candle_gen::gen_core::weightsmeta::Dtype;
    use candle_gen::quant::{
        mlx_packed_bits_gs, mlx_packed_qtensor_resident_bytes, MLX_GROUP_SIZE,
    };

    let headers = candle_gen::gen_core::weightsmeta::safetensors_path_tensor_headers(
        root.join("dit.safetensors"),
    )?;
    let tensors: BTreeMap<_, _> = headers
        .into_iter()
        .map(|header| (header.name.clone(), header))
        .collect();
    // A Candle-native GGML tier (SW-7285) stores a packed projection as ONE `{base}.weight` of GGML
    // blocks (`U8 [out, in / 32, block_bytes]`), the packed equivalent of the affine triple.
    let stored = |header: &candle_gen::gen_core::SafetensorsTensorHeader| {
        candle_gen::quant::stored_ggml::stored_header_geometry(header)
    };
    let has_packed_leaf = tensors.iter().any(|(name, header)| {
        name.ends_with(".scales")
            || name.ends_with(".biases")
            || (name.ends_with(".weight")
                && (header.dtype == Dtype::U32 || stored(header).is_some()))
    });
    let Some(quant) = cfg.packed_quant else {
        if has_packed_leaf {
            return Err(CandleError::Msg(
                "scail2: dense config.json cannot admit MLX packed DiT leaves".into(),
            ));
        }
        return Ok(());
    };

    let expected = expected_packed_dit_projections(cfg);
    // The stored-GGML width declaration: the marker's `bits` plus any `overrides` the tier builder
    // recorded (`--keep-q8`), admitted by the one shared rule.
    let widths = stored_dit_widths(cfg, quant)?;
    for name in tensors
        .keys()
        .filter(|name| name.ends_with(".scales") || name.ends_with(".biases"))
    {
        let suffix = if name.ends_with(".scales") {
            ".scales"
        } else {
            ".biases"
        };
        let base = name.strip_suffix(suffix).expect("suffix checked");
        if !expected.contains_key(base) {
            return Err(CandleError::Msg(format!(
                "scail2: packed DiT has orphan or non-SCAIL2 sidecar {name}"
            )));
        }
    }
    for (name, header) in &tensors {
        if name.ends_with(".weight") && (header.dtype == Dtype::U32 || stored(header).is_some()) {
            let base = name.strip_suffix(".weight").expect("suffix checked");
            if !expected.contains_key(base) {
                return Err(CandleError::Msg(format!(
                    "scail2: packed DiT has unrecognized packed weight {name}"
                )));
            }
        }
    }
    for (base, schema) in expected {
        let weight_key = format!("{base}.weight");
        let scales_key = format!("{base}.scales");
        let biases_key = format!("{base}.biases");
        let bias_key = format!("{base}.bias");
        let weight = tensors.get(&weight_key).ok_or_else(|| {
            CandleError::Msg(format!("scail2: packed DiT is missing {weight_key}"))
        })?;
        if let Some((dtype, rows, cols)) = stored(weight) {
            validate_stored_projection(
                &base,
                (dtype, rows, cols),
                schema,
                &widths,
                tensors.contains_key(&scales_key) || tensors.contains_key(&biases_key),
                tensors.get(&bias_key).map(|bias| bias.shape.as_slice()),
            )?;
            continue;
        }
        let scales = tensors.get(&scales_key).ok_or_else(|| {
            CandleError::Msg(format!("scail2: packed DiT is missing {scales_key}"))
        })?;
        let biases = tensors.get(&biases_key).ok_or_else(|| {
            CandleError::Msg(format!("scail2: packed DiT is missing {biases_key}"))
        })?;
        let bias = tensors
            .get(&bias_key)
            .ok_or_else(|| CandleError::Msg(format!("scail2: packed DiT is missing {bias_key}")))?;
        if !matches!(scales.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32)
            || !matches!(biases.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32)
        {
            return Err(CandleError::Msg(format!(
                "scail2: packed DiT {base} sidecars must be F16, BF16, or F32 (scales {:?}, biases {:?})",
                scales.dtype, biases.dtype
            )));
        }
        let input = schema.input;
        let scale_columns = input.checked_div(MLX_GROUP_SIZE).filter(|_| input.is_multiple_of(MLX_GROUP_SIZE)).ok_or_else(|| {
            CandleError::Msg(format!(
                "scail2: packed DiT {base} input width {input} is not divisible by group size {MLX_GROUP_SIZE}"
            ))
        })?;
        let bits = quant.bits() as usize;
        let packed_columns = input
            .checked_mul(bits)
            .filter(|encoded| encoded.is_multiple_of(32))
            .map(|encoded| encoded / 32)
            .ok_or_else(|| {
                CandleError::Msg(format!(
                    "scail2: packed DiT {base} schema {input}×Q{bits} cannot form U32 code words"
                ))
            })?;
        if weight.shape.as_slice() != [schema.output, packed_columns]
            || scales.shape.as_slice() != [schema.output, scale_columns]
            || biases.shape.as_slice() != [schema.output, scale_columns]
            || bias.shape.as_slice() != [schema.output]
        {
            return Err(CandleError::Msg(format!(
                "scail2: packed DiT {base} violates its schema: expected weight [{}, {packed_columns}], \
                 scales/biases [{}, {scale_columns}], and bias [{}]; got weight {:?}, scales {:?}, biases {:?}, bias {:?}",
                schema.output,
                schema.output,
                schema.output,
                weight.shape,
                scales.shape,
                biases.shape,
                bias.shape,
            )));
        }
        // The shared helper then validates U32 codes, triple compatibility, and GGML block
        // alignment without reading a tensor payload.
        mlx_packed_qtensor_resident_bytes(weight, scales, biases, MLX_GROUP_SIZE)?;
        let packed_bits = mlx_packed_bits_gs(weight.shape[1], scales.shape[1], MLX_GROUP_SIZE);
        if packed_bits != bits {
            return Err(CandleError::Msg(format!(
                "scail2: packed DiT {base} is Q{packed_bits}, but config.json declares Q{}",
                quant.bits()
            )));
        }
    }
    // Every override's recorded `count` against the stored blocks of the DiT (the only packed
    // file of the shared tier).
    widths
        .admit_headers(tensors.values())
        .map_err(|e| CandleError::Msg(format!("scail2: packed DiT: {e}")))?;
    Ok(())
}

/// The stored-GGML width declaration a `quant` DiT is admitted against: `config.json`'s
/// (`bits` plus any `overrides`), else a uniform `quant` tier.
pub(crate) fn stored_dit_widths(
    cfg: &Scail2Config,
    quant: Quant,
) -> CResult<candle_gen::quant::stored_ggml::StoredGgmlWidths> {
    candle_gen::quant::stored_ggml::StoredGgmlWidths::resolve(
        cfg.stored_widths.as_ref(),
        quant.bits() as usize,
    )
    .map_err(|e| CandleError::Msg(format!("scail2: config.json: {e}")))
}

/// One stored-GGML SCAIL2 projection (SW-7285) against its schema: the blocks decode to exactly the
/// logical `[output, input]`, their block type is admitted by the declared widths (the marker's
/// `bits` or a declared override), no affine sidecar rides beside them (a projection is stored one
/// way, never both), and the dense `.bias` is present.
fn validate_stored_projection(
    base: &str,
    (dtype, rows, cols): (candle_gen::candle_core::quantized::GgmlDType, usize, usize),
    schema: PackedProjectionSchema,
    widths: &candle_gen::quant::stored_ggml::StoredGgmlWidths,
    has_affine_sidecar: bool,
    bias: Option<&[usize]>,
) -> CResult<()> {
    if has_affine_sidecar {
        return Err(CandleError::Msg(format!(
            "scail2: packed DiT {base} is stored as GGML blocks and also carries an affine \
             sidecar — a tier stores a projection one way, never both"
        )));
    }
    if (rows, cols) != (schema.output, schema.input) {
        return Err(CandleError::Msg(format!(
            "scail2: packed DiT {base} stored {dtype:?} blocks decode to [{rows}, {cols}], \
             expected [{}, {}]",
            schema.output, schema.input
        )));
    }
    candle_gen::quant::stored_ggml::admit_stored(widths, "scail2: packed DiT", base, dtype)?;
    if bias != Some(&[schema.output][..]) {
        return Err(CandleError::Msg(format!(
            "scail2: packed DiT {base} bias must be [{}], got {bias:?}",
            schema.output
        )));
    }
    Ok(())
}

/// The loaded SCAIL-2 model: resolved config + snapshot dir, with the heavy components (DiT / VAE /
/// UMT5 / CLIP) loaded lazily on first generate and cached.
pub struct Scail2 {
    load_binding: gen_core::RenderLoadBinding,
    descriptor: ModelDescriptor,
    config: Scail2Config,
    root: PathBuf,
    layout: SnapshotLayout,
    device: Device,
    /// Inference adapters (LoRA / LoKr / LoHa / lightx2v lightning diff-patch) folded into the DiT
    /// before build; empty for the stock path (sc-6838).
    adapters: Vec<AdapterSpec>,
    memory_strategy: Option<crate::memory_strategy::PreparedMemory>,
    components: Mutex<Option<Arc<Components>>>,
}

impl Scail2 {
    /// Open the flat or sharded DiT once. Dense tensors widen on CPU before GPU transfer, and
    /// adapters preserve source-native projections and fold ordinary dense targets on the host.
    fn transformer_vb(&self) -> CResult<VarBuilder<'static>> {
        let files = match self.layout {
            SnapshotLayout::SharedMlxTier => vec![self.root.join("dit.safetensors")],
            SnapshotLayout::LegacyComponents => {
                candle_gen::sorted_safetensors(&self.root.join("transformer"), "scail2")?
            }
        };
        let vb = cpu_cast_mmap_var_builder(&files, DType::F32, &self.device)?;
        if self.adapters.is_empty() {
            Ok(vb)
        } else {
            crate::adapters::fold_checkpoint(vb, &self.adapters)
        }
    }

    fn load_text_encoder(&self) -> CResult<(Umt5Encoder, gen_core_tokenizer::TextTokenizer)> {
        let te_vb = match self.layout {
            SnapshotLayout::SharedMlxTier => shared_umt5_vb(&self.root, &self.device)?,
            SnapshotLayout::LegacyComponents => {
                component_vb(&self.root, &self.device, "text_encoder")?
            }
        };
        let te = Umt5Encoder::new(&TextEncoderConfig::umt5_xxl(), te_vb)?;
        let tok = match self.layout {
            SnapshotLayout::SharedMlxTier => crate::generate::build_tokenizer_from_path(
                self.root.join("tokenizer.json"),
                &TextEncoderConfig::umt5_xxl(),
            )?,
            SnapshotLayout::LegacyComponents => {
                crate::generate::build_tokenizer(&self.root, &TextEncoderConfig::umt5_xxl())?
            }
        };
        Ok((te, tok))
    }

    fn load_dit(
        &self,
        block_window: Option<usize>,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> CResult<Scail2Dit> {
        if block_window.is_some() && !self.adapters.is_empty() {
            return Err(CandleError::Unsupported(format!(
                "{MODEL_ID}: bounded transformer residency does not support runtime adapters"
            )));
        }
        let dit_vb = self.transformer_vb()?;
        if let Some(window) = block_window {
            Ok(Scail2Dit::new_deferred(
                dit_vb,
                &self.config,
                window,
                cancel.clone(),
            )?)
        } else {
            Ok(Scail2Dit::new(dit_vb, &self.config)?)
        }
    }

    fn load_vae_encoder(&self) -> CResult<ProviderVae> {
        let vae_vb = match self.layout {
            SnapshotLayout::SharedMlxTier => shared_vae_vb(&self.root, &self.device)?,
            SnapshotLayout::LegacyComponents => component_vb(&self.root, &self.device, "vae")?,
        };
        Ok(ProviderVae::new_with_encoder(
            &Vae16Config::wan21(),
            vae_vb,
        )?)
    }

    fn load_vae_decoder(&self) -> CResult<ProviderVae> {
        let vae_vb = match self.layout {
            SnapshotLayout::SharedMlxTier => shared_vae_vb(&self.root, &self.device)?,
            SnapshotLayout::LegacyComponents => component_vb(&self.root, &self.device, "vae")?,
        };
        Ok(ProviderVae::new(&Vae16Config::wan21(), vae_vb)?)
    }

    fn load_clip(&self) -> CResult<ScailClip> {
        let clip_vb = match self.layout {
            SnapshotLayout::SharedMlxTier => cpu_cast_mmap_var_builder(
                &[self.root.join("clip.safetensors")],
                DType::F32,
                &self.device,
            )?,
            SnapshotLayout::LegacyComponents => component_vb(&self.root, &self.device, "clip")?,
        };
        Ok(ScailClip::new(clip_vb, &ClipVisionConfig::vit_h_14())?)
    }

    /// DiT block and text-encoder bytes held by the component cache, or `None` when it is empty or a
    /// render is using it. The small remaining weights are left out, so this never over-credits.
    fn cached_weight_bytes(&self) -> Option<u64> {
        let ready = self.components.try_lock().ok()?;
        let components = ready.as_ref()?;
        let weights = components
            .dit
            .resident_block_weight_bytes()
            .checked_add(components.te.resident_weight_bytes())?;
        u64::try_from(weights).ok()
    }

    fn evict_cached_components(&self) -> CResult<()> {
        let mut cached = candle_gen::lock_recover(&self.components);
        if cached.is_some() {
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            )?;
            drop(cached.take());
        }
        Ok(())
    }

    fn load_components(&self) -> CResult<Components> {
        let (te, tok) = self.load_text_encoder()?;
        let dit = self.load_dit(None, &candle_gen::gen_core::CancelFlag::default())?;
        let vae = self.load_vae_encoder()?;
        let clip = self.load_clip()?;
        Ok(Components {
            te,
            dit,
            vae,
            clip,
            tok,
        })
    }

    fn components(&self) -> CResult<Arc<Components>> {
        candle_gen::cached(&self.components, || Ok(Arc::new(self.load_components()?)))
    }
}

/// Construct a candle SCAIL-2 generator. `spec.weights` must be a [`WeightsSource::Dir`] containing
/// either the flat dense `SceneWorks/scail2-mlx` bf16 tier in [`SHARED_TIER_FILES`] or the legacy
/// candle component tree (`text_encoder/`, `transformer/`, `vae/`, `clip/`, and
/// `tokenizer/tokenizer.json`). Inference
/// adapters (`spec.adapters` — LoRA / LoKr / LoHa / lightx2v lightning diff-patch / Bias-Aware DPO) are
/// merged into the dense DiT before build (sc-6838). Q4/Q8 select the matching hosted packed tier;
/// they are not on-the-fly quantization.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(
                "scail2: expected a snapshot directory (a shared SceneWorks/scail2-mlx bf16 tier or \
                 the legacy text_encoder/ transformer/ vae/ clip/ tokenizer/ tree), not a single \
                 .safetensors file"
                    .into(),
            ));
        }
    };
    if !root.exists() {
        return Err(gen_core::Error::Msg(format!(
            "scail2: snapshot dir does not exist: {}",
            root.display()
        )));
    }
    let layout = snapshot_layout(&root)?;
    let config = Scail2Config::from_model_dir(&root)?;
    if layout == SnapshotLayout::SharedMlxTier {
        validate_shared_packed_dit(&root, &config)?;
    }
    if spec.quantize != config.packed_quant {
        return Err(gen_core::Error::Unsupported(format!(
            "scail2: requested precision tier {:?} does not match the snapshot's {:?} DiT layout",
            spec.quantize, config.packed_quant
        )));
    }
    if config.packed_quant.is_some() && !spec.adapters.is_empty() {
        return Err(gen_core::Error::Unsupported(
            "scail2: adapters require the dense DiT; packed Q4/Q8 tiers refuse adapter merging rather than staging a dense base".into(),
        ));
    }
    // A shared tier that is not the canonical dense-bf16 public-animation artifact — a
    // non-canonical snapshot, or a packed VACE-Fun Q4/Q8 tier — carries no public memory evidence,
    // but it must still load and render exactly as it did before this epic. The memory seams fail
    // closed on `None` (`memory_strategy_safety_check` Rejects and `validate` refuses a request
    // that asks for memory), so dropping the receipt cannot silently admit anything.
    let memory_strategy = if layout == SnapshotLayout::SharedMlxTier {
        crate::memory_strategy::PreparedMemory::prepare(spec).ok()
    } else {
        None
    };
    if let Some(memory) = &memory_strategy {
        memory.ensure_unchanged(&spec.adapters)?;
    }
    let device = candle_gen::default_device()?;
    Ok(Box::new(Scail2 {
        load_binding: gen_core::RenderLoadBinding::from_video_spec(spec),
        descriptor: descriptor(),
        config,
        root,
        layout,
        device,
        adapters: spec.adapters.clone(),
        memory_strategy,
        components: Mutex::new(None),
    }))
}

fn capture_scail2_execution(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    on_progress: &mut dyn FnMut(Progress),
    loaded_adapter_count: usize,
    run: impl FnOnce(&mut dyn FnMut(Progress)) -> gen_core::Result<GenerationOutput>,
) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
    candle_gen::execution::capture_generation(descriptor, req, on_progress, |progress| {
        // Dense DiT merging discards its install report; a retained spec is not an applied receipt.
        candle_gen::execution::unobserved_adapters(
            loaded_adapter_count,
            "candle-gen-scail2/src/pipeline.rs",
        );
        let output = run(progress)?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.nag = scail2_nag_report(descriptor, req)?;
        Ok(report)
    })
}

/// SCAIL-2's NAG on its DiT text cross-attention (SW-7522): the shared route declaration, CFG off
/// at guidance 1.0, one 14B Wan DiT workspace.
pub fn scail2_nag_capability() -> gen_core::NagCapability {
    gen_core_family::wan_nag::scail2_nag_capability()
}

/// The NAG receipt of a finished render: every denoise step of every window ran NAG.
fn scail2_nag_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
    let Some(config) = descriptor.capabilities.resolve_nag(req)? else {
        return Ok(None);
    };
    let negative = String::new();
    let job = scail2_job(descriptor, req, &negative).map_err(gen_core::Error::from)?;
    let windows = crate::generate::job_segments(&job)?.len();
    let steps = job.steps.saturating_mul(windows);
    Ok(Some(config.execution_report(
        u32::try_from(steps).unwrap_or(u32::MAX),
    )))
}

/// Map the request conditioning onto a [`Scail2Job`].
fn scail2_job<'a>(
    descriptor: &ModelDescriptor,
    req: &'a GenerationRequest,
    negative_prompt: &'a str,
) -> CResult<Scail2Job<'a>> {
    let (characters, driving, (width, height)) = registered_inputs(descriptor, req)?;
    Ok(Scail2Job {
        prompt: &req.prompt,
        negative_prompt,
        width,
        height,
        reference: characters.primary,
        additional: characters.additional,
        driving_frames: driving.frames,
        driving_masks: driving.mask,
        replace_flag: replace_flag_for_request(req),
        seed: req.seed.unwrap_or_else(gen_core::default_seed),
        steps: req.steps.unwrap_or(DEFAULT_STEPS) as usize,
        shift: req.scheduler_shift.unwrap_or(DEFAULT_SHIFT) as f64,
        guidance: req.guidance.unwrap_or(DEFAULT_GUIDANCE) as f64,
        sampler: Sampler::parse(req.sampler.as_deref()),
        fps: req.fps.unwrap_or(DEFAULT_FPS),
        segment_len: SEGMENT_LEN,
        segment_overlap: SEGMENT_OVERLAP,
        nag: descriptor.capabilities.resolve_nag(req)?,
    })
}

fn registered_inputs<'a>(
    descriptor: &ModelDescriptor,
    req: &'a GenerationRequest,
) -> CResult<(
    gen_core::generator::Scail2CharacterReferences<'a>,
    gen_core::ControlClipRef<'a>,
    (u32, u32),
)> {
    let characters =
        gen_core::generator::Scail2CharacterReferences::from_request(descriptor.id, req)?;
    let driving = req.control_clip().ok_or_else(|| {
        CandleError::Msg(
            "scail2: a ControlClip (driving video frames + per-frame color masks) is required"
                .into(),
        )
    })?;

    let first: &Image = driving
        .frames
        .first()
        .ok_or_else(|| CandleError::Msg("scail2: the ControlClip has no driving frames".into()))?;
    // The shared floor exempts `0×0` because it cannot inspect the driving clip. Resolve and
    // enforce the edge/area envelope before loading components, then project source media to the
    // same render lattice used by the MLX sibling.
    let (width, height) = resolve_render_size(&descriptor.capabilities, req, first)?;

    Ok((characters, driving, (width, height)))
}

pub(crate) fn compile_video_plan(
    _spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::VideoPlanLayout>> {
    registered_layout(req).map(Some)
}

/// Candle's windowing: full windows plus a shortened causal tail ([`crate::generate::job_segments`]).
/// The one source of the tail: the price, the plan layout, and the rendered windows all read it.
pub(crate) const SEGMENT_TAIL: gen_core_family::scail2::SegmentTail =
    gen_core_family::scail2::SegmentTail::AlignedRemainder;

fn registered_layout(req: &GenerationRequest) -> gen_core::Result<gen_core::VideoPlanLayout> {
    let descriptor = descriptor();
    reject_zero_steps(MODEL_ID, req)?;
    reject_unimplemented_control_clip_knobs(req)?;
    descriptor.capabilities.validate_request(MODEL_ID, req)?;
    let (characters, driving, size) = registered_inputs(&descriptor, req)?;
    gen_core_family::scail2::video_layout(
        SEGMENT_TAIL,
        candle_gen::default_memory_budget_domain(),
        size,
        1 + characters.additional.len(),
        driving,
    )
}

/// SW-7522: the extra bytes an active NAG request adds, priced at the geometry this provider
/// renders rather than the raw request. The canvas comes from [`registered_inputs`] (a `0x0`
/// request resolves from the first driving frame onto the 32 lattice), the frames from the driving
/// clip cut into this backend's windows, and the reference rows from the packed characters and
/// half-resolution poses the DiT carries beside the target. Inactive NAG costs nothing and
/// resolves nothing.
fn scail2_nag_workspace_bytes(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<Option<u64>> {
    gen_core_family::scail2::request_nag_workspace_bytes(
        &descriptor.capabilities,
        req,
        SEGMENT_TAIL,
        || {
            let (characters, driving, size) = registered_inputs(descriptor, req)?;
            Ok((size, 1 + characters.additional.len(), driving))
        },
    )
}

impl Generator for Scail2 {
    fn video_plan_resident_weight_bytes(&self, plan: &gen_core::VideoRenderPlan) -> Option<u64> {
        if !self.device.is_cuda()
            || plan.geometry().reference_count < 2
            || plan
                .check_provider(self.descriptor(), self.video_load_binding())
                .is_err()
        {
            return None;
        }
        self.cached_weight_bytes()
    }

    /// What a fully loaded render left on the device. A staged render leaves nothing.
    fn retained_weight_bytes(&self) -> Option<u64> {
        self.device
            .is_cuda()
            .then(|| self.cached_weight_bytes())
            .flatten()
    }

    fn video_load_binding(&self) -> Option<&gen_core::RenderLoadBinding> {
        Some(&self.load_binding)
    }

    fn validate_video_plan(
        &self,
        plan: &gen_core::VideoRenderPlan,
        req: &GenerationRequest,
    ) -> gen_core::Result<()> {
        plan.check_provider(self.descriptor(), self.video_load_binding())?;
        if &registered_layout(req)? != plan.layout() {
            return Err(gen_core::Error::Unsupported(
                "scail2: compiled video layout differs from this decoder and source".into(),
            ));
        }
        Ok(())
    }

    fn video_memory_evidence_tier(
        &self,
        plan: &gen_core::VideoRenderPlan,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<gen_core::MemoryNumericTier>> {
        self.validate_video_plan(plan, req)?;
        Ok(self
            .memory_strategy
            .as_ref()
            .filter(|_| crate::memory_strategy::validate_generation_request(req).is_ok())
            .map(|memory| memory.structural_evidence.tier))
    }

    fn project_video_memory_context(
        &self,
        plan: &gen_core::VideoRenderPlan,
        req: &GenerationRequest,
        context: &mut gen_core::MemoryRunContext,
    ) -> gen_core::Result<bool> {
        self.validate_video_plan(plan, req)?;
        let Some(memory) = &self.memory_strategy else {
            return Ok(false);
        };
        if crate::memory_strategy::validate_generation_request(req).is_err() {
            return Ok(false);
        }
        plan.check_inputs(req)?;
        memory.ensure_unchanged(&self.adapters)?;
        let revision = crate::memory_strategy::request_evidence_revision(
            &memory.structural_evidence,
            req,
            context.selection,
        )?;
        gen_core_family::scail2::project_catalog_context(
            self.descriptor.backend,
            req,
            plan.geometry(),
            &memory.contract,
            &memory.structural_evidence,
            revision,
            context,
        )
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        scail2_nag_workspace_bytes(&self.descriptor, req)
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        // Gate on `req.memory`, as the since-retired SVD did. Running the exact Resident envelope
        // for *every* request hard-rejected the documented `0x0` resolve-from-clip sentinel and the
        // multi-character Reference/Mask pairs this pipeline still accepts.
        if req.memory.is_some() {
            let memory = self.memory_strategy.as_ref().ok_or_else(|| {
                gen_core::Error::Unsupported(format!(
                    "{MODEL_ID}: memory request requires the sealed canonical dense-bf16 receipt"
                ))
            })?;
            crate::memory_strategy::validate_generation_request(req)?;
            // The executing request must be the one the admitted scope opened.
            crate::memory_strategy::validate_active_request(memory, req)?;
        }
        // Validate pair/order/cardinality before the generic capability floor. This keeps an image-only
        // MultiReference or an orphan Mask an actionable request error instead of a render that omits a
        // character, and does not load any components.
        let _ =
            gen_core::generator::Scail2CharacterReferences::from_request(self.descriptor.id, req)?;
        reject_zero_steps(self.descriptor.id, req)?;
        // sc-20262 — refuse the ControlClip knobs this pipeline does not implement, rather than
        // silently dropping them. One site is enough on this lane: `generate` above calls
        // `validate` (the MLX sibling needs it on both seams because `impl_generator!`'s `generate`
        // does not).
        reject_unimplemented_control_clip_knobs(req)?;
        self.descriptor
            .capabilities
            .validate_request(self.descriptor.id, req)?;
        self.descriptor.capabilities.resolve_nag(req)?;
        // The shared floor can validate an explicit size but cannot see what the `0×0` sentinel
        // resolves to. Bound that driving-frame geometry here so preflight and render agree.
        resolve_pre_flight_size(req).map_or(Ok(()), |(width, height)| {
            reject_unrenderable_geometry(&self.descriptor.capabilities, req, width, height)
        })
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        capture_scail2_execution(
            self.descriptor(),
            req,
            on_progress,
            self.adapters.len(),
            |progress| self.generate_with_observer(req, observer, progress),
        )
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_observer(req, None, on_progress)
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_strategy.as_ref().map(|memory| &memory.contract)
    }

    fn structural_resident_evidence(&self) -> Option<&gen_core::MemoryStructuralResidentEvidence> {
        self.memory_strategy
            .as_ref()
            .map(|memory| &memory.structural_evidence)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        self.memory_strategy.as_ref().map_or_else(
            || gen_core::MemorySafetyDecision::Reject {
                reason: format!("{MODEL_ID}: legacy snapshot has no public memory evidence"),
            },
            |memory| crate::memory_strategy::safety_check(memory, context),
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let Some(memory) = &self.memory_strategy else {
            return Ok(None);
        };
        crate::memory_strategy::prepare_execution(memory, self.device.clone(), context)
    }
}

/// Refuse the [`Conditioning::ControlClip`] knobs SCAIL-2 does not implement (sc-20262).
///
/// SCAIL-2 consumes the ControlClip as a **driving video + per-frame color masks** — `run` reads
/// `frames` and `mask` and nothing else. The other three fields belong to the LTX / Wan-VACE
/// replace_person mask-injection mechanism, which this pipeline does not have:
///
/// * `masking_strength` weights a mask-injection step count (`ceil(steps · masking_strength)`) —
///   SCAIL-2 has no mask-injection stage to weight; the driving masks are consumed as color-coded
///   region labels, not as a blend.
/// * `start_frame` aligns the clip to an output latent frame — SCAIL-2's segmented driving loop
///   starts at frame 0 by construction (`SEGMENT_LEN` / `SEGMENT_OVERLAP`).
/// * `mode` is the replacement granularity — SCAIL-2 re-renders the whole tracked person, so there
///   is no face-only vs full-person branch here to select.
///
/// Until sc-20262 these were silently dropped: a caller who set one got a render that ignored it
/// with no diagnostic. The sc-19571 rule is that a control either works or is refused with a clear
/// error, so this is the refusal. It fires **only on a non-default value** — a request carrying the
/// contract defaults (`1.0` / `0` / `ReplacementMode::default()`) passes through unchanged, which is
/// every request SceneWorks builds today.
///
/// Typed [`gen_core::Error::Unsupported`], not `Msg`: the worker classifies `Unsupported` as a
/// user-facing invalid-payload refusal and `Msg` as an opaque internal engine failure. Byte-for-byte
/// the MLX sibling's `reject_unimplemented_control_clip_knobs` — a knob one backend refuses and the
/// other silently drops is the divergence this class of work keeps paying for.
fn reject_unimplemented_control_clip_knobs(req: &GenerationRequest) -> gen_core::Result<()> {
    let Some(clip) = req.control_clip() else {
        return Ok(());
    };
    if clip.masking_strength != 1.0 {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID} does not implement masking_strength (got {}); remove it or leave it at the \
             default 1.0 — SCAIL-2 consumes the ControlClip masks as color-coded region labels and \
             has no mask-injection stage to weight",
            clip.masking_strength
        )));
    }
    if clip.start_frame != 0 {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID} does not implement start_frame (got {}); remove it or leave it at the \
             default 0 — SCAIL-2's segmented driving loop starts at frame 0 by construction",
            clip.start_frame
        )));
    }
    if clip.mode != ReplacementMode::default() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID} does not implement mode (got {:?}); remove it or leave it at the default \
             {:?} — SCAIL-2 re-renders the whole tracked person, so there is no replacement \
             granularity to select",
            clip.mode,
            ReplacementMode::default()
        )));
    }
    Ok(())
}

/// Reject an explicit `steps: Some(0)` loudly instead of running zero denoise iterations and
/// VAE-decoding the pure prior — on video that is MINUTES of GPU time for garbage (sc-9016, F-032).
/// Mirrors the registered `SdxlGenerator::validate` steps floor; this worker-driven video path has no
/// gen-core steps floor upstream of it. A `None` legitimately falls through to `DEFAULT_STEPS`.
fn reject_zero_steps(id: &str, req: &GenerationRequest) -> gen_core::Result<()> {
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(format!(
            "{id}: steps must be >= 1 (an explicit 0 renders undenoised noise)"
        )));
    }
    Ok(())
}

/// The geometry the pipeline will render: explicit dimensions where non-zero, otherwise the first
/// driving frame. Only the exact `0×0` pair reaches this policy through the advertised floor; the
/// per-axis form keeps this helper identical to the assignment in [`Scail2::run`].
fn resolve_target_size(req: &GenerationRequest, first: &Image) -> (u32, u32) {
    (
        if req.width > 0 {
            req.width
        } else {
            first.width
        },
        if req.height > 0 {
            req.height
        } else {
            first.height
        },
    )
}

/// [`resolve_target_size`] for preflight, where conditioning may not have been assembled yet.
fn resolve_pre_flight_size(req: &GenerationRequest) -> Option<(u32, u32)> {
    if req.width > 0 && req.height > 0 {
        return Some((req.width, req.height));
    }
    req.control_clip()
        .and_then(|clip| clip.frames.first())
        .map(|first| resolve_target_size(req, first))
}

/// Resolve, bound, and lattice-project the geometry consumed by [`Scail2Job`].
fn resolve_render_size(
    caps: &Capabilities,
    req: &GenerationRequest,
    first: &Image,
) -> gen_core::Result<(u32, u32)> {
    let (width, height) = resolve_target_size(req, first);
    reject_unrenderable_geometry(caps, req, width, height)?;
    if req.width == 0 && req.height == 0 {
        Ok((align(width) as u32, align(height) as u32))
    } else {
        Ok((width, height))
    }
}

/// Reject a requested or driving-video-resolved geometry outside SCAIL-2's advertised edge and area
/// envelope. Sentinel-resolved edges and every area are measured after projection onto the same
/// lattice the render uses; source media can be off-grid, while explicit off-grid requests have
/// already failed the shared floor and retain exact requested-edge policy here.
fn reject_unrenderable_geometry(
    caps: &Capabilities,
    req: &GenerationRequest,
    width: u32,
    height: u32,
) -> gen_core::Result<()> {
    let auto_sized = req.width == 0 && req.height == 0;
    let origin = if auto_sized {
        "resolved from the driving video"
    } else {
        "requested"
    };
    let (bounded_width, bounded_height) = if auto_sized {
        (align(width) as u32, align(height) as u32)
    } else {
        (width, height)
    };
    let outside_range = bounded_width < caps.min_size
        || bounded_width > caps.max_size
        || bounded_height < caps.min_size
        || bounded_height > caps.max_size;

    if !outside_range {
        return reject_over_area(MODEL_ID, width, height);
    }

    let reason = format!(
        "each edge must be within {}..={}",
        caps.min_size, caps.max_size
    );
    let advice = match suggest_in_envelope(width, height, caps.min_size, caps.max_size) {
        Some((suggested_width, suggested_height)) => format!(
            "pass an explicit width/height — the largest geometry this engine accepts at this \
             aspect is {suggested_width}×{suggested_height} (the same driving clip is resized to \
             whatever target you set)"
        ),
        None => "pass an explicit width/height inside the advertised range".to_string(),
    };
    Err(gen_core::Error::Msg(format!(
        "{MODEL_ID}: {width}×{height} ({origin}) is outside this model's advertised size envelope — \
         {reason}; {advice}"
    )))
}

/// Largest on-lattice geometry at the source aspect that fits the advertised edge and area bounds.
/// Integer arithmetic avoids a float round-trip dropping an extra lattice step at `x.999…`.
fn suggest_in_envelope(
    width: u32,
    height: u32,
    min_size: u32,
    max_size: u32,
) -> Option<(u32, u32)> {
    if width == 0 || height == 0 {
        return None;
    }
    let step = u64::from(DIM_ALIGN);
    let clamp = |value: u64| u32::try_from(value).unwrap_or(u32::MAX);
    let floor = min_size.max(DIM_ALIGN);
    let mut suggested_width = clamp(u64::from(width.min(max_size)) / step * step);
    while suggested_width >= floor {
        let numerator = u64::from(suggested_width) * u64::from(height);
        let denominator = u64::from(width);
        let rounded_up = clamp(numerator.div_ceil(denominator * step) * step);
        let rounded_down = clamp(numerator / denominator / step * step);
        for suggested_height in [rounded_up, rounded_down] {
            if suggested_height >= min_size
                && suggested_height <= max_size
                && suggested_width as usize * suggested_height as usize <= MAX_AREA_14B
            {
                return Some((suggested_width, suggested_height));
            }
        }
        suggested_width -= DIM_ALIGN;
    }
    None
}

/// Reject an over-area request loudly instead of letting the 14B DiT run for minutes and OOM. SCAIL-2's
/// DiT runs **f32** (≈ 56 GiB resident) with a packed conditioning sequence >2× the plain token count,
/// so a far-over-envelope request (e.g. 1280×1280×81) validates and dies with an opaque CUDA OOM at the
/// VAE-decode peak. Reject past the shared A14B cap with an actionable message, mirroring the A14B MoE
/// lane (`wan14b.rs`, sc-9028 / F-044); the incident class F-090 (sc-11215) left this lane open. `max_size`
/// alone only bounds each edge, so 1280×1280 (both ≤ 1280) slips through without the area check.
///
/// sc-16197 made this helper measure the lattice-projected geometry rather than the raw product.
/// `1280×730`, for example, projects to `1280×704`. sc-16198 then advertised that same
/// [`DIM_ALIGN`] lattice through the descriptor's explicit-size policy. Sentinel-resolved source
/// geometry can be off-grid, so [`reject_unrenderable_geometry`] also calls this helper before the
/// render projects it to the lattice.
fn reject_over_area(id: &str, width: u32, height: u32) -> gen_core::Result<()> {
    let (w, h) = (align(width), align(height));
    let area = w * h;
    if area > MAX_AREA_14B {
        // Report the geometry the gate measured, and name the snap when it happened. Quoting the raw
        // product alone would send an off-lattice caller hunting for an off-by-one that isn't there.
        // (The wording is candle-only: `mlx-gen-scail2` reaches the same end by naming the requested
        // geometry in the head of its message and the rendered one in the reason clause.)
        let snapped = if (w, h) == (width as usize, height as usize) {
            String::new()
        } else {
            format!(
                " (the requested {}×{} snaps onto the {DIM_ALIGN}-px lattice)",
                width, height
            )
        };
        return Err(gen_core::Error::Msg(format!(
            "{id}: width×height ({w}×{h} = {area} px){snapped} exceeds the max area \
             {MAX_AREA_14B} px (1280×720); reduce the resolution"
        )));
    }
    Ok(())
}

impl Scail2 {
    fn generate_with_observer(
        &self,
        req: &GenerationRequest,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.validate(req)?;
        if let Some(memory) = &self.memory_strategy {
            memory.ensure_unchanged(&self.adapters)?;
        }
        let output = self.run(req, observer, on_progress)?;
        if let Some(memory) = &self.memory_strategy {
            memory.ensure_unchanged(&self.adapters)?;
        }
        Ok(output)
    }

    /// Map the request conditioning onto a [`Scail2Job`] and run the denoise pipeline.
    fn run(
        &self,
        req: &GenerationRequest,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<GenerationOutput> {
        let neg = req.negative_prompt.clone().unwrap_or_default();
        let job = scail2_job(&self.descriptor, req, &neg)?;
        let te_cfg = TextEncoderConfig::umt5_xxl();
        let staged = crate::memory_strategy::staged_from_memory(req.memory);
        let block_window = crate::memory_strategy::transformer_window_from_memory(req.memory)?;
        if block_window.is_some() && !self.adapters.is_empty() {
            return Err(CandleError::Unsupported(format!(
                "{MODEL_ID}: bounded transformer residency does not support runtime adapters"
            )));
        }
        if staged || block_window.is_some() {
            self.evict_cached_components()?;
            let load_te = || self.load_text_encoder();
            let load_clip = || self.load_clip();
            let load_vae_enc = || self.load_vae_encoder();
            let load_vae_dec = || self.load_vae_decoder();
            let load_dit = |window: Option<usize>, cancel: &candle_gen::gen_core::CancelFlag| {
                self.load_dit(window, cancel)
            };
            let sync = || {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            };
            let loaders = crate::generate::StagedLoaders {
                device: &self.device,
                load_text_encoder: &load_te,
                load_clip: &load_clip,
                load_vae_encoder: &load_vae_enc,
                load_vae_decoder: &load_vae_dec,
                load_dit: &load_dit,
                sync: &sync,
            };
            let out = crate::generate::generate_staged_with_observer_and_memory(
                &loaders,
                &te_cfg,
                &job,
                req.memory,
                &req.cancel,
                observer,
                on_progress,
            );
            let _ = sync();
            out
        } else {
            crate::generate::generate_with_observer_and_memory(
                || self.components(),
                &te_cfg,
                &job,
                req.memory,
                &req.cancel,
                observer,
                on_progress,
            )
        }
    }
}

/// SCAIL-2's provider mode is the engine's cross-identity switch. Legacy requests that predate the
/// explicit mode remain animation; the memory-backed public surface validates the only two accepted
/// values before this mapping is reached.
fn replace_flag_for_request(req: &GenerationRequest) -> bool {
    req.video_mode.as_deref() == Some("replacement")
}

#[cfg(test)]
mod tests {
    #[test]
    fn scail2_output_rounds_rgb8_half_ties_to_even() {
        let pixels =
            Tensor::new(&[0.49f32, 0.5, 1.5, 2.5, 3.5, 254.5, 255.0], &Device::Cpu).unwrap();
        assert_eq!(
            candle_gen::round_rgb8(&pixels)
                .unwrap()
                .to_vec1::<u8>()
                .unwrap(),
            [0, 0, 2, 2, 4, 254, 255]
        );
    }

    #[test]
    fn scail2_video_plan_projects_only_the_sealed_worker_request() {
        use crate::memory_strategy::{tests, PreparedMemory};
        let (_temp, spec) = tests::candle_fixture(Some("hybrid"));
        let memory = PreparedMemory::prepare(&spec).unwrap();
        let req = tests::request("replacement", 832, 480, 45);
        let context = tests::admitted_context(&memory, &req, gen_core::MemoryCacheState::Warm);
        let mut generator = unloaded();
        generator.load_binding = gen_core::RenderLoadBinding::from_video_spec(&spec);
        generator.adapters = spec.adapters.clone();
        generator.memory_strategy = Some(memory);
        gen_core_testkit::scail2::assert_projected_context(
            crate::provider_registry().unwrap(),
            &generator,
            &spec,
            &req,
            context,
        );
    }

    /// The fully optimized composition the app selects when the resident one does not fit: accepted
    /// on a deferred load without adapters, refused where the loaded contract cannot stream blocks.
    #[test]
    fn scail2_video_plan_projects_the_optimized_composition_only_where_it_can_run() {
        use crate::memory_strategy::{tests, PreparedMemory};
        let optimize = |context: &mut gen_core::MemoryRunContext,
                        memory: &PreparedMemory,
                        req: &GenerationRequest| {
            context.selection.strategy = gen_core::MemoryStrategy::BoundedTransformerResidency;
            context.selection.parameters = gen_core::MemoryStrategyParameters {
                stage_residency: Some(true),
                decode_tile_edge: Some(192),
                decode_overlap: Some(64),
                attention_chunk_size: Some(16_777_216),
                transformer_window_size: Some(1),
                transformer_window_component: Some(gen_core::TransformerComponent::Dit),
            };
            context.optimization_authority = gen_core::MemoryOptimizationAuthority::Estimated;
            context.evidence_revision = crate::memory_strategy::request_evidence_revision(
                &memory.structural_evidence,
                req,
                context.selection,
            )
            .unwrap();
        };
        let build = |spec: &LoadSpec, memory: PreparedMemory| {
            let mut generator = unloaded();
            generator.load_binding = gen_core::RenderLoadBinding::from_video_spec(spec);
            generator.adapters = spec.adapters.clone();
            generator.memory_strategy = Some(memory);
            generator
        };
        for mode in ["animation", "replacement"] {
            let (_temp, spec) = tests::candle_fixture(None);
            let spec = spec.with_load_shape(gen_core::LoadShape::DeferredMaterialization);
            let memory = PreparedMemory::prepare(&spec).unwrap();
            let req = tests::request(mode, 1280, 704, 77);
            let mut context =
                tests::admitted_context(&memory, &req, gen_core::MemoryCacheState::Cold);
            context.overlay = None;
            optimize(&mut context, &memory, &req);
            gen_core_testkit::scail2::assert_projected_context(
                crate::provider_registry().unwrap(),
                &build(&spec, memory),
                &spec,
                &req,
                context,
            );
        }

        // Eager loads and adapter loads cannot stream transformer blocks.
        let (_eager_temp, eager) = tests::candle_fixture(None);
        let (_adapter_temp, adapted) = tests::candle_fixture(Some("hybrid"));
        let adapted = adapted.with_load_shape(gen_core::LoadShape::DeferredMaterialization);
        for spec in [eager, adapted] {
            let memory = PreparedMemory::prepare(&spec).unwrap();
            let req = tests::request("animation", 832, 480, 45);
            let mut context =
                tests::admitted_context(&memory, &req, gen_core::MemoryCacheState::Cold);
            context.overlay = (!spec.adapters.is_empty()).then(|| "adapter".to_owned());
            optimize(&mut context, &memory, &req);
            let plan = crate::provider_registry()
                .unwrap()
                .compile_video_plan(MODEL_ID, &spec, &req)
                .unwrap()
                .unwrap();
            let error = build(&spec, memory)
                .project_video_memory_context(&plan, &req, &mut context)
                .unwrap_err()
                .to_string();
            assert!(error.contains("BoundedTransformerResidency"), "{error}");
        }
    }

    #[test]
    fn scail2_video_plan_tracks_registered_characters_and_backend_windows() {
        let generator = unloaded();
        gen_core_testkit::scail2::assert_registered_characters_and_windows(
            crate::provider_registry().unwrap(),
            &generator,
            |req| registered_inputs(generator.descriptor(), req).unwrap().0,
        );
    }

    use super::*;
    use gen_core::Conditioning;
    use std::collections::BTreeSet;

    struct AdapterReportFixture(ModelDescriptor);

    impl Generator for AdapterReportFixture {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }

        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            candle_gen::execution::rng_scheme("adapter-report-fixture");
            candle_gen::execution::draw("initial_noise", 7, 0);
            candle_gen::execution::without_schedule("fixture", "single-step", "flow");
            candle_gen::execution::policy("decoder", serde_json::json!("fixture"));
            candle_gen::execution::runtime(&Device::Cpu, DType::F32);
            Ok(GenerationOutput::Video {
                frames: vec![Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                }],
                fps: 1,
                audio: None,
            })
        }
    }

    #[test]
    fn scail2_report_refuses_loaded_adapters_without_receipt_but_allows_clean_attempt() {
        use candle_gen::gen_core::generator::ExecutionIdentity;

        let fixture = AdapterReportFixture(descriptor());
        let req = GenerationRequest::default();
        let clean =
            capture_scail2_execution(fixture.descriptor(), &req, &mut |_| {}, 0, |progress| {
                fixture.generate(&req, progress)
            })
            .unwrap();
        assert!(matches!(
            clean.execution,
            ExecutionIdentity::Resolved { .. }
        ));
        let adapted =
            capture_scail2_execution(fixture.descriptor(), &req, &mut |_| {}, 1, |progress| {
                fixture.generate(&req, progress)
            })
            .unwrap();
        let ExecutionIdentity::Unavailable { reason } = adapted.execution else {
            panic!("loaded adapters need an applied-stack receipt")
        };
        assert!(reason
            .missing_facts
            .iter()
            .any(|fact| fact.contains("selected adapter count 1")));
    }

    #[test]
    fn provider_mode_selects_the_exact_engine_replace_flag() {
        for (mode, expected) in [
            (Some("animation"), false),
            (Some("replacement"), true),
            (None, false),
        ] {
            let request = GenerationRequest {
                video_mode: mode.map(Into::into),
                ..Default::default()
            };
            assert_eq!(replace_flag_for_request(&request), expected, "{mode:?}");
        }
    }

    type MapMutation = Box<dyn Fn(&mut HashMap<String, Tensor>)>;

    fn mini_packed_config(quant: Option<Quant>) -> Scail2Config {
        let mut cfg = Scail2Config::scail2_14b();
        // Keep the real projection *schema* (attention/cross-attention dim×dim and asymmetric
        // FFN matrices) while making the safetensors fixture small enough for ordinary CPU CI.
        cfg.dim = 64;
        cfg.ffn_dim = 192;
        cfg.num_heads = 1;
        cfg.num_layers = 1;
        cfg.packed_quant = quant;
        cfg
    }

    fn packed_projection(bits: usize, output: usize, input: usize) -> (Tensor, Tensor, Tensor) {
        let dense = Tensor::from_vec(
            vec![0.25_f32; output * input],
            (output, input),
            &Device::Cpu,
        )
        .unwrap();
        candle_gen::quant::pack_mlx_affine(&dense, bits, 64).unwrap()
    }

    fn packed_dit_map(bits: usize) -> HashMap<String, Tensor> {
        let mut out = HashMap::new();
        for (base, schema) in expected_packed_dit_projections(&mini_packed_config(Some(Quant::Q4)))
        {
            let (weight, scales, biases) = packed_projection(bits, schema.output, schema.input);
            out.insert(format!("{base}.weight"), weight);
            out.insert(format!("{base}.scales"), scales);
            out.insert(format!("{base}.biases"), biases);
            out.insert(
                format!("{base}.bias"),
                Tensor::zeros(schema.output, DType::F32, &Device::Cpu).unwrap(),
            );
        }
        out
    }

    fn dense_dit_map() -> HashMap<String, Tensor> {
        expected_packed_dit_projections(&mini_packed_config(None))
            .into_iter()
            .map(|(base, schema)| {
                (
                    format!("{base}.weight"),
                    Tensor::zeros((schema.output, schema.input), DType::F32, &Device::Cpu).unwrap(),
                )
            })
            .collect()
    }

    fn write_dit(root: &Path, tensors: &HashMap<String, Tensor>) {
        cst::save(tensors, root.join("dit.safetensors")).unwrap();
    }

    fn touch(path: &Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, b"").unwrap();
    }

    /// The Candle-native GGML form of [`packed_dit_map`] (SW-7285): each projection's triple
    /// replaced by the stored GGML blocks its repack builds — no `.scales` / `.biases`.
    fn stored_dit_map(bits: usize) -> HashMap<String, Tensor> {
        let mut out = packed_dit_map(bits);
        for (base, _) in expected_packed_dit_projections(&mini_packed_config(Some(Quant::Q4))) {
            let wq = out.remove(&format!("{base}.weight")).unwrap();
            let scales = out.remove(&format!("{base}.scales")).unwrap();
            let biases = out.remove(&format!("{base}.biases")).unwrap();
            let qt = candle_gen::quant::repack_packed_weight_uncached(
                &wq,
                &scales,
                &biases,
                64,
                &Device::Cpu,
            )
            .unwrap();
            out.insert(
                format!("{base}.weight"),
                candle_gen::candle_layers::llm_projection::to_ggml_block_tensor(&qt).unwrap(),
            );
        }
        out
    }

    /// SW-7285: the published-format gate admits a stored-GGML SCAIL2 DiT at its declared width,
    /// and refuses it at the other width, under a dense config, or stored both ways. Header-only.
    #[test]
    fn shared_packed_dit_gate_accepts_stored_ggml_blocks_at_the_declared_width() {
        for (bits, quant, other) in [(4, Quant::Q4, Quant::Q8), (8, Quant::Q8, Quant::Q4)] {
            let tmp = tempfile::tempdir().unwrap();
            let stored = stored_dit_map(bits);
            write_dit(tmp.path(), &stored);
            validate_shared_packed_dit(tmp.path(), &mini_packed_config(Some(quant))).unwrap();
            let err = validate_shared_packed_dit(tmp.path(), &mini_packed_config(Some(other)))
                .unwrap_err()
                .to_string();
            assert!(err.contains("blocks (Q") && err.contains("marker"), "{err}");
            let err = validate_shared_packed_dit(tmp.path(), &mini_packed_config(None))
                .unwrap_err()
                .to_string();
            assert!(err.contains("dense config.json"), "{err}");

            let mut both = stored.clone();
            let (base, schema) = expected_packed_dit_projections(&mini_packed_config(Some(quant)))
                .into_iter()
                .next()
                .unwrap();
            let (_, scales, _) = packed_projection(bits, schema.output, schema.input);
            both.insert(format!("{base}.scales"), scales);
            write_dit(tmp.path(), &both);
            let err = validate_shared_packed_dit(tmp.path(), &mini_packed_config(Some(quant)))
                .unwrap_err()
                .to_string();
            assert!(err.contains("never both"), "{err}");
        }
    }

    /// SW-7285 review: a q4 SCAIL2 tier the family-generic builder converts with `--keep-q8`
    /// stores the named projection as Q8_0 and declares it in `quantization.overrides`; the
    /// `pipeline::load` published-format gate (and the memory pricer) admit exactly that tier
    /// through the shared `StoredGgmlWidths` rule, and refuse it once the declaration is dropped
    /// or miscounted. Conversion and headers only; no forward runs.
    #[test]
    fn keep_q8_scail2_tier_round_trips_through_the_load_gate() {
        use candle_gen::ggml_tier::{
            convert_component_with, Bf16Source, ConvertOptions, KeepQ8, KeepQ8Spec, SourceMode,
        };
        let tmp = tempfile::tempdir().unwrap();
        let (src, dense, dst) = (
            tmp.path().join("q4"),
            tmp.path().join("bf16"),
            tmp.path().join("ggml"),
        );
        std::fs::create_dir_all(&src).unwrap();
        let cfg = mini_packed_config(Some(Quant::Q4));
        write_dit(&src, &packed_dit_map(4));
        let config = |quantization: serde_json::Value| {
            serde_json::json!({
                "dim": cfg.dim, "ffn_dim": cfg.ffn_dim, "num_heads": cfg.num_heads,
                "num_layers": cfg.num_layers, "quantization": quantization,
            })
            .to_string()
        };
        std::fs::write(
            src.join("config.json"),
            config(serde_json::json!({"bits": 4, "group_size": 64})),
        )
        .unwrap();
        let (q, pattern) = ("blocks.0.self_attn.q", r"^blocks\.0\.self_attn\.q$");
        std::fs::create_dir_all(&dense).unwrap();
        cst::save(
            &HashMap::from([(
                format!("{q}.weight"),
                Tensor::from_vec(
                    vec![0.25_f32; cfg.dim * cfg.dim],
                    (cfg.dim, cfg.dim),
                    &Device::Cpu,
                )
                .unwrap(),
            )]),
            dense.join("dit.safetensors"),
        )
        .unwrap();
        let options = ConvertOptions {
            keep_q8: Some(KeepQ8 {
                patterns: KeepQ8Spec::new(&[pattern.to_owned()], std::path::PathBuf::new())
                    .unwrap()
                    .patterns,
                source: Bf16Source {
                    dir: dense,
                    prefix_maps: Vec::new(),
                },
            }),
        };
        let report =
            convert_component_with(&src, &dst, &SourceMode::FromMlx, &options, &mut |_, _| {
                Ok(())
            })
            .unwrap();
        assert_eq!(report.keep_q8, 1);
        let headers = candle_gen::gen_core::weightsmeta::safetensors_path_tensor_headers(
            dst.join("dit.safetensors"),
        )
        .unwrap();
        let block = |name: &str| {
            headers
                .iter()
                .find(|h| h.name == format!("{name}.weight"))
                .unwrap()
                .shape[2]
        };
        assert_eq!((block(q), block("blocks.0.self_attn.k")), (34, 20));

        // The load path reads the converted config and gates the DiT against its declaration.
        let converted = Scail2Config::from_model_dir(&dst).unwrap();
        assert_eq!(converted.packed_quant, Some(Quant::Q4));
        validate_shared_packed_dit(&dst, &converted).unwrap();
        let widths = stored_dit_widths(&converted, Quant::Q4).unwrap();
        assert_eq!(widths.overrides().len(), 1);

        // Without the declaration (or with a miscounted one) the same blocks are refused.
        for quantization in [
            serde_json::json!({"bits": 4, "storage": "ggml"}),
            serde_json::json!({"bits": 4, "storage": "ggml", "overrides": [
                {"pattern": pattern, "bits": 8, "count": 2}
            ]}),
        ] {
            std::fs::write(dst.join("config.json"), config(quantization)).unwrap();
            let cfg = Scail2Config::from_model_dir(&dst).unwrap();
            let err = validate_shared_packed_dit(&dst, &cfg)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("no `quantization.overrides` pattern declares it")
                    || err.contains("records count 2, but 1"),
                "{err}"
            );
        }
    }

    #[test]
    fn shared_model_manager_tier_is_complete_or_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        for file in SHARED_TIER_FILES {
            touch(&tmp.path().join(file));
        }
        assert_eq!(
            snapshot_layout(tmp.path()).unwrap(),
            SnapshotLayout::SharedMlxTier
        );

        std::fs::remove_file(tmp.path().join("t5_encoder.safetensors")).unwrap();
        let error = snapshot_layout(tmp.path()).unwrap_err().to_string();
        assert!(error.contains("t5_encoder.safetensors"), "got: {error}");
        assert!(error.contains("text_encoder/"), "got: {error}");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn hosted_q4_q8_scail2_block_keys_load_as_quantized_without_dense_staging() {
        for (bits, quant) in [(4, Quant::Q4), (8, Quant::Q8)] {
            let tmp = tempfile::tempdir().unwrap();
            write_dit(tmp.path(), &packed_dit_map(bits));
            let cfg = mini_packed_config(Some(quant));
            validate_shared_packed_dit(tmp.path(), &cfg).unwrap();

            for file in SHARED_TIER_FILES {
                if *file != "config.json" && *file != "dit.safetensors" {
                    touch(&tmp.path().join(file));
                }
            }
            std::fs::write(
                tmp.path().join("config.json"),
                serde_json::json!({
                    "dim": cfg.dim,
                    "ffn_dim": cfg.ffn_dim,
                    "num_heads": cfg.num_heads,
                    "num_layers": 1,
                    "quantization": { "bits": bits, "group_size": 64 }
                })
                .to_string(),
            )
            .unwrap();
            let selected =
                LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf())).with_quant(quant);
            // sc-20799: the Resident animation receipt is dense-bf16 only, but that is a *memory*
            // surface — a packed VACE-Fun tier must still load and render, as it did before the
            // memory-ladder epic. It simply carries no memory contract.
            let generator =
                load(&selected).unwrap_or_else(|e| panic!("Q{bits} tier must be selectable: {e}"));
            assert!(
                generator.memory_strategy_contract().is_none(),
                "Q{bits}: a packed tier has no public memory evidence"
            );

            // This is the exact bounded mmap + raw SCAIL2 key form used by transformer_vb.  The
            // assertion proves the q/k block projection chose QLinear's packed arm rather than a
            // dense `Linear` over the U32 codes.
            let vb = cpu_cast_mmap_var_builder(
                &[tmp.path().join("dit.safetensors")],
                DType::F32,
                &Device::Cpu,
            )
            .unwrap();
            let q = crate::common::packed_linear(cfg.dim, cfg.dim, &vb, "blocks.0.self_attn.q")
                .unwrap();
            assert!(q.is_quantized(), "Q{bits} must stay packed-resident");
            assert_eq!(
                q.forward(&Tensor::ones((1, cfg.dim), DType::F32, &Device::Cpu).unwrap())
                    .unwrap()
                    .dims(),
                &[1, cfg.dim]
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::tests::hosted_q4_q8_scail2_block_keys_load_as_quantized_without_dense_staging");
    }

    #[test]
    fn packed_projection_schema_matches_scail2_14b() {
        let cfg = Scail2Config::scail2_14b();
        let expected = expected_packed_dit_projections(&cfg);
        for base in [
            "blocks.0.self_attn.q",
            "blocks.0.cross_attn.k_img",
            "blocks.39.cross_attn.v_img",
        ] {
            assert_eq!(
                expected[base],
                PackedProjectionSchema {
                    output: 5120,
                    input: 5120
                },
                "{base} must remain a dim×dim projection"
            );
        }
        assert_eq!(
            expected["blocks.0.ffn.0"],
            PackedProjectionSchema {
                output: 13824,
                input: 5120
            }
        );
        assert_eq!(
            expected["blocks.39.ffn.2"],
            PackedProjectionSchema {
                output: 5120,
                input: 13824
            }
        );
    }

    #[test]
    fn packed_dit_sidecars_must_be_floating() {
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let tmp = tempfile::tempdir().unwrap();
            let mut map = packed_dit_map(4);
            for key in ["blocks.0.self_attn.q.scales", "blocks.0.self_attn.q.biases"] {
                map.insert(
                    key.into(),
                    Tensor::zeros((64, 1), dtype, &Device::Cpu).unwrap(),
                );
            }
            write_dit(tmp.path(), &map);
            assert!(
                validate_shared_packed_dit(tmp.path(), &mini_packed_config(Some(Quant::Q4)))
                    .is_ok(),
                "{dtype:?} sidecars must be accepted"
            );
        }

        for (key, dtype) in [
            ("blocks.0.self_attn.q.scales", DType::U32),
            ("blocks.0.self_attn.q.biases", DType::U32),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let mut map = packed_dit_map(4);
            map.insert(
                key.into(),
                Tensor::zeros((64, 1), dtype, &Device::Cpu).unwrap(),
            );
            write_dit(tmp.path(), &map);
            let error =
                validate_shared_packed_dit(tmp.path(), &mini_packed_config(Some(Quant::Q4)))
                    .unwrap_err()
                    .to_string();
            assert!(
                error.contains("sidecars must be F16, BF16, or F32"),
                "got: {error}"
            );
        }
    }

    #[test]
    fn dense_base_uses_raw_scail2_keys_and_refuses_packed_leaves_without_marker() {
        let tmp = tempfile::tempdir().unwrap();
        write_dit(tmp.path(), &dense_dit_map());
        validate_shared_packed_dit(tmp.path(), &mini_packed_config(None)).unwrap();

        write_dit(tmp.path(), &packed_dit_map(4));
        let error = validate_shared_packed_dit(tmp.path(), &mini_packed_config(None))
            .unwrap_err()
            .to_string();
        assert!(error.contains("dense config.json"), "got: {error}");
    }

    #[test]
    fn packed_dit_fails_closed_on_partial_mixed_or_orphan_sidecars() {
        let cfg = mini_packed_config(Some(Quant::Q4));
        let cases: Vec<(&str, MapMutation)> = vec![
            (
                "missing biases",
                Box::new(|map| {
                    map.remove("blocks.0.self_attn.q.biases");
                }),
            ),
            (
                "mixed dense q",
                Box::new(|map| {
                    map.remove("blocks.0.self_attn.q.scales");
                    map.remove("blocks.0.self_attn.q.biases");
                    map.insert(
                        "blocks.0.self_attn.q.weight".into(),
                        Tensor::zeros((64, 64), DType::F32, &Device::Cpu).unwrap(),
                    );
                }),
            ),
            (
                "wrong but internally consistent ffn schema",
                Box::new(|map| {
                    let (weight, scales, biases) = packed_projection(4, 64, 64);
                    map.insert("blocks.0.ffn.0.weight".into(), weight);
                    map.insert("blocks.0.ffn.0.scales".into(), scales);
                    map.insert("blocks.0.ffn.0.biases".into(), biases);
                    map.insert(
                        "blocks.0.ffn.0.bias".into(),
                        Tensor::zeros(64, DType::F32, &Device::Cpu).unwrap(),
                    );
                }),
            ),
            (
                "missing dense bias",
                Box::new(|map| {
                    map.remove("blocks.0.cross_attn.k_img.bias");
                }),
            ),
            (
                "wrong dense bias length",
                Box::new(|map| {
                    map.insert(
                        "blocks.0.self_attn.o.bias".into(),
                        Tensor::zeros(63, DType::F32, &Device::Cpu).unwrap(),
                    );
                }),
            ),
            (
                "orphan sidecar",
                Box::new(|map| {
                    map.insert(
                        "transformer.blocks.0.self_attn.q.scales".into(),
                        Tensor::zeros((2, 1), DType::F32, &Device::Cpu).unwrap(),
                    );
                }),
            ),
        ];
        for (label, mutate) in cases {
            let tmp = tempfile::tempdir().unwrap();
            let mut map = packed_dit_map(4);
            mutate(&mut map);
            write_dit(tmp.path(), &map);
            assert!(
                validate_shared_packed_dit(tmp.path(), &cfg).is_err(),
                "{label} must be rejected"
            );
        }
    }

    #[test]
    fn packed_dit_rejects_manifest_payload_bit_mismatch() {
        let tmp = tempfile::tempdir().unwrap();
        write_dit(tmp.path(), &packed_dit_map(4));
        let error = validate_shared_packed_dit(tmp.path(), &mini_packed_config(Some(Quant::Q8)))
            .unwrap_err()
            .to_string();
        assert!(error.contains("violates its schema"), "got: {error}");
    }

    #[test]
    fn legacy_component_layout_remains_supported() {
        let tmp = tempfile::tempdir().unwrap();
        for sub in ["transformer", "text_encoder", "vae", "clip"] {
            std::fs::create_dir_all(tmp.path().join(sub)).unwrap();
        }
        touch(&tmp.path().join("tokenizer/tokenizer.json"));
        assert_eq!(
            snapshot_layout(tmp.path()).unwrap(),
            SnapshotLayout::LegacyComponents
        );
    }

    #[test]
    fn shared_umt5_projection_covers_every_loaded_tensor_key() {
        let mut requested = Vec::new();
        requested.push("shared.weight".to_owned());
        requested.push("encoder.final_layer_norm.weight".to_owned());
        let leaves = [
            "layer.0.layer_norm.weight",
            "layer.0.SelfAttention.q.weight",
            "layer.0.SelfAttention.k.weight",
            "layer.0.SelfAttention.v.weight",
            "layer.0.SelfAttention.o.weight",
            "layer.0.SelfAttention.relative_attention_bias.weight",
            "layer.1.layer_norm.weight",
            "layer.1.DenseReluDense.wi_0.weight",
            "layer.1.DenseReluDense.wi_1.weight",
            "layer.1.DenseReluDense.wo.weight",
        ];
        for block in 0..TextEncoderConfig::umt5_xxl().num_layers {
            requested.extend(
                leaves
                    .iter()
                    .map(|leaf| format!("encoder.block.{block}.{leaf}")),
            );
        }
        assert_eq!(requested.len(), 242, "UMT5-XXL loads exactly 242 tensors");
        let projected: BTreeSet<String> =
            requested.iter().map(|key| shared_umt5_key(key)).collect();
        assert_eq!(
            projected.len(),
            requested.len(),
            "projection must be bijective"
        );
        assert!(projected.contains("token_embedding.weight"));
        assert!(projected.contains("blocks.23.pos_embedding.embedding.weight"));
        assert!(projected.contains("blocks.23.ffn.fc2.weight"));
        assert!(projected.contains("norm.weight"));
        assert_eq!(
            shared_umt5_key("encoder.block.0.unexpected.weight"),
            "encoder.block.0.unexpected.weight",
            "unknown keys stay loud at the underlying missing-tensor gate"
        );
    }

    fn write_bf16_safetensors(path: &Path) {
        let cpu = Device::Cpu;
        let mut tensors = HashMap::new();
        tensors.insert(
            "weight".to_owned(),
            Tensor::new(&[[1.0_f32, 2.0], [3.0, 4.0]], &cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap(),
        );
        tensors.insert(
            "bias".to_owned(),
            Tensor::new(&[5.0_f32, 6.0], &cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap(),
        );
        cst::save(&tensors, path).unwrap();
    }

    #[test]
    fn shared_dense_loader_casts_on_cpu_and_releases_source_mapping() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("source.safetensors");
        let moved = tmp.path().join("moved.safetensors");
        write_bf16_safetensors(&source);

        let map = cpu_f32_tensor_map(std::slice::from_ref(&source)).unwrap();
        assert_eq!(map.len(), 2);
        for tensor in map.values() {
            assert_eq!(tensor.dtype(), DType::F32);
            assert!(tensor.device().is_cpu());
        }
        // The returned CPU/F32 map owns its tensors rather than retaining a live file mapping. This
        // is especially load-bearing on Windows, where an open mmap would make the rename fail.
        std::fs::rename(&source, &moved).unwrap();
        assert_eq!(
            map["weight"]
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn bounded_shared_backend_returns_final_dtype_without_retaining_bf16_tensor() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("source.safetensors");
        write_bf16_safetensors(&source);

        // Exercise the backend's pre-upload seam directly: the only tensor it can hand to the
        // target-device transfer is already CPU/F32.
        let mapped =
            unsafe { cst::MmapedSafetensors::multi(std::slice::from_ref(&source)) }.unwrap();
        let backend = CpuCastMmap {
            tensors: candle_gen::loader::MappedWeights::Plain(mapped),
        };
        let prepared = backend.load_cpu("weight", DType::F32).unwrap();
        assert_eq!(prepared.dtype(), DType::F32);
        assert!(prepared.device().is_cpu());
        assert_eq!(prepared.dims(), &[2, 2]);

        // And exercise the exact VarBuilder path used by dense DiT/T5/CLIP. A mutation back to the
        // stock mmap backend makes the source-structure gate below fail even though CPU-only CI
        // cannot observe the intermediate CUDA allocation.
        let vb = cpu_cast_mmap_var_builder(std::slice::from_ref(&source), DType::F32, &Device::Cpu)
            .unwrap();
        let loaded = vb.get((2, 2), "weight").unwrap();
        assert_eq!(loaded.dtype(), DType::F32);
        assert!(loaded.device().is_cpu());
    }

    #[test]
    fn every_shared_component_avoids_the_stock_device_then_cast_backend() {
        let source = include_str!("pipeline.rs")
            .split_once("\n#[cfg(test)]\nmod tests {")
            .map(|(production, _tests)| production)
            .expect("production source before tests");
        let forbidden = [
            "SnapshotLayout::SharedMlxTier => candle_gen::",
            "mmap_var_builder",
        ]
        .concat();
        assert!(
            !source.contains(&forbidden),
            "a shared component must never upload its stored dtype before widening to f32"
        );
        for required in [
            "let inner = cpu_cast_mmap_var_builder",
            "let vb = cpu_cast_mmap_var_builder(&files, DType::F32",
            "SnapshotLayout::SharedMlxTier => cpu_cast_mmap_var_builder",
            "let map = cpu_f32_tensor_map(&[root.join(\"vae.safetensors\")])",
            "remap_vae_wan_mlx_to_diffusers(map)",
        ] {
            assert!(
                source.contains(required),
                "shared dense component lost the CPU-first loader seam: {required}"
            );
        }
        assert!(
            source.contains("crate::adapters::fold_checkpoint(vb, &self.adapters)"),
            "the adapter DiT must begin from the same CPU/F32 invariant as the stock path"
        );
    }

    #[test]
    fn shared_cuda_profile_reuses_one_stable_idle_policy_and_validates_before_publish() {
        const SOURCE: &str = include_str!("pipeline.rs");
        const WORKFLOW: &str = include_str!("../../../../../.github/workflows/real-weights.yml");
        const PROFILE_SCRIPT: &str = include_str!(
            "../../../../../scripts/ci/real-weights/candle-scail2-shared/load-through-the-production-provider-minimally-render-and-measure-the-shared-package.sh"
        );
        let profile_start = SOURCE
            .rfind("\n    fn shared_bf16_real_weights_cuda_loads_and_renders_with_measured_peak()")
            .expect("exact SCAIL profile declaration");
        let profile_end = SOURCE[profile_start..]
            .find("\n    fn registers_and_resolves_as_candle_video()")
            .map(|offset| profile_start + offset)
            .expect("profile boundary");
        let profile = &SOURCE[profile_start..profile_end];

        for required in [
            "const STABLE_IDLE: candle_gen::testkit::StableIdleConfig =",
            ".assert_stable_idle(STABLE_IDLE)",
            ".assert_trustworthy(STABLE_IDLE.max_baseline_gb)",
        ] {
            assert!(
                profile.contains(required),
                "missing shared idle policy: {required}"
            );
        }
        assert_eq!(
            profile.matches("STABLE_IDLE").count(),
            3,
            "the one stable-idle config must be declared once and consumed by both validations"
        );
        assert!(
            !profile.contains("assert_trustworthy(1.0)"),
            "the legacy headless ceiling must not override the validated WDDM policy"
        );

        let raw = profile
            .find("[[SCAIL2_CUDA_VRAM_RAW]]")
            .expect("raw diagnostic marker");
        let validation = profile
            .find(".assert_trustworthy(STABLE_IDLE.max_baseline_gb)")
            .expect("post-report validation");
        let validated = profile
            .find("[[SCAIL2_CUDA_VRAM]]")
            .expect("validated publication marker");
        assert!(raw < validation && validation < validated);
        let job = WORKFLOW
            .split_once("\n  candle-scail2-shared:\n")
            .expect("exact shared SCAIL workflow job")
            .1
            .split_once("\n  candle-media:\n")
            .expect("shared SCAIL workflow job boundary")
            .0;
        assert!(
            job.contains(concat!(
                "shell: bash\n        run: source ",
                "scripts/ci/real-weights/candle-scail2-shared/",
                "load-through-the-production-provider-minimally-render-and-measure-the-shared-package.sh"
            )),
            "the shared SCAIL job must source the checked-in publication guard through Bash"
        );
        let invocation = PROFILE_SCRIPT
            .find("pipeline::tests::shared_bf16_real_weights_cuda_loads_and_renders_with_measured_peak")
            .expect("exact shared CUDA profile invocation");
        let publication = PROFILE_SCRIPT
            .find("grep -Fq '[[SCAIL2_CUDA_VRAM]]'")
            .expect("validated workflow publication guard");
        assert!(invocation < publication);
        assert!(
            PROFILE_SCRIPT.contains("grep -Fq '[[SCAIL2_CUDA_VRAM]]' \"$evidence_log\" || {"),
            "workflow must accept only the final validated marker"
        );
        assert!(
            !PROFILE_SCRIPT.contains("grep -Fq '[[SCAIL2_CUDA_VRAM_RAW]]'"),
            "raw diagnostics must never satisfy publication"
        );
    }

    /// Exact shared-package CUDA gate. The official real-weight workflow provisions
    /// `SceneWorks/scail2-mlx@ce88cfdb.../bf16`, runs this test on an otherwise-idle CUDA device,
    /// and records both driver-reserved (the admission unit) and concurrent-live pool peaks.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs the exact 47.2 GB shared SCAIL bf16 package and an idle >=96 GB CUDA GPU"]
    fn shared_bf16_real_weights_cuda_loads_and_renders_with_measured_peak() {
        const REPOSITORY: &str = "SceneWorks/scail2-mlx";
        const REVISION: &str = "ce88cfdb1008f395e9c820e525e6db7b6695f7b3";
        const WIDTH: u32 = 832;
        const HEIGHT: u32 = 480;
        const FRAMES: usize = 81;
        const STEPS: u32 = 1;
        const STABLE_IDLE: candle_gen::testkit::StableIdleConfig =
            candle_gen::testkit::StableIdleConfig::new(2.0, 6, 64, 200);

        let root = PathBuf::from(
            std::env::var("SCAIL2_SHARED_BF16_DIR")
                .expect("set SCAIL2_SHARED_BF16_DIR to the exact Model Manager bf16 tier"),
        );
        let canonical = root.canonicalize().expect("canonical shared snapshot path");
        let normalized = canonical.to_string_lossy().replace('\\', "/");
        let expected_suffix = format!("models--SceneWorks--scail2-mlx/snapshots/{REVISION}/bf16");
        assert!(
            normalized.ends_with(&expected_suffix),
            "snapshot must be the exact fixed repository/revision/tier, got {normalized}"
        );
        assert_eq!(
            snapshot_layout(&canonical).unwrap(),
            SnapshotLayout::SharedMlxTier
        );

        // Bind the runtime proof to the exact complete VAE header. The FNV-1a input is the sorted
        // `name<TAB>dtype<TAB>dimxdim...<LF>` stream; this guards all 194 names and source shapes
        // without checking a hand-selected subset. The loader independently validates every tensor
        // class and its post-transpose weight/bias relationship before device construction.
        let vae_mapped = unsafe { cst::MmapedSafetensors::new(canonical.join("vae.safetensors")) }
            .expect("map exact VAE header");
        let mut vae_specs = vae_mapped
            .tensors()
            .into_iter()
            .map(|(name, view)| {
                format!(
                    "{name}\t{:?}\t{}\n",
                    view.dtype(),
                    view.shape()
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join("x")
                )
            })
            .collect::<Vec<_>>();
        vae_specs.sort_unstable();
        assert_eq!(vae_specs.len(), 194, "exact SCAIL VAE tensor count");
        let vae_header_fnv = vae_specs
            .concat()
            .bytes()
            .fold(0xcbf29ce484222325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            });
        assert_eq!(
            // Canonical LF is part of the digest input. Do not derive this through a platform text
            // pipeline: PowerShell's CRLF rendering produces a different value for the same header.
            vae_header_fnv,
            0xa7b83f24867477ab,
            "exact SceneWorks/scail2-mlx@ce88 VAE name/dtype/shape header drift"
        );

        let mut source_dtypes = Vec::new();
        for file in [
            "dit.safetensors",
            "t5_encoder.safetensors",
            "vae.safetensors",
            "clip.safetensors",
        ] {
            let path = canonical.join(file);
            let mapped = unsafe { cst::MmapedSafetensors::new(&path) }.unwrap();
            let mut counts = std::collections::BTreeMap::<String, usize>::new();
            for (_, view) in mapped.tensors() {
                *counts.entry(format!("{:?}", view.dtype())).or_default() += 1;
            }
            source_dtypes.push(format!("{file}={counts:?}"));
        }
        assert!(
            source_dtypes[0].contains("BF16"),
            "DiT must exercise widening"
        );
        assert!(
            source_dtypes[1].contains("BF16"),
            "T5 must exercise widening"
        );
        assert!(
            source_dtypes[2].contains("F32"),
            "VAE is the shared f32 companion"
        );
        assert!(
            source_dtypes[3].contains("F32"),
            "CLIP is the shared f32 companion"
        );

        let pool =
            candle_gen::cuda_mempool::MemPool::device_default(0).expect("CUDA default memory pool");
        assert!(pool.reset_high_water(), "reset CUDA pool high-water marks");
        // The self-hosted Windows lane's isolated GPU has a stable ~1.6 GB WDDM/UI baseline even
        // when pmon shows no pure compute process. Prove that exact condition instead of either
        // accepting a one-shot busy sample or pretending this runner is a headless <1 GB device.
        let mut probe =
            candle_gen::testkit::VramProbe::start_rendered().assert_stable_idle(STABLE_IDLE);

        let load_phase = probe.phase();
        let load_started = std::time::Instant::now();
        // Use the public provider entry point that worker dispatch calls. `load` deliberately keeps
        // component construction lazy, so its settled residency is near zero; the generate phase
        // below covers both real component materialization and the smallest valid render.
        let model = load(&LoadSpec::new(WeightsSource::Dir(canonical)))
            .expect("production SCAIL provider accepts the shared package");
        probe.end_load(load_phase);
        let load_seconds = load_started.elapsed().as_secs_f64();

        let image = |rgb: [u8; 3]| Image {
            width: WIDTH,
            height: HEIGHT,
            pixels: std::iter::repeat_n(rgb, (WIDTH * HEIGHT) as usize)
                .flatten()
                .collect(),
        };
        let driving_frame = image([96, 128, 160]);
        let driving_mask = image([0, 0, 255]);
        let req = GenerationRequest {
            prompt: "a character follows the driving motion".to_owned(),
            negative_prompt: Some(String::new()),
            width: WIDTH,
            height: HEIGHT,
            count: 1,
            steps: Some(STEPS),
            guidance: Some(5.0),
            seed: Some(18473),
            fps: Some(16),
            video_mode: Some("animation".into()),
            conditioning: vec![
                Conditioning::Reference {
                    image: image([120, 80, 40]),
                    strength: None,
                },
                Conditioning::Mask {
                    image: image([0, 0, 255]),
                },
                Conditioning::ControlClip {
                    frames: vec![driving_frame; FRAMES],
                    mask: vec![driving_mask; FRAMES],
                    masking_strength: 1.0,
                    start_frame: 0,
                    mode: Default::default(),
                },
            ],
            ..Default::default()
        };
        let render_phase = probe.phase();
        let render_started = std::time::Instant::now();
        let output = model
            .generate(&req, &mut |_| {})
            .expect("minimal production-provider render");
        probe.end_gen(render_phase);
        let render_seconds = render_started.elapsed().as_secs_f64();
        let GenerationOutput::Video { frames, fps, .. } = output else {
            panic!("SCAIL must return video");
        };
        assert_eq!(frames.len(), FRAMES);
        assert_eq!(fps, 16);
        assert!(frames
            .iter()
            .any(|frame| frame.pixels.iter().any(|&v| v != 0)));

        let report = probe.report();
        let used_high = pool.used_high().expect("USED_MEM_HIGH") as f64 / 1.0e9;
        let reserved_high = pool.reserved_high().expect("RESERVED_MEM_HIGH") as f64 / 1.0e9;
        eprintln!(
            "[[SCAIL2_CUDA_VRAM_RAW]] baselineGb={:.3} loadPeakGb={:.3} steadyGb={:.3} \
             overallPeakGb={:.3} poolUsedHighGb={used_high:.3} poolReservedHighGb={reserved_high:.3}",
            report.baseline_gb, report.load_peak_gb, report.steady_gb, report.peak_gb,
        );
        let report = report.assert_trustworthy(STABLE_IDLE.max_baseline_gb);
        assert!(
            report.peak_gb > 50.0,
            "the real component stack was not observed through the production provider: {report}"
        );
        println!(
            "[[SCAIL2_CUDA_VRAM]] repository={REPOSITORY} revision={REVISION} tier=bf16 width={WIDTH} \
             height={HEIGHT} frames={FRAMES} steps={STEPS} baselineGb={:.3} loadPeakGb={:.3} \
             steadyGb={:.3} overallPeakGb={:.3} poolUsedHighGb={used_high:.3} \
             poolReservedHighGb={reserved_high:.3} loadSeconds={load_seconds:.3} \
             renderSeconds={render_seconds:.3} sourceDtypes=\"{}\"",
            report.baseline_gb,
            report.load_peak_gb,
            report.steady_gb,
            report.peak_gb,
            source_dtypes.join(";"),
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::tests::shared_bf16_real_weights_cuda_loads_and_renders_with_measured_peak");
    }

    #[test]
    fn registers_and_resolves_as_candle_video() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        // The snapshot dir doesn't exist, so `load` errors — but the engine must be REGISTERED (the
        // registry resolves the id to this provider's `load`).
        let err = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .err()
            .expect("dir missing");
        assert!(
            err.to_string().contains("does not exist"),
            "expected a missing-dir error from the scail2 loader, got: {err}"
        );
    }

    /// SW-7522: SCAIL-2 declares NAG on its DiT with CFG off at guidance 1.0. CFG on (explicitly
    /// or by the route default) and PAG refuse with a typed error, phi 0 / alpha 0 resolve to no
    /// guidance, and a job carrying NAG with CFG on is refused before any work.
    #[test]
    fn scail2_declares_nag_and_refuses_cfg_and_pag() {
        let d = descriptor();
        assert_eq!(d.capabilities.nag, Some(scail2_nag_capability()));
        assert_eq!(
            DEFAULT_GUIDANCE,
            gen_core_family::wan_nag::SCAIL2_DEFAULT_GUIDANCE,
            "the shared declaration carries this route's default"
        );
        let request = |guidance: Option<f32>| GenerationRequest {
            prompt: "a dancer".into(),
            guidance,
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(d
            .capabilities
            .resolve_nag(&request(Some(1.0)))
            .unwrap()
            .is_some());
        assert!(d.capabilities.resolve_nag(&request(Some(5.0))).is_err());
        assert!(d.capabilities.resolve_nag(&request(None)).is_err());
        let mut pag = request(Some(1.0));
        pag.features.pag = Some(gen_core::PagConfig {
            scale: 1.5,
            ..Default::default()
        });
        assert!(d.capabilities.resolve_nag(&pag).is_err());
        let mut off = request(Some(1.0));
        off.features.nag.as_mut().unwrap().phi = 0.0;
        assert!(d.capabilities.resolve_nag(&off).unwrap().is_none());
        let mut off = request(Some(1.0));
        off.features.nag.as_mut().unwrap().alpha = 0.0;
        assert!(d.capabilities.resolve_nag(&off).unwrap().is_none());
    }

    #[test]
    fn descriptor_surface() {
        let d = descriptor();
        assert_eq!(d.id, MODEL_ID);
        assert_eq!(d.family, "scail2");
        assert_eq!(d.backend, "candle");
        assert_eq!(d.modality, Modality::Video);
        assert!(!d.capabilities.mac_only);
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_true_cfg);
        assert!(d.capabilities.supports_lora);
        assert!(d.capabilities.supports_lokr);
        assert!(d.capabilities.accepts(ConditioningKind::Reference));
        assert!(d.capabilities.accepts(ConditioningKind::Mask));
        assert!(d.capabilities.accepts(ConditioningKind::ControlClip));
        assert!(!d.capabilities.accepts(ConditioningKind::MultiReference));
        assert_eq!(
            d.capabilities.samplers,
            ["uni_pc", "dpmpp_2m", "unipc", "dpm++"]
        );
        assert_eq!(Sampler::parse(Some("uni_pc")), Sampler::UniPC);
        assert_eq!(Sampler::parse(Some("dpmpp_2m")), Sampler::Dpmpp2m);
        // Keep the historical Candle alias behavior for saved requests.
        assert_eq!(Sampler::parse(Some("dpm++")), Sampler::UniPC);
        assert_eq!(
            d.capabilities.size_floor.explicit_size_multiple(),
            Some(DIM_ALIGN)
        );
        assert_eq!(
            d.capabilities.size_floor,
            SizeFloor::ResolvedDownstreamExplicitGrid {
                multiple: DIM_ALIGN
            }
        );
    }

    #[test]
    fn explicit_off_grid_size_is_refused_weights_free() {
        for (width, height) in [(1280, 730), (730, 1280)] {
            let req = GenerationRequest {
                width,
                height,
                count: 1,
                ..Default::default()
            };

            let err = descriptor()
                .capabilities
                .validate_request(MODEL_ID, &req)
                .expect_err("an explicit off-grid size must be refused before loading")
                .to_string();
            assert!(
                err.contains("multiples of 32") && err.contains(&format!("{width}×{height}")),
                "the refusal must name the required grid and requested size, got: {err}"
            );
        }
    }

    #[test]
    fn public_character_contract_uses_one_ordered_pair_and_never_truncates() {
        let image = |tag| Image {
            width: 64,
            height: 64,
            pixels: vec![tag; 64 * 64 * 3],
        };
        let primary_image = image(11);
        let primary_mask = image(12);
        let paired = GenerationRequest {
            prompt: "one character".into(),
            width: 64,
            height: 64,
            count: 1,
            conditioning: vec![
                Conditioning::Reference {
                    image: primary_image,
                    strength: None,
                },
                Conditioning::Mask {
                    image: primary_mask,
                },
                // ControlClip may retain its existing position; pair ordering is evaluated only
                // across Reference and Mask inputs.
                Conditioning::ControlClip {
                    frames: vec![image(31)],
                    mask: vec![image(32)],
                    masking_strength: 1.0,
                    start_frame: 0,
                    mode: Default::default(),
                },
            ],
            ..Default::default()
        };
        descriptor()
            .capabilities
            .validate_request(MODEL_ID, &paired)
            .expect("the advertised pair kinds validate");
        let resolved =
            gen_core::generator::Scail2CharacterReferences::from_request(MODEL_ID, &paired)
                .expect("ordered pairs");
        assert_eq!(resolved.primary.image.pixels[0], 11);
        assert_eq!(resolved.primary.mask.pixels[0], 12);
        assert!(resolved.additional.is_empty());

        let image_only = GenerationRequest {
            conditioning: vec![Conditioning::MultiReference {
                images: vec![image(41), image(42)],
            }],
            ..Default::default()
        };
        descriptor()
            .capabilities
            .validate_request(MODEL_ID, &image_only)
            .expect_err("MultiReference is outside the public SCAIL-2 carrier");
        let error =
            gen_core::generator::Scail2CharacterReferences::from_request(MODEL_ID, &image_only)
                .expect_err("maskless input");
        assert!(
            matches!(error, gen_core::Error::Unsupported(_)),
            "got: {error}"
        );
        assert!(
            error.to_string().contains("paired color-coded"),
            "got: {error}"
        );

        let misordered = GenerationRequest {
            conditioning: vec![
                Conditioning::Mask { image: image(51) },
                Conditioning::Reference {
                    image: image(52),
                    strength: None,
                },
            ],
            ..Default::default()
        };
        let error =
            gen_core::generator::Scail2CharacterReferences::from_request(MODEL_ID, &misordered)
                .expect_err("misordered");
        assert!(error.to_string().contains("without a preceding Reference"));

        let mut too_many = Vec::new();
        for tag in 0..=MAX_REFERENCE_CHARACTERS {
            too_many.push(Conditioning::Reference {
                image: image(tag as u8),
                strength: None,
            });
            too_many.push(Conditioning::Mask {
                image: image(tag as u8 + 64),
            });
        }
        let error = gen_core::generator::Scail2CharacterReferences::from_request(
            MODEL_ID,
            &GenerationRequest {
                conditioning: too_many,
                ..Default::default()
            },
        )
        .expect_err("the seventh pair must not be silently dropped");
        assert!(error.to_string().contains("no pairs were truncated"));
    }

    #[test]
    fn zero_steps_is_rejected_loudly() {
        // An explicit `steps: Some(0)` is a fast, actionable error — NOT minutes of video decoded from
        // undenoised prior noise (sc-9016, F-032).
        let zero = GenerationRequest {
            prompt: "a character".into(),
            steps: Some(0),
            ..Default::default()
        };
        let err = reject_zero_steps(MODEL_ID, &zero).expect_err("steps==0 must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("steps must be >= 1"), "got: {msg}");
        // A valid step count and an unset (default) step count both pass this guard.
        let valid = GenerationRequest {
            steps: Some(40),
            ..zero.clone()
        };
        assert!(reject_zero_steps(MODEL_ID, &valid).is_ok());
        let unset = GenerationRequest {
            steps: None,
            ..zero
        };
        assert!(reject_zero_steps(MODEL_ID, &unset).is_ok());
    }

    #[test]
    fn over_area_is_rejected_loudly() {
        // A far-over-envelope request (1280×1280, both edges ≤ `max_size` so `max_size` alone lets it
        // through) must be a fast, actionable rejection — NOT minutes of the f32 14B DiT running to an
        // opaque CUDA OOM (F-090 / sc-11215, mirroring the A14B MoE lane's sc-9028 guard).
        let over = GenerationRequest {
            prompt: "a character".into(),
            width: 1280,
            height: 1280,
            ..Default::default()
        };
        let err = reject_over_area(MODEL_ID, over.width, over.height)
            .expect_err("over-area must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("max area"), "message names the cap: {msg}");
        // Both edges are already on the lattice, so nothing was snapped and the message must not
        // claim otherwise — the parenthetical is reserved for a request whose measured geometry
        // differs from the typed one.
        assert!(
            msg.contains("1280×1280 = 1638400 px") && !msg.contains("snaps onto"),
            "an on-lattice refusal quotes the geometry as typed, with no snap note: {msg}"
        );
        // The canonical 720p and a small in-bounds request both pass the guard. 1280×720 is
        // `MAX_AREA_14B` exactly *as typed* — it did not pass while this cap carried the TI2V-5B's
        // 901 120 (sc-12308) — but since sc-16197 the gate measures the rendered geometry, and
        // SCAIL-2's own lattice is 32, not the z16 VAE's 16: `720` floors to `704`, so what is
        // actually weighed here is 1280×704 = 901 120, with 20 480 px of slack. The strict-`>`
        // boundary duty therefore moved to the on-lattice 960×960 row in
        // `over_area_is_judged_on_the_aligned_geometry`; this row's job is now the headline
        // resolution passing, which the raw reading would have left one pixel of slack from refusing.
        assert_eq!(1280 * 720, MAX_AREA_14B);
        let at_cap = GenerationRequest {
            width: 1280,
            height: 720,
            ..over.clone()
        };
        assert!(reject_over_area(MODEL_ID, at_cap.width, at_cap.height).is_ok());
        let small = GenerationRequest {
            width: 512,
            height: 512,
            ..over
        };
        assert!(reject_over_area(MODEL_ID, small.width, small.height).is_ok());
    }

    /// The helper projects onto the render lattice before measuring the cap (sc-16197).
    ///
    /// The area helper projects every edge down to the [`DIM_ALIGN`] lattice. The provider now
    /// rejects these off-grid requests before calling it (sc-16198), but direct rows still pin the
    /// sc-16197 arithmetic independently: a regression to the raw product turns this test RED.
    ///
    /// Every row appears in **both orientations**. The fix aligns two edges, and a landscape-only
    /// table gates only one of them: with `1280` and `1216` already on the lattice, dropping the
    /// `align` from the *width* alone would leave a landscape-only table green. `mlx-gen-wan` pairs
    /// its own area rows the same way.
    #[test]
    fn over_area_is_judged_on_the_aligned_geometry() {
        for (w, h, aw, ah) in [
            // The story's headline row: 934 400 raw, 901 120 rendered.
            (1280u32, 730u32, 1280usize, 704usize),
            (730, 1280, 704, 1280),
            // …and one where neither edge is the one the headline row snapped.
            (1216, 760, 1216, 736),
            (760, 1216, 736, 1216),
        ] {
            // Pin the area helper's retained projection arithmetic independently of provider
            // validation and low-level generation.
            assert_eq!(
                (align(w), align(h)),
                (aw, ah),
                "{w}×{h} renders at {aw}×{ah}"
            );
            assert!(
                w as usize * h as usize > MAX_AREA_14B,
                "{w}×{h} must be over the cap AS TYPED, or this row proves nothing"
            );
            assert!(
                aw * ah <= MAX_AREA_14B,
                "{aw}×{ah} must be inside the cap once aligned"
            );
            reject_over_area(MODEL_ID, w, h)
                .unwrap_or_else(|e| panic!("{w}×{h} renders at {aw}×{ah}, inside the cap: {e}"));
        }

        // The band is a band, not a hole: once the ALIGNED geometry is over the cap, the request is
        // still refused — and the message reports the measured geometry plus the snap that produced
        // it, so the caller is not left hunting for an off-by-one against the number they typed.
        // Both orientations again, so the reported dims cannot come out transposed.
        for (w, h, aw, ah) in [
            (1280u32, 760u32, 1280usize, 736usize),
            (760, 1280, 736, 1280),
        ] {
            assert_eq!((align(w), align(h)), (aw, ah));
            assert!(aw * ah > MAX_AREA_14B, "{aw}×{ah} is over the cap");
            let err = reject_over_area(MODEL_ID, w, h)
                .expect_err("942 080 px is over the cap even after aligning");
            let msg = err.to_string();
            assert!(
                msg.contains(&format!("{aw}×{ah} = {} px", aw * ah)),
                "the refusal quotes the RENDERED geometry: {msg}"
            );
            assert!(
                msg.contains(&format!(
                    "the requested {w}×{h} snaps onto the 32-px lattice"
                )),
                "the refusal names the snap that produced it: {msg}"
            );
        }

        // The cap stays a strict `>`: 960×960 is on-lattice and EXACTLY `MAX_AREA_14B`, so aligning
        // changes nothing and it must still pass. (The mirror of `mlx-gen-scail2`'s own 960×960 row.)
        assert_eq!(960 * 960, MAX_AREA_14B);
        assert!(reject_over_area(MODEL_ID, 960, 960).is_ok());

        // [`align`]'s min-one-tile floor is load-bearing for the paragraph in `reject_over_area`'s
        // doc that reasons about it: a sub-lattice edge snaps UP to one tile, so the measured area
        // can only ever grow, and the `0×0` sentinel measures 32×32 = 1024 px rather than 0. Drop
        // the `.max(1)` and the doc's argument silently stops being true.
        assert_eq!((align(0), align(1), align(31)), (32, 32, 32));
        assert!(reject_over_area(MODEL_ID, 0, 0).is_ok());
        // …and that raise is not a hole: an edge under one tile still refuses when the OTHER edge
        // carries it past the cap. `1×30000` → `32×29984` = 959 488 px.
        assert_eq!((align(1), align(30000)), (32, 29984));
        assert!(reject_over_area(MODEL_ID, 1, 30000).is_err());
    }

    /// A canonical shared-tier `Scail2` that *does* hold a sealed Resident receipt.
    fn with_sealed_memory() -> (tempfile::TempDir, Scail2) {
        let (temp, spec) = crate::memory_strategy::tests::candle_fixture(None);
        let root = match &spec.weights {
            WeightsSource::Dir(root) => root.clone(),
            _ => unreachable!(),
        };
        let generator = Scail2 {
            load_binding: gen_core::RenderLoadBinding::from_video_spec(&spec),
            descriptor: descriptor(),
            config: Scail2Config::default(),
            root,
            layout: SnapshotLayout::SharedMlxTier,
            device: Device::Cpu,
            adapters: Vec::new(),
            memory_strategy: Some(crate::memory_strategy::PreparedMemory::prepare(&spec).unwrap()),
            components: Mutex::new(None),
        };
        (temp, generator)
    }

    fn animation_clip(width: u32, height: u32, frames: u32) -> Vec<Image> {
        (0..frames)
            .map(|_| Image {
                width,
                height,
                pixels: vec![3; width as usize * height as usize * 3],
            })
            .collect()
    }

    /// sc-20799: the exact Resident envelope is a *memory* surface. Running it for every request
    /// hard-rejected the documented `0x0` resolve-from-clip sentinel and the multi-character
    /// Reference/Mask pairs this pipeline still accepts, on every canonical shared-tier load.
    #[test]
    fn a_sealed_tier_still_accepts_the_sentinel_and_multi_character_pairs_without_memory() {
        let (_temp, generator) = with_sealed_memory();
        assert!(generator.memory_strategy_contract().is_some());
        let character = |tag| Image {
            width: 64,
            height: 64,
            pixels: vec![tag; 64 * 64 * 3],
        };

        // `0x0` resolves from the driving clip.
        let mut sentinel = GenerationRequest {
            prompt: "sentinel".into(),
            width: 0,
            height: 0,
            count: 1,
            frames: Some(45),
            fps: Some(16),
            video_mode: Some("animation".into()),
            conditioning: vec![
                Conditioning::Reference {
                    image: character(11),
                    strength: None,
                },
                Conditioning::Mask {
                    image: character(12),
                },
                Conditioning::ControlClip {
                    frames: animation_clip(832, 480, 45),
                    mask: animation_clip(832, 480, 45),
                    masking_strength: 1.0,
                    start_frame: 0,
                    mode: ReplacementMode::default(),
                },
            ],
            ..Default::default()
        };
        generator.validate(&sentinel).expect("0x0 sentinel");

        // Two ordered character pairs.
        let mut pairs = sentinel.clone();
        pairs.width = 832;
        pairs.height = 480;
        pairs.conditioning.insert(
            2,
            Conditioning::Mask {
                image: character(22),
            },
        );
        pairs.conditioning.insert(
            2,
            Conditioning::Reference {
                image: character(21),
                strength: None,
            },
        );
        assert_eq!(
            gen_core::generator::Scail2CharacterReferences::from_request(MODEL_ID, &pairs)
                .unwrap()
                .additional
                .len(),
            1
        );
        generator.validate(&pairs).expect("two character pairs");

        // ...but a request that *asks* for memory is still held to the exact envelope.
        sentinel.memory = Some(gen_core::GenerationMemory::default());
        assert!(generator.validate(&sentinel).is_err());
    }

    fn unloaded() -> Scail2 {
        Scail2 {
            load_binding: gen_core::RenderLoadBinding::from_video_spec(&LoadSpec::new(
                WeightsSource::Dir(PathBuf::from("/nonexistent-scail2-snapshot")),
            )),
            descriptor: descriptor(),
            config: Scail2Config::default(),
            root: PathBuf::from("/nonexistent-scail2-snapshot"),
            layout: SnapshotLayout::LegacyComponents,
            device: Device::Cpu,
            adapters: Vec::new(),
            memory_strategy: None,
            components: Mutex::new(None),
        }
    }

    fn img(width: u32, height: u32) -> Image {
        Image {
            width,
            height,
            pixels: Vec::new(),
        }
    }

    fn auto_sized(width: u32, height: u32) -> GenerationRequest {
        GenerationRequest {
            prompt: "a character".into(),
            width: 0,
            height: 0,
            count: 1,
            conditioning: vec![
                Conditioning::Reference {
                    image: img(64, 64),
                    strength: None,
                },
                Conditioning::Mask { image: img(64, 64) },
                Conditioning::ControlClip {
                    frames: vec![img(width, height)],
                    mask: vec![img(width, height)],
                    masking_strength: 1.0,
                    start_frame: 0,
                    mode: Default::default(),
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn sentinel_is_advertised_without_weakening_explicit_size_validation() {
        let caps = descriptor().capabilities;
        assert!(
            caps.validate_request(MODEL_ID, &auto_sized(832, 480))
                .is_ok(),
            "0×0 must advertise the resolve-from-driving-video convention"
        );
        for (width, height) in [(0, 512), (512, 0), (1280, 730)] {
            let req = GenerationRequest {
                width,
                height,
                count: 1,
                ..Default::default()
            };
            assert!(
                caps.validate_request(MODEL_ID, &req).is_err(),
                "{width}×{height} is not the sentinel or an explicit on-grid size"
            );
        }
    }

    #[test]
    fn auto_size_bounds_the_resolved_geometry_in_preflight_and_render() {
        let m = unloaded();

        Generator::validate(&m, &auto_sized(832, 480))
            .expect("an in-envelope driving clip must clear preflight");

        for (width, height, suggestion, over_area) in [
            (3840, 2160, "1280×704", false),
            (1280, 1280, "960×960", true),
        ] {
            let over = auto_sized(width, height);
            let preflight = Generator::validate(&m, &over)
                .expect_err("unsafe resolved geometry must fail before model loading")
                .to_string();
            if over_area {
                assert_eq!(
                    preflight,
                    reject_over_area(MODEL_ID, width, height)
                        .expect_err("fixture is over-area")
                        .to_string(),
                    "the geometry seam must preserve the canonical area refusal verbatim"
                );
            } else {
                assert!(
                    preflight.contains("advertised size envelope")
                        && preflight.contains(&format!("{width}×{height}"))
                        && preflight.contains("resolved from the driving video")
                        && preflight.contains(suggestion),
                    "the edge refusal must name the unsafe resolved geometry and a usable \
                     alternative: {preflight}"
                );
            }

            let rendered = m
                .run(&over, None, &mut |_| {})
                .expect_err("the render path must independently bound resolved geometry")
                .to_string();
            assert_eq!(
                rendered, preflight,
                "preflight and render must expose the same geometry refusal"
            );
        }
    }

    #[test]
    fn auto_size_projects_source_media_onto_the_render_lattice() {
        for (source, rendered) in [((640, 360), (640, 352)), ((1290, 704), (1280, 704))] {
            let req = auto_sized(source.0, source.1);
            let first = req
                .control_clip()
                .and_then(|clip| clip.frames.first())
                .expect("fixture has a driving frame");
            assert_eq!(
                resolve_render_size(&descriptor().capabilities, &req, first)
                    .expect("the rendered geometry is inside the advertised envelope"),
                rendered
            );
        }

        let explicit = GenerationRequest {
            width: 1290,
            height: 704,
            ..Default::default()
        };
        let error = resolve_render_size(
            &descriptor().capabilities,
            &explicit,
            &img(explicit.width, explicit.height),
        )
        .expect_err("explicit geometry keeps the exact edge-bound policy")
        .to_string();
        assert!(error.contains("requested") && error.contains("each edge must be within"));
    }

    #[test]
    fn load_rejects_single_file_and_unwired_surfaces() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        // single-file source
        let f = LoadSpec::new(WeightsSource::File("/tmp/w.safetensors".into()));
        assert!(load(&f).is_err());
        // LoRA adapters are now ACCEPTED (sc-6838) — `load` proceeds past the adapter check and fails
        // only on the missing snapshot dir, NOT with an Unsupported("LoRA") error.
        let lora = LoadSpec::new(WeightsSource::Dir("/nonexistent".into())).with_adapters(vec![
            AdapterSpec::new("/lora.safetensors".into(), 1.0, AdapterKind::Lora),
        ]);
        let err = load(&lora).err().expect("missing dir");
        assert!(
            !matches!(err, gen_core::Error::Unsupported(_)),
            "got: {err}"
        );
        assert!(err.to_string().contains("does not exist"), "got: {err}");
        // Q4/Q8 select an already-packed hosted tier. Use an owned empty directory rather than
        // `/snap`: the latter is a real system directory on Ubuntu CI, so the correct rejection is
        // the complete-layout diagnostic, not a missing-directory error.
        let empty_snapshot = tempfile::tempdir().expect("empty snapshot fixture");
        let quant = LoadSpec::new(WeightsSource::Dir(empty_snapshot.path().to_path_buf()))
            .with_quant(Quant::Q8);
        let err = load(&quant).err().expect("err");
        assert!(
            err.to_string().contains("incomplete snapshot"),
            "got: {err}"
        );
    }

    /// A 640×480 request whose driving ControlClip carries the given sc-20262 knob values.
    fn with_clip_knobs(
        masking_strength: f32,
        start_frame: i32,
        mode: ReplacementMode,
    ) -> GenerationRequest {
        let img = Image {
            width: 640,
            height: 480,
            pixels: vec![0u8; 640 * 480 * 3],
        };
        GenerationRequest {
            prompt: "a character follows the driving motion".into(),
            width: 640,
            height: 480,
            count: 1,
            conditioning: vec![
                Conditioning::Reference {
                    image: img.clone(),
                    strength: None,
                },
                Conditioning::Mask { image: img.clone() },
                Conditioning::ControlClip {
                    frames: vec![img.clone()],
                    mask: vec![img],
                    masking_strength,
                    start_frame,
                    mode,
                },
            ],
            ..Default::default()
        }
    }

    /// sc-20262 — `masking_strength` / `start_frame` / `mode` were silently dropped. Each is now a
    /// typed [`gen_core::Error::Unsupported`] naming the field and the model, raised from
    /// `Generator::validate` (which `generate` calls first), so the refusal is reachable through
    /// the seam SceneWorks actually drives.
    ///
    /// Every case uses a genuinely NON-default value; the companion test pins that the defaults
    /// still pass.
    #[test]
    fn non_default_control_clip_knobs_are_refused_by_name() {
        let m = unloaded();
        for (req, field) in [
            (
                with_clip_knobs(0.5, 0, ReplacementMode::default()),
                "masking_strength",
            ),
            (
                with_clip_knobs(1.0, 3, ReplacementMode::default()),
                "start_frame",
            ),
            (
                with_clip_knobs(1.0, 0, ReplacementMode::FullPersonReplaceOutfit),
                "mode",
            ),
        ] {
            let err =
                Generator::validate(&m, &req).expect_err("a non-default knob must be refused");
            assert!(
                matches!(err, gen_core::Error::Unsupported(_)),
                "{field}: typed Unsupported, got {err:?}"
            );
            let msg = err.to_string();
            assert!(msg.contains(field), "{field}: names the field: {msg}");
            assert!(msg.contains(MODEL_ID), "{field}: names the model: {msg}");
        }
    }

    /// sc-20262 — the refusal fires **only** on a value a caller actually set. A request carrying
    /// the contract defaults — every request SceneWorks builds today — validates unchanged.
    #[test]
    fn default_control_clip_knobs_still_pass_unchanged() {
        let m = unloaded();
        Generator::validate(&m, &with_clip_knobs(1.0, 0, ReplacementMode::default()))
            .expect("a default-valued ControlClip must still validate");
    }

    #[test]
    fn adapted_scail2_rejects_bounded_transformer_residency() {
        let mut m = unloaded();
        m.adapters.push(AdapterSpec::new(
            PathBuf::from("/tmp/fake.safetensors"),
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        let err = m
            .load_dit(Some(1), &candle_gen::gen_core::CancelFlag::default())
            .err()
            .expect("adapted SCAIL-2 must fail closed on block_window");
        assert!(
            matches!(err, CandleError::Unsupported(_)),
            "expected Unsupported, got {err:?}"
        );
    }

    // -------------------------------------------------------------------------------------------
    // SW-7522: active NAG is priced at the geometry this provider renders. Weights-free: the price
    // is arithmetic over the provider's own resolver and windowing.
    // -------------------------------------------------------------------------------------------

    /// A `width` x `height` request with active NAG (CFG off), `characters` ordered character
    /// pairs and a `frames`-frame driving clip whose frames are `clip`. Stub pixels: the resolver
    /// reads only geometry.
    fn nag_request(
        width: u32,
        height: u32,
        clip: (u32, u32),
        frames: usize,
        characters: usize,
    ) -> GenerationRequest {
        let mut conditioning = Vec::new();
        for _ in 0..characters {
            conditioning.push(Conditioning::Reference {
                image: img(64, 64),
                strength: None,
            });
            conditioning.push(Conditioning::Mask { image: img(64, 64) });
        }
        conditioning.push(Conditioning::ControlClip {
            frames: vec![img(clip.0, clip.1); frames],
            mask: vec![img(clip.0, clip.1); frames],
            masking_strength: 1.0,
            start_frame: 0,
            mode: Default::default(),
        });
        GenerationRequest {
            prompt: "a dancer".into(),
            width,
            height,
            count: 1,
            guidance: Some(1.0),
            video_mode: Some("animation".into()),
            conditioning,
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn nag_price(req: &GenerationRequest) -> gen_core::Result<Option<u64>> {
        let priced = scail2_nag_workspace_bytes(&descriptor(), req);
        // The trait seam the worker calls is this function.
        assert_eq!(
            format!("{priced:?}"),
            format!("{:?}", unloaded().request_nag_workspace_bytes(req))
        );
        priced
    }

    /// The declared workspace at `size` with `frames` target frames and `reference_rows` beside.
    fn nag_expected(size: (u32, u32), frames: u32, reference_rows: u64) -> u64 {
        scail2_nag_capability()
            .incremental_workspace_bytes(size.0, size.1, Some(frames), 1, 512, 512, reference_rows)
            .unwrap()
    }

    /// Half-resolution pose rows of one latent frame at 832x480: (240 / 16) x (416 / 16).
    const POSE_ROWS_832X480: u64 = 15 * 26;

    #[test]
    fn nag_prices_the_auto_sized_canvas_resolved_from_the_driving_clip() {
        let workspace = gen_core_family::wan_nag::WAN_14B_NAG_WORKSPACE;
        let auto = nag_request(0, 0, (832, 480), 45, 1);
        let priced = nag_price(&auto).unwrap().expect("active NAG is priced");
        assert_eq!(
            nag_price(&nag_request(832, 480, (832, 480), 45, 1)).unwrap(),
            Some(priced),
            "0x0 renders the clip's 832x480"
        );
        // 12 latent frames of 1,560 target rows; one canvas of character rows plus 12
        // half-resolution pose frames beside them.
        assert_eq!(workspace.frame_target_rows(832, 480), 1_560);
        assert_eq!(
            workspace.frame_target_rows(416, 240),
            POSE_ROWS_832X480,
            "pose rows"
        );
        let reference_rows = 1_560 + 12 * POSE_ROWS_832X480;
        assert_eq!(
            priced,
            workspace.incremental_target_workspace_bytes(18_720, 1, 512, 512, reference_rows)
        );
        assert_eq!(priced, nag_expected((832, 480), 45, reference_rows));
        // The trait default priced the 0x0 canvas as one row per latent frame (12 target rows).
        let mut framed = nag_request(0, 0, (832, 480), 45, 1);
        framed.frames = Some(45);
        let default = gen_core::nag_request_workspace_bytes(
            &descriptor().capabilities,
            &framed,
            gen_core::NagRequestShape::of(&framed),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            default,
            workspace.incremental_target_workspace_bytes(12, 1, 512, 512, 1),
            "the default priced 12 target rows and one reference row"
        );
        assert!(priced > default);
    }

    #[test]
    fn nag_prices_the_clip_when_frames_is_unset() {
        let unset = nag_request(832, 480, (832, 480), 45, 1);
        assert_eq!(unset.frames, None);
        let priced = nag_price(&unset)
            .expect("an unset clip length is the driving clip's, never an error")
            .expect("active NAG is priced");
        let mut set = nag_request(832, 480, (832, 480), 45, 1);
        set.frames = Some(45);
        assert_eq!(nag_price(&set).unwrap(), Some(priced));
        assert_eq!(
            priced,
            nag_expected((832, 480), 45, 1_560 + 12 * POSE_ROWS_832X480)
        );
    }

    #[test]
    fn nag_prices_one_window_of_a_long_clip() {
        let window = nag_price(&nag_request(832, 480, (832, 480), SEGMENT_LEN, 1))
            .unwrap()
            .unwrap();
        assert_eq!(
            window,
            nag_expected((832, 480), 81, 1_560 + 21 * POSE_ROWS_832X480)
        );
        for frames in [82usize, 120, 157, 161, 200, 400] {
            assert_eq!(
                nag_price(&nag_request(832, 480, (832, 480), frames, 1)).unwrap(),
                Some(window),
                "{frames} driving frames run windows of at most {SEGMENT_LEN}"
            );
            let segments = gen_core_family::scail2::resolve_segments(
                SEGMENT_TAIL,
                gen_core::MemoryGeometry {
                    width: 832,
                    height: 480,
                    frames: frames as u32,
                    batch: 1,
                    reference_count: 1,
                },
                SEGMENT_LEN,
                SEGMENT_OVERLAP,
            )
            .unwrap();
            assert!(
                segments
                    .iter()
                    .all(|segment| segment.identity.geometry.frames as usize <= SEGMENT_LEN),
                "{frames}: the aligned-remainder tail is never larger than the window"
            );
            assert_eq!(segments[0].identity.geometry.frames as usize, SEGMENT_LEN);
        }
        // 200 frames: two full windows and a shortened 45-frame causal tail.
        let tail = gen_core_family::scail2::resolve_segments(
            SEGMENT_TAIL,
            gen_core::MemoryGeometry {
                width: 832,
                height: 480,
                frames: 200,
                batch: 1,
                reference_count: 1,
            },
            SEGMENT_LEN,
            SEGMENT_OVERLAP,
        )
        .unwrap();
        assert_eq!(tail.len(), 3);
        assert_eq!(tail[2].identity.geometry.frames, 45);
    }

    #[test]
    fn nag_prices_an_off_lattice_auto_size_at_the_aligned_canvas() {
        let auto = nag_price(&nag_request(0, 0, (850, 500), 45, 1))
            .unwrap()
            .unwrap();
        assert_eq!(
            nag_price(&nag_request(832, 480, (850, 500), 45, 1)).unwrap(),
            Some(auto)
        );
        assert_eq!(
            auto,
            nag_expected((832, 480), 45, 1_560 + 12 * POSE_ROWS_832X480)
        );
    }

    #[test]
    fn nag_prices_every_character_canvas() {
        let one = nag_price(&nag_request(832, 480, (832, 480), 45, 1))
            .unwrap()
            .unwrap();
        let two = nag_price(&nag_request(832, 480, (832, 480), 45, 2))
            .unwrap()
            .unwrap();
        assert_eq!(
            two,
            nag_expected((832, 480), 45, 2 * 1_560 + 12 * POSE_ROWS_832X480),
            "a second character packs one more canvas of reference rows"
        );
        assert!(two > one);
        // Replacement consumes exactly one character: it prices like animation, and a second
        // pair is the provider's own refusal.
        let mut replacement = nag_request(832, 480, (832, 480), 45, 1);
        replacement.video_mode = Some("replacement".into());
        assert_eq!(nag_price(&replacement).unwrap(), Some(one));
        let mut crowded = nag_request(832, 480, (832, 480), 45, 2);
        crowded.video_mode = Some("replacement".into());
        let refused = nag_price(&crowded).unwrap_err().to_string();
        assert!(
            refused.contains("too many reference/mask pairs"),
            "{refused}"
        );
    }

    #[test]
    fn inactive_nag_costs_nothing_and_resolves_nothing() {
        let mut absent = nag_request(0, 0, (832, 480), 45, 1);
        absent.features.nag = None;
        absent.guidance = None;
        let mut phi = nag_request(0, 0, (832, 480), 45, 1);
        phi.features.nag.as_mut().unwrap().phi = 0.0;
        let mut alpha = nag_request(0, 0, (832, 480), 45, 1);
        alpha.features.nag.as_mut().unwrap().alpha = 0.0;
        for req in [absent, phi, alpha] {
            assert_eq!(nag_price(&req).unwrap(), None);
            // No geometry is resolved: the same request without its clip is still free.
            let mut bare = req.clone();
            bare.conditioning.pop();
            assert_eq!(nag_price(&bare).unwrap(), None);
        }
    }

    #[test]
    fn a_request_the_provider_refuses_returns_the_nag_provider_error() {
        let mut no_clip = nag_request(0, 0, (832, 480), 45, 1);
        no_clip.conditioning.pop();
        let provider = gen_core::Error::from(
            registered_inputs(&descriptor(), &no_clip)
                .map(|_| ())
                .expect_err("SCAIL-2 needs a driving clip"),
        )
        .to_string();
        assert!(provider.contains("ControlClip"), "{provider}");
        assert_eq!(nag_price(&no_clip).unwrap_err().to_string(), provider);
        // An auto size the provider refuses, and NAG the route refuses (CFG on).
        let over = nag_price(&nag_request(0, 0, (3840, 2160), 45, 1))
            .unwrap_err()
            .to_string();
        assert!(over.contains("advertised size envelope"), "{over}");
        let mut cfg = nag_request(832, 480, (832, 480), 45, 1);
        cfg.guidance = Some(5.0);
        assert!(nag_price(&cfg).is_err());
    }
}
