//! `Flux3Klein` — the distilled FLUX 3 Image Klein text-to-image [`Generator`]: descriptor, load,
//! request validation and the staged generate (text encoder → DiT + autoencoder), registered as
//! [`MODEL_ID`].

use std::path::{Path, PathBuf};

use gen_core::GenerationReport;
use gen_core_flux3::{
    validate_generation_request, Flux3Config, GenerationParams, GenerationResources, FAMILY,
    SAMPLERS,
};
use mlx_gen::exec_policy::{materialize, materialize_all, materialize_pending_loads};
use mlx_gen::gen_core::{
    AdapterInstallPolicy, AdapterSurface, ConditioningSurface, FamilyDriverSpec,
    LatentCodecDeclaration, ModelBinding, OutputSurface, Pass0ConditioningRequirement,
    PreviewSupport, ProductLimits, ResidencyPhaseKind, ResidencyPhaseNode, ResidencySurface,
    RouteBindings, RouteDefaults, RouteRecord, RouteStructure, SamplingSurface,
    SeedAndBatchSemantics, SeedScheme, StepSupport, TextEncoderDeclaration, TextEncoderSurface,
    WeightPlanDeclaration, WeightSourceKind,
};
use mlx_gen::weights::Weights;
use mlx_gen::{
    gen_core, Error, GenerationOutput, GenerationRequest, Generator, LoadSpec, Modality,
    ModelDescriptor, Precision, Progress, Residency, Result, SizeFloor,
};
use mlx_rs::Dtype;

use crate::autoencoder::Flux3AutoEncoder;
use crate::dit::Flux3Dit;
use crate::pipeline::denoise_one_with_references;
use crate::text_encoder::{Flux3TextEncoder, TextConditioning};
use gen_core_flux3::artifacts::{ArtifactBackend, NativeDitStorage};
use gen_core_flux3::conversion::ComponentRole;
use gen_core_flux3::quantization::DitFormat;
use gen_core_flux3::{references, references::PreparedReferences};

/// Registry id (the SceneWorks worker's `payload.model`).
pub const MODEL_ID: &str = gen_core::flux3::DISTILLED_MODEL_ID;
/// Output sides must be multiples of the token size.
pub const SIZE_MULTIPLE: u32 = gen_core_flux3::DOWNSAMPLING_RATIO;
/// Smallest side (`pipeline.MIN_SIDE`).
pub const MIN_SIZE: u32 = gen_core_flux3::MIN_SIDE;
/// Largest side (`pipeline.MAX_SIDE`).
pub const MAX_SIZE: u32 = gen_core_flux3::MAX_SIDE;
/// Images per request (rendered one after another, each from `seed + i`).
pub const MAX_COUNT: u32 = 8;

fn new_image_fence() -> gen_core::core_llm::text_llm::OwnedExecutionFence<mlx_rs::Stream> {
    gen_core::core_llm::text_llm::OwnedExecutionFence::new(
        mlx_rs::Stream::cpu(),
        mlx_rs::Stream::task_local_or_default(),
    )
}
fn synchronize_image_stream(stream: &mlx_rs::Stream) -> Result<()> {
    mlx_gen::exec_policy::synchronize_stream(stream).map_err(|error| {
        Error::Msg(format!(
            "FLUX3 image stream fence failed; no release claimed: {error}"
        ))
    })
}

fn fenced_image_load<T>(load: impl FnOnce() -> Result<T>) -> Result<T> {
    // Created INSIDE the Send+Sync loader invocation; no non-Send stream handle
    // is captured by its reusable path/config closure.
    let streams = new_image_fence();
    let primary = load();
    if primary.is_err() {
        if let Err(cleanup) = streams.synchronize(synchronize_image_stream) {
            eprintln!("FLUX3 partial image-load cleanup fence failed; primary error preserved, no release claimed: {cleanup}");
        }
    }
    primary
}

/// Primary typed route declaration for distilled FLUX 3 Image Klein (`REG-1`, `AP5`).
pub fn route() -> RouteRecord {
    RouteRecord {
        route_id: MODEL_ID,
        family: FAMILY,
        backend: "mlx",
        modality: Modality::Image,
        mac_only: true,
        structure: RouteStructure {
            text_encoders: TextEncoderSurface {
                encoders: vec![TextEncoderDeclaration::new("qwen3_vl_4b", None)],
                encoder_contract: None,
                max_prompt_tokens: None,
                max_enhance_tokens: Some(gen_core::flux3::pup::MAX_TOKENS),
                supports_caption_overflow_policy: false,
                supports_prompt_enhancement: true,
            },
            conditioning: ConditioningSurface {
                kinds: vec![
                    gen_core::ConditioningKind::Reference,
                    gen_core::ConditioningKind::ReferenceRgba,
                    gen_core::ConditioningKind::MultiReference,
                ],
                control_kinds: None,
                pass0_requirement: Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: false,
                modules: vec![],
                ..Default::default()
            },
            sampling: SamplingSurface {
                samplers: SAMPLERS.to_vec(),
                schedulers: Vec::new(),
                guidance_methods: vec![],
                supports_guidance: false,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: ModelBinding::family_driver(
                FamilyDriverSpec::new(crate::pipeline::flux3_driver_support("flux3_klein"))
                    .with_pag(gen_core_flux3::flux3_pag_capability(true))
                    .with_nag(gen_core_flux3::flux3_nag_capability(true)),
            ),
            latent_codec: LatentCodecDeclaration {
                codec_id: Some("flux3_ae"),
                output_latent_space: None,
                normalization: Some(mlx_gen::gen_core::FLUX3_BATCHNORM_NORMALIZATION),
                tiling_law: Some(&mlx_gen::gen_core::KL2D_FLUX3_TILING_LAW),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: None,
                supports_diffusion_decoder: false,
            },
            adapters: AdapterSurface::lora_only(AdapterInstallPolicy::ForwardResidual)
                .with_routing(mlx_gen::gen_core::CanonicalAdapterRouting::new(
                    "flux3-mlx",
                    "transformer",
                    mlx_gen::gen_core::adapter_routing::families::flux3_alias_table(),
                    true,
                )),
            residency: ResidencySurface {
                lifetime_graph: vec![
                    ResidencyPhaseNode::new(
                        ResidencyPhaseKind::PromptEncode,
                        ["qwen3_vl_4b"],
                        true,
                    ),
                    ResidencyPhaseNode::new(ResidencyPhaseKind::Denoise, ["flux3_dit"], true),
                    ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["flux3_ae"], false),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            memory_contract: Some(crate::memory_strategy::flux3_memory_contract_spec(true)),
            weight_plan: WeightPlanDeclaration {
                source_kind: WeightSourceKind::SnapshotDirectory,
                supported_quants: &[
                    gen_core::Quant::Q4,
                    gen_core::Quant::Q8,
                    gen_core::Quant::Fp8Rowwise,
                ],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::flux3_weight_plan(MODEL_ID)),
                ..Default::default()
            },
            output: OutputSurface {
                preview: PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            supported_family_extensions: vec![gen_core::FamilyExtensionKind::Flux3],
            ..Default::default()
        },
        limits: ProductLimits {
            min_size: MIN_SIZE,
            max_size: MAX_SIZE,
            size_floor: SizeFloor::RangeCheckedOnGrid {
                multiple: SIZE_MULTIPLE,
            },
            supported_steps: StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::BackendGlobalSeeded,
            max_count: MAX_COUNT,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults {
            steps: Some(gen_core_flux3::DEFAULT_STEPS),
            guidance: None,
            sampler: Some(SAMPLERS[0]),
            schedule: None,
            shift: None,
            strength: None,
            dimensions: Some((gen_core_flux3::DEFAULT_SIZE, gen_core_flux3::DEFAULT_SIZE)),
            ..Default::default()
        },
        bindings: RouteBindings::generator(descriptor, |spec| load(spec).map_err(Into::into))
            .with_reference_workspace(
                crate::memory_strategy::REFERENCE_WORKSPACE_REGISTRATION.reference_workspace_bytes,
            )
            .with_memory_registration(crate::memory_strategy::MEMORY_REGISTRATION)
            .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
            .with_memory_load_validation(crate::memory_strategy::validate_load)
            .with_memory_execution_registration(
                crate::memory_strategy::MEMORY_EXECUTION_REGISTRATION,
            ),
    }
}

/// Primary typed route declaration for base FLUX 3 Image Klein (`REG-1`, `AP5`).
pub fn route_base() -> RouteRecord {
    let mut r = route();
    r.route_id = gen_core::flux3::BASE_MODEL_ID;
    r.structure.conditioning.supports_negative_prompt = true;
    r.structure.sampling.supports_guidance = true;
    r.structure.sampling.supports_true_cfg = false;
    r.structure.denoiser = ModelBinding::family_driver(
        FamilyDriverSpec::new(crate::pipeline::flux3_driver_support("flux3_klein_base"))
            .with_pag(gen_core_flux3::flux3_pag_capability(false))
            .with_nag(gen_core_flux3::flux3_nag_capability(false)),
    );
    r.structure.weight_plan.plan = Some(crate::weight_plan::flux3_weight_plan(
        gen_core::flux3::BASE_MODEL_ID,
    ));
    r.structure.memory_contract = Some(crate::memory_strategy::flux3_memory_contract_spec(false));
    r.defaults.steps = Some(gen_core_flux3::BASE_DEFAULT_STEPS);
    r.defaults.guidance = Some(gen_core_flux3::BASE_DEFAULT_GUIDANCE);
    r.bindings =
        RouteBindings::generator(descriptor_base, |spec| load_base(spec).map_err(Into::into))
            .with_reference_workspace(
                crate::memory_strategy::BASE_REFERENCE_WORKSPACE_REGISTRATION
                    .reference_workspace_bytes,
            )
            .with_memory_registration(crate::memory_strategy::BASE_MEMORY_REGISTRATION)
            .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
            .with_memory_load_validation(crate::memory_strategy::validate_load)
            .with_memory_execution_registration(
                crate::memory_strategy::BASE_MEMORY_EXECUTION_REGISTRATION,
            );
    r
}

/// Identity + capabilities, constructible without weights, computed from `route`.
pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// Base checkpoint public surface, computed from `route_base`.
pub fn descriptor_base() -> ModelDescriptor {
    route_base().compute_descriptor()
}

/// The heavy half: the DiT and the autoencoder.
pub struct Heavy {
    pub dit: Flux3Dit,
    pub ae: Flux3AutoEncoder,
}

impl gen_core::StagedHeavy for Heavy {
    type Light = Flux3AutoEncoder;
    type DecodeView<'a> = &'a Flux3AutoEncoder;
    fn shed_dit(self) -> Self::Light {
        let Self { dit, ae } = self;
        drop(dit);
        ae
    }
    fn decode_view(&self) -> Self::DecodeView<'_> {
        &self.ae
    }
    fn light_view(light: &Self::Light) -> Self::DecodeView<'_> {
        light
    }
}

/// A loaded distilled generator.
pub struct Flux3Klein {
    descriptor: ModelDescriptor,
    adapter_reports: Vec<gen_core::AdapterApplyReport>,
    config: Flux3Config,
    residency: Residency<Flux3TextEncoder, Heavy>,
    /// The spec this generator was loaded from: the tier and residency policy the shared
    /// memory-strategy seam checks a request selection against.
    spec: LoadSpec,
    /// The loaded memory contract, published through [`Generator::memory_strategy_contract`].
    memory_strategy: gen_core::MemoryProviderContract,
    /// No VLM weights or prefix cache exist until an enabled prepare phase.
    upsampler_dir: Option<PathBuf>,
    upsampler: gen_core_flux3::phase_resource::PhaseResourceSlot<crate::pup::Flux3PromptUpsampler>,
    image_execution_fence: gen_core::core_llm::text_llm::OwnedExecutionFence<mlx_rs::Stream>,
    armed_stream_window: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

/// Whether one request runs staged: the request's admitted `GenerationMemory::stage_residency`
/// (written by the memory-strategy request scope) OR a `Sequential` load policy.
pub(crate) fn stage_residency_for(spec: &LoadSpec, req: &GenerationRequest) -> bool {
    req.memory.is_some_and(|memory| memory.stage_residency)
        || spec.offload_policy == gen_core::OffloadPolicy::Sequential
}

/// The DiT compute dtype a load spec selects: the release's bf16 autocast by default, the
/// oracle's FP32 path on an explicit `Precision::Fp32`. The autoencoder is f32 either way.
pub fn compute_dtype(spec: &LoadSpec) -> Dtype {
    match spec.precision {
        Precision::Bf16 => Dtype::Bfloat16,
        Precision::Fp32 => Dtype::Float32,
    }
}

/// Load the DiT from the package's `model.safetensors` and evaluate every parameter before
/// returning, so no forward ever reads a weight lazily.
pub fn load_dit(weights: &Path, config: &Flux3Config, compute: Dtype) -> Result<Flux3Dit> {
    load_dit_with_storage(
        weights,
        config,
        compute,
        NativeDitStorage::Publisher(DitFormat::Dense),
    )
}

/// [`load_dit`] for an explicit native storage. The exact physical inventory is checked from
/// the headers before any tensor is read. Packed codes are NEVER cast (a numeric cast of `u32`
/// codes would silently destroy them); their scales/biases follow the compute dtype. Every
/// source layout is validated against the package declaration.
pub fn load_dit_with_storage(
    weights: &Path,
    config: &Flux3Config,
    compute: Dtype,
    storage: NativeDitStorage,
) -> Result<Flux3Dit> {
    let affine = match storage {
        NativeDitStorage::Publisher(DitFormat::Dense) => None,
        NativeDitStorage::Publisher(DitFormat::Fp8Rowwise)
            if mlx_gen::metal_available() && compute == Dtype::Bfloat16 =>
        {
            None
        }
        NativeDitStorage::Publisher(DitFormat::Fp8Rowwise) => {
            return Err(Error::Unsupported(
                "FLUX3 FP8R requires Metal and BF16 compute".into(),
            ))
        }
        NativeDitStorage::MlxAffine { bits, group_size } => Some(crate::nn::AffineTargets {
            targets: storage.packed_targets(&config.dit)?,
            bits: bits as i32,
            group_size: group_size as i32,
        }),
        other => {
            return Err(Error::Unsupported(format!(
                "flux3: {} DiT storage has no MLX loader; install the MLX affine tier or the \
                 dense package",
                other.key()?
            )))
        }
    };
    // Dense and packed alike: the exact inventory before any tensor is read.
    let encoded = storage.validate_source_headers(
        &config.dit,
        weights,
        &gen_core::weightsmeta::safetensors_path_tensor_headers(weights)?,
    )?;
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let _compiled_plan = mlx_gen::weight_plan::compile_mlx_component_source(
        &crate::weight_plan::flux3_dit_plan(),
        "transformer",
        &mlx_gen::WeightsSource::File(weights.to_path_buf()),
        None,
        None,
        &cancel,
        &mut hooks,
    )?;
    let mut weights = Weights::from_file_with_layout(
        weights,
        |_| false,
        |key, tensors| {
            if tensors[key].ndim() < 2 {
                Dtype::Float32
            } else {
                compute
            }
        },
    )
    .map_err(|e| Error::Msg(format!("flux3: loading {}: {e}", weights.display())))?;
    if encoded {
        for (key, tensor) in storage.expected_tensors(&config.dit)? {
            if let (Some(base), [rows, cols]) =
                (key.strip_suffix(".weight"), tensor.shape.as_slice())
            {
                let extent = |n: usize| {
                    i32::try_from(n).map_err(|_| {
                        Error::Msg(format!("{key}: tensor dimension exceeds MLX index range"))
                    })
                };
                weights.declare_projection_shape(base, [extent(*rows)?, extent(*cols)?])?;
            }
        }
    }
    // The release ships bf16. Cast every tensor to the compute dtype ONE TENSOR AT A TIME and
    // drop its source handle, so the load peak is the compute-dtype model plus a single source
    // tensor rather than both full copies (the f32 path doubles the DiT; bf16 is a no-op cast).
    let packed_targets = storage.packed_targets(&config.dit)?;
    let mut keys: Vec<String> = weights.keys().map(str::to_owned).collect();
    keys.sort();
    let native = weights.native_tensor_keys();
    for key in keys {
        if native.contains(&key) {
            continue;
        }
        let Some(array) = weights.remove(&key) else {
            continue;
        };
        // Read the file bytes on MLX's CPU stream first: a GPU cast over an unread `Load` makes
        // the Metal command buffer wait on the disk (sc-24245).
        materialize_pending_loads([&array])?;
        let packed_codes = packed_targets.contains(&key);
        let array = if array.ndim() >= 2 && !packed_codes {
            array.as_dtype(compute)?
        } else {
            array
        };
        materialize(&array)?;
        weights.insert(key, array);
    }
    let dit = Flux3Dit::from_weights_affine(&weights, &config.dit, compute, affine.as_ref())?;
    let arrays = dit.arrays();
    for group in arrays.chunks(64) {
        materialize_all(group.iter().copied())?;
    }
    drop(weights);
    Ok(dit)
}

/// Streamed counterpart of [`load_dit_with_storage`]: validates the full inventory header-only,
/// loads only the stem/modulations/head resident, and streams early and single blocks through
/// `MlxBlockStack` with `window_size`.
pub fn load_dit_with_storage_streamed(
    weights: &Path,
    config: &Flux3Config,
    compute: Dtype,
    storage: NativeDitStorage,
    window_size: usize,
) -> Result<Flux3Dit> {
    let affine = match storage {
        NativeDitStorage::Publisher(DitFormat::Dense) => None,
        NativeDitStorage::Publisher(DitFormat::Fp8Rowwise)
            if mlx_gen::metal_available() && compute == Dtype::Bfloat16 =>
        {
            None
        }
        NativeDitStorage::Publisher(DitFormat::Fp8Rowwise) => {
            return Err(Error::Unsupported(
                "FLUX3 FP8R requires Metal and BF16 compute".into(),
            ))
        }
        NativeDitStorage::MlxAffine { bits, group_size } => Some(crate::nn::AffineTargets {
            targets: storage.packed_targets(&config.dit)?,
            bits: bits as i32,
            group_size: group_size as i32,
        }),
        other => {
            return Err(Error::Unsupported(format!(
                "flux3: {} DiT storage has no MLX loader; install the MLX affine tier or the \
                 dense package",
                other.key()?
            )))
        }
    };
    let encoded = storage.validate_source_headers(
        &config.dit,
        weights,
        &gen_core::weightsmeta::safetensors_path_tensor_headers(weights)?,
    )?;
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let _compiled_plan = mlx_gen::weight_plan::compile_mlx_component_source(
        &crate::weight_plan::flux3_dit_plan(),
        "transformer",
        &mlx_gen::WeightsSource::File(weights.to_path_buf()),
        None,
        None,
        &cancel,
        &mut hooks,
    )?;
    let weights_path = weights.to_path_buf();
    let dit_cfg_for_open = config.dit.clone();
    let open_weights = move || -> Result<Weights> {
        let mut w = Weights::from_file_with_layout(
            &weights_path,
            |_| false,
            |key, tensors| {
                if tensors[key].ndim() < 2 {
                    Dtype::Float32
                } else {
                    compute
                }
            },
        )
        .map_err(|e| Error::Msg(format!("flux3: loading {}: {e}", weights_path.display())))?;
        if encoded {
            for (key, tensor) in storage.expected_tensors(&dit_cfg_for_open)? {
                if let (Some(base), [rows, cols]) =
                    (key.strip_suffix(".weight"), tensor.shape.as_slice())
                {
                    let extent = |n: usize| {
                        i32::try_from(n).map_err(|_| {
                            Error::Msg(format!("{key}: tensor dimension exceeds MLX index range"))
                        })
                    };
                    w.declare_projection_shape(base, [extent(*rows)?, extent(*cols)?])?;
                }
            }
        }
        Ok(w)
    };
    let dit = Flux3Dit::from_weights_streamed_affine(
        open_weights,
        &config.dit,
        compute,
        affine,
        window_size,
    )?;
    let arrays = dit.arrays();
    for group in arrays.chunks(64) {
        materialize_all(group.iter().copied())?;
    }
    Ok(dit)
}

/// Load the autoencoder (f32) and evaluate every parameter.
pub fn load_autoencoder(path: &Path) -> Result<Flux3AutoEncoder> {
    let plan = crate::weight_plan::flux3_autoencoder_plan();
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "autoencoder",
        &mlx_gen::WeightsSource::File(path.to_path_buf()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| {
            Weights::from_file(path)
                .map_err(|e| Error::Msg(format!("flux3: loading {}: {e}", path.display())))
        },
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, weights| {
            let ae = Flux3AutoEncoder::from_weights(&weights)?;
            let arrays = ae.arrays();
            for group in arrays.chunks(64) {
                materialize_all(group.iter().copied())?;
            }
            Ok(ae)
        },
        |_compiled, ae| Ok(ae),
        |ae, _receipt| Ok(ae),
    )
}

/// A native package loads only with its conversion receipt: owned outputs verified (by their sealed
/// produced identity when unchanged, else by full hash), the receipt's algorithm identical to the
/// declared storage, and every EXTERNAL component content-verified through the artifact seal where
/// this load reads it. Twin of the Candle check.
fn verify_native_package(
    route_id: &str,
    package_dir: &Path,
    storage: NativeDitStorage,
    config: &Flux3Config,
    resources: &GenerationResources,
) -> Result<()> {
    let receipt = gen_core_flux3::conversion::open_conversion(package_dir)?;
    let (algorithm, bits, group_size) = storage.receipt_algorithm()?;
    if receipt.algorithm != algorithm || receipt.bits != bits || receipt.group_size != group_size {
        return Err(Error::Unsupported(format!(
            "{route_id}: {} receipt records {} (bits {:?}, group {:?}), not the declared {}",
            package_dir.display(),
            receipt.algorithm,
            receipt.bits,
            receipt.group_size,
            storage.key()?
        )));
    }
    let te_prefix = format!("{}/", config.text_encoder.path);
    receipt.verify_external_with(|role, path| match role {
        ComponentRole::TextEncoder => path
            .strip_prefix(&te_prefix)
            .map(|rest| resources.text_encoder_dir.join(rest))
            .ok_or_else(|| {
                gen_core::Error::Unsupported(format!("{route_id}: text-encoder path {path}"))
            }),
        ComponentRole::Autoencoder if path == config.vae.path => {
            Ok(resources.autoencoder_file.clone())
        }
        other => Err(gen_core::Error::Unsupported(format!(
            "{route_id}: external {} file {path} has no resolved load location",
            other.name()
        ))),
    })?;
    Ok(())
}

fn refuse_unsupported_spec(route_id: &str, spec: &LoadSpec) -> Result<()> {
    crate::memory_strategy::refuse_deferred_load_shape(route_id, spec)?;
    if let Some(q @ gen_core::Quant::Nvfp4) = spec.quantize {
        return Err(Error::Unsupported(format!(
            "{route_id}: LoadSpec::quantize {} has no MLX FLUX3 kernel",
            q.key()
        )));
    }
    let refusals: [(&str, bool); 6] = [
        ("text_encoder", spec.text_encoder.is_some()),
        ("control", spec.control.is_some()),
        ("extra_controls", !spec.extra_controls.is_empty()),
        ("ip_adapter", spec.ip_adapter.is_some()),
        ("pid", spec.pid.is_some()),
        ("identity", spec.identity.is_some()),
    ];
    for (field, set) in refusals {
        if set {
            return Err(Error::Unsupported(format!(
                "{route_id}: LoadSpec::{field} is not supported by the FLUX 3 route \
                 (quantized variants are sc-26241, LoRA is sc-26239; the text encoder is the \
                 '{}' component)",
                gen_core_flux3::TEXT_ENCODER_COMPONENT
            )));
        }
    }
    Ok(())
}

/// Construct the generator from the package: `spec.weights` = the package root (`config.json` +
/// `model.safetensors`), with the bundled `text_encoder/` and `ae.safetensors` unless the
/// `text_encoder` / `autoencoder` components override them. `Resident` (default) loads every
/// component now; `Sequential` loads the encoder, encodes, drops it, then loads the DiT and the
/// autoencoder, per request. A `Resident` generator runs one request the same staged way when
/// its admitted `GenerationMemory::stage_residency` is set.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_inner(spec, false)
}

pub fn load_base(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_inner(spec, true)
}

fn load_inner(spec: &LoadSpec, base: bool) -> Result<Box<dyn Generator>> {
    Ok(Box::new(load_model(spec, base)?))
}

/// The checkpoint authority every actual MLX boundary (load, memory contract, training) runs
/// BEFORE any text-encoder, autoencoder, adapter, memory or dataset work: the strict header
/// resolver ([`gen_core_flux3::resolve_checkpoint`], whose `ref_time_in` pair decides
/// `flow_map`), the selected route against that resolved mode, the declared storage against the
/// selection and this backend, then the FULL native inventory (dense and packed alike) from the
/// package's own DiT file/index headers — so a `Sequential` load, whose DiT materializes only on
/// the first request, refuses a malformed package at load like a `Resident` one.
pub(crate) fn resolve_package(
    package_dir: &Path,
    route_id: &str,
    quantize: Option<gen_core::Quant>,
    precision: Precision,
) -> gen_core::Result<(Flux3Config, NativeDitStorage)> {
    let config = gen_core_flux3::resolve_checkpoint(package_dir)?;
    config.validate_route(route_id)?;
    let storage = NativeDitStorage::from_package(package_dir)?;
    let selection = storage.source_selection(quantize);
    storage.validate_selection(selection, precision)?;
    if storage == NativeDitStorage::Publisher(DitFormat::Fp8Rowwise) && !mlx_gen::metal_available()
    {
        return Err(gen_core::Error::Unsupported(
            "FLUX3 FP8R requires Metal".into(),
        ));
    }
    storage.check_backend(ArtifactBackend::Mlx)?;
    if storage == NativeDitStorage::Publisher(DitFormat::Dense) {
        config.validate_supported()?;
    } else {
        config.validate_native_storage_graph()?;
    }
    storage.validate_source_headers(
        &config.dit,
        &package_dir.join(gen_core_flux3::DIT_WEIGHTS_FILE),
        &gen_core_flux3::checkpoint_tensor_headers(package_dir)?,
    )?;
    Ok((config, storage))
}

fn load_model(spec: &LoadSpec, base: bool) -> Result<Flux3Klein> {
    let route_id = if base {
        gen_core::flux3::BASE_MODEL_ID
    } else {
        MODEL_ID
    };
    refuse_unsupported_spec(route_id, spec)?;
    let package_dir = match &spec.weights {
        gen_core::WeightsSource::Dir(dir) => dir.clone(),
        gen_core::WeightsSource::File(file) => {
            return Err(Error::Msg(format!(
                "{route_id}: the weights resource must be the package directory, not {}",
                file.display()
            )))
        }
    };
    let (config, storage) = resolve_package(&package_dir, route_id, spec.quantize, spec.precision)?;
    let dense = storage == NativeDitStorage::Publisher(DitFormat::Dense);
    crate::adapters::validate(&spec.adapters, &config.dit)?;
    let adapter_reports = spec
        .adapters
        .iter()
        .map(|adapter| {
            Ok(gen_core::AdapterApplyReport {
                adapter_path: adapter.path.clone(),
                applied: gen_core_flux3::adapters::inspect(adapter, &config.dit)?.len(),
                skipped: Vec::new(),
            })
        })
        .collect::<gen_core::Result<Vec<_>>>()?;

    let resources = GenerationResources::from_spec(spec, &config, route_id)?;
    if !dense {
        verify_native_package(route_id, &package_dir, storage, &config, &resources)?;
    }
    let compute = compute_dtype(spec);
    let te_dir = resources.text_encoder_dir.clone();
    let te_cfg = config.text_encoder.clone();
    let text_in = config.dit.text_in_channels;
    let dit_path = resources.dit_weights();
    let ae_path = resources.autoencoder_file.clone();
    let heavy_cfg = config.clone();
    let adapters = spec.adapters.clone();
    // Header/config inventory precedes any model-weight materialization.
    let memory_strategy = crate::memory_strategy::generation_contract(spec, &resources, &config)?;
    let armed_stream_window = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let loader_stream_window = std::sync::Arc::clone(&armed_stream_window);
    let effective_policy = if spec.load_shape == gen_core::LoadShape::DeferredMaterialization {
        gen_core::OffloadPolicy::Sequential
    } else {
        spec.offload_policy
    };
    let residency = Residency::from_policy(
        effective_policy,
        move || fenced_image_load(|| Flux3TextEncoder::load(&te_dir, &te_cfg, text_in)),
        move |_use_pid| {
            fenced_image_load(|| {
                let stream_window = loader_stream_window.load(std::sync::atomic::Ordering::Acquire);
                let dit = if stream_window > 0 {
                    if !adapters.is_empty() {
                        return Err(Error::Unsupported(format!(
                            "{route_id}: transformer block streaming does not support runtime adapters"
                        )));
                    }
                    load_dit_with_storage_streamed(
                        &dit_path,
                        &heavy_cfg,
                        compute,
                        storage,
                        stream_window,
                    )?
                } else {
                    let mut dit = load_dit_with_storage(&dit_path, &heavy_cfg, compute, storage)?;
                    crate::adapters::install(&mut dit, &adapters)?;
                    dit
                };
                let ae = load_autoencoder(&ae_path)?;
                if ae.latent_channels() as usize != heavy_cfg.dit.image_in_channels {
                    return Err(Error::Msg(format!(
                        "{route_id}: the autoencoder at {} packs {} channels per token, the DiT \
                     reads {}",
                        ae_path.display(),
                        ae.latent_channels(),
                        heavy_cfg.dit.image_in_channels
                    )));
                }
                Ok(Heavy { dit, ae })
            })
        },
    )?;
    // Only an optional local source path is retained here. An enabled prepare
    // phase owns the VLM load and a bounded phase drops it before image encoding.
    let upsampler_dir = gen_core_flux3::pup::UpsamplePackage::component_dir(spec)?;
    let mut loaded_spec = spec.clone();
    loaded_spec.quantize = storage.source_selection(spec.quantize);
    Ok(Flux3Klein {
        adapter_reports,
        descriptor: if base {
            descriptor_base()
        } else {
            descriptor()
        },
        config,
        residency,
        spec: loaded_spec,
        memory_strategy,
        upsampler_dir,
        upsampler: Default::default(),
        image_execution_fence: new_image_fence(),
        armed_stream_window,
    })
}

// Keep cancellation at the image decode/completion boundaries too: the shared residency
// driver returns the renderer's result directly, and a Metal decode cannot be interrupted mid-op.
fn decode_batch<T, U>(
    tokens: &[T],
    cancel: &gen_core::CancelFlag,
    mut decode: impl FnMut(&T) -> Result<U>,
) -> Result<Vec<U>> {
    let mut images = Vec::with_capacity(tokens.len());
    for token in tokens {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        images.push(decode(token)?);
    }
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    Ok(images)
}

fn checked_completion<T>(cancel: &gen_core::CancelFlag, value: T) -> Result<T> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    Ok(value)
}

impl Flux3Klein {
    fn staged_images(
        &self,
        driver: &mlx_gen::ResidencyStageDriver<'_, Flux3TextEncoder, Heavy>,
        req: &GenerationRequest,
        prepared: Option<&PreparedReferences>,
        mem_opts: &crate::memory_strategy::Flux3MemoryOptions,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<gen_core::Image>> {
        let staged = driver.stage_residency();
        driver.run_three_phase_with_prepare(
            &req.cancel,
            false,
            on_progress,
            Some(|| self.synchronize_image()),
            |progress| self.effective_params(req, staged, progress),
            |te:&Flux3TextEncoder,params:GenerationParams| ->Result<(TextConditioning,Option<TextConditioning>,GenerationParams)> {
                let text=te.encode(&params.prompt)?;
                let negative=params.negative_caption().map(|caption|te.encode(caption)).transpose()?;
                Ok((text,negative,params))
            },
            |encoded:Option<&(TextConditioning,Option<TextConditioning>,GenerationParams)>| {
                if let Some((text,negative,_))=encoded {
                    materialize(&text.tokens)?;if let Some(negative)=negative {materialize(&negative.tokens)?;}
                }
                self.synchronize_image()
            },
            |heavy:&Heavy,(text,negative,params):(TextConditioning,Option<TextConditioning>,GenerationParams),progress| {
                let reference_tokens=prepared.map(|p|crate::references::encode(&heavy.ae,p,&req.cancel)).transpose()?;
                gen_core_flux3::phase_resource::conditioning_complete(&req.cancel, || {
                    (|| -> Result<()> {
                        materialize(&text.tokens)?;
                        if let Some(negative) = negative.as_ref() { materialize(&negative.tokens)?; }
                        if let Some(references) = reference_tokens.as_ref() { materialize(&references.tokens)?; }
                        self.synchronize_image()
                    })().map_err(gen_core::Error::from)
                }, progress)?;
                let total=params.steps*req.count;
                let mut tokens=Vec::with_capacity(req.count as usize);
                crate::nn::with_attention_budget(mem_opts.attn_budget, || -> Result<()> {
                    for index in 0..req.count {
                        let done=index*params.steps;
                        let seed=params.seed.wrapping_add(u64::from(index));
                        tokens.push(denoise_one_with_references(&heavy.dit,&text,negative.as_ref(),reference_tokens.as_ref(),&params,seed,&req.cancel,|step|progress(Progress::Step{current:done+step as u32,total}))?);
                    }
                    Ok(())
                })?;
                Ok((tokens,params))
            },
            |mid:Option<&(Vec<mlx_rs::Array>,GenerationParams)>| {
                if let Some((tokens,_))=mid {materialize_all(tokens.iter())?;}
                self.synchronize_image()
            },
            |ae,(tokens,params),progress| {
                progress(Progress::Decoding);
                if req.cancel.is_cancelled(){return Err(Error::Canceled);}
                let (h,w)=params.latent_shape()?;
                let primary=decode_batch(&tokens,&req.cancel,|token| {
                    let image=crate::pipeline::decode_tokens_with_tiling(ae,token,h,w,mem_opts.decode_tiling.as_ref(),Some(&req.cancel))?;
                    match prepared {Some(p)=>Ok(references::crop_output(image,&p.output)?),None=>Ok(image)}
                });
                let fence=self.synchronize_image();
                match primary {
                    Err(primary)=>{if let Err(cleanup)=fence{eprintln!("FLUX3 decode cleanup fence failed; primary error preserved: {cleanup}");}Err(primary)},
                    Ok(images)=>{fence?;mlx_rs::memory::clear_cache();Ok(images)},
                }
            },
        )
    }

    fn effective_params(
        &self,
        req: &GenerationRequest,
        staged: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationParams> {
        let outcome = self.upsampler.with_prompt_upsampling(
            req.enhance_prompt,staged,&req.cancel,
            || {
                let dir=self.upsampler_dir.as_ref().ok_or_else(||gen_core::Error::Unsupported(
                    "FLUX3 prompt enhancement requires the separate pinned prompt_upsampler component; install it or explicitly disable enhancement".into()
                ))?;
                let loaded=if staged {crate::pup::Flux3PromptUpsampler::load_bounded(dir)}else{crate::pup::Flux3PromptUpsampler::load(dir)};
                loaded.map_err(gen_core::Error::from)
            },
            |upsampler, progress|crate::pup::effective_prompt(upsampler,req,&references::upsampler_input(req)?,progress).map_err(gen_core::Error::from),
            crate::pup::Flux3PromptUpsampler::synchronize_before_release,
            ||{mlx_gen::residency::drain_allocator_cache();},
            on_progress,
        )?;
        crate::pup::observe_enhancement_outcome(&outcome);
        Ok(GenerationParams::resolve_caption(
            req,
            outcome.caption,
            &self.config,
        )?)
    }

    fn synchronize_image(&self) -> Result<()> {
        self.image_execution_fence
            .synchronize(synchronize_image_stream)
    }

    fn generate_impl(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationReport> {
        self.generate_impl_with_execution(req, None, on_progress)
    }

    fn generate_impl_with_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationReport> {
        let result = self.generate_inner(req, execution, on_progress);
        if result.is_err() {
            match self.upsampler.cleanup_pending() {
                Ok(false)=>if let Err(cleanup)=self.upsampler.release_cached(
                    crate::pup::Flux3PromptUpsampler::synchronize_before_release,
                    ||{mlx_gen::residency::drain_allocator_cache();},
                ) {eprintln!("FLUX3 PUP cleanup failed; primary generation error preserved, owner retained: {cleanup}");},
                Ok(true)=>eprintln!("FLUX3 PUP owner remains retained after failed cleanup; no duplicate fence or reclamation claimed"),
                Err(status)=>eprintln!("FLUX3 PUP cleanup state unavailable; primary generation error preserved: {status}"),
            }
        }
        result
    }

    fn generate_inner(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationReport> {
        self.validate_impl(req)?;
        // Validate all originals/geometry before PUP, text encoding, or heavy GPU work.
        let prepared: Option<PreparedReferences> = references::prepare_request(req)?;
        let lifetimes = crate::memory_strategy::component_lifetimes(self.descriptor.id)?;
        let driver = self.residency.stage_driver(
            execution,
            lifetimes,
            stage_residency_for(&self.spec, req),
            false,
        )?;
        let staged = driver.stage_residency();
        self.image_execution_fence.before_execution(
            mlx_rs::Stream::task_local_or_default(),
            synchronize_image_stream,
        )?;
        let mem_opts = crate::memory_strategy::resolve_request_memory_options(
            self.descriptor.id,
            req,
            !self.spec.adapters.is_empty(),
        )?;
        struct StreamWindowGuard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for StreamWindowGuard<'_> {
            fn drop(&mut self) {
                self.0.store(0, std::sync::atomic::Ordering::Release);
            }
        }
        self.armed_stream_window.store(
            mem_opts.stream_window_size.unwrap_or(0),
            std::sync::atomic::Ordering::Release,
        );
        let _stream_guard = StreamWindowGuard(&self.armed_stream_window);
        // Preparation belongs to the exclusive request lifecycle. In particular a staged
        // request must evict a reused resident pair before the optional VLM runs.
        let images = if staged {
            self.staged_images(&driver, req, prepared.as_ref(), &mem_opts, on_progress)?
        } else {
            driver.run_two_phase_with_prepare(
                &req.cancel,
                false,
                on_progress,
                |on_progress| self.effective_params(req, staged, on_progress),
            |te: &Flux3TextEncoder,
             params: GenerationParams|
             -> Result<(TextConditioning, Option<TextConditioning>, GenerationParams)> {
                let text = te.encode(&params.prompt)?;
                let negative = params
                    .negative_caption()
                    .map(|caption| te.encode(caption))
                    .transpose()?;
                Ok((text, negative, params))
            },
            |_| Ok(()),
            |heavy: &Heavy,
             (text, negative, params): (
                TextConditioning,
                Option<TextConditioning>,
                GenerationParams,
            ),
             on_progress| {
                let reference_tokens = prepared
                    .as_ref()
                    .map(|p| crate::references::encode(&heavy.ae, p, &req.cancel))
                    .transpose()?;
                gen_core_flux3::phase_resource::conditioning_complete(&req.cancel, || {
                    (|| -> Result<()> {
                        materialize(&text.tokens)?;
                        if let Some(negative) = negative.as_ref() { materialize(&negative.tokens)?; }
                        if let Some(references) = reference_tokens.as_ref() { materialize(&references.tokens)?; }
                        self.synchronize_image()
                    })().map_err(gen_core::Error::from)
                }, on_progress)?;
                let total = params.steps * req.count;
                // Every image's Euler loop first, then ONE `Decoding` and the decodes: the
                // progress contract reports the decode phase once per request.
                let mut tokens = Vec::with_capacity(req.count as usize);
                crate::nn::with_attention_budget(mem_opts.attn_budget, || -> Result<()> {
                    for c in 0..req.count {
                        let done = c * params.steps;
                        let seed = params.seed.wrapping_add(u64::from(c));
                        tokens.push(denoise_one_with_references(
                            &heavy.dit,
                            &text,
                            negative.as_ref(),
                            reference_tokens.as_ref(),
                            &params,
                            seed,
                            &req.cancel,
                            |step| {
                                on_progress(Progress::Step {
                                    current: done + step as u32,
                                    total,
                                })
                            },
                        )?);
                    }
                    Ok(())
                })?;
                on_progress(Progress::Decoding);
                if req.cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                let (h, w) = params.latent_shape()?;
                let images = decode_batch(&tokens, &req.cancel, |t| {
                    let image = crate::pipeline::decode_tokens_with_tiling(
                        &heavy.ae,
                        t,
                        h,
                        w,
                        mem_opts.decode_tiling.as_ref(),
                        Some(&req.cancel),
                    )?;
                    match prepared.as_ref() {
                        Some(p) => Ok(references::crop_output(image, &p.output)?),
                        None => Ok(image),
                    }
                })?;
                mlx_rs::memory::clear_cache();
                Ok(images)
            },
        )?
        };
        let resolved_steps = req.steps.unwrap_or(if self.config.dit.flow_map {
            self.config.sampler.steps
        } else {
            gen_core_flux3::BASE_DEFAULT_STEPS
        });
        let pag_report = self
            .descriptor
            .capabilities
            .resolve_pag(self.descriptor.id, req)?
            .map(|p| p.execution_report(resolved_steps));
        let nag_report = self
            .descriptor
            .capabilities
            .resolve_nag(req)?
            .map(|nag| nag.execution_report(resolved_steps));
        checked_completion(
            &req.cancel,
            GenerationReport {
                output: Some(GenerationOutput::Images(images)),
                artifacts: None,
                warnings: Vec::new(),
                prefix_kv_cache: None,
                pag: pag_report,
                nag: nag_report,
                low_res_start: None,
                edit_regions: Vec::new(),
                chained_denoise: None,
                step_cache: None,
                adapter_apply_reports: Vec::new(),
                family_report: None,
            },
        )
    }

    fn validate_impl(&self, req: &GenerationRequest) -> Result<()> {
        references::validate_request_with_resolved_output(
            &self.descriptor.capabilities,
            self.descriptor.id,
            req,
        )?;
        validate_generation_request(self.descriptor.id, req, &self.config)?;
        crate::memory_strategy::resolve_request_memory_options(
            self.descriptor.id,
            req,
            !self.spec.adapters.is_empty(),
        )?;
        Ok(())
    }
}

#[cfg(test)]
fn refuse_unhonored_memory(req: &GenerationRequest) -> Result<()> {
    crate::memory_strategy::resolve_request_memory_options(MODEL_ID, req, false)
        .map(|_| ())
        .map_err(Into::into)
}

impl Generator for Flux3Klein {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    /// The registered contract, priced from the loaded resources: the same one
    /// [`crate::memory_strategy::MEMORY_REGISTRATION`] builds for this spec.
    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        crate::memory_strategy::safety_check(&self.spec, &self.memory_strategy, context)
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        crate::memory_strategy::prepare_execution(&self.spec, &self.memory_strategy, context)
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        self.validate_impl(req).map_err(Into::into)
    }

    /// Priced at the reference plan [`Self::generate`] renders: its resolved canvas and exact
    /// packed reference rows, not `req.width x req.height` with one canvas per reference.
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        gen_core_flux3::nag::request_nag_workspace_bytes(&self.descriptor.capabilities, req)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        mlx_gen::image_execution::without_capture(|| self.generate_observed(req, on_progress))
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationReport> {
        mlx_gen::image_execution::without_capture(|| {
            self.generate_with_report_observed(req, on_progress)
        })
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        _observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
            let _ = gen_core_flux3::references::ReferenceExecutionPlan::new(exec.geometry)
                .validate_admitted_request(req)?;
        }
        mlx_gen::image_execution::complete_image_report_attempt(
            self.descriptor(),
            &req.cancel,
            || {
                mlx_gen::image_execution::policy_debug(
                    "Flux3Klein.loaded_sequential_residency",
                    &self.residency.is_sequential(),
                );
                mlx_gen::image_execution::policy_debug(
                    "Flux3Klein.load_precision_policy",
                    &self.spec.precision,
                );
                mlx_gen::image_execution::policy_debug(
                    "Flux3Klein.load_quantization_policy",
                    &self.spec.quantize,
                );
                mlx_gen::image_execution::applied_adapter_controls(
                    "Flux3Klein.applied_adapter_controls",
                    &self.spec.adapters,
                );
                let mut progress =
                    |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
                self.generate_with_report_observed_with_execution(req, execution, &mut progress)
            },
        )
    }
}

impl Flux3Klein {
    fn generate_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let report = self.generate_impl(req, on_progress)?;
        report
            .output
            .ok_or_else(|| gen_core::Error::Msg("flux3: the render produced no output".into()))
    }
    fn generate_with_report_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationReport> {
        self.generate_with_report_observed_with_execution(req, None, on_progress)
    }
    fn generate_with_report_observed_with_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationReport> {
        let mut report = self.generate_impl_with_execution(req, execution, on_progress)?;
        report.adapter_apply_reports = self.adapter_reports.clone();
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hosted-only (MLX does not build on Windows); the twin of the Candle generator test. Evidence
    /// for the `Sequential` PUP `PrecomputedThenEvicted` charge in `memory_strategy`. Mutations:
    /// load the VLM eagerly at generator load, keep it after a bounded request, or skip the
    /// bypass eviction of a resident owner.
    /// Hosted-only: the twin of the Candle GGML end-to-end test. A converted MLX affine package
    /// loads ONLY as its exact tier with its external encoder/AE verified where they are read, and
    /// renders through `quantized_matmul` close to the dense package at the same settings.
    #[test]
    fn converted_affine_package_loads_only_as_its_exact_tier_and_renders_close_to_dense() {
        use gen_core_flux3::native_convert::{convert_affine, ConversionSource};
        use gen_core_flux3::{AUTOENCODER_COMPONENT, TEXT_ENCODER_COMPONENT};
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-snapshot");
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("source");
        std::fs::create_dir_all(root.join("text_encoder")).unwrap();
        for entry in ["config.json", "model.safetensors", "ae.safetensors"] {
            std::fs::copy(fixtures.join(entry), root.join(entry)).unwrap();
        }
        for entry in std::fs::read_dir(fixtures.join("text_encoder")).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(
                entry.path(),
                root.join("text_encoder").join(entry.file_name()),
            )
            .unwrap();
        }
        std::fs::write(root.join("LICENSE.md"), b"license").unwrap();
        std::fs::write(root.join("NOTICE.md"), b"notice").unwrap();
        let source = ConversionSource {
            root: root.clone(),
            repository: gen_core_flux3::DISTILLED_WEIGHTS_REPO.into(),
            revision: gen_core_flux3::DISTILLED_WEIGHTS_REVISION.into(),
        };
        let render = |model: &Flux3Klein| -> Vec<u8> {
            let req = GenerationRequest {
                prompt: "a red fox in the snow".into(),
                width: 64,
                height: 64,
                steps: Some(2),
                seed: Some(7),
                ..Default::default()
            };
            match model.generate_impl(&req, &mut |_| {}).unwrap().output {
                Some(GenerationOutput::Images(images)) => images[0].pixels.clone(),
                other => panic!("expected an image, got {other:?}"),
            }
        };
        let dense = load_model(
            &LoadSpec::new(gen_core::WeightsSource::Dir(root.clone())),
            false,
        )
        .unwrap();
        let dense_pixels = render(&dense);
        let spec = |out: &Path, quant: Option<gen_core::Quant>| {
            let mut spec = LoadSpec::new(gen_core::WeightsSource::Dir(out.to_path_buf()));
            spec.quantize = quant;
            spec.components.insert(
                TEXT_ENCODER_COMPONENT.into(),
                gen_core::WeightsSource::Dir(root.join("text_encoder")),
            );
            spec.components.insert(
                AUTOENCODER_COMPONENT.into(),
                gen_core::WeightsSource::File(root.join("ae.safetensors")),
            );
            spec
        };
        for (bits, quant) in [(8, gen_core::Quant::Q8), (4, gen_core::Quant::Q4)] {
            let out = dir.path().join(format!("q{bits}"));
            convert_affine(&source, bits, 64, &out, &gen_core::CancelFlag::new()).unwrap();
            let model = load_model(&spec(&out, Some(quant)), false).unwrap();
            let pixels = render(&model);
            assert_ne!(
                pixels, dense_pixels,
                "q{bits}: the packed matmul must actually run"
            );
            let diff = pixels
                .iter()
                .zip(&dense_pixels)
                .map(|(a, b)| (*a as f64 - *b as f64).abs())
                .sum::<f64>()
                / pixels.len() as f64;
            assert!(
                diff < if bits == 8 { 12.0 } else { 32.0 },
                "q{bits}: {diff}"
            );
            assert!(load_model(&spec(&out, None), false).is_err());
        }
    }

    #[test]
    fn actual_generator_lazy_pup_bypass_and_exclusive_ownership_are_honest() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        for policy in [
            gen_core::OffloadPolicy::Resident,
            gen_core::OffloadPolicy::Sequential,
        ] {
            let mut spec =
                LoadSpec::new(gen_core::WeightsSource::Dir(fixtures.join("tiny-snapshot")))
                    .with_offload_policy(policy);
            spec.precision = Precision::Fp32;
            spec.components.insert(
                gen_core_flux3::pup::UPSAMPLER_COMPONENT.into(),
                gen_core::WeightsSource::Dir(fixtures.join("tiny-pup-snapshot")),
            );
            let model = load_model(&spec, false).unwrap();
            assert!(
                !model.upsampler.is_loaded().unwrap(),
                "loading the image generator must not load an unused VLM"
            );
            let mut req = GenerationRequest {
                prompt: "a red bicycle leaning against a brick wall".into(),
                width: 80,
                height: 64,
                steps: Some(1),
                seed: Some(17),
                ..Default::default()
            };
            model.generate_impl(&req, &mut |_| {}).unwrap();
            assert!(
                !model.upsampler.is_loaded().unwrap(),
                "bypass must not secretly load PUP"
            );
            req.enhance_prompt = true;
            req.enhance_max_tokens = Some(12);
            model.generate_impl(&req, &mut |_| {}).unwrap();
            assert_eq!(
                model.upsampler.is_loaded().unwrap(),
                policy == gen_core::OffloadPolicy::Resident
            );
            if policy == gen_core::OffloadPolicy::Sequential {
                assert!(model
                    .residency
                    .with_resident_parts(|_, _| ())
                    .unwrap()
                    .is_none());
            }
            req.enhance_prompt = false;
            req.enhance_max_tokens = None;
            model.generate_impl(&req, &mut |_| {}).unwrap();
            assert!(
                !model.upsampler.is_loaded().unwrap(),
                "bypass must evict a prior resident PUP owner"
            );
        }
    }

    /// Hosted-only here (MLX does not build on Windows). Mutations: remove the per-item guard
    /// (second decode runs), remove final guard (last decode publishes), or remove completion guard.
    #[test]
    fn late_decode_cancellation_never_returns_partial_or_completed_output() {
        let cancel = gen_core::CancelFlag::new();
        let mut calls = 0;
        let output = decode_batch(&[1u8, 2], &cancel, |token| {
            calls += 1;
            cancel.cancel();
            Ok(*token)
        });
        assert!(matches!(output, Err(Error::Canceled)));
        assert_eq!(calls, 1);
        let cancel = gen_core::CancelFlag::new();
        let output = decode_batch(&[1u8], &cancel, |token| {
            cancel.cancel();
            Ok(*token)
        });
        assert!(matches!(output, Err(Error::Canceled)));
        let cancel = gen_core::CancelFlag::new();
        cancel.cancel();
        assert!(matches!(
            checked_completion(&cancel, vec![1u8]),
            Err(Error::Canceled)
        ));
        let cancel = gen_core::CancelFlag::new();
        assert_eq!(
            decode_batch(&[1u8, 2], &cancel, |token| Ok(*token * 2)).unwrap(),
            [2, 4]
        );
    }

    #[test]
    fn decode_primary_error_is_preserved_when_cancellation_arrives_with_it() {
        let cancel = gen_core::CancelFlag::new();
        let output = decode_batch(&[1u8], &cancel, |_| {
            cancel.cancel();
            Err::<u8, _>(Error::Msg("primary decode error".into()))
        });
        assert!(matches!(output, Err(Error::Msg(message)) if message == "primary decode error"));
    }
    use mlx_gen::WeightsSource;

    #[test]
    fn descriptor_is_a_flow_map_and_honest() {
        let d = descriptor();
        assert_eq!(d.id, "flux3_klein");
        assert_eq!(d.family, "flux3");
        assert_eq!(d.backend, "mlx");
        assert!(d.denoiser_output_latent_space.is_none());
        assert_eq!(d.capabilities.samplers, ["euler"]);
        assert!(d.capabilities.schedulers.is_empty());
        assert!(!d.capabilities.supports_guidance);
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_true_cfg);
        assert!(d.capabilities.supports_lora && !d.capabilities.supports_lokr);
        assert!(!d.capabilities.supports_preview);
        assert!(d.required_components.is_empty());
        assert_eq!(
            d.capabilities.size_floor,
            SizeFloor::RangeCheckedOnGrid { multiple: 16 }
        );
        assert_eq!(
            (d.capabilities.min_size, d.capabilities.max_size),
            (64, 4096)
        );
    }

    #[test]
    fn unsupported_spec_fields_are_typed_refusals() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/flux3-not-on-disk".into()));
        // q4/q8 are real MLX affine tiers now (sc-26241); a format with no MLX kernel is the
        // typed `quantize` refusal, before any package is read.
        spec.quantize = Some(mlx_gen::Quant::Nvfp4);
        match load(&spec) {
            Err(Error::Unsupported(m)) => assert!(m.contains("quantize"), "{m}"),
            other => panic!("expected a typed refusal, got {:?}", other.err()),
        }
    }

    /// *Mutation that reds this:* dropping either arm of the `||` in `stage_residency_for`.
    #[test]
    fn stage_residency_is_the_request_selection_or_the_sequential_policy() {
        use mlx_gen::gen_core::{GenerationMemory, OffloadPolicy};
        let resident = LoadSpec::new(WeightsSource::Dir("/flux3-not-on-disk".into()));
        let sequential = resident
            .clone()
            .with_offload_policy(OffloadPolicy::Sequential);
        let plain = GenerationRequest::default();
        let staged = GenerationRequest {
            memory: Some(GenerationMemory {
                stage_residency: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(!stage_residency_for(&resident, &plain));
        assert!(stage_residency_for(&resident, &staged));
        assert!(stage_residency_for(&sequential, &plain));
    }

    /// *Mutation that reds this:* removing any row of `refuse_unhonored_memory`'s table.
    #[test]
    fn unhonoured_memory_controls_are_typed_refusals() {
        use mlx_gen::gen_core::GenerationMemory;
        let with = |memory: GenerationMemory| GenerationRequest {
            memory: Some(memory),
            ..Default::default()
        };
        refuse_unhonored_memory(&GenerationRequest::default()).unwrap();
        refuse_unhonored_memory(&with(GenerationMemory {
            stage_residency: true,
            ..Default::default()
        }))
        .unwrap();
        for (control, memory) in [
            (
                "tile_vae_decode",
                GenerationMemory {
                    tile_vae_decode: false,
                    decode_tile_edge: Some(512),
                    ..Default::default()
                },
            ),
            (
                "chunk_attention",
                GenerationMemory {
                    chunk_attention: false,
                    attention_chunk_size: Some(1 << 26),
                    ..Default::default()
                },
            ),
            (
                "stream_transformer_blocks",
                GenerationMemory {
                    stream_transformer_blocks: false,
                    transformer_window_size: Some(1),
                    ..Default::default()
                },
            ),
        ] {
            match refuse_unhonored_memory(&with(memory)) {
                Err(Error::Unsupported(message)) => {
                    assert!(message.contains(control), "{message}")
                }
                other => panic!("{control}: expected a typed refusal, got {other:?}"),
            }
        }
        for memory in [
            GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(512),
                decode_overlap: Some(128),
                ..Default::default()
            },
            GenerationMemory {
                chunk_attention: true,
                attention_chunk_size: Some(1 << 26),
                ..Default::default()
            },
            GenerationMemory {
                stage_residency: true,
                stream_transformer_blocks: true,
                transformer_window_size: Some(1),
                ..Default::default()
            },
        ] {
            refuse_unhonored_memory(&with(memory))
                .expect("honoured OPT-12 memory control must be accepted");
        }
    }

    #[test]
    fn a_missing_package_is_a_load_error_naming_the_config() {
        let dir = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()));
        let err = load(&spec).err().expect("an empty package must fail");
        assert!(err.to_string().contains("config.json"), "{err}");
    }

    /// The native DiT is a frozen SINGLE file. An index-only snapshot (no root
    /// `model.safetensors`, a root `model.safetensors.index.json` over an otherwise valid shard)
    /// is refused by both routes under both policies with EXACTLY the resolver's typed reason —
    /// before any text-encoder / autoencoder resolution (the package has neither, so reaching
    /// them would be a different error) and before any device work. No shard is ever loaded.
    #[test]
    fn index_only_package_is_the_resolvers_typed_layout_refusal_on_both_routes() {
        use gen_core::OffloadPolicy;
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        for (fixture, route_load, route_id) in [
            (
                "tiny-snapshot",
                load as fn(&LoadSpec) -> Result<Box<dyn Generator>>,
                MODEL_ID,
            ),
            (
                "tiny-base-snapshot",
                load_base,
                gen_core::flux3::BASE_MODEL_ID,
            ),
        ] {
            let source = fixtures.join(fixture);
            let dir = tempfile::tempdir().unwrap();
            std::fs::copy(source.join("config.json"), dir.path().join("config.json")).unwrap();
            let shard = "model-00001-of-00001.safetensors";
            std::fs::copy(source.join("model.safetensors"), dir.path().join(shard)).unwrap();
            let weight_map: serde_json::Map<String, serde_json::Value> =
                gen_core::weightsmeta::safetensors_path_tensor_headers(
                    source.join("model.safetensors"),
                )
                .unwrap()
                .into_iter()
                .map(|h| (h.name, serde_json::Value::from(shard)))
                .collect();
            std::fs::write(
                dir.path().join("model.safetensors.index.json"),
                serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
            )
            .unwrap();
            assert!(!dir.path().join("model.safetensors").exists());

            let resolver = gen_core_flux3::resolve_checkpoint(dir.path())
                .expect_err("an index-only native DiT is not a supported checkpoint layout");
            assert!(
                matches!(resolver, gen_core::Error::Unsupported(_)),
                "{resolver:?}"
            );
            assert!(
                resolver
                    .to_string()
                    .contains("unsupported checkpoint layout"),
                "{resolver}"
            );
            let expected = Error::from(resolver).to_string();
            for policy in [OffloadPolicy::Resident, OffloadPolicy::Sequential] {
                let spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()))
                    .with_offload_policy(policy);
                let err = route_load(&spec)
                    .err()
                    .expect("an index-only package must not load");
                assert!(
                    matches!(err, Error::Unsupported(_)),
                    "{route_id} {policy:?}: {err:?}"
                );
                assert_eq!(err.to_string(), expected, "{route_id} {policy:?}");
                let contract = crate::memory_strategy::memory_strategy_contract(route_id, &spec)
                    .expect_err("no memory contract for an index-only package");
                assert_eq!(
                    Error::from(contract).to_string(),
                    expected,
                    "{route_id} {policy:?}"
                );
            }
        }
    }

    #[test]
    fn descriptors_advertise_flux3_nag_on_both_routes() {
        for (desc, flow_map) in [(descriptor(), true), (descriptor_base(), false)] {
            assert_eq!(
                desc.capabilities.nag,
                Some(gen_core_flux3::flux3_nag_capability(flow_map)),
                "{}",
                desc.id
            );
        }
        let nag = gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let req = |guidance: Option<f32>| GenerationRequest {
            prompt: "a fox".into(),
            width: 512,
            height: 512,
            guidance,
            features: gen_core::FeatureParams {
                nag: Some(nag.clone()),
                ..Default::default()
            },
            ..Default::default()
        };
        // The flow map runs NAG as is; base needs CFG off.
        assert!(descriptor()
            .capabilities
            .resolve_nag(&req(None))
            .unwrap()
            .is_some());
        let base = descriptor_base();
        assert!(base.capabilities.resolve_nag(&req(None)).is_err());
        assert!(base
            .capabilities
            .resolve_nag(&req(Some(1.0)))
            .unwrap()
            .is_some());
    }

    /// The route's NAG price is the shared FLUX 3 law over its own declared capability: the
    /// reference plan's packed rows (a 2048x2048 reference on a 512x512 output packs 16384, not
    /// the default's 1024) and nothing when NAG is inactive. `Generator::request_nag_workspace_bytes`
    /// is exactly this call on the loaded descriptor; no generator is constructible weight-free.
    #[test]
    fn route_nag_price_follows_the_reference_plan() {
        for (desc, guidance) in [(descriptor(), None), (descriptor_base(), Some(1.0))] {
            let mut req = GenerationRequest {
                prompt: "a fox".into(),
                width: 512,
                height: 512,
                guidance,
                conditioning: vec![gen_core::Conditioning::Reference {
                    image: gen_core::Image {
                        width: 2048,
                        height: 2048,
                        pixels: vec![0; 2048 * 2048 * 3],
                    },
                    strength: None,
                }],
                features: gen_core::FeatureParams {
                    nag: Some(gen_core::NagConfig {
                        negative_prompt: "blurry".into(),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
            let caps = &desc.capabilities;
            let price = gen_core_flux3::nag::request_nag_workspace_bytes(caps, &req)
                .unwrap()
                .unwrap();
            let exact = gen_core::nag_request_workspace_bytes(
                caps,
                &req,
                gen_core::NagRequestShape::of(&req)
                    .with_canvas(512, 512)
                    .with_reference_tokens(128 * 128),
            )
            .unwrap()
            .unwrap();
            let default = gen_core::nag_request_workspace_bytes(
                caps,
                &req,
                gen_core::NagRequestShape::of(&req),
            )
            .unwrap()
            .unwrap();
            assert_eq!(price, exact, "{}", desc.id);
            assert!(price > default, "{}: {price} <= {default}", desc.id);
            req.features.nag = None;
            assert_eq!(
                gen_core_flux3::nag::request_nag_workspace_bytes(caps, &req).unwrap(),
                None,
                "{}",
                desc.id
            );
        }
    }
}
