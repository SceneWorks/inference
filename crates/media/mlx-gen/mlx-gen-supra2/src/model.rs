//! The registered Supra2-IMG generator: load the converted bundle + pinned Flan-T5 + SD VAE, then run
//! upstream's `generate()` — tokenize/truncate/mask, encode, stored-or-fallback unconditional
//! context, CFG-or-plain Euler flow integration, VAE decode, `save_image` quantization.

use std::ops::Deref;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use crate::sampling::{self, ContextBatch};
use gen_core_checkpoint::{
    supra2 as s2,
    supra2::{
        image_seed, initial_noise, quantize_rgb, BundleCheck, Supra2Bundle, Supra2Config,
        Supra2Resolved, Supra2Tokenizer, PROVIDER_ID, TEXT_ENCODER_COMPONENT, VAE_COMPONENT,
    },
};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::gen_core::{
    self, GenerationReport, LoadShape, MemoryAssetFacts, MemoryProviderContract, MemoryRunContext,
    MemorySafetyDecision, Modality, PerComponentBytes, SizeFloor,
};
use mlx_gen::towers::t5::{T5Geometry, T5TextEncoder};
use mlx_gen::weights::Weights;
use mlx_gen::{
    CancelFlag, Error, GenerationOutput, GenerationRequest, Generator, Image, LoadSpec,
    ModelDescriptor, OffloadPolicy, Precision, Progress, Result, WeightsSource,
};
use mlx_gen_sdxl::config::VaeConfig;
use mlx_gen_sdxl::vae::Autoencoder;
use mlx_rs::Array;

use crate::dit::SupraDit;
use crate::memory_strategy;

/// Primary typed route declaration for Supra2-IMG (`REG-1`, `AP5`).
pub(crate) fn route_supra2() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: PROVIDER_ID,
        family: s2::FAMILY,
        backend: "mlx",
        modality: Modality::Image,
        mac_only: true,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new(
                    "flan_t5_base",
                    Some(s2::MAX_PROMPT_TOKENS),
                )],
                max_prompt_tokens: Some(s2::MAX_PROMPT_TOKENS),
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: Vec::new(),
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: false,
                modules: Vec::new(),
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: vec![s2::SAMPLER],
                schedulers: vec![s2::SCHEDULER],
                guidance_methods: vec!["cfg"],
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("supra2_dit").with_nag(supra2_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("sd_vae_ft_mse"),
                // The SD VAE's 4-channel f8 latent, scaled by 0.18215 — the SD-VAE space
                // `SVD_LATENT_SPACE` names.
                output_latent_space: Some(&gen_core::SVD_LATENT_SPACE),
                tiling_law: Some(&gen_core::KL2D_SDXL_TILING_LAW),
                pixel_stride: Some(8),
                token_width: None,
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            adapters: gen_core::AdapterSurface::unsupported(),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["flan_t5_base"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["supra2_dit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["sd_vae_ft_mse"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::supra2_memory_contract_spec()),
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[],
                component_precision_floors: &[],
                required_components: &[TEXT_ENCODER_COMPONENT, VAE_COMPONENT],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::supra2_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: s2::IMAGE_SIZE,
            max_size: s2::IMAGE_SIZE,
            size_floor: SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: s2::MAX_IMAGES,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(s2::DEFAULT_STEPS),
            guidance: Some(s2::DEFAULT_GUIDANCE),
            sampler: Some(s2::SAMPLER),
            schedule: Some(s2::SCHEDULER),
            shift: None,
            strength: None,
            dimensions: Some((s2::IMAGE_SIZE, s2::IMAGE_SIZE)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_footprint(footprint)
            .with_memory_registration(MEMORY)
            .with_memory_execution_registration(memory_strategy::memory_execution())
            .with_memory_runtime_facts(memory_strategy::runtime_facts),
    }
}

/// Extra activation geometry of NAG on the Supra2 DiT text cross-attention: the 576-wide trunk
/// with its 2304-wide MLP, the 128-token, 768-wide Flan-T5 context, and one token per 16 pixels
/// (VAE ×8, patch 2). Mirrors `candle-gen-supra2`.
pub const SUPRA2_NAG_WORKSPACE: gen_core::NagWorkspace = gen_core::NagWorkspace {
    hidden_size: 576,
    intermediate_size: 2304,
    text_embedding_width: 768,
    max_text_tokens: s2::MAX_PROMPT_TOKENS,
    max_edit_text_tokens: s2::MAX_PROMPT_TOKENS,
    activation_element_bytes: 4,
    image_patch_edge: 16,
};

/// NAG on Supra2: classifier-free guidance (default 3.0) must be off (1.0).
pub fn supra2_nag_capability() -> gen_core::NagCapability {
    gen_core::NagCapability::new(s2::DEFAULT_GUIDANCE, 1.0).with_workspace(SUPRA2_NAG_WORKSPACE)
}

/// The weights-free descriptor.
pub fn descriptor() -> ModelDescriptor {
    route_supra2().compute_descriptor()
}

/// The resolved component directories of one load (backend-neutral; shared with the Candle port).
pub use gen_core_checkpoint::supra2::Supra2Sources;

fn vae_config() -> VaeConfig {
    VaeConfig {
        scaling_factor: s2::VAE_SCALE,
        ..VaeConfig::sdxl_base()
    }
}

/// sd-vae-ft-mse predates diffusers' attention rename: map its legacy mid-block attention keys
/// (`query`/`key`/`value`/`proj_attn`) onto the `to_q`/`to_k`/`to_v`/`to_out.0` layout the shared
/// AutoencoderKL reads. Newer-layout files pass through unchanged.
pub(crate) fn rename_legacy_vae_attention(w: &mut Weights) {
    let renames: Vec<(String, String)> = w
        .keys()
        .filter(|k| k.contains(".attentions."))
        .filter_map(|k| {
            [
                (".query.", ".to_q."),
                (".key.", ".to_k."),
                (".value.", ".to_v."),
                (".proj_attn.", ".to_out.0."),
            ]
            .iter()
            .find(|(from, _)| k.contains(from))
            .map(|(from, to)| (k.to_string(), k.replace(from, to)))
        })
        .collect();
    for (from, to) in renames {
        if let Some(t) = w.remove(&from) {
            w.insert(to, t);
        }
    }
}

/// Load the shared AutoencoderKL from an sd-vae-ft-mse snapshot, f32.
pub fn load_vae(dir: &Path) -> Result<Autoencoder> {
    let path = dir.join("diffusion_pytorch_model.safetensors");
    let plan = crate::weight_plan::supra2_vae_plan();
    let cancel = CancelFlag::new();
    let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "vae",
        &WeightsSource::File(path.clone()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_file(&path),
        |_compiled, mut w| {
            rename_legacy_vae_attention(&mut w);
            w.cast_all(mlx_rs::Dtype::Float32)?;
            Ok(w)
        },
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let vae = Autoencoder::from_weights(&w, &vae_config())?;
            w.materialize_accessed()?;
            let unused = w.unused_keys();
            if !unused.is_empty() {
                return Err(Error::Unsupported(format!(
                    "supra2: unconsumed VAE tensors {unused:?}"
                )));
            }
            Ok(vae)
        },
        |_compiled, vae| Ok(vae),
        |vae, _receipt| Ok(vae),
    )
}

/// Load the Flan-T5-Base encoder (12 blocks × 12 heads), f32.
pub fn load_text_encoder(dir: &Path) -> Result<T5TextEncoder> {
    let path = dir.join("model.safetensors");
    let plan = crate::weight_plan::supra2_text_encoder_plan();
    let cancel = CancelFlag::new();
    let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "text_encoder",
        &WeightsSource::File(path.clone()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_file(&path),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let t5 = T5TextEncoder::from_weights_with_geometry(
                &w,
                "",
                // Affine group size is only read for packed checkpoints; Flan-T5 loads dense f32.
                64,
                T5Geometry {
                    blocks: s2::T5_LAYERS,
                    heads: s2::T5_HEADS as i32,
                },
            )?;
            w.materialize_accessed()?;
            Ok(t5)
        },
        |_compiled, t5| Ok(t5),
        |t5, _receipt| Ok(t5),
    )
}

/// Load the converted denoiser, verifying the exact tensor inventory.
pub fn load_denoiser(bundle: &Supra2Bundle) -> Result<SupraDit> {
    let path = bundle.denoiser_path();
    let plan = crate::weight_plan::supra2_transformer_plan();
    let cancel = CancelFlag::new();
    let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "transformer",
        &WeightsSource::File(path.clone()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_file(&path),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let dit = SupraDit::from_weights(&w, &bundle.manifest.config)?;
            w.materialize_accessed()?;
            Ok(dit)
        },
        |_compiled, dit| Ok(dit),
        |dit, _receipt| Ok(dit),
    )
}

/// Host text conditioning for one prompt: `[1, ctx_len, ctx_dim]` f32 + its 0/1 mask.
#[derive(Clone)]
pub struct TextConditioning {
    pub context: Array,
    pub mask: Vec<f32>,
}

/// The denoised result of one request.
pub struct Supra2Output {
    /// Final latents `[count, C, S, S]` (row-major f32, before VAE scaling).
    pub latents: Vec<f32>,
    pub images: Vec<Image>,
    /// Untruncated prompt token count and whether truncation to `ctx_len` happened.
    pub prompt_tokens: usize,
    pub truncated: bool,
    /// Whether CFG used the checkpoint-stored unconditional embedding (`false` ⇒ fallback or no CFG).
    pub used_stored_unconditional: bool,
}

fn check(cancel: &CancelFlag) -> Result<()> {
    if cancel.is_cancelled() {
        Err(Error::Canceled)
    } else {
        Ok(())
    }
}

struct ResidentSupra2 {
    text_encoder: T5TextEncoder,
    dit: SupraDit,
    vae: Autoencoder,
}

/// Guard referencing a warm resident Supra2 component.
pub struct ResidentRef<'a, T> {
    guard: MutexGuard<'a, Option<ResidentSupra2>>,
    project: fn(&ResidentSupra2) -> &T,
}

impl<T> Deref for ResidentRef<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        (self.project)(
            self.guard
                .as_ref()
                .expect("supra2: resident component is not loaded"),
        )
    }
}

/// Native Supra2-IMG generator.
pub struct Supra2Image {
    descriptor: ModelDescriptor,
    spec: LoadSpec,
    config: Supra2Config,
    tokenizer: Supra2Tokenizer,
    sources: Option<Supra2Sources>,
    resident: Mutex<Option<ResidentSupra2>>,
    stored_unconditional: Option<TextConditioning>,
    memory: MemoryProviderContract,
}

/// Registry load entry point.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    Ok(Box::new(Supra2Image::load(spec)?))
}

impl Supra2Image {
    /// Load Supra2-IMG in Resident or Sequential (staged/deferred-streamed) mode.
    pub fn load(spec: &LoadSpec) -> Result<Self> {
        if spec.precision != Precision::Bf16
            || spec.quantize.is_some()
            || !spec.adapters.is_empty()
            || spec.control.is_some()
            || spec.pid.is_some()
        {
            return Err(Error::Unsupported(format!(
                "{PROVIDER_ID}: only dense f32 checkpoint loads are supported (no quantization, \
                 adapters, controls, or PiD)"
            )));
        }
        let sources = Supra2Sources::resolve(spec)?;
        let memory = memory_strategy::contract_for(spec, &sources)?;
        let tokenizer = Supra2Tokenizer::from_dir(&sources.text_encoder)?;
        let stored_unconditional = match sources.bundle.conditioning_path() {
            Some(path) => {
                let w = Weights::from_file(&path)?;
                let cfg = &sources.bundle.manifest.config;
                let text = w.require("uncond_text")?.clone();
                let mask = mlx_gen::array::contiguous(
                    &w.require("uncond_mask")?.as_dtype(mlx_rs::Dtype::Float32)?,
                )?;
                MlxExecPolicy::new().materialize_all([&text, &mask])?;
                Some(TextConditioning {
                    context: text.reshape(&[1, cfg.ctx_len as i32, cfg.ctx_dim as i32])?,
                    mask: mask.as_slice::<f32>().to_vec(),
                })
            }
            None => None,
        };
        let resident = if spec.offload_policy == OffloadPolicy::Resident
            && spec.load_shape == LoadShape::EagerMaterialization
        {
            let text_encoder = load_text_encoder(&sources.text_encoder)?;
            let dit = load_denoiser(&sources.bundle)?;
            let vae = load_vae(&sources.vae)?;
            Some(ResidentSupra2 {
                text_encoder,
                dit,
                vae,
            })
        } else {
            None
        };
        let config = sources.bundle.manifest.config;
        Ok(Self {
            descriptor: descriptor(),
            spec: spec.clone(),
            config,
            tokenizer,
            sources: Some(sources),
            resident: Mutex::new(resident),
            stored_unconditional,
            memory,
        })
    }

    /// **Test seam** — assemble a generator from already-built parts on a non-published
    /// `config` (the crate's tiny random-weight `tests/`). The registered provider never reaches
    /// it: [`load`] builds only through [`Supra2Image::load`], which reads a pinned bundle. The
    /// memory contract carries the geometry and no byte facts.
    #[doc(hidden)]
    pub fn from_parts(
        config: Supra2Config,
        tokenizer: Supra2Tokenizer,
        text_encoder: T5TextEncoder,
        dit: SupraDit,
        vae: Autoencoder,
        stored_unconditional: Option<TextConditioning>,
    ) -> Self {
        Self {
            descriptor: descriptor(),
            spec: LoadSpec::new(WeightsSource::Dir(std::path::PathBuf::new())),
            config,
            tokenizer,
            sources: None,
            resident: Mutex::new(Some(ResidentSupra2 {
                text_encoder,
                dit,
                vae,
            })),
            stored_unconditional,
            memory: memory_strategy::contract_with_facts(&config, MemoryAssetFacts::default()),
        }
    }

    /// **Test seam** — drop the checkpoint-stored unconditional conditioning so CFG takes
    /// upstream's empty-string fallback on the real checkpoint (`tests/real_weights.rs`). Not
    /// reachable from the registered provider, whose pinned bundle always stores one.
    #[doc(hidden)]
    pub fn without_stored_unconditional(mut self) -> Self {
        self.stored_unconditional = None;
        self
    }

    pub fn config(&self) -> &Supra2Config {
        &self.config
    }

    fn ensure_resident(&self) -> Result<MutexGuard<'_, Option<ResidentSupra2>>> {
        let mut guard = self
            .resident
            .lock()
            .map_err(|_| Error::Msg("supra2: resident lock poisoned".into()))?;
        if guard.is_none() {
            let sources = self.sources.as_ref().ok_or_else(|| {
                Error::Unsupported("supra2: resident components unavailable without sources".into())
            })?;
            let text_encoder = load_text_encoder(&sources.text_encoder)?;
            let dit = if self.spec.load_shape == LoadShape::DeferredMaterialization {
                SupraDit::load_streamed(
                    &sources.bundle.denoiser_path(),
                    &self.config,
                    memory_strategy::TRANSFORMER_WINDOW_SIZE as usize,
                )?
            } else {
                load_denoiser(&sources.bundle)?
            };
            let vae = load_vae(&sources.vae)?;
            *guard = Some(ResidentSupra2 {
                text_encoder,
                dit,
                vae,
            });
        }
        Ok(guard)
    }

    fn evict_resident_and_clear_cache(&self) -> Result<()> {
        let evicted = {
            let mut guard = self
                .resident
                .lock()
                .map_err(|_| Error::Msg("supra2: resident lock poisoned".into()))?;
            guard.take()
        };
        if evicted.is_some() {
            drop(evicted);
            mlx_rs::memory::clear_cache();
        }
        Ok(())
    }

    pub fn denoiser(&self) -> ResidentRef<'_, SupraDit> {
        let guard = self
            .ensure_resident()
            .expect("supra2: denoiser() requires resident weights");
        ResidentRef {
            guard,
            project: |r| &r.dit,
        }
    }

    pub fn vae(&self) -> ResidentRef<'_, Autoencoder> {
        let guard = self
            .ensure_resident()
            .expect("supra2: vae() requires resident weights");
        ResidentRef {
            guard,
            project: |r| &r.vae,
        }
    }

    /// The checkpoint-stored unconditional conditioning, when the bundle has one.
    pub fn stored_unconditional(&self) -> Option<&TextConditioning> {
        self.stored_unconditional.as_ref()
    }

    /// The NAG negative prompt encoded by the same Flan-T5 pass as the prompt, with its additive
    /// key mask. `None` without active NAG.
    fn encode_nag(
        &self,
        t5: &T5TextEncoder,
        nag: Option<&gen_core::NagConfig>,
    ) -> Result<Option<crate::dit::Supra2Nag>> {
        let Some(config) = nag else {
            return Ok(None);
        };
        let (text, _) = self.encode_prompt_with(t5, &config.negative_prompt)?;
        let mask = SupraDit::additive_mask(&text.mask, 1, text.mask.len())?;
        Ok(Some(crate::dit::Supra2Nag::new(
            text.context,
            mask,
            config.clone(),
        )))
    }

    fn encode_prompt_with(
        &self,
        t5: &T5TextEncoder,
        prompt: &str,
    ) -> Result<(TextConditioning, s2::Supra2Tokens)> {
        let ctx_len = self.config().ctx_len;
        let tokens = self.tokenizer.encode(prompt, ctx_len)?;
        let ids = Array::from_slice(&tokens.ids, &[1, ctx_len as i32]);
        let additive: Vec<f32> = tokens
            .mask
            .iter()
            .map(|&m| if m == 1 { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        let mask = Array::from_slice(&additive, &[1, 1, 1, ctx_len as i32]);
        let context = t5.forward_masked(&ids, Some(&mask))?;
        MlxExecPolicy::new().materialize(&context)?;
        Ok((
            TextConditioning {
                context,
                mask: tokens.mask.iter().map(|&m| m as f32).collect(),
            },
            tokens,
        ))
    }

    /// Tokenize (truncate to `ctx_len`, pad, mask) and encode one prompt with Flan-T5.
    pub fn encode_prompt(&self, prompt: &str) -> Result<(TextConditioning, s2::Supra2Tokens)> {
        let guard = self.ensure_resident()?;
        let resident = guard
            .as_ref()
            .ok_or_else(|| Error::Msg("supra2: resident encoder missing".into()))?;
        self.encode_prompt_with(&resident.text_encoder, prompt)
    }

    /// Unconditional conditioning: the checkpoint's stored embedding when present, else the
    /// empty-string encoding (upstream's fallback). Returns whether the stored one was used.
    pub fn unconditional(&self) -> Result<(TextConditioning, bool)> {
        match &self.stored_unconditional {
            Some(stored) => Ok((stored.clone(), true)),
            None => Ok((self.encode_prompt("")?.0, false)),
        }
    }

    fn broadcast(c: &TextConditioning, n: usize) -> Result<(Array, Array)> {
        sampling::broadcast(&c.context, &c.mask, n)
    }

    fn decode_nhwc_with(
        vae: &Autoencoder,
        zi: &Array,
        tiling: Option<&mlx_gen::tiling::TilingConfig>,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        let decoded = if let Some(cfg) = tiling {
            vae.decode_tiled(zi, cfg, Some(cancel))?
        } else {
            vae.decode(zi)?
        };
        let out = mlx_gen::array::contiguous(&decoded.as_dtype(mlx_rs::Dtype::Float32)?)?;
        MlxExecPolicy::new().materialize(&out)?;
        Ok(out)
    }

    /// Full generation. `noise` overrides the seeded initial latents (`count × C×S×S` f32) so a
    /// reference run can feed both sides the identical tensor.
    pub fn generate_with(
        &self,
        request: &GenerationRequest,
        noise: Option<&[f32]>,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Supra2Output> {
        self.validate_request(request)?;
        let mem_opts = memory_strategy::resolve_request_memory_options(&self.spec, request)?;
        let r = Supra2Resolved::resolve(request)?;
        let nag = self.descriptor.capabilities.resolve_nag(request)?;
        let cfg = *self.config();
        let n = r.count as usize;
        let per_image = cfg.latent_numel();
        check(&request.cancel)?;

        let z0_vec: Vec<f32> = match noise {
            Some(values) => {
                if values.len() != n * per_image {
                    return Err(Error::Msg(format!(
                        "supra2: supplied noise has {} values, expected {}",
                        values.len(),
                        n * per_image
                    )));
                }
                values.to_vec()
            }
            None => (0..r.count)
                .flat_map(|i| initial_noise(image_seed(r.seed, i), per_image))
                .collect(),
        };
        let s = cfg.latent_size as i32;

        if mem_opts.stage_residency {
            let sources = self.sources.as_ref().ok_or_else(|| {
                Error::Unsupported(format!(
                    "{PROVIDER_ID}: staged/streamed execution requires resolved checkpoint sources"
                ))
            })?;
            // Warm-cache eviction + Metal cache clear before loading Phase 1 weights.
            self.evict_resident_and_clear_cache()?;

            // Phase 1: Conditioning (T5) -> encode -> drop + clear_cache.
            let (_cond, cond_ctx, cond_mask, uncond, used_stored, tokens, nag_text) =
                mlx_gen::gen_core::with_prompt_encoding(
                    progress,
                    || -> std::result::Result<_, mlx_gen::Error> {
                        let t5 = load_text_encoder(&sources.text_encoder)?;
                        let (cond, tokens) = self.encode_prompt_with(&t5, &request.prompt)?;
                        let (cond_ctx, cond_mask) = Self::broadcast(&cond, n)?;
                        let (uncond, used_stored) = if r.use_cfg {
                            let (u, stored) = match &self.stored_unconditional {
                                Some(stored) => (stored.clone(), true),
                                None => (self.encode_prompt_with(&t5, "")?.0, false),
                            };
                            (Some(Self::broadcast(&u, n)?), stored)
                        } else {
                            (None, false)
                        };
                        let nag_text = self.encode_nag(&t5, nag)?;
                        drop(t5);
                        mlx_rs::memory::clear_cache();
                        Ok((
                            cond,
                            cond_ctx,
                            cond_mask,
                            uncond,
                            used_stored,
                            tokens,
                            nag_text,
                        ))
                    },
                )?;
            check(&request.cancel)?;

            // Phase 2: Denoise (DiT resident or MlxBlockStack streamed) -> materialize -> drop + clear_cache.
            let z0 = Array::from_slice(&z0_vec, &[n as i32, cfg.latent_channels as i32, s, s]);
            let dit = if let Some(window) = mem_opts.stream_window_size {
                SupraDit::load_streamed(&sources.bundle.denoiser_path(), &self.config, window)?
            } else {
                load_denoiser(&sources.bundle)?
            };
            let z = crate::dit::with_attention_budget(mem_opts.attn_budget, || {
                sampling::denoise_nag(
                    &dit,
                    z0,
                    r.steps,
                    r.guidance,
                    ContextBatch {
                        context: &cond_ctx,
                        mask: &cond_mask,
                    },
                    uncond
                        .as_ref()
                        .map(|(context, mask)| ContextBatch { context, mask }),
                    nag_text.as_ref(),
                    &request.cancel,
                    progress,
                )
            })?;
            let flat = mlx_gen::array::contiguous(&z)?;
            MlxExecPolicy::new().materialize(&flat)?;
            drop(dit);
            mlx_rs::memory::clear_cache();
            check(&request.cancel)?;

            mlx_gen::image_execution::scalar("supra2.guidance", r.guidance);
            mlx_gen::image_execution::policy_debug("supra2.use_cfg", &r.use_cfg);
            mlx_gen::image_execution::policy_debug("supra2.stored_unconditional", &used_stored);
            mlx_gen::image_execution::policy_debug(
                "supra2.decoder",
                &if mem_opts.decode_tiling.is_some() {
                    "staged-tiled-sd-vae-rgb8-round-half-up-v1"
                } else {
                    "staged-sd-vae-rgb8-round-half-up-v1"
                },
            );
            if noise.is_some() {
                mlx_gen::image_execution::unavailable(
                    "supra2_external_noise",
                    "explicit initial noise bypassed the seeded producer and has no recorded digest",
                    "initial_noise",
                );
            } else {
                let consumed = s2::euler_timesteps(r.steps);
                for i in 0..r.count {
                    mlx_gen::image_execution::sampled_native_with_rng(
                        "supra2-euler-v1",
                        "clean-fraction",
                        z.dtype(),
                        &consumed,
                        image_seed(r.seed, i),
                        "splitmix64-box-muller-f64-to-f32-v1;initial=output-seed;no-step-draws",
                    );
                }
            }
            let latents = flat.as_slice::<f32>().to_vec();
            if latents.iter().any(|v| !v.is_finite()) {
                return Err(Error::Msg("supra2: non-finite latents".into()));
            }

            // Phase 3: Decode (VAE, optional tiled decode) -> drop + clear_cache.
            progress(Progress::Decoding);
            let vae = load_vae(&sources.vae)?;
            let mut images = Vec::with_capacity(n);
            for i in 0..n {
                check(&request.cancel)?;
                let zi = mlx_gen::attention::slice_axis(&z, 0, i as i32, 1)?
                    .transpose_axes(&[0, 2, 3, 1])?;
                let decoded = Self::decode_nhwc_with(
                    &vae,
                    &zi,
                    mem_opts.decode_tiling.as_ref(),
                    &request.cancel,
                )?;
                let sh = decoded.shape();
                images.push(Image {
                    width: sh[2] as u32,
                    height: sh[1] as u32,
                    pixels: quantize_rgb(decoded.as_slice::<f32>()),
                });
            }
            drop(vae);
            mlx_rs::memory::clear_cache();
            check(&request.cancel)?;
            return Ok(Supra2Output {
                latents,
                images,
                prompt_tokens: tokens.prompt_tokens,
                truncated: tokens.truncated,
                used_stored_unconditional: used_stored,
            });
        }

        // Resident execution path.
        let guard = self.ensure_resident()?;
        let resident = guard
            .as_ref()
            .ok_or_else(|| Error::Msg("supra2: resident components missing".into()))?;

        let (_cond, cond_ctx, cond_mask, uncond, used_stored, tokens, nag_text) =
            mlx_gen::gen_core::with_prompt_encoding(
                progress,
                || -> std::result::Result<_, mlx_gen::Error> {
                    let (cond, tokens) =
                        self.encode_prompt_with(&resident.text_encoder, &request.prompt)?;
                    let (cond_ctx, cond_mask) = Self::broadcast(&cond, n)?;
                    let (uncond, used_stored) = if r.use_cfg {
                        let (u, stored) = match &self.stored_unconditional {
                            Some(stored) => (stored.clone(), true),
                            None => (
                                self.encode_prompt_with(&resident.text_encoder, "")?.0,
                                false,
                            ),
                        };
                        (Some(Self::broadcast(&u, n)?), stored)
                    } else {
                        (None, false)
                    };
                    let nag_text = self.encode_nag(&resident.text_encoder, nag)?;
                    Ok((
                        cond,
                        cond_ctx,
                        cond_mask,
                        uncond,
                        used_stored,
                        tokens,
                        nag_text,
                    ))
                },
            )?;
        check(&request.cancel)?;

        let z0 = Array::from_slice(&z0_vec, &[n as i32, cfg.latent_channels as i32, s, s]);
        let z = crate::dit::with_attention_budget(mem_opts.attn_budget, || {
            sampling::denoise_nag(
                &resident.dit,
                z0,
                r.steps,
                r.guidance,
                ContextBatch {
                    context: &cond_ctx,
                    mask: &cond_mask,
                },
                uncond
                    .as_ref()
                    .map(|(context, mask)| ContextBatch { context, mask }),
                nag_text.as_ref(),
                &request.cancel,
                progress,
            )
        })?;
        check(&request.cancel)?;
        mlx_gen::image_execution::scalar("supra2.guidance", r.guidance);
        mlx_gen::image_execution::policy_debug("supra2.use_cfg", &r.use_cfg);
        mlx_gen::image_execution::policy_debug("supra2.stored_unconditional", &used_stored);
        mlx_gen::image_execution::policy_debug(
            "supra2.decoder",
            &if mem_opts.decode_tiling.is_some() {
                "resident-tiled-sd-vae-rgb8-round-half-up-v1"
            } else {
                "resident-sd-vae-rgb8-round-half-up-v1"
            },
        );
        if noise.is_some() {
            mlx_gen::image_execution::unavailable(
                "supra2_external_noise",
                "explicit initial noise bypassed the seeded producer and has no recorded digest",
                "initial_noise",
            );
        } else {
            let consumed = s2::euler_timesteps(r.steps);
            for i in 0..r.count {
                mlx_gen::image_execution::sampled_native_with_rng(
                    "supra2-euler-v1",
                    "clean-fraction",
                    z.dtype(),
                    &consumed,
                    image_seed(r.seed, i),
                    "splitmix64-box-muller-f64-to-f32-v1;initial=output-seed;no-step-draws",
                );
            }
        }
        let flat = mlx_gen::array::contiguous(&z)?;
        MlxExecPolicy::new().materialize(&flat)?;
        let latents = flat.as_slice::<f32>().to_vec();
        if latents.iter().any(|v| !v.is_finite()) {
            return Err(Error::Msg("supra2: non-finite latents".into()));
        }

        progress(Progress::Decoding);
        let mut images = Vec::with_capacity(n);
        for i in 0..n {
            check(&request.cancel)?;
            let zi = mlx_gen::attention::slice_axis(&z, 0, i as i32, 1)?
                .transpose_axes(&[0, 2, 3, 1])?;
            let decoded = Self::decode_nhwc_with(
                &resident.vae,
                &zi,
                mem_opts.decode_tiling.as_ref(),
                &request.cancel,
            )?;
            let sh = decoded.shape();
            images.push(Image {
                width: sh[2] as u32,
                height: sh[1] as u32,
                pixels: quantize_rgb(decoded.as_slice::<f32>()),
            });
        }
        check(&request.cancel)?;
        Ok(Supra2Output {
            latents,
            images,
            prompt_tokens: tokens.prompt_tokens,
            truncated: tokens.truncated,
            used_stored_unconditional: used_stored,
        })
    }

    fn validate_request(&self, request: &GenerationRequest) -> Result<()> {
        self.descriptor
            .capabilities
            .validate_request(PROVIDER_ID, request)?;
        let _ = memory_strategy::resolve_request_memory_options(&self.spec, request)?;
        if request.use_pid() {
            return Err(Error::Unsupported(format!(
                "{PROVIDER_ID}: PiD decoding is not available for the SD VAE latent space"
            )));
        }
        Supra2Resolved::resolve(request)?;
        Ok(())
    }
}

impl Generator for Supra2Image {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, request: &GenerationRequest) -> gen_core::Result<()> {
        self.validate_request(request).map_err(Into::into)
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        mlx_gen::image_execution::without_capture(|| self.generate_observed(request, on_progress))
    }

    /// The render plus a [`s2::PROMPT_TRUNCATED_WARNING`] when the prompt exceeded the
    /// [`s2::MAX_PROMPT_TOKENS`]-token context (upstream truncates it and logs a warning).
    fn generate_with_report(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationReport> {
        mlx_gen::image_execution::without_capture(|| {
            self.generate_with_report_observed(request, on_progress)
        })
    }

    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        Some(&self.memory)
    }

    fn memory_strategy_safety_check(&self, context: &MemoryRunContext) -> MemorySafetyDecision {
        memory_strategy::safety(&self.spec, &self.memory, context)
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        memory_strategy::prepare_execution_with_cleanup(
            &self.spec,
            &self.memory,
            context,
            mlx_gen::request_scope::MlxScopeCleanup::Device,
        )
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        mlx_gen::image_execution::complete_image_report_attempt(
            self.descriptor(),
            &req.cancel,
            || {
                mlx_gen::image_execution::policy_debug(
                    "Supra2Image.load_precision_policy",
                    &self.spec.precision,
                );
                mlx_gen::image_execution::policy_debug(
                    "Supra2Image.load_quantization_policy",
                    &self.spec.quantize,
                );
                let mut progress =
                    |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
                self.generate_with_report_observed(req, &mut progress)
            },
        )
    }
}

impl Supra2Image {
    fn generate_observed(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(request, on_progress)?
            .output
            .ok_or_else(|| gen_core::Error::Msg("supra2: the render produced no output".into()))
    }
    fn generate_with_report_observed(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationReport> {
        let out = self.generate_with(request, None, on_progress)?;
        let mut report = GenerationReport::from_output(GenerationOutput::Images(out.images));
        report.nag = match self.descriptor.capabilities.resolve_nag(request)? {
            Some(config) => Some(config.execution_report(Supra2Resolved::resolve(request)?.steps)),
            None => None,
        };
        report.warnings.extend(s2::prompt_truncated_warning(
            out.prompt_tokens,
            self.config.ctx_len,
        ));
        Ok(report)
    }
}

fn footprint(spec: &LoadSpec) -> gen_core::Result<PerComponentBytes> {
    let sources = Supra2Sources::resolve_checked(spec, BundleCheck::SizesOnly)?;
    let f = memory_strategy::facts(&sources)?;
    Ok(PerComponentBytes {
        text_encoder: f.conditioning_bytes,
        dit: f.transformer_bytes,
        vae: f.decoder_bytes,
    })
}

pub(crate) const MEMORY: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: PROVIDER_ID,
    contract: memory_strategy::contract,
    safety_check: memory_strategy::safety,
};

#[cfg(test)]
mod cpu_tests {
    use super::*;

    /// The 256² geometry and the 128-token prompt limit are advertised weights-free.
    #[test]
    fn descriptor_advertises_the_native_geometry_and_prompt_limit() {
        let d = descriptor();
        assert_eq!(d.backend, "mlx");
        assert_eq!(
            (d.capabilities.min_size, d.capabilities.max_size),
            (256, 256)
        );
        assert_eq!(d.capabilities.max_prompt_tokens, Some(128));
    }

    /// sd-vae-ft-mse's legacy mid-block attention keys map onto the AutoencoderKL layout; keys
    /// already in the new layout, and non-attention keys, are left alone. Tensor-free (no eval).
    #[test]
    fn legacy_vae_attention_keys_are_renamed_and_new_keys_left_alone() {
        let t = || Array::from_slice(&[0f32], &[1]);
        let mut map = std::collections::HashMap::new();
        for side in ["encoder", "decoder"] {
            for leaf in ["query", "key", "value", "proj_attn"] {
                for kind in ["weight", "bias"] {
                    map.insert(format!("{side}.mid_block.attentions.0.{leaf}.{kind}"), t());
                }
            }
        }
        map.insert(
            "decoder.mid_block.attentions.0.group_norm.weight".into(),
            t(),
        );
        map.insert("other.attentions.0.to_q.weight".into(), t());
        map.insert("decoder.conv_in.weight".into(), t());
        let mut w = Weights::from_map(map);
        rename_legacy_vae_attention(&mut w);
        let mut keys: Vec<&str> = w.keys().collect();
        keys.sort_unstable();
        let mut want = vec![
            "decoder.conv_in.weight".to_string(),
            "decoder.mid_block.attentions.0.group_norm.weight".into(),
            "other.attentions.0.to_q.weight".into(),
        ];
        for side in ["encoder", "decoder"] {
            for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
                for kind in ["weight", "bias"] {
                    want.push(format!("{side}.mid_block.attentions.0.{leaf}.{kind}"));
                }
            }
        }
        want.sort_unstable();
        assert_eq!(keys, want);
    }

    /// Supra2 guides its DiT text cross-attention with NAG once CFG is off (guidance 1.0); CFG,
    /// PAG and an inactive setting never reach it. Mirrors `candle-gen-supra2`.
    #[test]
    fn supra2_declares_nag_with_cfg_off() {
        let d = descriptor();
        assert_eq!(d.capabilities.nag, Some(supra2_nag_capability()));
        let guided = |guidance: Option<f32>| GenerationRequest {
            prompt: "a lighthouse".into(),
            width: s2::IMAGE_SIZE,
            height: s2::IMAGE_SIZE,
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
        let on = guided(Some(1.0));
        d.capabilities.validate_request(PROVIDER_ID, &on).unwrap();
        assert!(d.capabilities.resolve_nag(&on).unwrap().is_some());
        assert!(!Supra2Resolved::resolve(&on).unwrap().use_cfg);
        for cfg_on in [None, Some(3.0)] {
            assert!(d
                .capabilities
                .validate_request(PROVIDER_ID, &guided(cfg_on))
                .is_err());
        }
        let mut pag = guided(Some(1.0));
        pag.features.pag = Some(gen_core::PagConfig {
            scale: 1.5,
            ..Default::default()
        });
        assert!(d.capabilities.resolve_nag(&pag).is_err());
        let mut off = guided(Some(1.0));
        off.features.nag.as_mut().unwrap().phi = 0.0;
        assert!(d.capabilities.resolve_nag(&off).unwrap().is_none());
    }
}
