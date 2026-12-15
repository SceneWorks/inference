//! The registered Supra2-IMG generator on Candle: load the converted bundle + pinned Flan-T5 + SD
//! VAE, then run upstream's `generate()` — tokenize/truncate/mask, encode, stored-or-fallback
//! unconditional context, CFG-or-plain Euler flow integration, VAE decode, `save_image`
//! quantization. The request/load surface is the MLX twin's (`mlx-gen-supra2`), field for field:
//! both read [`gen_core_checkpoint::supra2`].

use std::ops::Deref;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::exec_policy::CandleExecPolicy;
use candle_gen::gen_core::exec_policy::ExecPolicy;
use candle_gen::gen_core::{
    self, CancelFlag, GenerationOutput, GenerationReport, GenerationRequest, Generator, Image,
    LoadShape, LoadSpec, MemoryAssetFacts, MemoryProviderContract, MemoryRunContext,
    MemorySafetyDecision, Modality, ModelDescriptor, OffloadPolicy, PerComponentBytes, Precision,
    Progress, SizeFloor, WeightsSource,
};
use candle_gen::towers::t5::{T5Encoder, T5HfSpec, T5Storage};
use candle_gen::{CandleError as Error, Result};
use candle_gen_sdxl::vae_decoder::SdxlVaeDecoder;
use candle_transformers::models::stable_diffusion::vae::AutoEncoderKLConfig;
use gen_core_checkpoint::{
    supra2 as s2,
    supra2::{
        image_seed, initial_noise, quantize_rgb, BundleCheck, Supra2Bundle, Supra2Config,
        Supra2Resolved, Supra2Sources, Supra2Tokenizer, Supra2Tokens, PROVIDER_ID,
        TEXT_ENCODER_COMPONENT, VAE_COMPONENT,
    },
};

use crate::dit::SupraDit;
use crate::memory_strategy;
use crate::sampling::{self, ContextBatch};

/// Primary typed route declaration for Candle Supra2-IMG (`REG-1`, `AP5`).
pub(crate) fn route() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: PROVIDER_ID,
        family: s2::FAMILY,
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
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
                supports_negative_prompt: false,
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: vec![s2::SAMPLER],
                schedulers: vec![s2::SCHEDULER],
                guidance_methods: vec!["cfg"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("supra2_dit").with_nag(supra2_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("sd_vae_ft_mse"),
                output_latent_space: Some(&gen_core::SVD_LATENT_SPACE),
                tiling_law: Some(&gen_core::KL2D_SDXL_TILING_LAW),
                ..Default::default()
            },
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
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                required_components: &[TEXT_ENCODER_COMPONENT, VAE_COMPONENT],
                plan: Some(crate::weight_plan::supra2_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::memory_contract_spec()),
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
            dimensions: Some((s2::IMAGE_SIZE, s2::IMAGE_SIZE)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_footprint(footprint)
            .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
            .with_memory_runtime_facts(memory_strategy::runtime_facts)
            .with_memory_registration(MEMORY)
            .with_memory_execution_registration(memory_strategy::memory_execution()),
    }
}

/// Extra activation geometry of NAG on the Supra2 DiT text cross-attention: the 576-wide trunk
/// with its 2304-wide MLP, the 128-token, 768-wide Flan-T5 context, and one token per 16 pixels
/// (VAE ×8, patch 2). Mirrors `mlx-gen-supra2`.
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

/// The weights-free descriptor — computed from `route`.
pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// The SD VAE ft-MSE AutoencoderKL geometry ([`gen_core_checkpoint::supra2`]'s pinned constants).
pub fn vae_config() -> AutoEncoderKLConfig {
    AutoEncoderKLConfig {
        block_out_channels: s2::VAE_BLOCK_OUT_CHANNELS.to_vec(),
        layers_per_block: s2::VAE_LAYERS_PER_BLOCK,
        latent_channels: Supra2Config::published().latent_channels,
        norm_num_groups: s2::VAE_NORM_GROUPS,
        use_quant_conv: true,
        use_post_quant_conv: true,
    }
}

/// Load the SD VAE decoder (f32) from an sd-vae-ft-mse snapshot. The shared SDXL decoder reads both
/// the legacy `query`/`key`/`value`/`proj_attn` mid-block attention keys this checkpoint carries and
/// diffusers' renamed `to_q`/… layout.
pub fn load_vae(sources: &Supra2Sources, device: &Device) -> Result<SdxlVaeDecoder> {
    SdxlVaeDecoder::from_file_with_scale(
        &sources.vae_weights(),
        device,
        DType::F32,
        &vae_config(),
        s2::VAE_SCALE as f64,
    )
}

/// Load the Flan-T5-Base encoder (12 blocks × 12 heads, f32) — shared L2 T5 encoder, which reads
/// `shared.*` + `encoder.*` and never touches the decoder half of the checkpoint.
pub fn load_text_encoder(sources: &Supra2Sources, device: &Device) -> Result<T5Encoder> {
    let cfg_path = sources.text_encoder.join("config.json");
    let spec =
        T5HfSpec::from_hf_slice(&std::fs::read(&cfg_path).map_err(|e| {
            Error::Unsupported(format!("supra2: read {}: {e}", cfg_path.display()))
        })?)
        .map_err(|e| Error::Unsupported(format!("supra2: invalid {}: {e}", cfg_path.display())))?;
    let te_weights = sources.text_encoder_weights();
    let te_source = WeightsSource::File(te_weights.clone());
    let (_receipt, vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &crate::weight_plan::text_encoder_load_plan(),
        "text_encoder",
        &te_source,
        None,
        None,
        &CancelFlag::new(),
        &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
        |_compiled| candle_gen::mmap_var_builder(&[te_weights], DType::F32, device),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |v, receipt| Ok((receipt, v)),
    )?;
    Ok(T5Encoder::new_from_hf_spec(&spec, vb, T5Storage::Dense)?)
}

/// Load the converted denoiser, verifying the exact tensor inventory.
pub fn load_denoiser(bundle: &Supra2Bundle, device: &Device) -> Result<SupraDit> {
    SupraDit::load(&bundle.denoiser_path(), &bundle.manifest.config, device)
}

/// Text conditioning for one prompt: `[1, ctx_len, ctx_dim]` f32 on the device + its 0/1 mask.
#[derive(Clone)]
pub struct TextConditioning {
    pub context: Tensor,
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

/// A direct render, retaining latents and prompt diagnostics with its completed identity.
pub struct CompletedSupra2Output {
    pub output: Supra2Output,
    pub execution: gen_core::generator::ExecutionIdentity,
}

fn check(cancel: &CancelFlag) -> Result<()> {
    if cancel.is_cancelled() {
        Err(Error::Canceled)
    } else {
        Ok(())
    }
}

/// Run the T5 encoder over one tokenized prompt and lay the result out as upstream's padded
/// `[1, ctx_len, ctx_dim]` context.
///
/// Upstream runs the HF encoder over all `ctx_len` positions with the attention mask. Candle's
/// T5 encoder takes no key-padding mask, so the **real** tokens (`mask == 1`, always a prefix — the
/// tokenizer right-pads) are encoded at their natural length: with every padded key masked, each
/// real token attends to exactly the same keys with the same relative-position buckets, so these
/// rows are upstream's rows. The padded rows are written as zeros. Upstream's padded rows hold
/// finite values that nothing reads: the DiT's cross-attention masks those keys with `-inf`, so
/// their weight is exactly zero (`tests/` asserts that invariance and holds the real rows to the
/// torch reference).
pub fn encode_tokens(
    t5: &T5Encoder,
    tokens: &Supra2Tokens,
    ctx_dim: usize,
    device: &Device,
) -> Result<Tensor> {
    let ctx_len = tokens.ids.len();
    let real = tokens.mask.iter().take_while(|&&m| m == 1).count();
    if real == 0 || tokens.mask[real..].iter().any(|&m| m != 0) {
        return Err(Error::Msg(
            "supra2: the token mask must be a non-empty prefix of real tokens".into(),
        ));
    }
    let ids: Vec<u32> = tokens.ids[..real].iter().map(|&i| i as u32).collect();
    let ids = Tensor::from_vec(ids, (1, real), device)?;
    let hidden = t5.forward_in_load_dtype(&ids, None)?.to_dtype(DType::F32)?;
    if hidden.dims() != [1, real, ctx_dim] {
        return Err(Error::Msg(format!(
            "supra2: text encoder produced {:?}, expected [1, {real}, {ctx_dim}]",
            hidden.dims()
        )));
    }
    if real == ctx_len {
        return Ok(hidden);
    }
    let pad = Tensor::zeros((1, ctx_len - real, ctx_dim), DType::F32, device)?;
    Ok(Tensor::cat(&[&hidden, &pad], 1)?)
}

struct ResidentSupra2 {
    text_encoder: T5Encoder,
    dit: SupraDit,
    vae: SdxlVaeDecoder,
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

/// A loaded Supra2-IMG generator (resident or staged/streamed, f32).
pub struct Supra2Image {
    descriptor: ModelDescriptor,
    spec: LoadSpec,
    config: Supra2Config,
    device: Device,
    tokenizer: Supra2Tokenizer,
    sources: Option<Supra2Sources>,
    resident: Mutex<Option<ResidentSupra2>>,
    stored_unconditional: Option<TextConditioning>,
    memory: MemoryProviderContract,
}

/// Registry load entry point, on the process-default device (`cuda:0` on a CUDA build).
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    Ok(Box::new(Supra2Image::load_on_device(
        spec,
        candle_gen::default_device()?,
    )?))
}

impl Supra2Image {
    /// Load Supra2-IMG on `device` in Resident or Sequential (staged/deferred-streamed) mode.
    pub fn load_on_device(spec: &LoadSpec, device: Device) -> Result<Self> {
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
        candle_gen::execution::policy("supra2/model/memory", format!("{memory:?}").into());
        let tokenizer = Supra2Tokenizer::from_dir(&sources.text_encoder)?;
        let stored_unconditional = match sources.bundle.conditioning_path() {
            Some(path) => Some(load_stored_unconditional(
                &path,
                &sources.bundle.manifest.config,
                &device,
            )?),
            None => None,
        };
        let resident = if spec.offload_policy == OffloadPolicy::Resident
            && spec.load_shape == LoadShape::EagerMaterialization
        {
            let text_encoder = load_text_encoder(&sources, &device)?;
            let dit = load_denoiser(&sources.bundle, &device)?;
            let vae = load_vae(&sources, &device)?;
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
            device,
            tokenizer,
            sources: Some(sources),
            resident: Mutex::new(resident),
            stored_unconditional,
            memory,
        })
    }

    /// **Test seam** — assemble a generator from already-built parts on a non-published
    /// `config` (the crate's tiny random-weight `tests/`). The registered provider never reaches
    /// it: [`load`] builds only through [`Supra2Image::load_on_device`], which reads a pinned
    /// bundle. The memory contract carries the geometry and no byte facts.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        config: Supra2Config,
        device: Device,
        tokenizer: Supra2Tokenizer,
        text_encoder: T5Encoder,
        dit: SupraDit,
        vae: SdxlVaeDecoder,
        stored_unconditional: Option<TextConditioning>,
    ) -> Self {
        Self {
            descriptor: descriptor(),
            spec: LoadSpec::new(WeightsSource::Dir(std::path::PathBuf::new())),
            config,
            device,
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

    pub fn device(&self) -> &Device {
        &self.device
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
            let text_encoder = load_text_encoder(sources, &self.device)?;
            let dit = if self.spec.load_shape == LoadShape::DeferredMaterialization {
                SupraDit::load_streamed(
                    &sources.bundle.denoiser_path(),
                    &self.config,
                    &self.device,
                    memory_strategy::TRANSFORMER_WINDOW_SIZE as usize,
                )?
            } else {
                load_denoiser(&sources.bundle, &self.device)?
            };
            let vae = load_vae(sources, &self.device)?;
            *guard = Some(ResidentSupra2 {
                text_encoder,
                dit,
                vae,
            });
        }
        Ok(guard)
    }

    fn evict_resident_and_sync(&self) -> Result<()> {
        let evicted = {
            let mut guard = self
                .resident
                .lock()
                .map_err(|_| Error::Msg("supra2: resident lock poisoned".into()))?;
            guard.take()
        };
        if evicted.is_some() {
            drop(evicted);
            CandleExecPolicy::new(self.device.clone()).synchronize()?;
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

    pub fn vae(&self) -> ResidentRef<'_, SdxlVaeDecoder> {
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

    fn encode_prompt_with(
        &self,
        t5: &T5Encoder,
        prompt: &str,
    ) -> Result<(TextConditioning, Supra2Tokens)> {
        let cfg = *self.config();
        let tokens = self.tokenizer.encode(prompt, cfg.ctx_len)?;
        let context = encode_tokens(t5, &tokens, cfg.ctx_dim, &self.device)?;
        Ok((
            TextConditioning {
                context,
                mask: tokens.mask.iter().map(|&m| m as f32).collect(),
            },
            tokens,
        ))
    }

    /// The NAG negative prompt encoded by the same Flan-T5 pass as the prompt, with its additive
    /// key mask. `None` without active NAG.
    fn encode_nag(
        &self,
        t5: &T5Encoder,
        nag: Option<&gen_core::NagConfig>,
    ) -> Result<Option<crate::dit::Supra2Nag>> {
        let Some(config) = nag else {
            return Ok(None);
        };
        let (text, _) = self.encode_prompt_with(t5, &config.negative_prompt)?;
        let mask = SupraDit::additive_mask(&text.mask, 1, text.mask.len(), &self.device)?;
        Ok(Some(crate::dit::Supra2Nag::new(
            text.context,
            mask,
            config.clone(),
        )))
    }

    /// Tokenize (truncate to `ctx_len`, pad, mask) and encode one prompt with Flan-T5.
    pub fn encode_prompt(&self, prompt: &str) -> Result<(TextConditioning, Supra2Tokens)> {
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

    /// Decode one unscaled latent `[1, C, S, S]` (the codec applies `/ 0.18215` here, as upstream's
    /// `vae.decode(z / VAE_SCALE)`) → `[1, 3, 8S, 8S]` f32 in ~[-1, 1].
    pub fn decode_latent(&self, z: &Tensor) -> Result<Tensor> {
        let guard = self.ensure_resident()?;
        let resident = guard
            .as_ref()
            .ok_or_else(|| Error::Msg("supra2: resident VAE missing".into()))?;
        <SdxlVaeDecoder as candle_gen::codecs::LatentCodec>::decode(&resident.vae, z)
    }

    fn decode_latent_with(
        vae: &SdxlVaeDecoder,
        z: &Tensor,
        tiling: Option<&gen_core::tiling::TilingConfig>,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        if let Some(cfg) = tiling {
            <SdxlVaeDecoder as candle_gen::codecs::LatentCodec>::decode_tiled(
                vae,
                z,
                cfg,
                Some(cancel),
            )
        } else {
            <SdxlVaeDecoder as candle_gen::codecs::LatentCodec>::decode(vae, z)
        }
    }

    /// Full generation. `noise` overrides the seeded initial latents (`count × C×S×S` f32) so a
    /// reference run can feed both sides the identical tensor.
    /// Direct generation with optional externally supplied noise and an attempt-local report.
    pub fn generate_with_noise_and_execution_report(
        &self,
        request: &GenerationRequest,
        noise: Option<&[f32]>,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<CompletedSupra2Output> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| progress(event));
        let attempt = candle_gen::execution::Attempt::begin();
        let mut output = self.generate_with(request, noise, &mut report_progress)?;
        check(&request.cancel)?;
        let images = GenerationOutput::Images(std::mem::take(&mut output.images));
        let execution = attempt.finish_image(&self.descriptor, &images);
        let GenerationOutput::Images(images) = images else {
            unreachable!()
        };
        output.images = images;
        Ok(CompletedSupra2Output { output, execution })
    }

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
                candle_gen::execution::rng_scheme("explicit-f32-noise-v1");
                for (index, image_noise) in values.chunks_exact(per_image).enumerate() {
                    candle_gen::execution::noise("supplied_initial_noise", image_noise, index);
                }
                values.to_vec()
            }
            None => (0..r.count)
                .flat_map(|i| {
                    let seed = image_seed(r.seed, i);
                    candle_gen::execution::rng_scheme("splitmix64-box-muller-f32-v1");
                    candle_gen::execution::draw("image_initial_noise", seed, i as usize);
                    initial_noise(seed, per_image)
                })
                .collect(),
        };
        let s = cfg.latent_size;

        if mem_opts.stage_residency {
            let sources = self.sources.as_ref().ok_or_else(|| {
                Error::Unsupported(format!(
                    "{PROVIDER_ID}: staged/streamed execution requires resolved checkpoint sources"
                ))
            })?;
            // Warm-cache eviction + device sync before loading Phase 1 weights.
            self.evict_resident_and_sync()?;
            let exec = CandleExecPolicy::new(self.device.clone());

            // Phase 1: Conditioning (T5) -> encode -> drop + sync.
            let (cond, tokens, uncond, used_stored, nag_text) =
                candle_gen::gen_core::with_prompt_encoding(
                    progress,
                    || -> std::result::Result<_, candle_gen::CandleError> {
                        let t5 = load_text_encoder(sources, &self.device)?;
                        let (cond, tokens) = self.encode_prompt_with(&t5, &request.prompt)?;
                        let (uncond, used_stored) = if r.use_cfg {
                            match &self.stored_unconditional {
                                Some(stored) => (Some(stored.clone()), true),
                                None => (Some(self.encode_prompt_with(&t5, "")?.0), false),
                            }
                        } else {
                            (None, false)
                        };
                        let nag_text = self.encode_nag(&t5, nag)?;
                        drop(t5);
                        ExecPolicy::synchronize(&exec)?;
                        Ok((cond, tokens, uncond, used_stored, nag_text))
                    },
                )?;
            check(&request.cancel)?;

            // Phase 2: Denoise (DiT resident or CandleBlockStack streamed) -> drop + sync.
            let z0 = Tensor::from_vec(z0_vec, (n, cfg.latent_channels, s, s), &self.device)?;
            let (cond_ctx, cond_mask) = sampling::broadcast(&cond.context, &cond.mask, n)?;
            let uncond = uncond
                .map(|u| sampling::broadcast(&u.context, &u.mask, n))
                .transpose()?;
            let dit = if let Some(window) = mem_opts.stream_window_size {
                SupraDit::load_streamed(
                    &sources.bundle.denoiser_path(),
                    &self.config,
                    &self.device,
                    window,
                )?
            } else {
                load_denoiser(&sources.bundle, &self.device)?
            };
            let z = crate::dit::with_attention_budget(mem_opts.attn_scores_budget, || {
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
            drop(dit);
            ExecPolicy::synchronize(&exec)?;
            check(&request.cancel)?;

            let latents = z.flatten_all()?.to_vec1::<f32>()?;
            if latents.iter().any(|v| !v.is_finite()) {
                return Err(Error::Msg("supra2: non-finite latents".into()));
            }

            // Phase 3: Decode (VAE, optional tiled decode) -> drop + sync.
            progress(Progress::Decoding);
            let vae = load_vae(sources, &self.device)?;
            let mut images = Vec::with_capacity(n);
            for i in 0..n {
                check(&request.cancel)?;
                let decoded = Self::decode_latent_with(
                    &vae,
                    &z.narrow(0, i, 1)?,
                    mem_opts.decode_tiling.as_ref(),
                    &request.cancel,
                )?;
                let (_, _, h, w) = decoded.dims4()?;
                let hwc = decoded
                    .squeeze(0)?
                    .permute((1, 2, 0))?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                images.push(Image {
                    width: w as u32,
                    height: h as u32,
                    pixels: quantize_rgb(&hwc),
                });
            }
            drop(vae);
            ExecPolicy::synchronize(&exec)?;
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

        let (cond, tokens, uncond, used_stored, nag_text) =
            candle_gen::gen_core::with_prompt_encoding(
                progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    let (cond, tokens) =
                        self.encode_prompt_with(&resident.text_encoder, &request.prompt)?;
                    let (uncond, used_stored) = if r.use_cfg {
                        match &self.stored_unconditional {
                            Some(stored) => (Some(stored.clone()), true),
                            None => (
                                Some(self.encode_prompt_with(&resident.text_encoder, "")?.0),
                                false,
                            ),
                        }
                    } else {
                        (None, false)
                    };
                    let nag_text = self.encode_nag(&resident.text_encoder, nag)?;
                    Ok((cond, tokens, uncond, used_stored, nag_text))
                },
            )?;
        check(&request.cancel)?;

        let z0 = Tensor::from_vec(z0_vec, (n, cfg.latent_channels, s, s), &self.device)?;
        let (cond_ctx, cond_mask) = sampling::broadcast(&cond.context, &cond.mask, n)?;
        let uncond = uncond
            .map(|u| sampling::broadcast(&u.context, &u.mask, n))
            .transpose()?;
        let z = crate::dit::with_attention_budget(mem_opts.attn_scores_budget, || {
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
        let latents = z.flatten_all()?.to_vec1::<f32>()?;
        if latents.iter().any(|v| !v.is_finite()) {
            return Err(Error::Msg("supra2: non-finite latents".into()));
        }

        progress(Progress::Decoding);
        let mut images = Vec::with_capacity(n);
        for i in 0..n {
            check(&request.cancel)?;
            let decoded = Self::decode_latent_with(
                &resident.vae,
                &z.narrow(0, i, 1)?,
                mem_opts.decode_tiling.as_ref(),
                &request.cancel,
            )?;
            let (_, _, h, w) = decoded.dims4()?;
            let hwc = decoded
                .squeeze(0)?
                .permute((1, 2, 0))?
                .flatten_all()?
                .to_vec1::<f32>()?;
            images.push(Image {
                width: w as u32,
                height: h as u32,
                pixels: quantize_rgb(&hwc),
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

/// Read the bundle's stored `uncond_text` `[ctx_len, ctx_dim]` + `uncond_mask` `[ctx_len]`.
fn load_stored_unconditional(
    path: &Path,
    cfg: &Supra2Config,
    device: &Device,
) -> Result<TextConditioning> {
    let w = candle_gen::candle_core::safetensors::load(path, &Device::Cpu)?;
    let get = |name: &str| -> Result<Tensor> {
        w.get(name)
            .cloned()
            .ok_or_else(|| Error::Msg(format!("supra2: conditioning is missing `{name}`")))
    };
    let text = get("uncond_text")?;
    let mask = get("uncond_mask")?;
    if text.dims() != [cfg.ctx_len, cfg.ctx_dim] || mask.dims() != [cfg.ctx_len] {
        return Err(Error::Msg(format!(
            "supra2: stored conditioning has shapes {:?}/{:?}",
            text.dims(),
            mask.dims()
        )));
    }
    Ok(TextConditioning {
        context: text
            .to_dtype(DType::F32)?
            .reshape((1, cfg.ctx_len, cfg.ctx_dim))?
            .to_device(device)?,
        mask: mask.to_dtype(DType::F32)?.to_vec1::<f32>()?,
    })
}

impl Generator for Supra2Image {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture(self, req, on_progress)
    }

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
        self.generate_with_report(request, on_progress)?
            .output
            .ok_or_else(|| gen_core::Error::Msg("supra2: the render produced no output".into()))
    }

    /// The render plus a [`s2::PROMPT_TRUNCATED_WARNING`] when the prompt exceeded the
    /// [`s2::MAX_PROMPT_TOKENS`]-token context (upstream truncates it and logs a warning) — the
    /// MLX twin's report, field for field.
    fn generate_with_report(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationReport> {
        let out = self.generate_with(request, None, on_progress)?;
        let mut report = GenerationReport::from_output(GenerationOutput::Images(out.images));
        report.nag = match self.descriptor.capabilities.resolve_nag(request)? {
            Some(config) => {
                let steps = Supra2Resolved::resolve(request)?.steps;
                Some(config.execution_report(steps))
            }
            None => None,
        };
        report.warnings.extend(s2::prompt_truncated_warning(
            out.prompt_tokens,
            self.config.ctx_len,
        ));
        Ok(report)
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
        memory_strategy::prepare_execution_with_device(
            &self.spec,
            self.device.clone(),
            &self.memory,
            context,
        )
    }
}

fn footprint(spec: &LoadSpec) -> gen_core::Result<PerComponentBytes> {
    // Footprint queries never re-hash the 417 MB denoiser; the load that follows does.
    let f = s2::memory_asset_facts(&Supra2Sources::resolve_checked(
        spec,
        BundleCheck::SizesOnly,
    )?)?;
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
mod tests {
    use super::*;
    use candle_gen::gen_core::WeightsSource;

    #[test]
    fn descriptor_mirrors_the_mlx_twin_on_candle() {
        let d = descriptor();
        assert_eq!(d.id, "supra2_img");
        assert_eq!(d.family, "supra2");
        assert_eq!(d.backend, "candle");
        assert!(!d.capabilities.mac_only);
        assert_eq!(d.required_components, ["text_encoder", "vae"]);
        assert_eq!(d.capabilities.samplers, ["euler"]);
        assert_eq!(d.capabilities.schedulers, ["supra2_uniform_flow"]);
        assert_eq!(
            (d.capabilities.min_size, d.capabilities.max_size),
            (256, 256)
        );
        assert_eq!(d.capabilities.max_count, 64);
        assert_eq!(d.capabilities.max_prompt_tokens, Some(128));
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(d.capabilities.supports_guidance);
    }

    #[test]
    fn off_contract_loads_are_typed_refusals() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/supra2-not-on-disk".into()));
        spec.quantize = Some(gen_core::Quant::Q4);
        match load(&spec) {
            Err(gen_core::Error::Unsupported(m)) => assert!(m.contains("dense f32"), "{m}"),
            other => panic!("expected a typed refusal, got {:?}", other.err()),
        }
        let spec = LoadSpec::new(WeightsSource::Dir("/supra2-not-on-disk".into()));
        match load(&spec) {
            Err(gen_core::Error::Unsupported(m)) => assert!(m.contains("bundle"), "{m}"),
            other => panic!("expected a missing-bundle refusal, got {:?}", other.err()),
        }
    }

    /// Supra2 guides its DiT text cross-attention with NAG once CFG is off (guidance 1.0); CFG,
    /// PAG and an inactive setting never reach it, and the published no-negative-prompt rule is
    /// untouched (the NAG negative lives in its own setting).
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
        let mut negative = guided(Some(1.0));
        negative.negative_prompt = Some("blurry".into());
        assert!(Supra2Resolved::resolve(&negative).is_err());
    }
}
