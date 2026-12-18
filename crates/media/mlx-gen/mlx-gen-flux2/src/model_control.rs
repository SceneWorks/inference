//! `Flux2DevControl` — the FLUX.2-dev **Fun-Controlnet-Union** variant (sc-2292): strict-pose
//! (VACE-style) conditioning via `alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union`, registered as its
//! own `Generator` (`flux2_dev_control`).
//!
//! Mirrors the Z-Image-turbo control port (sc-2257) onto the dev base: the transformer is a
//! [`Flux2ControlTransformer`] (the parity-proven dev DiT + the control branch) and `generate`
//! threads a VAE-encoded control context through it under the embedded-guidance denoise (dev is
//! guidance-distilled — a single forward, no true-CFG). [`load_dev_control`] needs the dev snapshot
//! (`spec.weights`) **and** the control checkpoint (`spec.control`); the base loads manifest-aware
//! (a pre-quantized dev snapshot loads packed, sc-5917) and the bf16 control overlay loads dense,
//! The selected text encoder follows the base transformer's effective tier, including a packed base
//! selected without `spec.quantize`. An explicit `spec.quantize` also packs the dense control branch
//! and VAE in place (the packed base no-ops); without that explicit request those two components stay
//! dense. The control patch embedder always stays dense (its 260 in-features is not a multiple of the
//! quant group size).
//!
//! Architecture (`videox_fun/models/flux2_transformer2d_control.py`): a VACE ControlNet on the first
//! 4 of dev's 8 base double blocks. The control context is the VAE-encoded pose/union skeleton
//! (`control_latents` 128) concatenated with a zero inpaint mask (4) and a zero inpaint latent (128)
//! = 260 channels per image token (the union ControlNet's pose-only layout). See
//! [`crate::transformer::Flux2ControlBranch`] for the hint-injection forward.

use mlx_gen::array::scalar;
use mlx_gen::exec_policy::{materialize, materialize_all};
use mlx_gen::image::decoded_to_image;
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::{
    gen_core, require_base_dir, require_control, run_flow_sampler_with_phase_transition_spans,
    Conditioning, ConditioningKind, ControlBranch, Error, GenerationOutput, GenerationRequest,
    Generator, Image, LoadSpec, ModelDescriptor, OffloadPolicy, Precision, Progress, Quant,
    Residency, Result, SamplerRun, TimestepConvention,
};
use mlx_rs::ops::{add, multiply, subtract};
use mlx_rs::Array;

use crate::chunk::MemoryConfig;
use crate::config::{Flux2Config, FLUX2_DEV_CONTROL_ID};
use crate::model::{crop_to_even, match_latent_spatial_size, validate_request, Flux2TextOwned};
use crate::pipeline::{
    add_noise_by_interpolation, create_noise, fun_control_context_from_latents, init_time_step,
    pack_latents, patchify_latents, prepare_grid_ids, prepare_text_ids, preprocess_ref_image,
    schedule_with,
};
use crate::transformer::Flux2ControlTransformer;
use crate::vae::Flux2Vae;
use crate::{loader, CONTROL_IN_DIM};

/// Primary typed route declaration for the FLUX.2-dev Fun-Controlnet-Union variant (`REG-1`, `AP5`).
pub fn route_dev_control() -> gen_core::RouteRecord {
    let mut route = crate::config::Flux2Variant::Dev.route_record();
    route.route_id = FLUX2_DEV_CONTROL_ID;
    route.structure.text_encoders.encoder_contract = Some(crate::config::DEV_ENCODER_CONTRACT);
    route.structure.text_encoders.supports_prompt_enhancement = false;
    route.structure.conditioning.kinds =
        vec![ConditioningKind::Control, ConditioningKind::Reference];
    route.structure.conditioning.control_kinds = Some(mlx_gen::AcceptedControlKinds::Any);
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresControl;
    route.structure.conditioning.modules = vec!["flux2_controlnet_union"];
    route.structure.conditioning.module_specs =
        vec![crate::transformer::flux2_controlnet_module_spec()];
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("flux2_dev_mmdit_control")
            .with_pag(crate::config::Flux2Variant::Dev.pag_capability())
            .with_nag(gen_core_family::flux_embedded_nag_capability(
                gen_core_family::FLUX2_DEV_NAG_WORKSPACE,
            )),
    );
    route.structure.upsamplers.components.clear();
    route.structure.adapters.install_policy = gen_core::AdapterInstallPolicy::BaseDenoiserOnly;
    route.structure.weight_plan.requires_control_overlay = true;
    route.structure.weight_plan.plan = Some(crate::weight_plan::flux2_dev_control_weight_plan());
    route.structure.memory_contract =
        Some(crate::memory_strategy::dev_control_memory_contract_spec());
    route.bindings = gen_core::RouteBindings::generator(descriptor_dev_control, |spec| {
        load_dev_control(spec).map_err(Into::into)
    })
    .with_footprint(crate::model::dev_control_component_footprint)
    .with_render_plan(compile_dev_control)
    .with_memory_registration(DEV_CONTROL_MEMORY_REGISTRATION)
    .with_memory_runtime_facts(crate::memory_strategy::dev_runtime_facts)
    .with_memory_execution_registration(DEV_CONTROL_MEMORY_EXECUTION);
    route
}

/// The control variant's identity + capabilities, computed from `route_dev_control`.
pub fn descriptor_dev_control() -> ModelDescriptor {
    route_dev_control().compute_descriptor()
}

/// The heavy render-phase components for the FLUX.2 control variant — the control transformer (the dev
/// DiT plus the Fun-Controlnet-Union control branch, loaded together) and the VAE. No PiD overlay (the
/// FLUX.2 PiD story scoped the control path out — sc-7847). Owned by the `Resident` components or by a
/// `Sequential` generate.
pub(crate) struct Flux2ControlHeavyOwned {
    transformer: Flux2ControlTransformer,
    vae: Flux2Vae,
}

/// A loaded control generator: the dev Mistral-3 text encoder + the control transformer + VAE, held via
/// the shared [`Residency`] seam (sc-10840). `Resident` (default) keeps every component warm;
/// `Sequential` drops the text encoder after the prompt encode, then loads the control transformer
/// (base DiT + control branch) + VAE, bounding peak to `max(TE, DiT+control+VAE)`.
pub struct Flux2DevControl {
    descriptor: ModelDescriptor,
    config: Flux2Config,
    memory_strategy: gen_core::MemoryProviderContract,
    memory_numeric_tier: gen_core::MemoryNumericTier,
    loaded_spec: LoadSpec,
    tokenizer: Option<TextTokenizer>,
    adapters: Vec<mlx_gen::AdapterSpec>,
    residency: Residency<Flux2TextOwned, Flux2ControlHeavyOwned>,
}

/// FLUX.2-dev strict pose (sc-2292): load the dev snapshot + the Fun-Controlnet-Union control
/// checkpoint and assemble the [`Flux2DevControl`] generator, honoring [`LoadSpec::offload_policy`]
/// (sc-10840).
///
/// `spec.weights` must be the dev snapshot directory (tokenizer/ text_encoder/ transformer/ vae/);
/// `spec.control` (required) the Fun-Controlnet-Union checkpoint (a single `.safetensors` `File`, or
/// a `Dir`). The base loads manifest-aware (pre-quantized dev → packed); the bf16 control overlay
/// loads dense. The selected text encoder inherits the effective base transformer tier. An explicit
/// `spec.quantize` (Q4/Q8) additionally packs the dense control branch + VAE — a no-op on an already
/// packed base (the control patch embedder stays dense, since its in-features is not a multiple of
/// 64). A packed base selected without an explicit request leaves the control branch + VAE dense.
pub fn load_dev_control(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(format!(
            "{FLUX2_DEV_CONTROL_ID}: only the default precision is wired; drop the precision \
             override (Q4/Q8 = spec.quantize)"
        )));
    }
    // Shared load boilerplate (sc-8241): the base must be a snapshot dir, the control checkpoint is
    // required — checked up front (fail fast) so a missing control checkpoint errors before any
    // component loads.
    let root = require_base_dir(
        spec,
        FLUX2_DEV_CONTROL_ID,
        "a FLUX.2-dev snapshot directory",
    )?;
    require_control(
        spec,
        FLUX2_DEV_CONTROL_ID,
        "FLUX.2-dev-Fun-Controlnet-Union",
    )?;
    // F-181: a `Sequential` + `spec.quantize` load over a dense snapshot re-quantizes every generate.
    if let Some(q) = spec.quantize {
        if matches!(spec.offload_policy, OffloadPolicy::Sequential) {
            mlx_gen::residency::warn_sequential_requantize(FLUX2_DEV_CONTROL_ID, q.bits());
        }
    }
    let text_encoder_source = crate::config::DEV_ENCODER_CONTRACT.source_for_load(spec, root)?;
    let tokenizer = loader::load_validated_tokenizer_dev(&text_encoder_source)?;
    let memory_numeric_tier =
        crate::model::effective_dev_memory_numeric_tier(spec, FLUX2_DEV_CONTROL_ID)?;
    Ok(Box::new(Flux2DevControl {
        descriptor: descriptor_dev_control(),
        config: Flux2Config::dev(),
        memory_strategy: crate::memory_strategy::registered_dev_control_contract(spec)?,
        memory_numeric_tier,
        loaded_spec: spec.clone(),
        tokenizer: Some(tokenizer),
        adapters: spec.adapters.clone(),
        residency: build_control_residency_with_source(spec, text_encoder_source)?,
    }))
}

/// The policy→[`Residency`] dispatch for the FLUX.2 control variant (sc-10840). `Resident` eager-loads
/// the text encoder + control heavy bundle now; `Sequential` captures the two per-phase loaders and
/// loads nothing now. The text phase is the dev Mistral-3 encoder only (no caption upsample — the
/// control variant has no vision tower), reusing the shared [`Flux2TextOwned`]; the heavy loader builds
/// the control transformer (base + control branch) + VAE.
fn build_control_residency_with_source(
    spec: &LoadSpec,
    text_encoder_source: gen_core::ValidatedEncoderSource,
) -> Result<Residency<Flux2TextOwned, Flux2ControlHeavyOwned>> {
    let root = require_base_dir(
        spec,
        FLUX2_DEV_CONTROL_ID,
        "a FLUX.2-dev snapshot directory",
    )?;
    let effective_quant_bits =
        crate::model::effective_base_quant(spec, root, FLUX2_DEV_CONTROL_ID)?.map(Quant::bits);
    let text_encoder_load_time_quant_bits =
        text_encoder_source.load_time_quant_bits(effective_quant_bits, FLUX2_DEV_CONTROL_ID)?;
    build_control_residency_from_admitted_source(
        spec,
        text_encoder_source,
        text_encoder_load_time_quant_bits,
    )
}

fn build_control_residency_from_admitted_source(
    spec: &LoadSpec,
    text_encoder_source: gen_core::ValidatedEncoderSource,
    text_encoder_load_time_quant_bits: Option<i32>,
) -> Result<Residency<Flux2TextOwned, Flux2ControlHeavyOwned>> {
    let spec_heavy = spec.clone();
    Residency::request_scoped_from_policy(
        spec.offload_policy,
        move |_streamable| {
            load_control_text(&text_encoder_source, text_encoder_load_time_quant_bits)
        },
        // The control variant has no PiD overlay, so the heavy loader ignores `use_pid`.
        move |_use_pid, streamable| load_control_heavy(&spec_heavy, streamable),
    )
}

/// Load the dev Mistral-3 text encoder (+ optional Q4/Q8) — the phase-A component dropped first under
/// `Sequential`. No vision tower / projector (the control variant does not caption-upsample), so it
/// wraps the encoder in a text-only [`Flux2TextOwned`].
fn load_control_text(
    text_encoder_source: &gen_core::ValidatedEncoderSource,
    text_encoder_load_time_quant_bits: Option<i32>,
) -> Result<Flux2TextOwned> {
    text_encoder_source.read_unchanged(|source| {
        let mut text_encoder = loader::load_text_encoder_dev_from_source(source)?;
        if let Some(bits) = text_encoder_load_time_quant_bits {
            text_encoder.quantize(bits)?;
        }
        Ok(Flux2TextOwned {
            text_encoder,
            vision_tower: None,
            projector: None,
        })
    })
}

/// Load the control heavy bundle — the control transformer (dev DiT + the Fun-Controlnet-Union control
/// branch, from `spec.control`) and the VAE (+ Q4/Q8 + LoRA/LoKr residuals on the base DiT) — everything
/// but the text encoder. The control branch loads here with the DiT (the heavy phase), not the
/// text-encoder phase. Byte-identical to the pre-seam composition.
fn load_control_heavy(
    spec: &LoadSpec,
    stream_transformer_blocks: bool,
) -> Result<Flux2ControlHeavyOwned> {
    let root = require_base_dir(
        spec,
        FLUX2_DEV_CONTROL_ID,
        "a FLUX.2-dev snapshot directory",
    )?;
    let control = require_control(
        spec,
        FLUX2_DEV_CONTROL_ID,
        "FLUX.2-dev-Fun-Controlnet-Union",
    )?;
    let stream_blocks =
        crate::memory_strategy::dev_control_streamable(spec) && stream_transformer_blocks;
    let mut transformer = loader::load_control_transformer_dev_with(root, control, stream_blocks)?;
    let mut vae = loader::load_vae(root)?;
    if stream_blocks {
        // Arm and evict the lazy base block stack BEFORE runtime quantization so
        // `transformer.quantize` packs only the small resident trunk + control branch and records
        // `runtime_quant_bits` for streamed base blocks.
        let quant = crate::loader::read_component_quant(&root.join("transformer"))?;
        transformer.base_mut().arm_snapshot_block_stream(
            root.join("transformer"),
            Flux2Config::dev(),
            quant,
        );
        transformer.base_mut().finalize_block_stream()?;
    }
    if let Some(q) = spec.quantize {
        let bits = q.bits();
        transformer.quantize(bits)?;
        vae.quantize(bits)?;
    }
    // LoRA/LoKr (sc-2646): applied to the base DiT (the control branch is never an adapter target),
    // after quantization, as forward-time residuals. No-op when empty.
    if !spec.adapters.is_empty() {
        crate::adapters::apply_flux2_adapters(transformer.base_mut(), &spec.adapters)?;
    }
    Ok(Flux2ControlHeavyOwned { transformer, vae })
}

fn request_dev_control_transformer_window(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> Result<Option<usize>> {
    let window = crate::memory_strategy::transformer_window(req)?;
    if let Some(size) = window {
        let staged = mlx_gen::request_scope::requested_stage_residency(
            req.memory,
            spec.offload_policy == OffloadPolicy::Sequential,
        );
        if !crate::memory_strategy::dev_control_streamable(spec)
            || !staged
            || size != crate::memory_strategy::TRANSFORMER_WINDOW_SIZE as usize
        {
            return Err(Error::Unsupported(
                "flux2_dev_control: transformer windows require a streamable control load, staged residency, and the supported DiT block window".to_owned(),
            ));
        }
    }
    Ok(window)
}

impl Flux2DevControl {
    #[cfg(test)]
    fn new_for_tests(spec: &LoadSpec) -> Result<Self> {
        Ok(Self {
            descriptor: descriptor_dev_control(),
            config: Flux2Config::dev(),
            memory_strategy: crate::memory_strategy::registered_dev_control_contract(spec)?,
            memory_numeric_tier: crate::model::effective_dev_memory_numeric_tier(
                spec,
                FLUX2_DEV_CONTROL_ID,
            )?,
            loaded_spec: spec.clone(),
            tokenizer: None,
            adapters: spec.adapters.clone(),
            residency: Residency::sequential(
                || {
                    Err(Error::Msg(
                        "flux2 dev control: text encoder not loadable in a test-only instance"
                            .into(),
                    ))
                },
                |_use_pid| {
                    Err(Error::Msg(
                        "flux2 dev control: heavy bundle not loadable in a test-only instance"
                            .into(),
                    ))
                },
            ),
        })
    }

    /// Tokenize + encode the prompt into `(prompt_embeds, text_ids)` (the dev Mistral TE path; same
    /// as [`crate::model::Flux2`]'s `encode`). Takes the encoder as an argument so the residency seam's
    /// phase-A closure supplies either the warm-resident or the just-loaded `Sequential` encoder.
    fn encode(
        tokenizer: &TextTokenizer,
        text: &Flux2TextOwned,
        prompt: &str,
    ) -> Result<(Array, Array)> {
        let tok = tokenizer.tokenize(prompt)?;
        let (input_ids, attention_mask) = mlx_gen::tokenizer::to_arrays(&tok);
        let embeds = text
            .text_encoder
            .prompt_embeds(&input_ids, &attention_mask)?;
        let ids = prepare_text_ids(embeds.shape()[1] as usize);
        Ok((embeds, ids))
    }

    /// The optional img2img init image (a single `Reference`) + its strength (the per-reference
    /// strength wins over `req.strength`). More than one `Reference` is an error.
    fn resolve_reference<'a>(
        &self,
        req: &'a GenerationRequest,
    ) -> Result<Option<(&'a Image, Option<f32>)>> {
        let mut reference = None;
        for c in &req.conditioning {
            if let Conditioning::Reference { image, strength } = c {
                if reference.is_some() {
                    return Err(Error::Msg(format!(
                        "{FLUX2_DEV_CONTROL_ID}: a single img2img init reference is supported"
                    )));
                }
                reference = Some((image, strength.or(req.strength)));
            }
        }
        Ok(reference)
    }

    /// img2img init conditioning (same encode chain as [`crate::model::Flux2`]): resize → VAE-encode
    /// → NCHW → crop-to-even → match the target latent grid → 2×2 patchify → BN-normalize → pack.
    /// Returns the **clean** packed init latents `[1, lat_h·lat_w, 128]` (seed-independent).
    fn encode_init_latents(
        vae: &Flux2Vae,
        image: &Image,
        width: u32,
        height: u32,
    ) -> Result<Array> {
        let pre = preprocess_ref_image(image, width, height)?;
        let enc = vae.encode_mean(&pre)?;
        let enc = enc.transpose_axes(&[0, 3, 1, 2])?;
        let enc = crop_to_even(&enc)?;
        let enc = match_latent_spatial_size(&enc, (height / 8) as i32, (width / 8) as i32)?;
        let patchified = patchify_latents(&enc)?;
        let normed = vae.bn_normalize_nchw(&patchified)?;
        pack_latents(&normed)
    }

    /// Build the packed control context `[1, seq, 260]` from the pose/union control image — the
    /// fork's `pipeline_flux2_control.py`: VAE-encode → 2×2 patchify → BN-normalize → pack
    /// (`control_latents`, 128), concatenated with a zero inpaint **mask** (4) and a zero **inpaint
    /// latent** (128). For pure pose (no inpaint image / mask) the fork's mask is `1 − ones = 0` and
    /// the inpaint latent is a zeros tensor, so both are all-zero here. `seq` equals the target
    /// latent sequence (built at the same `width`/`height`), so the control context aligns 1:1 with
    /// the base image tokens.
    fn encode_control_context(
        &self,
        vae: &Flux2Vae,
        image: &Image,
        width: u32,
        height: u32,
    ) -> Result<Array> {
        let pre = preprocess_ref_image(image, width, height)?;
        let enc = vae.encode_mean(&pre)?; // NHWC [1,H/8,W/8,32]
        let enc = enc.transpose_axes(&[0, 3, 1, 2])?; // NCHW
        let enc = crop_to_even(&enc)?;
        let enc = match_latent_spatial_size(&enc, (height / 8) as i32, (width / 8) as i32)?;
        let patchified = patchify_latents(&enc)?; // [1,128,h,w]
        let control_lat = vae.bn_normalize_nchw(&patchified)?;
        // Union pose-only layout: pack the control latent → [1, seq, 128], then concat a zero mask
        // (1 latent channel × 2×2 patch = 4) + zero inpaint latent (= in_channels, 128) on the packed
        // feature axis → 260 = CONTROL_IN_DIM. The pack + channel-fill is `fun_control_context_from_latents`
        // (byte-golden'd against the fork's `pipeline_flux2_control` in `tests/fun_control_parity.rs`).
        let in_ch = self.config.in_channels as i32;
        let num_latent_channels = self.config.num_latent_channels as i32;
        let cc = fun_control_context_from_latents(&control_lat, in_ch, num_latent_channels)?;
        debug_assert_eq!(
            cc.shape()[2],
            CONTROL_IN_DIM,
            "control context must be 260ch"
        );
        Ok(cc)
    }

    fn generate_planned_with_observer(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<gen_core::GenerationReport> {
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
        let transformer_window = request_dev_control_transformer_window(&self.loaded_spec, req)?;
        mlx_gen::image_execution::policy_debug("flux2.transformer_window", &transformer_window);
        let decode_tiling = crate::memory_strategy::decode_tiling(req)?;
        let pag = self
            .descriptor
            .capabilities
            .resolve_pag(FLUX2_DEV_CONTROL_ID, req)?;
        mlx_gen::image_execution::policy_debug("flux2.pag", &pag);
        // Active NAG (dev's guidance is embedded, so CFG is off) encodes its negative caption with
        // the prompt; the control branch reads the positive caption only.
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Msg(format!("{FLUX2_DEV_CONTROL_ID}: model is not loaded")))?;
        // F-037: bail before the TE encode + the control-context / img2img VAE encodes (all pre-denoise).
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let steps = req.steps.unwrap_or(self.config_default_steps()) as usize;
        let guidance = plan.guidance();
        mlx_gen::image_execution::scalar("flux2.guidance", guidance);
        // dev is guidance-distilled: the scale is an embedded scalar (single forward), never true-CFG.
        let embedded_guidance = Some(guidance);
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(exec.observer()),
            _ => None,
        };
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        let run = gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);

        // `resolve_control` is cheap (reads `req.conditioning`), so resolve it before the residency
        // seam runs; the control-context VAE-encode happens in the heavy phase.
        let (control_image, control_scale) = self.resolve_control(req)?;
        observe_control_scale(control_scale);
        // Optional img2img init (the fork's `image`/`inpaint_image` seed) via a single `Reference`.
        let img2img = self.resolve_reference(req)?;
        let start_step = match &img2img {
            Some((_, strength)) => init_time_step(steps, *strength),
            None => 0,
        };

        let sched = schedule_with(steps, req.width, req.height, req.scheduler.as_deref())?;
        let sched =
            mlx_gen::FlowMatchEuler::from_sigmas(mlx_gen::resolve_flow_schedule_with_shift(
                req.scheduler.as_deref(),
                req.scheduler_shift,
                mlx_gen::gen_core::sampling::compute_mu(
                    mlx_gen::gen_core::sampling::image_seq_len(req.width, req.height),
                    steps,
                ),
                steps,
                &sched.sigmas,
            )?)?;
        let lat_h = (req.height / 16) as usize;
        let lat_w = (req.width / 16) as usize;
        let latent_ids = prepare_grid_ids(lat_h, lat_w, 0);
        let in_channels = self.config.in_channels as i32;
        let lifetimes = crate::memory_strategy::component_lifetimes(FLUX2_DEV_CONTROL_ID)?;
        let driver = self.residency.stage_driver(
            execution,
            lifetimes,
            mlx_gen::request_scope::requested_stage_residency(
                req.memory,
                self.residency.is_sequential(),
            ),
            transformer_window.is_some(),
        )?;

        // Staged residency lifecycle (sc-10840): under `Sequential` the seam loads the Mistral-3
        // encoder, encodes the prompt, materializes, then DROPS it + `clear_cache()` before the control
        // transformer + VAE load. The control-context + img2img-init VAE-encodes run in the heavy phase
        // (byte-identical — deterministic, TE-independent encodes).
        driver.run_two_phase(
            &req.cancel,
            // The control variant has no PiD overlay; `use_pid` is inert for the heavy loader.
            req.use_pid(),
            on_progress,
            |text: &Flux2TextOwned| -> Result<EncodedCaptions> {
                run.begin_conditioning()?;
                let (prompt_embeds, text_ids) = Self::encode(tokenizer, text, &req.prompt)?;
                let negative = nag
                    .map(|nag| Self::encode(tokenizer, text, &nag.negative_prompt))
                    .transpose()?;
                Ok((prompt_embeds, text_ids, negative))
            },
            |encoded| {
                let Some((prompt_embeds, _text_ids, negative)) = encoded else {
                    return Ok(());
                };
                materialize(prompt_embeds)?;
                if let Some((negative_embeds, _)) = negative {
                    materialize(negative_embeds)?;
                }
                Ok(())
            },
            |heavy, (prompt_embeds, text_ids, negative), on_progress| {
                let vae = &heavy.vae;
                // The control context + the clean img2img init latents are constant across steps + the
                // batch (they depend only on the image + dims, not the per-seed noise) — encode once.
                let control_context =
                    self.encode_control_context(vae, control_image, req.width, req.height)?;
                let clean_init = match &img2img {
                    Some((image, _)) if start_step > 0 => Some(Self::encode_init_latents(
                        vae, image, req.width, req.height,
                    )?),
                    _ => None,
                };
                // F-037: force the control-context (and any img2img init) VAE encode so the check
                // observes it, then honor a cancel arriving during that encode before the denoise loop.
                match &clean_init {
                    Some(ci) => materialize_all([&control_context, ci])?,
                    None => materialize(&control_context)?,
                }
                if req.cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                run.end_conditioning()?;

                // Compiled elementwise glue (sc-2963), shared with the base flux2 path. Scoped +
                // restored on drop by the RAII guard (F-007).
                let _compile_glue = crate::transformer::CompileGlueGuard::enable();

                let sampler_name = req.sampler.as_deref();
                let denoise_sigmas = &sched.sigmas[start_step..];
                let images = run.images_with_denoise_phases(
                    on_progress,
                    |seed| {
                        let noise =
                            create_noise(seed, req.width, req.height, self.config.in_channels)?;
                        match &clean_init {
                            Some(clean) => {
                                add_noise_by_interpolation(clean, &noise, sched.sigmas[start_step])
                            }
                            None => Ok(noise),
                        }
                    },
                    |seed, latents, on_progress| {
                        // Curated unified-framework solver (epic 7114 P3); the control branch is the
                        // `predict` closure. FLUX.2 feeds `sigma · 1000` as the transformer timestep (Sigma
                        // convention). Cancellation, the per-step `eval`, and progress live in
                        // `run_flow_sampler_with_phase_transition_spans`.
                        // sc-18317: the request's typed execution selections (graph-evaluation cadence /
                        // FFN chunk) overlay the control route's historical `OFF` base. An unset
                        // selection leaves `OFF`, so this route stays byte-for-byte the pre-sc-18317
                        // forward; the env knobs stay scoped to the base route they were introduced on
                        // (sc-6266), so nothing here changes for a deployment that only sets those.
                        let mem =
                            MemoryConfig::with_request(MemoryConfig::OFF, req.memory.as_ref());
                        let total_steps = denoise_sigmas.len().saturating_sub(1);
                        let canonical_solver =
                            mlx_gen::gen_core::sampling::canonical_solver_or_euler(sampler_name);
                        let mut eval_idx = 0usize;
                        let attention_plan = crate::memory_strategy::attention_plan(req);
                        let block_window = transformer_window.map(|size| (size, &req.cancel));
                        let predict = |latents: &Array, sigma: f32| -> Result<Array> {
                            let ts = sigma * 1000.0;
                            let current_eval = eval_idx;
                            eval_idx += 1;
                            let step_idx = mlx_gen::gen_core::sampling::step_index_for_eval(
                                canonical_solver,
                                current_eval,
                                total_steps,
                            );
                            let pos = heavy.transformer.forward_with_mem_pag_options(
                                latents,
                                &prompt_embeds,
                                &latent_ids,
                                &text_ids,
                                ts,
                                embedded_guidance,
                                &control_context,
                                control_scale,
                                &mem,
                                attention_plan,
                                block_window,
                                None,
                                negative.as_ref().zip(nag).map(
                                    |((negative, negative_ids), config)| {
                                        crate::transformer::Flux2Nag {
                                            negative,
                                            negative_ids,
                                            target_rows: latents.shape()[1],
                                            config,
                                        }
                                    },
                                ),
                            )?;
                            let step_pag = pag
                                .as_ref()
                                .map_or(0.0, |p| p.step_scale(step_idx, total_steps));
                            if step_pag > 0.0 {
                                materialize(&pos)?;
                                let layers = pag
                                    .as_ref()
                                    .map_or(&[][..], |p| p.step_layers(step_idx, total_steps));
                                let pert = heavy.transformer.forward_with_mem_pag_options(
                                    latents,
                                    &prompt_embeds,
                                    &latent_ids,
                                    &text_ids,
                                    ts,
                                    embedded_guidance,
                                    &control_context,
                                    control_scale,
                                    &mem,
                                    attention_plan,
                                    block_window,
                                    Some(layers),
                                    None,
                                )?;
                                Ok(add(
                                    &pos,
                                    &multiply(&subtract(&pos, &pert)?, scalar(step_pag))?,
                                )?)
                            } else {
                                Ok(pos)
                            }
                        };
                        let previews = mlx_gen::preview::PreviewCounter::new(denoise_sigmas);
                        run_flow_sampler_with_phase_transition_spans(
                            SamplerRun {
                                sampler_name,
                                sigmas: denoise_sigmas,
                                seed,
                                cancel: &req.cancel,
                                on_progress,
                            },
                            TimestepConvention::Sigma,
                            latents,
                            &run.plan().denoise_spans(),
                            Some(&run),
                            |latents, sigma| {
                                crate::preview::emit_flux_preview(
                                    &req.preview,
                                    &previews,
                                    denoise_sigmas,
                                    sigma,
                                    latents,
                                    lat_h as i32,
                                    lat_w as i32,
                                    vae,
                                );
                            },
                            predict,
                            None,
                        )
                    },
                    |_seed, final_latents, on_progress| {
                        materialize(&final_latents)?;
                        mlx_gen::memory_probe::clear_cache();
                        on_progress(Progress::Decoding);
                        // The PiD decode overlay (sc-7847) is wired on the FLUX.2 txt2img/edit path;
                        // `flux2_dev_control` is NOT in that story's model list, so it stays on the native
                        // VAE — mirroring the sc-7846 Z-Image Fun-ControlNet scoping decision.
                        let packed =
                            final_latents.reshape(&[1, lat_h as i32, lat_w as i32, in_channels])?;
                        let decoded = match &decode_tiling {
                            Some(tiling) => heavy.vae.decode_packed_latents_tiled(
                                &packed,
                                tiling,
                                Some(&req.cancel),
                            )?,
                            None => heavy.vae.decode_packed_latents(&packed)?,
                        }; // NHWC [1,H,W,3]
                        let nchw = decoded.transpose_axes(&[0, 3, 1, 2])?;
                        decoded_to_image(&nchw)
                    },
                )?;
                let executed_steps = denoise_sigmas.len().saturating_sub(1) as u32;
                let mut report =
                    gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
                report.pag = pag.map(|p| p.execution_report(executed_steps));
                report.nag = nag.map(|nag| nag.execution_report(executed_steps));
                Ok(report)
            },
        )
    }

    fn config_default_steps(&self) -> u32 {
        crate::config::DEFAULT_STEPS_DEV
    }
}

/// The prompt's embeds + ids, and the active NAG negative caption's.
type EncodedCaptions = (Array, Array, Option<(Array, Array)>);

/// Compile the weights-free FLUX.2-dev control trajectory for `req`.
pub fn compile_control_trajectory(
    req: &GenerationRequest,
) -> gen_core::Result<gen_core::RenderPlan> {
    let desc = descriptor_dev_control();
    validate_request(&desc, false, false, req)?;
    if !req
        .conditioning
        .iter()
        .any(|c| matches!(c, Conditioning::Control { .. }))
    {
        return Err(gen_core::Error::Msg(format!(
            "{FLUX2_DEV_CONTROL_ID}: requires a Control conditioning image (Conditioning::Control)"
        )));
    }
    let (sigmas, start_step, keep) = crate::model::resolved_schedule_for_request(
        &desc,
        crate::config::DEFAULT_STEPS_DEV,
        false,
        false,
        req,
    )?;
    let sliced = sigmas[start_step..].to_vec();
    let executed_steps = keep.saturating_sub(start_step).saturating_sub(1);
    let capture_sigma = *sliced.get(executed_steps).unwrap_or(&0.0);
    let guidance = req.guidance.unwrap_or(crate::config::DEFAULT_GUIDANCE_DEV);
    let sampler = req.sampler.as_deref().unwrap_or("flow_match_euler");
    gen_core::RenderPlan::packed_image_trajectory(
        &desc,
        req,
        gen_core::render::PackedImagePass {
            pixel_stride: crate::config::SIZE_MULTIPLE,
            token_width: 128,
            sampler,
            guidance,
            sigmas: sliced,
            executed_steps,
            capture_sigma,
        },
    )
}

pub(crate) fn compile_dev_control(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    if spec.precision != Precision::Bf16 {
        return Err(gen_core::Error::Msg(format!(
            "{FLUX2_DEV_CONTROL_ID}: only the default precision is wired; drop the precision \
             override (Q4/Q8 = spec.quantize)"
        )));
    }
    require_base_dir(
        spec,
        FLUX2_DEV_CONTROL_ID,
        "a FLUX.2-dev snapshot directory",
    )?;
    require_control(
        spec,
        FLUX2_DEV_CONTROL_ID,
        "FLUX.2-dev-Fun-Controlnet-Union",
    )?;
    request_dev_control_transformer_window(spec, req)?;
    compile_control_trajectory(req)
        .map(|plan| plan.bind_load(spec))
        .map(Some)
}

/// The Fun-Controlnet-Union is a *union* ControlNet (pose / canny / depth / … share one VAE-encoded
/// control path), so the input-agnostic default [`mlx_gen::AcceptedControlKinds::Any`] applies and all the
/// control boilerplate (resolve/validate-present + the load helpers above) comes from the shared
/// trait (sc-8241). The default message bodies already match this variant's wording, so no override
/// is needed.
impl ControlBranch for Flux2DevControl {
    fn model_id(&self) -> &'static str {
        FLUX2_DEV_CONTROL_ID
    }
}

impl Generator for Flux2DevControl {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        // Shared capability floor (size/count/guidance/negative/accepted conditioning + multiple-of-16),
        // then the shared control-present check (sc-8241's `ControlBranch::require_control_present`).
        // `is_edit = false`: the control variant requires a *Control* image, not an edit reference.
        validate_request(&self.descriptor, false, false, req)?;
        self.require_control_present(req)?;
        Ok(())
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
    ) -> gen_core::Result<gen_core::GenerationReport> {
        mlx_gen::image_execution::without_capture(|| {
            self.generate_report_observed(req, on_progress)
        })
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let (report_res, step_cache) = mlx_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_planned_with_observer(req, plan, execution, observer, on_progress)
        });
        let mut report = report_res?;
        report.step_cache = step_cache;
        Ok(report)
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        crate::memory_strategy::dev_control_safety_check(
            &self.memory_strategy,
            context,
            self.memory_numeric_tier,
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        crate::memory_strategy::prepare_dev_execution(
            &self.memory_strategy,
            context,
            self.memory_numeric_tier,
        )
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        let plan = compile_control_trajectory(req)?.bind_load(&self.loaded_spec);
        self.generate_planned_with_execution(req, &plan, None, None, on_progress)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        mlx_gen::image_execution::complete_planned_image_report_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                mlx_gen::image_execution::policy_debug(
                    "Flux2DevControl.memory_numeric_tier",
                    &self.memory_numeric_tier,
                );
                mlx_gen::image_execution::policy_debug(
                    "Flux2DevControl.loaded_sequential_residency",
                    &self.residency.is_sequential(),
                );
                mlx_gen::image_execution::applied_adapter_controls(
                    "Flux2DevControl.applied_adapter_controls",
                    &self.adapters,
                );
            },
        )
    }
}

impl Flux2DevControl {
    fn generate_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let report = self.generate_report_observed(req, on_progress)?;
        report.output.ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{FLUX2_DEV_CONTROL_ID}: generation completed without output"
            ))
        })
    }

    fn generate_report_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        let plan = compile_control_trajectory(req)?.bind_load(&self.loaded_spec);
        self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
    }
}

// The registration constant bridges the crate's rich `Result` into backend-neutral
// `gen_core::Result`. Its footprint is a direct function pointer so the public catalog's production
// callback mapping is mechanically testable without opening model artifacts. The `impl Generator`
// above stays hand-written because `validate` adds a control-conditioning check beyond the shared
// `validate_request`, so it is not the plain delegation `impl_generator!` expresses.
#[cfg(test)]
pub(crate) const DEV_CONTROL_REGISTRATION: gen_core::ModelRegistration =
    gen_core::ModelRegistration {
        descriptor: descriptor_dev_control,
        load: |spec| load_dev_control(spec).map_err(Into::into),
        footprint: Some(crate::model::dev_control_component_footprint),
    };

pub(crate) const DEV_CONTROL_MEMORY_REGISTRATION: gen_core::MemoryRegistration =
    gen_core::MemoryRegistration {
        provider_id: FLUX2_DEV_CONTROL_ID,
        contract: crate::memory_strategy::registered_dev_control_contract,
        safety_check: crate::memory_strategy::registered_dev_control_safety_check,
    };

pub(crate) const DEV_CONTROL_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: FLUX2_DEV_CONTROL_ID,
        valid_fixtures: crate::memory_strategy::registered_dev_fixture,
        prepare_execution: crate::memory_strategy::registered_dev_prepare_execution,
    };

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::{
        MemoryBudget, MemoryCacheState, MemoryGeometry, MemoryMode, MemoryNumericTier,
        MemoryRunContext, MemorySafetyDecision, MemorySelection, MemoryStrategy,
    };
    use mlx_gen::WeightsSource;

    #[test]
    fn descriptor_is_flux2_dev_control() {
        let d = descriptor_dev_control();
        assert_eq!(d.id, "flux2_dev_control");
        assert_eq!(d.family, "flux2");
        assert!(d.capabilities.accepts(ConditioningKind::Control));
        assert!(d.capabilities.accepts(ConditioningKind::Reference));
        // dev embedded guidance: guidance on, negative / true-CFG off; no KV cache; mac-only.
        assert!(d.capabilities.supports_guidance);
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_true_cfg);
        assert!(!d.capabilities.supports_kv_cache);
        assert!(d.capabilities.mac_only);
    }

    #[test]
    fn load_rejects_missing_control_weights() {
        // Without `spec.control`, load must fail on the missing control weights (proving the control
        // overlay is wired as a hard requirement) — not on the missing snapshot.
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let err = load_dev_control(&spec)
            .err()
            .expect("expected error")
            .to_string();
        assert!(err.contains("Fun-Controlnet-Union"), "got: {err}");
    }

    #[test]
    fn load_rejects_single_file_base() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/dev.safetensors".into()))
            .with_control(WeightsSource::File("/tmp/control.safetensors".into()));
        let err = load_dev_control(&spec)
            .err()
            .expect("expected error")
            .to_string();
        assert!(err.contains("snapshot directory"), "got: {err}");
    }

    fn tier_spec(
        root: &std::path::Path,
        packed_bits: Option<i32>,
        requested: Option<Quant>,
    ) -> LoadSpec {
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        std::fs::write(
            root.join("transformer/config.json"),
            packed_bits.map_or_else(
                || "{}".to_owned(),
                |bits| format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
            ),
        )
        .unwrap();
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()))
            .with_control(WeightsSource::File(
                "/nonexistent/control.safetensors".into(),
            ))
            .with_offload_policy(OffloadPolicy::Sequential);
        spec.quantize = requested;
        spec
    }

    fn bounded_admitted_control_source(
        root: &std::path::Path,
        policy: OffloadPolicy,
    ) -> (LoadSpec, gen_core::ValidatedEncoderSource) {
        let contract = crate::config::bounded_dev_encoder_contract();
        gen_core_testkit::write_encoder_contract_fixture(&root.join("text_encoder"), contract)
            .unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()))
            .with_control(WeightsSource::File(
                "/nonexistent/control.safetensors".into(),
            ))
            .with_offload_policy(policy);
        let source = contract
            .source_for_load(&spec, root)
            .expect("bounded source must exercise the real sealed-source admission path");
        (spec, source)
    }

    fn public_control_context(
        contract: &gen_core::MemoryProviderContract,
        tier: MemoryNumericTier,
    ) -> MemoryRunContext {
        MemoryRunContext {
            low_res_start: None,

            reference_resources: None,
            optimization_authority: mlx_gen::gen_core::MemoryOptimizationAuthority::Estimated,
            selection: MemorySelection {
                strategy: MemoryStrategy::Resident,
                parameters: Default::default(),
                tier,
            },
            calibration_abi: 0,
            calibration_fingerprint: String::new(),
            load_shape: contract.load_shape,
            mode: MemoryMode::TextToImage,
            has_reference: true,
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: 768,
                height: 768,
                batch: 1,
                frames: 1,
                reference_count: 1,
            },
            overlay: Some(crate::memory_strategy::DEV_CONTROL_OVERLAY.to_owned()),
            budget: MemoryBudget {
                total_bytes: 96 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: "flux2-dev-control-estimated-fallback".to_owned(),
        }
    }

    #[test]
    fn build_residency_sequential_defers_all_component_loads() {
        let fixture = tempfile::tempdir().unwrap();
        let (spec, source) =
            bounded_admitted_control_source(fixture.path(), OffloadPolicy::Sequential);
        let res = build_control_residency_from_admitted_source(&spec, source, None)
            .expect("Sequential must retain the admitted receipt and defer payload loads");
        assert!(
            res.is_sequential(),
            "Sequential policy must build a Sequential (deferred) residency"
        );
    }

    #[test]
    fn build_residency_resident_enters_payload_bracket_after_admission() {
        let fixture = tempfile::tempdir().unwrap();
        let (spec, source) =
            bounded_admitted_control_source(fixture.path(), OffloadPolicy::Resident);
        std::fs::write(
            fixture
                .path()
                .join("text_encoder/added-after-admission.safetensors"),
            [],
        )
        .unwrap();
        let err = build_control_residency_from_admitted_source(&spec, source, None)
            .err()
            .expect("Resident must immediately enter the admitted payload-load bracket");
        assert!(
            err.to_string()
                .contains("shard inventory changed after validation"),
            "expected eager payload-bracket mutation detection: {err}"
        );
    }

    #[test]
    fn control_numeric_tier_and_registered_safety_use_the_effective_base_tier() {
        let registry = crate::provider_registry().unwrap();
        let registration = registry
            .memory_strategy_registrations()
            .find(|registration| registration.provider_id == FLUX2_DEV_CONTROL_ID)
            .expect("DevControl memory registration");
        assert_eq!(
            registry
                .memory_strategy_registrations()
                .filter(|registration| registration.provider_id == FLUX2_DEV_CONTROL_ID)
                .count(),
            1
        );

        for (quant, bits) in [(Quant::Q4, 4), (Quant::Q8, 8)] {
            for prepacked in [false, true] {
                let fixture = tempfile::tempdir().unwrap();
                let spec = tier_spec(
                    fixture.path(),
                    prepacked.then_some(bits),
                    (!prepacked).then_some(quant),
                );
                let subject = Flux2DevControl::new_for_tests(&spec)
                    .unwrap_or_else(|error| panic!("Q{bits} prepacked={prepacked}: {error}"));
                let contract = subject
                    .memory_strategy_contract()
                    .expect("test control contract");
                assert_eq!(contract.provider_id, FLUX2_DEV_CONTROL_ID);
                assert_eq!(contract.load_shape, spec.load_shape);
                assert!(contract.calibration.is_none());
                assert_eq!(contract.asset_facts, Default::default());
                assert!(contract.conformance_errors().is_empty());
                assert!(contract
                    .strategies
                    .iter()
                    .all(|capability| match capability.strategy {
                        MemoryStrategy::Resident
                        | MemoryStrategy::StagedResidency
                        | MemoryStrategy::BoundedDecode
                        | MemoryStrategy::BoundedAttention => {
                            capability.support == gen_core::MemoryStrategySupport::Implemented
                        }
                        MemoryStrategy::BoundedTransformerResidency => {
                            capability.support == gen_core::MemoryStrategySupport::Missing
                        }
                    }));
                let deferred_spec = spec
                    .clone()
                    .with_offload_policy(OffloadPolicy::Sequential)
                    .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization);
                let deferred_contract = (registration.contract)(&deferred_spec).unwrap();
                assert_eq!(
                    deferred_contract
                        .capability(MemoryStrategy::BoundedTransformerResidency)
                        .unwrap()
                        .support,
                    gen_core::MemoryStrategySupport::Implemented
                );
                let tier = MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: Some(quant),
                    component_precision_floors: &[],
                };
                let context = public_control_context(contract, tier);
                assert_eq!(
                    subject.memory_strategy_safety_check(&context),
                    MemorySafetyDecision::Accept,
                    "test control Q{bits} prepacked={prepacked}"
                );

                let registered_contract = (registration.contract)(&spec).unwrap();
                assert_eq!(registered_contract, *contract);
                assert_eq!(
                    (registration.safety_check)(&spec, &registered_contract, &context),
                    MemorySafetyDecision::Accept,
                    "registered Q{bits} prepacked={prepacked}"
                );
                let mut wrong_tier = context.clone();
                wrong_tier.selection.tier.quant = Some(if quant == Quant::Q4 {
                    Quant::Q8
                } else {
                    Quant::Q4
                });
                for decision in [
                    subject.memory_strategy_safety_check(&wrong_tier),
                    (registration.safety_check)(&spec, &registered_contract, &wrong_tier),
                ] {
                    let MemorySafetyDecision::Reject { reason } = decision else {
                        panic!("wrong Q{bits} control tier must reject")
                    };
                    assert!(reason.contains("does not match loaded tier"), "{reason}");
                }
                assert!(DEV_CONTROL_REGISTRATION.footprint.is_some());
            }
        }
    }

    #[test]
    fn control_contract_rejects_tier_mismatches_and_non_control_public_contexts() {
        let registry = crate::provider_registry().unwrap();
        let registration = registry
            .memory_strategy_registrations()
            .find(|registration| registration.provider_id == FLUX2_DEV_CONTROL_ID)
            .unwrap();
        for (stored_bits, requested) in [(4, Quant::Q8), (8, Quant::Q4)] {
            let fixture = tempfile::tempdir().unwrap();
            let mismatch = tier_spec(fixture.path(), Some(stored_bits), Some(requested));
            let tier_error =
                crate::model::effective_dev_memory_numeric_tier(&mismatch, FLUX2_DEV_CONTROL_ID)
                    .expect_err("control numeric tier must reject a requested/stored mismatch")
                    .to_string();
            assert!(
                tier_error.contains(FLUX2_DEV_CONTROL_ID) && tier_error.contains("pre-quantized"),
                "{tier_error}"
            );
            let contract = (registration.contract)(&mismatch).unwrap();
            let context = public_control_context(
                &contract,
                MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: Some(requested),
                    component_precision_floors: &[],
                },
            );
            let MemorySafetyDecision::Reject { reason } =
                (registration.safety_check)(&mismatch, &contract, &context)
            else {
                panic!("registered mismatch must reject")
            };
            assert!(
                reason.contains(FLUX2_DEV_CONTROL_ID) && reason.contains("pre-quantized"),
                "{reason}"
            );
        }

        let fixture = tempfile::tempdir().unwrap();
        let spec = tier_spec(fixture.path(), Some(4), None);
        let subject = Flux2DevControl::new_for_tests(&spec).unwrap();
        let contract = subject.memory_strategy_contract().unwrap();
        let tier = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        };
        let exact = public_control_context(contract, tier);
        for wrong in [
            {
                let mut context = exact.clone();
                context.overlay = None;
                context
            },
            {
                let mut context = exact.clone();
                context.mode = MemoryMode::ImageToImage;
                context.has_reference = true;
                context.geometry.reference_count = 1;
                context
            },
            {
                let mut context = exact.clone();
                context.use_pid = true;
                context
            },
        ] {
            let MemorySafetyDecision::Reject { reason } =
                subject.memory_strategy_safety_check(&wrong)
            else {
                panic!("non-control public context must reject: {wrong:?}")
            };
            assert!(reason.contains(FLUX2_DEV_CONTROL_ID), "{reason}");
        }

        let mut missing_control = spec.clone();
        missing_control.control = None;
        let registered_contract = (registration.contract)(&missing_control).unwrap();
        let MemorySafetyDecision::Reject { reason } =
            (registration.safety_check)(&missing_control, &registered_contract, &exact)
        else {
            panic!("registered control safety must reject a missing control artifact")
        };
        assert!(reason.contains("Fun-Controlnet-Union"), "{reason}");
    }
}

fn observe_control_scale(control_scale: f32) {
    mlx_gen::image_execution::scalar("flux2.control_scale", control_scale);
}

#[cfg(test)]
mod execution_policy_tests {
    use super::*;

    fn capture(observe: impl FnOnce()) -> mlx_gen::gen_core::generator::ExecutionIdentity {
        let descriptor = crate::model_control::descriptor_dev_control();
        mlx_gen::image_execution::complete_image_attempt(
            &descriptor,
            &mlx_gen::CancelFlag::new(),
            || {
                mlx_gen::image_execution::policy_debug("test.output", &"rgb8");
                observe();
                mlx_gen::image_execution::sampled_native(
                    "test-metadata",
                    "resolved-sigmas",
                    mlx_rs::Dtype::Float32,
                    &[1.0, 0.5, 0.0],
                    17,
                );
                Ok(mlx_gen::GenerationOutput::Images(vec![mlx_gen::Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                }]))
            },
        )
        .unwrap()
        .execution
    }

    #[test]
    fn execution_control_strength_distinguishes_same_seed_and_schedule() {
        let weak = capture(|| observe_control_scale(0.25));
        let strong = capture(|| observe_control_scale(0.75));
        let weak = weak.resolved().unwrap();
        let strong = strong.resolved().unwrap();
        assert_eq!(weak.randomness, strong.randomness);
        assert_eq!(weak.schedule, strong.schedule);
        assert_ne!(weak.provider_choices, strong.provider_choices);
    }
}
