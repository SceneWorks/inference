//! Native Ideogram 4.6 Dev: packed reference conditioning and CFG-free sampling.

use std::sync::Arc;

use gen_core_family::ideogram_4_6::magic_prompt::{
    plan_prompt, resolve_prompt, MagicPromptAssets, MagicPromptStage, PromptPlan, MAX_NEW_TOKENS,
};
use gen_core_family::ideogram_4_6::{
    format_prompt, plan_request, reference_latent_norm, reference_position_ids,
    validate_text_tokens, Plan, DEFAULT_STEPS, IMAGE_POSITION_OFFSET, LATENT_SCALE, LATENT_SHIFT,
    MAX_TEXT_TOKENS, REFERENCE_PATCH_SIZE,
};
use mlx_gen::attention::{AttentionBudget, AttentionPlan};
use mlx_gen::codecs::kl2d::{
    bounded_vae_attention_plan, unpatchify_nhwc_patch_first, AutoencoderKl2d, Kl2dHooks,
};
use mlx_gen::driver::{run_mlx_driver_slices, DriverRunState, SliceSpec, StepHooks};
use mlx_gen::gen_core::nag::AttnNag;
use mlx_gen::gen_core::{self, BoundaryState, FamilyDriverSpec, ModelBinding, PreviewSupport};
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::{
    default_seed, CancelFlag, Error, GenerationOutput, GenerationRequest, Generator, Image,
    LoadSpec, ModelDescriptor, Progress, Residency, Result, TilingConfig, WeightsSource,
};
use mlx_rs::ops::{add, concatenate_axis, divide, multiply, subtract};
use mlx_rs::{random, Array};

use crate::config::Ideogram4DitConfig;
use crate::loader::{load_46_transformer, load_46_vae, load_text_encoder_component, DevSnapshot};
use crate::magic_prompt::MagicPromptModel;
use crate::memory_strategy;
use crate::pipeline::{
    decoded_rgb8, encode_prompt, ideogram_euler_driver_support, IdeogramEulerDriver,
    IdeogramRunOptions, IdeogramVelocityForward, AE_SCALE, PATCH,
};
use crate::text_encoder::Ideogram4TextEncoder;
use crate::transformer::model::PreparedConditioning;
use crate::Ideogram4Transformer;

pub use gen_core_family::ideogram_4_6::PROVIDER_ID as MODEL_ID;

const DRIVER_ID: &str = "mlx_ideogram_4_6_euler";
const OUTPUT_STRIDE: u32 = PATCH * AE_SCALE;
const LATENT_CHANNELS: i32 = 32;

// At the VAE's full resolution a BF16 128-channel feature map takes 256 MiB at
// 1024². At 4096², Metal Winograd allocates ~14 GiB for two transformed maps
// alone. Reuse KL2D's halo tiling and global GroupNorm above the smaller canvas.
const DENSE_VAE_MAX_PIXELS: u64 = 1024 * 1024;

/// Register BF16 and stored affine DiT/Qwen weights with the canonical BF16 codec.
pub fn route() -> gen_core::RouteRecord {
    let mut route = crate::model::route_turbo();
    route.route_id = MODEL_ID;
    route.structure.text_encoders.encoders[0].max_sequence_length = Some(MAX_TEXT_TOKENS as u32);
    route.structure.text_encoders.max_prompt_tokens = Some(MAX_TEXT_TOKENS as u32);
    route.structure.text_encoders.supports_prompt_enhancement = true;
    route.structure.text_encoders.max_enhance_tokens = Some(MAX_NEW_TOKENS);
    route.structure.conditioning.kinds = vec![
        mlx_gen::ConditioningKind::Reference,
        mlx_gen::ConditioningKind::MultiReference,
    ];
    // Dev guidance defaults to 1.0, which is CFG off.
    route.structure.denoiser = ModelBinding::family_driver(
        FamilyDriverSpec::new(ideogram_euler_driver_support(DRIVER_ID)).with_nag(
            crate::config::nag_capability(crate::config::NAG_CFG_OFF_GUIDANCE),
        ),
    );
    route.structure.latent_codec.output_latent_space = None;
    route.structure.latent_codec.normalization = Some(gen_core::LatentNormalization::PerChannel(
        gen_core::LatentNormalizationStats::from_vectors(MODEL_ID, &LATENT_SHIFT, &LATENT_SCALE),
    ));
    route.structure.upsamplers = Default::default();
    // Dev admits plain transformer LoRA only (no LoKr), routed through the same canonical
    // Ideogram table as the 4.0 routes and the Candle Dev twin: PEFT `transformer.` keys strip to
    // the native DiT module paths `adapters::dev_adapters` installs onto.
    route.structure.adapters =
        gen_core::AdapterSurface::lora_only(gen_core::AdapterInstallPolicy::ForwardResidual)
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "ideogram-mlx",
                "transformer",
                gen_core::adapter_routing::families::ideogram_alias_table(),
                true,
            ));
    route.structure.residency.lifetime_graph[1].components = vec!["ideogram_4_6_dit", "flux2_ae"];
    route.structure.weight_plan.supported_quants = &[gen_core::Quant::Q4, gen_core::Quant::Q8];
    route.structure.weight_plan.plan = Some(crate::weight_plan::ideogram_46_weight_plan(MODEL_ID));
    route.structure.output.preview = PreviewSupport::Unsupported;
    route.structure.supported_family_extensions = vec![gen_core::FamilyExtensionKind::Ideogram46];
    let mut memory = memory_strategy::memory_contract_spec("ideogram-4-6-dev");
    memory.load_rules.validate_supported_quants_from_weight_plan = true;
    memory.load_rules.allow_adapters = true;
    memory.load_rules.allow_pid_when_clean_base = false;
    route.structure.memory_contract = Some(memory);
    route.limits.min_size = gen_core_family::ideogram_4_6::MIN_IMAGE_SIDE;
    route.limits.max_size = gen_core_family::ideogram_4_6::MAX_IMAGE_SIDE;
    route.limits.size_floor = gen_core::SizeFloor::ResolvedDownstreamExplicitGrid {
        multiple: OUTPUT_STRIDE,
    };
    route.defaults.steps = Some(DEFAULT_STEPS);
    // Upstream requires an explicit size for text-to-image, and infers both dimensions for edits.
    route.defaults.dimensions = None;
    route.bindings =
        gen_core::RouteBindings::generator(descriptor, |spec| load(spec).map_err(Into::into))
            .with_footprint(component_footprint)
            .with_memory_registration(gen_core::MemoryRegistration {
                provider_id: MODEL_ID,
                contract: |spec| memory_strategy::memory_strategy_contract(MODEL_ID, spec),
                safety_check: memory_strategy::registered_safety_check,
            })
            .with_memory_runtime_facts(memory_strategy::runtime_facts)
            .with_reference_workspace(reference_workspace_bytes)
            .with_memory_execution_registration(gen_core::MemoryExecutionRegistration {
                provider_id: MODEL_ID,
                valid_fixtures: memory_strategy::registered_valid_fixture,
                prepare_execution: |spec, contract, context| {
                    memory_strategy::registered_prepare_execution(MODEL_ID, spec, contract, context)
                },
            });
    route
}

pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// Count the final raw or structured prompt with the exact selected tokenizer and chat framing.
pub fn prompt_token_count(
    spec: &LoadSpec,
    prompt: &str,
    has_references: bool,
) -> gen_core::Result<usize> {
    spec.read_prepared_files_unchanged(|| {
        let tokenizer = DevSnapshot::from_spec(spec)?.load_tokenizer()?;
        Ok(tokenize(&tokenizer, prompt, has_references)?.len())
    })
}

fn tokenize(tokenizer: &TextTokenizer, prompt: &str, has_references: bool) -> Result<Vec<i32>> {
    let tokens = tokenizer.encode_ids(&format_prompt(prompt, has_references), false)?;
    validate_text_tokens(tokens.len())?;
    Ok(tokens)
}

pub(crate) fn component_footprint(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::PerComponentBytes> {
    DevSnapshot::from_spec(spec)?
        .footprint()
        .map_err(Into::into)
}

struct RenderComponents {
    dit: Ideogram4Transformer,
    vae: AutoencoderKl2d,
}

struct Ideogram46 {
    descriptor: ModelDescriptor,
    spec: LoadSpec,
    memory: gen_core::MemoryProviderContract,
    tokenizer: TextTokenizer,
    snapshot: Arc<DevSnapshot>,
    residency: Residency<Ideogram4TextEncoder, RenderComponents>,
}

/// Load the official BF16 snapshot or an explicitly supplied pair of stored affine components.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    if !memory_strategy::dev_overlays_supported(spec) {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID} only accepts Dev transformer LoRA overlays"
        )));
    }
    let snapshot = Arc::new(DevSnapshot::from_spec(spec)?);
    let adapters = crate::adapters::dev_adapters(spec)?;
    let tokenizer = snapshot.load_tokenizer()?;
    let route = route();
    let mode = gen_core::RouteMemoryDerivationMode::Production;
    route.validate_memory_load(spec, mode)?;
    let memory = route.derive_memory_contract_with_overrides(
        spec,
        mode,
        memory_strategy::dev_runtime_facts(spec, &snapshot)?,
    )?;
    if memory.asset_facts.overlay_bytes < adapters.resident_bytes() {
        return Err(Error::Unsupported(
            "Dev adapter file changed between validation and memory admission".into(),
        ));
    }
    let text = Arc::clone(&snapshot);
    let render = Arc::clone(&snapshot);
    let residency = Residency::request_scoped_from_policy(
        spec.offload_policy,
        move |_| load_text_encoder_component(&text.text),
        move |_, streamed| {
            let mut dit = load_46_transformer(&render.transformer, streamed)?;
            adapters.install(&mut dit)?;
            dit.compact_streamed_adapters();
            Ok(RenderComponents {
                dit,
                vae: load_46_vae(&render.vae)?,
            })
        },
    )?;
    let mut descriptor = route.compute_descriptor();
    descriptor.capabilities.supports_guidance = !spec.adapters.is_empty();
    Ok(Box::new(Ideogram46 {
        descriptor,
        spec: spec.clone(),
        memory,
        tokenizer,
        snapshot,
        residency,
    }))
}

impl Ideogram46 {
    fn validated<'a>(
        &self,
        req: &'a GenerationRequest,
    ) -> Result<(Plan<'a>, PromptPlan, Option<Vec<i32>>)> {
        self.descriptor
            .capabilities
            .validate_request(MODEL_ID, req)?;
        let plan = plan_request(req)?;
        let mode = plan_prompt(req, &plan)?;
        let tokens = if mode.needs_magic() {
            None
        } else {
            Some(tokenize(
                &self.tokenizer,
                &req.prompt,
                !plan.references.is_empty(),
            )?)
        };
        Ok((plan, mode, tokens))
    }

    fn prepare_prompt(
        &self,
        req: &GenerationRequest,
        plan: &Plan<'_>,
        mode: PromptPlan,
        tokens: Option<Vec<i32>>,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<i32>> {
        if let Some(tokens) = tokens {
            resolve_prompt(req, plan, mode, None, |_, _| {
                unreachable!("literal caption never invokes Magic Prompt")
            })?;
            return Ok(tokens);
        }

        // The render's sealed inventory describes its own selected tier. Magic uses the
        // canonical publisher's BF16 encoder even when the render uses an affine pack.
        let root = self.snapshot.root();
        let mut magic_spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()));
        let pins =
            gen_core_family::ideogram_4_6::artifacts::bind_magic_prompt_files(&magic_spec, root)?;
        magic_spec.prepare_with_file_pins(pins.iter().cloned())?;
        let text_source = self.snapshot.magic_prompt_text(&magic_spec)?;
        let text_config = magic_spec
            .prepared_file_pins()
            .get(&root.join("text_encoder/config.json"))
            .ok_or_else(|| {
                Error::Msg("Ideogram Magic Prompt has no sealed text configuration".into())
            })?;
        let assets = MagicPromptAssets::load(root)?;
        let mut model = None;
        let prompt = resolve_prompt(req, plan, mode, Some(&assets), |turn, sampling| {
            let final_turn = turn.stage != MagicPromptStage::TextToImageBrief;
            let active = match model {
                Some(ref active) => active,
                None => model.insert(
                    MagicPromptModel::load(
                        &text_source,
                        text_config,
                        &assets,
                        sampling.stop_tokens,
                        &req.cancel,
                    )
                    .inspect_err(|_| {
                        // A failed cold load can leave allocator buffers even without a model.
                        mlx_gen::residency::drain_allocator_cache();
                    })?,
                ),
            };
            let response = active.generate(turn, sampling, &req.cancel, progress)?;
            if final_turn {
                // The resolver can call the consumer as soon as it receives the last response.
                model.take().map_or(Ok(()), MagicPromptModel::release)?;
            }
            Ok(response)
        });
        let release = model.map_or(Ok(()), MagicPromptModel::release);
        let prompt = prompt?;
        release?;
        req.cancel.check_or(|| Error::Canceled)?;
        for pin in &pins {
            pin.verify_unchanged()?;
        }
        let tokens = tokenize(&self.tokenizer, &prompt, !plan.references.is_empty())?;
        progress(Progress::PromptUpsamplingComplete);
        Ok(tokens)
    }

    fn run(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        req.cancel.check_or(|| Error::Canceled)?;
        self.snapshot.verify_components()?;
        let (plan, mode, tokens) = self.validated(req)?;
        if let Some(execution) = execution {
            validate_admitted_geometry(
                &plan,
                execution.geometry,
                execution.reference_resources.as_ref(),
            )?;
            if execution
                .request_output_size
                .is_some_and(|size| plan.output_size != size)
            {
                return Err(Error::Unsupported(format!(
                    "{MODEL_ID}: final output size differs from the admitted request"
                )));
            }
        }
        // Evict any warm render pair within the shared stage driver before the private
        // adapted Qwen instance loads. The prepare phase drops it before stock encoding.
        let stage = mode.needs_magic()
            || mlx_gen::request_scope::requested_stage_residency(
                req.memory,
                self.residency.is_sequential(),
            );
        let window = memory_strategy::transformer_window(MODEL_ID, &self.spec, req)?;
        let tiling = memory_strategy::decode_tiling(MODEL_ID, req)?;
        let options = IdeogramRunOptions {
            attention_plan: memory_strategy::attention_plan(req),
            decode_tiling: tiling.as_ref(),
            block_window: window,
            // Dev carries its NAG caption through `render`.
            nag: None,
        };
        let lifetimes = memory_strategy::component_lifetimes(MODEL_ID)?;
        let output = self
            .residency
            .stage_driver(execution, lifetimes, stage, window.is_some())?
            .run_two_phase_with_prepare(
                &req.cancel,
                false,
                progress,
                |progress| self.prepare_prompt(req, &plan, mode, tokens, progress),
                |encoder, tokens| {
                    mlx_gen::image_execution::policy(
                        "ideogram_4_6_framed_prompt_tokens",
                        serde_json::json!(tokens.len()),
                    );
                    let conditional = encode_prompt(encoder, &tokens)?;
                    let empty = if req.guidance.is_some_and(|g| g > 1.) {
                        let empty = self
                            .tokenizer
                            .encode_ids(&format_prompt("", false), false)?;
                        Some(encode_prompt(encoder, &empty)?)
                    } else {
                        None
                    };
                    // NAG (SW-7519): the negative caption is framed like the prompt.
                    let negative = match req
                        .negative_conditioning_prompt(false)
                        .filter(|_| req.active_nag().is_some())
                    {
                        Some(negative) => {
                            let ids = self.tokenizer.encode_ids(
                                &format_prompt(negative, !plan.references.is_empty()),
                                false,
                            )?;
                            validate_text_tokens(ids.len())?;
                            Some(encode_prompt(encoder, &ids)?)
                        }
                        None => None,
                    };
                    Ok((conditional, empty, negative))
                },
                |bundle| {
                    if let Some((conditional, empty, negative)) = bundle {
                        mlx_gen::exec_policy::materialize(conditional)?;
                        for extra in [empty, negative].into_iter().flatten() {
                            mlx_gen::exec_policy::materialize(extra)?;
                        }
                    }
                    Ok(())
                },
                |components, (conditional, empty, negative), progress| {
                    render(
                        &components.dit,
                        &components.vae,
                        req,
                        &plan,
                        (&conditional, empty.as_ref(), negative.as_ref()),
                        options,
                        progress,
                    )
                },
            )?;
        self.snapshot.verify_components()?;
        Ok(output)
    }
}

impl Generator for Ideogram46 {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        self.validated(req).map(|_| ()).map_err(Into::into)
    }

    /// SW-7522: price active NAG at the canvas and packed reference rows `plan_request` renders.
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        gen_core_family::ideogram_4_6::ideogram_4_6_nag_workspace_bytes(
            &self.descriptor.capabilities,
            req,
        )
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        mlx_gen::image_execution::without_capture(|| self.run(req, None, progress))
            .map_err(Into::into)
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        memory_strategy::safety_check(
            &self.memory,
            self.spec.precision,
            self.spec.quantize,
            context,
        )
    }

    fn prepare_memory_execution(
        &self,
        request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let output_size = if context.reference_resources.is_some() {
            let plan = plan_request(request)?;
            validate_admitted_geometry(
                &plan,
                context.geometry,
                context.reference_resources.as_ref(),
            )?;
            Some(plan.output_size)
        } else {
            None
        };
        let execution = memory_strategy::prepare_execution(
            MODEL_ID,
            &self.memory,
            self.spec.precision,
            self.spec.quantize,
            context,
        )?;
        Ok(execution.map(|handle| {
            if let Some(output_size) = output_size {
                handle.with_request_size((request.width, request.height), output_size)
            } else {
                handle
            }
        }))
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, progress)
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let output = mlx_gen::image_execution::without_capture(|| self.run(req, None, progress))?;
        self.report(req, output)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        _observer: Option<&mut dyn gen_core::PhaseObserver>,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        if let Some(execution) = execution {
            execution.validate_admitted_request(req)?;
        }
        mlx_gen::image_execution::complete_image_report_attempt(
            self.descriptor(),
            &req.cancel,
            || {
                mlx_gen::image_execution::policy_debug(
                    "Ideogram46.precision",
                    &self.spec.precision,
                );
                mlx_gen::image_execution::policy_debug("Ideogram46.quantize", &self.spec.quantize);
                let mut progress =
                    |event| mlx_gen::image_execution::without_capture(|| progress(event));
                let output = self.run(req, execution, &mut progress)?;
                self.report(req, output)
            },
        )
    }
}

impl Ideogram46 {
    /// The report of one render, with the NAG receipt (SW-7519) from the declared capability.
    fn report(
        &self,
        req: &GenerationRequest,
        output: GenerationOutput,
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let mut report = gen_core::GenerationReport::from_output(output);
        report.nag = crate::model::nag_report(
            &self.descriptor,
            req,
            req.steps.unwrap_or(DEFAULT_STEPS) as usize,
        )?;
        Ok(report)
    }
}

fn validate_admitted_geometry(
    plan: &Plan<'_>,
    geometry: gen_core::MemoryGeometry,
    reference_resources: Option<&gen_core::MemoryReferenceResourceFacts>,
) -> Result<()> {
    if plan.generation_size != (geometry.width, geometry.height)
        || plan.reference_resources().as_ref() != reference_resources
    {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: admitted canvas or ordered reference resources differ from the render request"
        )));
    }
    Ok(())
}

pub(crate) fn render(
    dit: &Ideogram4Transformer,
    vae: &AutoencoderKl2d,
    req: &GenerationRequest,
    plan: &Plan<'_>,
    text: (&Array, Option<&Array>, Option<&Array>),
    options: IdeogramRunOptions<'_>,
    progress: &mut dyn FnMut(Progress),
) -> Result<GenerationOutput> {
    let (text, empty, negative) = text;
    // NAG (SW-7519): the negative caption joins the conditional sequence; CFG does not run.
    let nag = req.active_nag().zip(negative);
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    let (width, height) = plan.generation_size;
    let (grid_h, grid_w) = (
        (height / OUTPUT_STRIDE) as i32,
        (width / OUTPUT_STRIDE) as i32,
    );
    let num_text = text.shape()[1] as usize;
    let mut positions = packed_position_ids(plan, num_text, grid_h, grid_w);
    if let Some((_, negative)) = nag {
        // The negative caption restarts at the origin, as it would alone: the output image sits at a
        // fixed offset. Shared references keep the positive caption's positions. Mirrors Candle.
        positions.extend((0..negative.shape()[1]).map(|i| [i; 3]));
    }
    let attention_plan = dit_attention_plan(options.attention_plan, positions.len(), &req.cancel);
    let position_ids = Array::from_slice(positions.as_flattened(), &[1, positions.len() as i32, 3]);
    let mut references = Vec::with_capacity(plan.references.len());
    for reference in &plan.references {
        req.cancel.check_or(|| Error::Canceled)?;
        let image = reference.prepare()?;
        req.cancel.check_or(|| Error::Canceled)?;
        let tokens = encode_latent(vae, &image, true, &req.cancel)?;
        mlx_gen::exec_policy::materialize(&tokens)?;
        references.push(tokens);
    }
    let reference_tokens = match references.as_slice() {
        [] => None,
        [tokens] => Some(tokens.clone()),
        _ => Some(concatenate_axis(&references.iter().collect::<Vec<_>>(), 1)?),
    };
    let image_tokens = grid_h * grid_w;
    let prep = dit.prepare_46_guided(
        text,
        nag.map(|(_, negative)| negative),
        reference_tokens.as_ref(),
        &position_ids,
        image_tokens,
    )?;
    let nag_layout = nag
        .map(|(_, negative)| {
            crate::transformer::model::nag_layout(
                num_text,
                reference_tokens
                    .as_ref()
                    .map_or(0, |tokens| tokens.shape()[1]) as usize,
                image_tokens as usize,
                negative.shape()[1] as usize,
            )
        })
        .transpose()?;
    let uncond = empty
        .filter(|_| nag.is_none())
        .map(|empty| {
            let positions =
                crate::dev::position_ids(vec![], empty.shape()[1] as usize, grid_h, grid_w);
            let ids = Array::from_slice(positions.as_flattened(), &[1, positions.len() as i32, 3]);
            dit.prepare_46(empty, None, &ids, image_tokens)
        })
        .transpose()?;
    let forward = DevForward {
        dit,
        uncond: uncond.as_ref(),
        prep: &prep,
        nag: nag
            .zip(nag_layout.as_ref())
            .map(|((config, _), layout)| AttnNag { layout, config }),
        options: IdeogramRunOptions {
            attention_plan,
            ..options
        },
        cancel: &req.cancel,
    };
    let steps = req.steps.unwrap_or(DEFAULT_STEPS) as usize;
    let times = plan.sampling_times(steps);
    let driver = IdeogramEulerDriver::new_sampled(
        DRIVER_ID,
        times.clone(),
        req.guidance.unwrap_or(1.),
        forward,
    );
    let base_seed = req.seed.unwrap_or_else(default_seed);
    let mut images = Vec::with_capacity(req.count as usize);
    let decode_hooks = VaeAttention::new(width, height, &req.cancel);
    let default_tiling = (options.decode_tiling.is_none() && needs_vae_conv_tiling(width, height))
        .then(|| {
            TilingConfig::spatial_only(
                memory_strategy::DECODE_TILE_EDGE as i32,
                memory_strategy::DECODE_OVERLAP as i32,
            )
        });
    let decode_tiling = options.decode_tiling.or(default_tiling.as_ref());
    for index in 0..req.count {
        req.cancel.check_or(|| Error::Canceled)?;
        let seed = base_seed.wrapping_add(index as u64);
        let key = random::key(seed)?;
        let noise = random::normal::<f32>(
            &[1, image_tokens, LATENT_SHIFT.len() as i32],
            None,
            None,
            Some(&key),
        )?;
        let mut materialize_step = |_: &_, latent: &Array| {
            mlx_gen::exec_policy::materialize(latent).map_err(gen_core::Error::from)
        };
        let mut hooks = StepHooks::new(progress);
        hooks.on_materialize = Some(&mut materialize_step);
        let slice = SliceSpec {
            geometry: Some((width, height)),
            ..SliceSpec::full(steps)
        };
        let output = run_mlx_driver_slices(
            &driver,
            [slice],
            BoundaryState::XSigma(noise),
            steps,
            seed,
            &req.cancel,
            None,
            &mut DriverRunState::new(),
            &mut hooks,
            |_, out, _| Ok(out),
        )?;
        let latent = match output {
            BoundaryState::XSigma(latent)
            | BoundaryState::CleanEstimate { latent, .. }
            | BoundaryState::RouteSpecific { state: latent, .. } => latent,
        };
        mlx_gen::image_execution::sampled_native_with_rng(
            DRIVER_ID,
            "clean-fraction",
            latent.dtype(),
            &times,
            seed,
            "mlx-keyed-normal-f32-v1;initial=output-seed;no-step-draws",
        );
        mlx_gen::memory_probe::clear_cache();
        req.cancel.check_or(|| Error::Canceled)?;
        progress(Progress::Decoding);
        let latent = add(
            &multiply(&latent, Array::from_slice(&LATENT_SCALE, &[1, 1, 128]))?,
            Array::from_slice(&LATENT_SHIFT, &[1, 1, 128]),
        )?;
        let raw = unpatchify_nhwc_patch_first(&latent, grid_h, grid_w)?;
        let decoded = match decode_tiling {
            Some(tiling) => {
                vae.decode_nhwc_tiled(&raw, tiling, Some(&req.cancel), &decode_hooks)?
            }
            None => vae.decode_nhwc(&raw, &decode_hooks)?,
        };
        let image = crate::model::array_to_image(&decoded_rgb8(&decoded)?)?;
        #[cfg(feature = "model-inference-proof")]
        crate::model_inference_device::record_model_inference_device();
        req.cancel.check_or(|| Error::Canceled)?;
        let image = plan.finish(image)?;
        req.cancel.check_or(|| Error::Canceled)?;
        images.push(image);
    }
    req.cancel.check_or(|| Error::Canceled)?;
    Ok(GenerationOutput::Images(images))
}

pub(crate) fn encode_latent(
    vae: &AutoencoderKl2d,
    image: &Image,
    reference: bool,
    cancel: &CancelFlag,
) -> Result<Array> {
    let size = [1, image.height as i32, image.width as i32, 3];
    let pixels: Vec<f32> = image
        .pixels
        .iter()
        .map(|&v| f32::from(v) / 127.5 - 1.0)
        .collect();
    let input = Array::from_slice(&pixels, &size);
    let hooks = VaeAttention::new(image.width, image.height, cancel);
    let mean = if needs_vae_conv_tiling(image.width, image.height) {
        vae.encode_mean_nhwc_tiled(
            &input,
            memory_strategy::DECODE_TILE_EDGE as i32,
            Some(cancel),
            false,
            &hooks,
        )?
    } else {
        vae.encode_mean_nhwc(&input, false, &hooks)?
    };
    let tokens = patchify(
        &mean,
        if reference {
            REFERENCE_PATCH_SIZE as i32
        } else {
            2
        },
    )?;
    let (ref_shift, ref_scale);
    let (shift, scale): (&[f32], &[f32]) = if reference {
        (ref_shift, ref_scale) = reference_latent_norm();
        (&ref_shift, &ref_scale)
    } else {
        (&LATENT_SHIFT, &LATENT_SCALE)
    };
    let shape = [1, 1, shift.len() as i32];
    Ok(divide(
        &subtract(&tokens, Array::from_slice(shift, &shape))?,
        Array::from_slice(scale, &shape),
    )?)
}

/// Metal materializes scores for long head-width 256 attention. Only chunk when the
/// packed query/keys need it or the caller already selected an explicit attention plan.
pub(crate) fn dit_attention_plan<'a>(
    requested: AttentionPlan<'a>,
    packed_tokens: usize,
    cancel: &'a CancelFlag,
) -> AttentionPlan<'a> {
    let tokens = packed_tokens as u64;
    let heads = Ideogram4DitConfig::v4().num_heads as u64;
    let budget = AttentionBudget::CONSTRAINED;
    if requested.budget.is_unbounded()
        && budget.query_block_rows(heads.saturating_mul(tokens), tokens) < tokens
    {
        AttentionPlan::budgeted(budget).with_cancel(cancel)
    } else {
        requested
    }
}

fn needs_vae_conv_tiling(width: u32, height: u32) -> bool {
    u64::from(width) * u64::from(height) > DENSE_VAE_MAX_PIXELS
}

fn reference_workspace_bytes(
    spec: &LoadSpec,
    facts: &gen_core::MemoryReferenceResourceFacts,
) -> gen_core::Result<u64> {
    // All supported storage tiers use the same Dev BF16 DiT activations and official codec.
    DevSnapshot::from_spec(spec)?;
    let encoder = gen_core_family::ideogram_4_6::reference_workspace_bytes(facts, |canvas| {
        Ok(reference_encoder_workspace(canvas))
    })?;

    // prepare_46 adds one BF16 padded reference projection where the no-reference path has none.
    // Its padding starts in F32. This hook runs before fit selection and has no output size or
    // prompt length, so price those non-reference rows at the legal envelope. The shared price
    // charges reference rows separately. Materialized fallback scores can grow up to one native
    // query chunk relative to an unedited request, whatever request memory rung is selected.
    let max_output_rows =
        gen_core_family::ideogram_4_6::MAX_IMAGE_PIXELS / u64::from(OUTPUT_STRIDE).pow(2);
    let padded_projection =
        (max_output_rows + MAX_TEXT_TOKENS as u64) * Ideogram4DitConfig::v4().emb_dim as u64 * 6;
    let attention = AttentionBudget::CONSTRAINED.max_score_elements() * 8;
    Ok(encoder + padded_projection + attention)
}

/// Derive MLX reference encoder scratch from its full maps, native tile and attention plans.
fn reference_encoder_workspace((width, height): (u32, u32)) -> u64 {
    let area = u64::from(width) * u64::from(height);
    // The resized RGB buffer, normalized F32 host/device arrays, and BF16 codec input.
    let input_bytes = area * 3 * (1 + 4 + 4 + 2);
    // The first width-128 stage has the largest feature maps. Each subsequent channel
    // doubling follows a 4× area reduction. Charge the residual, both convolution results,
    // normalization and tiled assembly at BF16 width.
    let full_maps = area * 128 * 2 * 6;
    let tiled = needs_vae_conv_tiling(width, height);
    let mut winograd = 0;
    for (level, channels) in [128u64, 256, 512, 512].into_iter().enumerate() {
        let tile_width = |side| {
            let side = u64::from(side >> level);
            if tiled {
                side.min(u64::from(memory_strategy::DECODE_TILE_EDGE >> level))
            } else {
                side
            }
        };
        let (w, h) = (tile_width(width), tile_width(height));
        let (tiles_w, tiles_h) = (w.div_ceil(6), h.div_ceil(6));
        // Metal's F(6×6,3×3) path pads the input, then holds 8×8 transforms of input,
        // output and filter. Charge equal input/output widths to cover channel transitions.
        let transforms = 64 * (tiles_w * tiles_h * 2 * channels + channels * channels);
        let padded = (6 * tiles_w + 2) * (6 * tiles_h + 2) * channels;
        let conv = (transforms + padded) * 2;
        if tiled {
            // The halo-tiled convolution evaluates each cropped core before advancing.
            winograd = winograd.max(conv);
        } else {
            // Dense encode enqueues two convolutions for each of its two residual units.
            // The final stage also prices the two residual units in the middle block.
            winograd += conv * if level == 3 { 8 } else { 4 };
        }
    }
    let mid_tokens = u64::from(width / AE_SCALE) * u64::from(height / AE_SCALE);
    let rows = bounded_vae_attention_plan()
        .budget
        .query_block_rows(mid_tokens, mid_tokens);
    // Include two BF16 score-sized arrays and an F32 softmax temporary. Query chunks keep
    // all keys, so Q/K/V, output and both residuals scale with the full mid-block lattice.
    let mid_block = rows * mid_tokens * 8 + mid_tokens * 512 * 2 * 6;
    input_bytes + full_maps + winograd + mid_block
}

/// KL2D attention sees the full 1/8-resolution feature map even when the surrounding
/// convolutions are tiled. Metal has no fused path for this codec's single 512-wide head.
struct VaeAttention<'a>(AttentionPlan<'a>);

impl<'a> VaeAttention<'a> {
    fn new(width: u32, height: u32, cancel: &'a CancelFlag) -> Self {
        let tokens = u64::from(width / AE_SCALE) * u64::from(height / AE_SCALE);
        let bounded = bounded_vae_attention_plan();
        if bounded.budget.query_block_rows(tokens, tokens) < tokens {
            Self(bounded.with_cancel(cancel))
        } else {
            Self(AttentionPlan::UNBOUNDED)
        }
    }
}

impl Kl2dHooks for VaeAttention<'_> {
    fn attention_plan(&self, _is_encoder: bool, _bounded: bool) -> AttentionPlan<'_> {
        self.0
    }
}

struct DevForward<'a> {
    dit: &'a Ideogram4Transformer,
    prep: &'a PreparedConditioning,
    /// NAG (SW-7519) over `[caption, references, image, negative caption]`.
    nag: Option<AttnNag<'a>>,
    uncond: Option<&'a PreparedConditioning>,
    options: IdeogramRunOptions<'a>,
    cancel: &'a gen_core::CancelFlag,
}

impl IdeogramVelocityForward for DevForward<'_> {
    fn predict_cond(&self, z: &Array, t: f32, _step: usize) -> Result<Array> {
        // The unpadded single-prompt sequence has only one attention segment.
        self.dit.forward_prepared_guided(
            z,
            &Array::from_slice(&[t], &[1]),
            self.prep,
            None,
            self.options.attention_plan,
            self.options
                .block_window
                .map(|window| (window, self.cancel)),
            self.nag,
        )
    }

    fn predict_uncond(&self, z: &Array, t: f32, _step: usize) -> Result<Option<Array>> {
        self.uncond
            .map(|prep| {
                self.dit.forward_prepared_with_options(
                    z,
                    &Array::from_slice(&[t], &[1]),
                    prep,
                    None,
                    self.options.attention_plan,
                    self.options.block_window.map(|n| (n, self.cancel)),
                )
            })
            .transpose()
    }
}

fn patchify(mean: &Array, patch: i32) -> Result<Array> {
    let (rows, cols) = (mean.shape()[1] / patch, mean.shape()[2] / patch);
    Ok(mean
        .reshape(&[1, rows, patch, cols, patch, LATENT_CHANNELS])?
        .transpose_axes(&[0, 1, 3, 2, 4, 5])?
        .reshape(&[1, rows * cols, patch * patch * LATENT_CHANNELS])?)
}

fn packed_position_ids(plan: &Plan<'_>, text_len: usize, rows: i32, cols: i32) -> Vec<[i32; 3]> {
    position_ids(
        reference_position_ids(&plan.references, text_len),
        text_len,
        rows,
        cols,
    )
}
pub(crate) fn position_ids(
    reference: Vec<[i32; 3]>,
    text_len: usize,
    rows: i32,
    cols: i32,
) -> Vec<[i32; 3]> {
    let mut positions: Vec<_> = (0..text_len as i32).map(|i| [i; 3]).collect();
    positions.extend(reference);
    for row in 0..rows {
        for col in 0..cols {
            positions.push([
                IMAGE_POSITION_OFFSET,
                IMAGE_POSITION_OFFSET + row,
                IMAGE_POSITION_OFFSET + col,
            ]);
        }
    }
    positions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dev_dit_default_chunks_only_when_packed_scores_exceed_the_budget() {
        use gen_core_family::ideogram_4_6::MAX_REFERENCE_TOKENS;

        let mut request = GenerationRequest::default();
        // Overshoot the fixed BF16 proof's text contribution. Its 288x256 canvas adds
        // 288 output tokens and its two snapped 288x256 references add 144 tokens.
        let small = 288 + 144 + 640;
        let large = 256 * 256 + MAX_REFERENCE_TOKENS + MAX_TEXT_TOKENS;
        let heads = Ideogram4DitConfig::v4().num_heads;
        for memory in [
            None,
            // The fixed sequential proof requests a DiT window but no attention override.
            Some(gen_core::GenerationMemory {
                stage_residency: true,
                stream_transformer_blocks: true,
                transformer_window_size: Some(4),
                ..Default::default()
            }),
        ] {
            request.memory = memory;
            let requested = memory_strategy::attention_plan(&request);
            let plan = dit_attention_plan(requested, small, &request.cancel);
            assert!(plan.budget.is_unbounded() && plan.cancel.is_none());

            let plan = dit_attention_plan(requested, large, &request.cancel);
            let tokens = large as i32;
            let rows = plan.budget.query_block(1, heads, tokens, tokens);
            assert!(rows > 1 && rows < tokens);
            assert_eq!(plan.budget, AttentionBudget::CONSTRAINED);
            assert!(heads as u64 * tokens as u64 * rows as u64 <= plan.budget.max_score_elements());
            assert!(plan.budget.eval_per_chunk());
            assert!(std::ptr::eq(plan.cancel.unwrap(), &request.cancel));
        }

        request.memory = Some(gen_core::GenerationMemory {
            chunk_attention: true,
            ..Default::default()
        });
        let explicit = memory_strategy::attention_plan(&request);
        for token_count in [small, large] {
            let plan = dit_attention_plan(explicit, token_count, &request.cancel);
            assert_eq!(plan.budget, explicit.budget);
            assert!(std::ptr::eq(plan.cancel.unwrap(), explicit.cancel.unwrap()));
        }
    }

    #[test]
    fn dev_vae_uses_independent_attention_and_convolution_bounds_for_both_phases() {
        let cancel = CancelFlag::new();
        // Small proof and the exact 16 Mi-score boundary keep the historical SDPA.
        for (width, height) in [(288, 256), (512, 512)] {
            let hooks = VaeAttention::new(width, height, &cancel);
            assert!(hooks.attention_plan(true, false).budget.is_unbounded());
            assert!(hooks.attention_plan(false, true).budget.is_unbounded());
            assert!(!needs_vae_conv_tiling(width, height));
        }
        // Score scratch is quadratic and needs a cap before convolution tiling does.
        let middle = VaeAttention::new(768, 512, &cancel);
        assert!(!needs_vae_conv_tiling(768, 512));
        assert!(middle.attention_plan(true, false).budget.eval_per_chunk());
        assert!(!needs_vae_conv_tiling(1024, 1024));
        assert!(needs_vae_conv_tiling(2048, 528));
        assert!(needs_vae_conv_tiling(4096, 4096));

        let large = VaeAttention::new(4096, 4096, &cancel);
        let tokens = 512 * 512;
        for (encoder, tiled) in [(false, false), (false, true), (true, false), (true, true)] {
            let plan = large.attention_plan(encoder, tiled);
            assert_eq!(plan.budget.max_score_elements(), 16_777_216);
            assert!(plan.budget.eval_per_chunk());
            assert_eq!(plan.budget.query_block(1, 1, tokens, tokens), 64);
            assert!(std::ptr::eq(plan.cancel.unwrap(), &cancel));
        }
    }

    #[test]
    fn dev_reference_workspace_uses_tiling_and_the_native_score_cap() {
        let dense = reference_encoder_workspace((1024, 1024));
        let tiled = reference_encoder_workspace((1024, 1056));
        // Just above the threshold the tiled convolution stops holding a dense stage's
        // outstanding transforms. Full feature maps and ordered reference rows still count.
        assert!(tiled < dense);
        let large = reference_encoder_workspace((4096, 4096));
        assert!(large > tiled);
        assert!(large < 32 * 1024 * 1024 * 1024);
        // At the same area with both axes above the tile edge, the workspace stays equal.
        assert_eq!(large, reference_encoder_workspace((8192, 2048)));
    }

    #[test]
    fn dev_reference_patch_order_matches_upstream_patch_rows_columns_and_channels() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let pixels: Vec<f32> = (0..4 * 8 * 32).map(|i| i as f32).collect();
            let mean = Array::from_slice(&pixels, &[1, 4, 8, 32]);
            let tokens = patchify(&mean, REFERENCE_PATCH_SIZE as i32).unwrap();
            assert_eq!(tokens.shape(), &[1, 2, 512]);
            // Upstream reshapes CHW to (C, row, patch-row, col, patch-col) and permutes
            // to (row, col, patch-row, patch-col, C), yielding these flattened NHWC indices.
            let flat = tokens.as_slice::<f32>();
            for (packed, expected) in [
                (31, 31.0),
                (32, 32.0),
                (128, 256.0),
                (511, 895.0),
                (512, 128.0),
                (640, 384.0),
                (1023, 1023.0),
            ] {
                assert_eq!(flat[packed], expected);
            }
        });
    }

    /// SW-7522: the provider prices active NAG through the shared planner, so a 0×0 request costs
    /// its first reference's snapped canvas and rows rather than one row of each.
    #[test]
    fn dev_nag_workspace_prices_the_planned_canvas_and_reference_rows() {
        let nag_request = |width, height| {
            let mut req = GenerationRequest {
                prompt: "Edit the first image".into(),
                width,
                height,
                ..Default::default()
            };
            req.conditioning.push(mlx_gen::Conditioning::Reference {
                image: Image {
                    width: 1000,
                    height: 700,
                    pixels: vec![9; 1000 * 700 * 3],
                },
                strength: None,
            });
            req.features.nag = Some(gen_core::NagConfig {
                negative_prompt: "blur".into(),
                ..Default::default()
            });
            req
        };
        let capabilities = descriptor().capabilities;
        let price = |req: &GenerationRequest| {
            gen_core_family::ideogram_4_6::ideogram_4_6_nag_workspace_bytes(&capabilities, req)
                .unwrap()
        };
        let auto = nag_request(0, 0);
        let priced = price(&auto).expect("active NAG is priced");
        assert_eq!(Some(priced), price(&nag_request(992, 672)));
        assert_eq!(
            Some(priced),
            gen_core::nag_request_workspace_bytes(
                &capabilities,
                &auto,
                gen_core::NagRequestShape::of(&auto)
                    .with_canvas(992, 672)
                    .with_reference_tokens(31 * 21),
            )
            .unwrap()
        );
        let default = gen_core::nag_request_workspace_bytes(
            &capabilities,
            &auto,
            gen_core::NagRequestShape::of(&auto),
        )
        .unwrap()
        .unwrap();
        assert!(priced > default);
        let mut inactive = auto;
        inactive.features.nag = None;
        assert_eq!(price(&inactive), None);
    }

    #[test]
    fn dev_output_positions_keep_reference_order_and_offset_all_output_axes() {
        let image = |width, height| Image {
            width,
            height,
            pixels: vec![0; (3 * width * height) as usize],
        };
        let mut request = GenerationRequest {
            prompt: "Edit the first image".into(),
            width: 256,
            height: 256,
            ..Default::default()
        };
        request
            .conditioning
            .push(mlx_gen::Conditioning::MultiReference {
                images: vec![image(320, 256), image(256, 320)],
            });
        let plan = plan_request(&request).unwrap();
        let ids = packed_position_ids(&plan, 3, 16, 16);
        assert_eq!(ids.len(), 3 + 80 + 80 + 256);
        assert_eq!(&ids[..3], &[[0; 3], [1; 3], [2; 3]]);
        assert_eq!(ids[3], [3; 3]);
        assert_eq!(ids[82], [3, 10, 12]);
        assert_eq!(ids[83], [14; 3]);
        assert_eq!(ids[162], [14, 23, 21]);
        assert_eq!(ids[163], [65_536; 3]);
        assert_eq!(ids[418], [65_536, 65_551, 65_551]);
    }
}
