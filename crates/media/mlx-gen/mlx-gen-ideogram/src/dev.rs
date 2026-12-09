//! Native Ideogram 4.6 Dev: packed reference conditioning and CFG-free sampling.

use gen_core_family::ideogram_4_6::{
    format_prompt, plan_request, reference_latent_norm, reference_position_ids,
    validate_text_tokens, Plan, DEFAULT_STEPS, IMAGE_POSITION_OFFSET, LATENT_SCALE, LATENT_SHIFT,
    MAX_TEXT_TOKENS, REFERENCE_PATCH_SIZE,
};
use mlx_gen::codecs::kl2d::{unpatchify_nhwc_patch_first, AutoencoderKl2d, NoopKl2dHooks};
use mlx_gen::driver::{run_mlx_driver_slices, DriverRunState, SliceSpec, StepHooks};
use mlx_gen::gen_core::{self, BoundaryState, FamilyDriverSpec, ModelBinding, PreviewSupport};
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::{
    default_seed, Error, GenerationOutput, GenerationRequest, Generator, Image, LoadSpec,
    ModelDescriptor, Precision, Progress, Residency, Result, WeightsSource,
};
use mlx_rs::ops::{add, concatenate_axis, divide, multiply, subtract};
use mlx_rs::{random, Array};

use crate::loader::{load_46_transformer, load_46_vae, load_text_encoder_for, load_tokenizer};
use crate::memory_strategy;
use crate::pipeline::{
    decoded_rgb8, encode_prompt, ideogram_euler_driver_support, IdeogramEulerDriver,
    IdeogramRunOptions, IdeogramVelocityForward, AE_SCALE, PATCH,
};
use crate::text_encoder::Ideogram4TextEncoder;
use crate::transformer::model::PreparedConditioning;
use crate::Ideogram4Transformer;

pub use gen_core_family::ideogram_4_6::MODEL_ID;

const DRIVER_ID: &str = "mlx_ideogram_4_6_euler";
const OUTPUT_STRIDE: u32 = PATCH * AE_SCALE;
const LATENT_CHANNELS: i32 = 32;

/// Register a single BF16 DiT plus the Qwen text tower and Flux2 codec.
pub fn route() -> gen_core::RouteRecord {
    let mut route = crate::model::route_turbo();
    route.route_id = MODEL_ID;
    route.structure.text_encoders.encoders[0].max_sequence_length = Some(MAX_TEXT_TOKENS as u32);
    route.structure.text_encoders.max_prompt_tokens = Some(MAX_TEXT_TOKENS as u32);
    route.structure.conditioning.kinds = vec![
        mlx_gen::ConditioningKind::Reference,
        mlx_gen::ConditioningKind::MultiReference,
    ];
    route.structure.denoiser = ModelBinding::family_driver(FamilyDriverSpec::new(
        ideogram_euler_driver_support(DRIVER_ID),
    ));
    route.structure.latent_codec.output_latent_space = None;
    route.structure.latent_codec.normalization = Some(gen_core::LatentNormalization::PerChannel(
        gen_core::LatentNormalizationStats::from_vectors(MODEL_ID, &LATENT_SHIFT, &LATENT_SCALE),
    ));
    route.structure.upsamplers = Default::default();
    route.structure.adapters = Default::default();
    route.structure.residency.lifetime_graph[1].components = vec!["ideogram_4_6_dit", "flux2_ae"];
    route.structure.weight_plan.supported_quants = &[];
    route.structure.weight_plan.plan = Some(crate::weight_plan::ideogram_46_weight_plan(MODEL_ID));
    route.structure.output.preview = PreviewSupport::Unsupported;
    route.structure.supported_family_extensions = vec![gen_core::FamilyExtensionKind::Ideogram46];
    let mut memory = memory_strategy::memory_contract_spec("ideogram-4-6-dev");
    memory.surface_universe = gen_core::RouteMemorySurfaceUniverse::Bf16Only;
    memory.load_rules.validate_supported_quants_from_weight_plan = true;
    memory.load_rules.allow_adapters = false;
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

pub(crate) fn component_footprint(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::PerComponentBytes> {
    gen_core::PerComponentBytes::from_spec_subdirs(
        spec,
        &["text_encoder"],
        &["transformer"],
        &["vae"],
    )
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
    residency: Residency<Ideogram4TextEncoder, RenderComponents>,
}

/// Load the official BF16 snapshot through the regular registry entry point.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    if spec.precision != Precision::Bf16 || spec.quantize.is_some() {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID} requires dense BF16 weights"
        )));
    }
    if !memory_strategy::clean_base(spec) {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID} does not accept load overlays"
        )));
    }
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(Error::Msg(format!(
            "{MODEL_ID} requires a snapshot directory"
        )));
    };
    let tokenizer = load_tokenizer(root)?;
    let text_root = root.clone();
    let render_root = root.clone();
    let memory = memory_strategy::memory_strategy_contract(MODEL_ID, spec)?;
    let residency = Residency::request_scoped_from_policy(
        spec.offload_policy,
        move |_| load_text_encoder_for(&text_root, true),
        move |_, streamed| {
            Ok(RenderComponents {
                dit: load_46_transformer(&render_root, streamed)?,
                vae: load_46_vae(&render_root)?,
            })
        },
    )?;
    Ok(Box::new(Ideogram46 {
        descriptor: descriptor(),
        spec: spec.clone(),
        memory,
        tokenizer,
        residency,
    }))
}

impl Ideogram46 {
    fn validated<'a>(&self, req: &'a GenerationRequest) -> Result<(Plan<'a>, Vec<i32>)> {
        self.descriptor
            .capabilities
            .validate_request(MODEL_ID, req)?;
        if req.steps == Some(0) || req.prompt.trim().is_empty() {
            return Err(Error::Msg(format!(
                "{MODEL_ID} requires a prompt and at least one step"
            )));
        }
        let plan = plan_request(req)?;
        let tokens = self.tokenizer.encode_ids(
            &format_prompt(&req.prompt, !plan.references.is_empty()),
            false,
        )?;
        validate_text_tokens(tokens.len())?;
        Ok((plan, tokens))
    }

    fn run(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        req.cancel.check_or(|| Error::Canceled)?;
        let (plan, tokens) = self.validated(req)?;
        let stage = mlx_gen::request_scope::requested_stage_residency(
            req.memory,
            self.residency.is_sequential(),
        );
        let window = memory_strategy::transformer_window(MODEL_ID, &self.spec, req)?;
        let tiling = memory_strategy::decode_tiling(MODEL_ID, req)?;
        let options = IdeogramRunOptions {
            attention_plan: memory_strategy::attention_plan(req),
            decode_tiling: tiling.as_ref(),
            block_window: window,
        };
        let lifetimes = memory_strategy::component_lifetimes(MODEL_ID)?;
        self.residency
            .stage_driver(execution, lifetimes, stage, window.is_some())?
            .run_two_phase(
                &req.cancel,
                false,
                progress,
                |encoder| encode_prompt(encoder, &tokens),
                |embeds| {
                    if let Some(embeds) = embeds {
                        mlx_gen::exec_policy::materialize(embeds)?;
                    }
                    Ok(())
                },
                |render, embeds, progress| render.generate(req, plan, &embeds, options, progress),
            )
    }
}

impl Generator for Ideogram46 {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        self.validated(req).map(|_| ()).map_err(Into::into)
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
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        memory_strategy::prepare_execution(
            MODEL_ID,
            &self.memory,
            self.spec.precision,
            self.spec.quantize,
            context,
        )
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, progress)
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
                let mut progress =
                    |event| mlx_gen::image_execution::without_capture(|| progress(event));
                let output = self.run(req, execution, &mut progress)?;
                Ok(gen_core::GenerationReport::from_output(output))
            },
        )
    }
}

impl RenderComponents {
    fn generate(
        &self,
        req: &GenerationRequest,
        plan: Plan<'_>,
        text: &Array,
        options: IdeogramRunOptions<'_>,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        let (width, height) = plan.generation_size;
        let (grid_h, grid_w) = (
            (height / OUTPUT_STRIDE) as i32,
            (width / OUTPUT_STRIDE) as i32,
        );
        let num_text = text.shape()[1] as usize;
        let positions = packed_position_ids(&plan, num_text, grid_h, grid_w);
        let position_ids =
            Array::from_slice(positions.as_flattened(), &[1, positions.len() as i32, 3]);
        let mut references = Vec::with_capacity(plan.references.len());
        for reference in &plan.references {
            req.cancel.check_or(|| Error::Canceled)?;
            let image = reference.prepare()?;
            let tokens = self.encode_reference(&image)?;
            mlx_gen::exec_policy::materialize(&tokens)?;
            references.push(tokens);
        }
        let reference_tokens = match references.as_slice() {
            [] => None,
            [tokens] => Some(tokens.clone()),
            _ => Some(concatenate_axis(&references.iter().collect::<Vec<_>>(), 1)?),
        };
        let image_tokens = grid_h * grid_w;
        let prep =
            self.dit
                .prepare_46(text, reference_tokens.as_ref(), &position_ids, image_tokens)?;
        let forward = DevForward {
            dit: &self.dit,
            prep: &prep,
            options,
            cancel: &req.cancel,
        };
        let steps = req.steps.unwrap_or(DEFAULT_STEPS) as usize;
        let times = plan.sampling_times(steps);
        let driver = IdeogramEulerDriver::new_sampled(DRIVER_ID, times.clone(), forward);
        let base_seed = req.seed.unwrap_or_else(default_seed);
        let mut images = Vec::with_capacity(req.count as usize);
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
            let decoded = match options.decode_tiling {
                Some(tiling) => {
                    self.vae
                        .decode_nhwc_tiled(&raw, tiling, Some(&req.cancel), &NoopKl2dHooks)?
                }
                None => self.vae.decode_nhwc(&raw, &NoopKl2dHooks)?,
            };
            let image = crate::model::array_to_image(&decoded_rgb8(&decoded)?)?;
            req.cancel.check_or(|| Error::Canceled)?;
            let image = plan.finish(image)?;
            req.cancel.check_or(|| Error::Canceled)?;
            images.push(image);
        }
        req.cancel.check_or(|| Error::Canceled)?;
        Ok(GenerationOutput::Images(images))
    }

    fn encode_reference(&self, image: &Image) -> Result<Array> {
        let size = [1, image.height as i32, image.width as i32, 3];
        let pixels: Vec<f32> = image
            .pixels
            .iter()
            .map(|&v| f32::from(v) / 127.5 - 1.0)
            .collect();
        let input = Array::from_slice(&pixels, &size);
        let mean = self.vae.encode_mean_nhwc(&input, false, &NoopKl2dHooks)?;
        let tokens = patchify_reference(&mean)?;
        let (shift, scale) = reference_latent_norm();
        let shape = [1, 1, shift.len() as i32];
        Ok(divide(
            &subtract(&tokens, Array::from_slice(&shift, &shape))?,
            Array::from_slice(&scale, &shape),
        )?)
    }
}

struct DevForward<'a> {
    dit: &'a Ideogram4Transformer,
    prep: &'a PreparedConditioning,
    options: IdeogramRunOptions<'a>,
    cancel: &'a gen_core::CancelFlag,
}

impl IdeogramVelocityForward for DevForward<'_> {
    fn predict_cond(&self, z: &Array, t: f32, _step: usize) -> Result<Array> {
        // The unpadded single-prompt sequence has only one attention segment.
        self.dit.forward_prepared_with_options(
            z,
            &Array::from_slice(&[t], &[1]),
            self.prep,
            None,
            self.options.attention_plan,
            self.options
                .block_window
                .map(|window| (window, self.cancel)),
        )
    }

    fn predict_uncond(&self, _z: &Array, _t: f32, _step: usize) -> Result<Option<Array>> {
        Ok(None)
    }
}

fn patchify_reference(mean: &Array) -> Result<Array> {
    let patch = REFERENCE_PATCH_SIZE as i32;
    let (rows, cols) = (mean.shape()[1] / patch, mean.shape()[2] / patch);
    Ok(mean
        .reshape(&[1, rows, patch, cols, patch, LATENT_CHANNELS])?
        .transpose_axes(&[0, 1, 3, 2, 4, 5])?
        .reshape(&[1, rows * cols, patch * patch * LATENT_CHANNELS])?)
}

fn packed_position_ids(plan: &Plan<'_>, text_len: usize, rows: i32, cols: i32) -> Vec<[i32; 3]> {
    let mut positions: Vec<_> = (0..text_len as i32).map(|i| [i; 3]).collect();
    positions.extend(reference_position_ids(&plan.references, text_len));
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
    fn dev_reference_patch_order_matches_upstream_patch_rows_columns_and_channels() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let pixels: Vec<f32> = (0..4 * 8 * 32).map(|i| i as f32).collect();
            let mean = Array::from_slice(&pixels, &[1, 4, 8, 32]);
            let tokens = patchify_reference(&mean).unwrap();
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
