//! Registered `Generator` wrappers for Candle Z-Image Control (`z_image_turbo_control`,
//! `z_image_control`) (`SW-6982`, `REG-6`, `PIPE-18`).

use candle_gen::gen_core::{
    self, Conditioning, GenerationMemory, GenerationOutput, GenerationRequest, Generator, Image,
    LoadSpec, ModelDescriptor, Progress, WeightsSource,
};

use crate::control::{
    ZImageControl, ZImageControlPaths, ZImageControlRequest, DEFAULT_CONTROL_SCALE,
};

const TURBO_DEFAULT_STEPS: usize = 4;
const BASE_DEFAULT_STEPS: usize = 50;

fn extract_control<'a>(
    request: &'a GenerationRequest,
    route_id: &str,
) -> gen_core::Result<(&'a Image, Option<f32>)> {
    match request.conditioning.as_slice() {
        [Conditioning::Control { image, scale, .. }] => Ok((image, *scale)),
        [] => Err(gen_core::Error::Unsupported(format!(
            "{route_id} requires a Control conditioning image"
        ))),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{route_id} accepts exactly one Control conditioning image (unsupported extra or non-Control conditioning)"
        ))),
    }
}

struct ZImageControlGenerator {
    descriptor: ModelDescriptor,
    loaded_spec: LoadSpec,
    base: bool,
    model: ZImageControl,
}

impl Generator for ZImageControlGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        if req.features.chained_denoise_passes.is_some() {
            if let Some(plan) = self.compile_control_plan(req)? {
                return self.generate_planned_with_execution(req, &plan, None, None, on_progress);
            }
        }
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::policy("z_image/control_route", self.descriptor.id.into());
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
        self.generate_planned_inner(req, plan, execution, observer, on_progress)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_planned_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                candle_gen::execution::policy("z_image/control_route", self.descriptor.id.into());
            },
        )
    }

    fn validate(&self, request: &GenerationRequest) -> gen_core::Result<()> {
        self.descriptor
            .capabilities
            .validate_request(self.descriptor.id, request)?;
        if request.prompt.trim().is_empty() {
            return Err(gen_core::Error::Msg(format!(
                "{}: prompt must not be empty",
                self.descriptor.id
            )));
        }
        let _ = extract_control(request, self.descriptor.id)?;
        Ok(())
    }

    /// The control report, PAG receipt included. `generate_with_execution_report` reaches this
    /// through `capture_with`, so the trait default (a bare report rebuilt from `generate`'s
    /// output) would drop the receipt from every unplanned control render.
    fn generate_with_report(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        if request.features.chained_denoise_passes.is_some() {
            if let Some(plan) = self.compile_control_plan(request)? {
                return self.generate_planned_inner(request, &plan, None, None, on_progress);
            }
        }
        self.generate_with_optional_run(request, None, on_progress)
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(request, on_progress)?
            .output
            .ok_or_else(|| {
                gen_core::Error::Msg(format!("{}: produced no output", self.descriptor.id))
            })
    }
}

impl ZImageControlGenerator {
    fn compile_control_plan(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<gen_core::RenderPlan>> {
        if self.base {
            crate::compile_base_control(&self.loaded_spec, req)
        } else {
            crate::compile_turbo_control(&self.loaded_spec, req)
        }
    }

    fn generate_with_optional_run(
        &self,
        request: &GenerationRequest,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(request)?;
        let (skeleton, cond_scale) = extract_control(request, self.descriptor.id)?;
        // The top-level or MOSS-scoped PAG config (a conflict is a typed refusal); the model
        // resolves it against the same capability this route's descriptor advertises.
        let pag = request.effective_pag()?.cloned();
        let default_steps = if self.base {
            BASE_DEFAULT_STEPS
        } else {
            TURBO_DEFAULT_STEPS
        };
        let steps = request.steps.map(|s| s as usize).unwrap_or(default_steps);
        let control_scale = cond_scale
            .or(request.control_scale)
            .unwrap_or(DEFAULT_CONTROL_SCALE);
        let base_seed = run.map_or_else(|| request.seed.unwrap_or(0), |r| r.plan().base_seed());
        if let Some(run) = run {
            run.begin_conditioning()?;
            run.end_conditioning()?;
            run.begin_rendering()?;
        }
        let mut images = Vec::with_capacity(request.count as usize);
        // The PAG receipt of the denoise that ran; every image of the request shares it (only the
        // seed differs). A planned run denoises the plan's spans over the same schedule, so the
        // model's step count is the plan's. The route declares no NAG.
        let mut pag_receipt = None;
        for idx in 0..request.count {
            if let Some(run) = run {
                run.reset_image_denoise_phases();
            }
            let control_req = ZImageControlRequest {
                prompt: request.prompt.clone(),
                width: request.width,
                height: request.height,
                steps,
                control_scale,
                guidance: request.guidance,
                scheduler_shift: request.scheduler_shift,
                sampler: request.sampler.as_deref().map(str::to_owned),
                scheduler: request.scheduler.as_deref().map(str::to_owned),
                negative_prompt: request.negative_prompt.clone(),
                seed: base_seed.wrapping_add(idx as u64),
                use_pid: request.use_pid(),
                memory: request.memory.unwrap_or_default(),
                cancel: request.cancel.clone(),
                preview: request.preview.clone(),
                pag: pag.clone(),
            };
            let (image, image_pag) = self
                .model
                .generate_with_run(&control_req, skeleton, run, on_progress)
                .map_err(gen_core::Error::from)?;
            images.push(image);
            if pag_receipt.is_none() {
                pag_receipt = image_pag;
            }
            if let Some(run) = run {
                run.finish_image_denoise_phases()?;
            }
        }
        if let Some(run) = run {
            run.finish_rendering();
        }
        Ok(gen_core::GenerationReport {
            pag: pag_receipt,
            ..gen_core::GenerationReport::from_output(GenerationOutput::Images(images))
        })
    }

    fn generate_planned_inner(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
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
        let effective_memory = execution
            .and_then(|exec| exec.effective_memory_for(req))
            .or(req.memory);
        let effective_request;
        let effective_req = if effective_memory != req.memory {
            effective_request = {
                let mut cloned = req.clone();
                cloned.memory = effective_memory;
                cloned
            };
            &effective_request
        } else {
            req
        };
        self.generate_with_optional_run(effective_req, Some(&run), on_progress)
    }
}

fn load_control_variant(
    descriptor: ModelDescriptor,
    base: bool,
    spec: &LoadSpec,
) -> gen_core::Result<Box<dyn Generator>> {
    spec.validate_prepared_file_pins()?;
    gen_core::reject_unknown_components(spec, &[], descriptor.id)?;
    if !spec.extra_controls.is_empty() || spec.identity.is_some() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{} does not accept extra control, identity, or IP-Adapter overlays",
            descriptor.id
        )));
    }
    let snapshot = match &spec.weights {
        WeightsSource::Dir(root) => root.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(format!(
                "{} requires a Z-Image snapshot directory",
                descriptor.id
            )));
        }
    };
    let control = match &spec.control {
        Some(WeightsSource::File(path) | WeightsSource::Dir(path)) => path.clone(),
        None => {
            return Err(gen_core::Error::Msg(format!(
                "{} requires spec.control",
                descriptor.id
            )));
        }
    };
    let paths = ZImageControlPaths {
        snapshot,
        text_encoder: spec.text_encoder.clone(),
        control,
        adapters: spec.adapters.clone(),
        base,
    };
    let mut model = ZImageControl::load_with_memory_spec(&paths, spec, GenerationMemory::default())
        .map_err(gen_core::Error::from)?;
    if let Some(pid) = &spec.pid {
        model = model.with_pid(pid).map_err(gen_core::Error::from)?;
    }
    Ok(Box::new(ZImageControlGenerator {
        descriptor,
        loaded_spec: spec.clone(),
        base,
        model,
    }))
}

pub(crate) fn load_turbo_control(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_control_variant(crate::turbo_control_descriptor(), false, spec)
}

pub(crate) fn load_base_control(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_control_variant(crate::base_control_descriptor(), true, spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::ControlKind;

    fn sample_image() -> Image {
        Image {
            width: 8,
            height: 8,
            pixels: vec![128; 8 * 8 * 3],
        }
    }

    #[test]
    fn extract_control_accepts_single_control_and_rejects_reference_conditioning() {
        let single = GenerationRequest {
            conditioning: vec![Conditioning::Control {
                kind: ControlKind::Pose,
                image: sample_image(),
                scale: Some(0.7),
            }],
            ..Default::default()
        };
        let (_, scale) = extract_control(&single, "z_image_turbo_control").expect("single control");
        assert_eq!(scale, Some(0.7));

        let ref_only = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: sample_image(),
                strength: Some(0.8),
            }],
            ..Default::default()
        };
        assert!(matches!(
            extract_control(&ref_only, "z_image_turbo_control"),
            Err(gen_core::Error::Unsupported(_))
        ));

        let control_plus_ref = GenerationRequest {
            conditioning: vec![
                Conditioning::Control {
                    kind: ControlKind::Canny,
                    image: sample_image(),
                    scale: Some(0.75),
                },
                Conditioning::Reference {
                    image: sample_image(),
                    strength: Some(0.8),
                },
            ],
            ..Default::default()
        };
        assert!(matches!(
            extract_control(&control_plus_ref, "z_image_control"),
            Err(gen_core::Error::Unsupported(_))
        ));
    }
}
