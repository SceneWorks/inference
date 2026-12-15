//! Registered `Generator` wrappers for Candle Kolors IP-Adapter (`kolors_ip_adapter`) and
//! Kolors ControlNet Pose (`kolors_control`) (`SW-6982`, `REG-6`, `PIPE-18`).

use candle_gen::gen_core::{
    self, Conditioning, ControlKind, GenerationOutput, GenerationRequest, Generator, Image,
    LoadSpec, ModelDescriptor, Progress, WeightsSource,
};

use crate::control::{KolorsControl, KolorsControlPaths, KolorsControlRequest};
use crate::ip_provider::{IpAdapterKolors, IpAdapterKolorsPaths, IpAdapterKolorsRequest};
use crate::{DEFAULT_CONTROL_SCALE, DEFAULT_IP_ADAPTER_SCALE, SIZE_MULTIPLE};

const DEFAULT_STEPS: usize = 50;
const DEFAULT_GUIDANCE: f32 = 5.0;

fn extract_reference<'a>(
    request: &'a GenerationRequest,
    route_id: &str,
) -> gen_core::Result<(&'a Image, Option<f32>)> {
    match request.conditioning.as_slice() {
        [Conditioning::Reference { image, strength }] => Ok((image, *strength)),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{route_id} requires exactly one Reference conditioning image"
        ))),
    }
}

fn extract_control<'a>(
    request: &'a GenerationRequest,
    route_id: &str,
) -> gen_core::Result<(&'a Image, Option<f32>)> {
    match request.conditioning.as_slice() {
        [Conditioning::Control {
            image,
            kind: ControlKind::Pose,
            scale,
        }] => Ok((image, *scale)),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{route_id} requires exactly one Pose Control conditioning image"
        ))),
    }
}

/// The NAG receipt of a finished render: the resolved settings over the denoise steps it guided
/// (the native leading-Euler and the curated schedule both run `steps`).
fn nag_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
    let steps = req.steps.map_or(DEFAULT_STEPS, |steps| steps as usize);
    Ok(descriptor
        .capabilities
        .resolve_nag(req)?
        .filter(|_| steps > 0)
        .map(|config| config.execution_report(steps as u32)))
}

pub(crate) fn route_ip_adapter() -> gen_core::RouteRecord {
    let mut route = crate::route_base();
    route.route_id = "kolors_ip_adapter";
    route.structure.conditioning.kinds = vec![gen_core::ConditioningKind::Reference];
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresReference;
    route.structure.conditioning.modules = vec!["kolors_ip_adapter"];
    route.structure.weight_plan.requires_ip_adapter_overlay = true;
    // NAG guides the UNet text cross-attention; the IP image tokens stay an unguided term.
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("kolors_sdxl_unet").with_nag(crate::kolors_nag_capability()),
    );
    route.defaults.strength = Some(DEFAULT_IP_ADAPTER_SCALE);
    route.structure.memory_contract = None;
    route.bindings = gen_core::RouteBindings::generator(ip_adapter_descriptor, load_ip_adapter)
        .with_feature_route(Some(crate::MODEL_ID), ip_adapter_descriptor);
    route
}

pub fn ip_adapter_descriptor() -> ModelDescriptor {
    route_ip_adapter().compute_descriptor()
}

struct KolorsIpAdapterGenerator {
    descriptor: ModelDescriptor,
    model: std::cell::RefCell<IpAdapterKolors>,
}

impl Generator for KolorsIpAdapterGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let output = self.generate(req, on_progress)?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.nag = nag_report(&self.descriptor, req)?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::policy("kolors/route", self.descriptor.id.into());
        })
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
        if !request.width.is_multiple_of(SIZE_MULTIPLE)
            || !request.height.is_multiple_of(SIZE_MULTIPLE)
        {
            return Err(gen_core::Error::Msg(format!(
                "{}: width/height must be multiples of {SIZE_MULTIPLE}",
                self.descriptor.id
            )));
        }
        let _ = extract_reference(request, self.descriptor.id)?;
        Ok(())
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.validate(request)?;
        let (reference, strength) = extract_reference(request, self.descriptor.id)?;
        let steps = request.steps.map(|s| s as usize).unwrap_or(DEFAULT_STEPS);
        let guidance = request.guidance.unwrap_or(DEFAULT_GUIDANCE);
        let ip_adapter_scale = strength.unwrap_or(DEFAULT_IP_ADAPTER_SCALE);
        let base_seed = request.seed.unwrap_or(0);
        let nag = self.descriptor.capabilities.resolve_nag(request)?.cloned();
        let mut model = self.model.borrow_mut();
        let mut images = Vec::with_capacity(request.count as usize);
        for idx in 0..request.count {
            let ip_req = IpAdapterKolorsRequest {
                prompt: request.prompt.clone(),
                negative: request.negative_prompt.clone().unwrap_or_default(),
                width: request.width,
                height: request.height,
                steps,
                guidance,
                ip_adapter_scale,
                sampler: request.sampler.as_deref().map(str::to_owned),
                scheduler: request.scheduler.as_deref().map(str::to_owned),
                seed: base_seed.wrapping_add(idx as u64),
                cancel: request.cancel.clone(),
                preview: request.preview.clone(),
                nag: nag.clone(),
            };
            images.push(
                model
                    .generate(&ip_req, reference, on_progress)
                    .map_err(gen_core::Error::from)?,
            );
        }
        Ok(GenerationOutput::Images(images))
    }
}

pub(crate) fn load_ip_adapter(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    spec.validate_prepared_file_pins()?;
    gen_core::reject_unknown_components(spec, &[], ip_adapter_descriptor().id)?;
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.identity.is_some()
        || spec.pid.is_some()
    {
        return Err(gen_core::Error::Unsupported(
            "kolors_ip_adapter does not accept control, identity, or PiD overlays".into(),
        ));
    }
    let kolors_base = match &spec.weights {
        WeightsSource::Dir(root) => root.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(
                "kolors_ip_adapter requires a Kolors snapshot directory".into(),
            ));
        }
    };
    let ip_adapter = match &spec.ip_adapter {
        Some(WeightsSource::Dir(path) | WeightsSource::File(path)) => path.clone(),
        None => {
            return Err(gen_core::Error::Msg(
                "kolors_ip_adapter requires spec.ip_adapter".into(),
            ));
        }
    };
    let paths = IpAdapterKolorsPaths {
        kolors_base,
        ip_adapter,
        adapters: spec.adapters.clone(),
    };
    let model = IpAdapterKolors::load(&paths).map_err(gen_core::Error::from)?;
    Ok(Box::new(KolorsIpAdapterGenerator {
        descriptor: ip_adapter_descriptor(),
        model: std::cell::RefCell::new(model),
    }))
}

pub(crate) fn route_control() -> gen_core::RouteRecord {
    let mut route = crate::route_base();
    route.route_id = "kolors_control";
    route.structure.conditioning.kinds = vec![gen_core::ConditioningKind::Control];
    route.structure.conditioning.control_kinds = Some(gen_core::AcceptedControlKinds::Only(vec![
        ControlKind::Pose,
    ]));
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresControl;
    route.structure.conditioning.modules = vec!["kolors_controlnet_pose"];
    route.structure.weight_plan.requires_control_overlay = true;
    // NAG guides the UNet text cross-attention; the pose ControlNet reads its own projection of the
    // positive caption, unguided.
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("kolors_sdxl_unet").with_nag(crate::kolors_nag_capability()),
    );
    route.defaults.strength = Some(DEFAULT_CONTROL_SCALE);
    route.structure.memory_contract = None;
    route.bindings = gen_core::RouteBindings::generator(control_descriptor, load_control)
        .with_feature_route(Some(crate::MODEL_ID), control_descriptor);
    route
}

pub fn control_descriptor() -> ModelDescriptor {
    route_control().compute_descriptor()
}

struct KolorsControlGenerator {
    descriptor: ModelDescriptor,
    model: KolorsControl,
}

impl Generator for KolorsControlGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let output = self.generate(req, on_progress)?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.nag = nag_report(&self.descriptor, req)?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::policy("kolors/route", self.descriptor.id.into());
        })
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
        if !request.width.is_multiple_of(SIZE_MULTIPLE)
            || !request.height.is_multiple_of(SIZE_MULTIPLE)
        {
            return Err(gen_core::Error::Msg(format!(
                "{}: width/height must be multiples of {SIZE_MULTIPLE}",
                self.descriptor.id
            )));
        }
        let _ = extract_control(request, self.descriptor.id)?;
        Ok(())
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.validate(request)?;
        let (control_image, cond_scale) = extract_control(request, self.descriptor.id)?;
        let steps = request.steps.map(|s| s as usize).unwrap_or(DEFAULT_STEPS);
        let guidance = request.guidance.unwrap_or(DEFAULT_GUIDANCE);
        let control_scale = cond_scale
            .or(request.control_scale)
            .unwrap_or(DEFAULT_CONTROL_SCALE);
        let base_seed = request.seed.unwrap_or(0);
        let nag = self.descriptor.capabilities.resolve_nag(request)?.cloned();
        let mut images = Vec::with_capacity(request.count as usize);
        for idx in 0..request.count {
            let control_req = KolorsControlRequest {
                prompt: request.prompt.clone(),
                negative: request.negative_prompt.clone().unwrap_or_default(),
                width: request.width,
                height: request.height,
                steps,
                guidance,
                control_scale,
                sampler: request.sampler.as_deref().map(str::to_owned),
                scheduler: request.scheduler.as_deref().map(str::to_owned),
                seed: base_seed.wrapping_add(idx as u64),
                use_pid: request.use_pid(),
                cancel: request.cancel.clone(),
                preview: request.preview.clone(),
                nag: nag.clone(),
            };
            images.push(
                self.model
                    .generate(&control_req, control_image, on_progress)
                    .map_err(gen_core::Error::from)?,
            );
        }
        Ok(GenerationOutput::Images(images))
    }
}

pub(crate) fn load_control(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    spec.validate_prepared_file_pins()?;
    gen_core::reject_unknown_components(spec, &[], control_descriptor().id)?;
    if !spec.extra_controls.is_empty() || spec.identity.is_some() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "kolors_control does not accept extra control, identity, or IP-Adapter overlays".into(),
        ));
    }
    let kolors_base = match &spec.weights {
        WeightsSource::Dir(root) => root.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(
                "kolors_control requires a Kolors snapshot directory".into(),
            ));
        }
    };
    let controlnet = match &spec.control {
        Some(WeightsSource::File(path) | WeightsSource::Dir(path)) => path.clone(),
        None => {
            return Err(gen_core::Error::Msg(
                "kolors_control requires spec.control".into(),
            ));
        }
    };
    let paths = KolorsControlPaths {
        kolors_base,
        controlnet,
        adapters: spec.adapters.clone(),
    };
    let mut model = KolorsControl::load(&paths).map_err(gen_core::Error::from)?;
    if let Some(pid) = &spec.pid {
        model = model.with_pid(pid).map_err(gen_core::Error::from)?;
    }
    Ok(Box::new(KolorsControlGenerator {
        descriptor: control_descriptor(),
        model,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Kolors IP-Adapter and ControlNet receipts count every leading-Euler or curated step the
    /// guided UNet runs, carry none for an inactive setting or an empty schedule, and refuse NAG
    /// under CFG.
    #[test]
    fn kolors_ip_and_control_nag_receipts_count_every_step() {
        let request = |steps: Option<u32>, guidance: Option<f32>| GenerationRequest {
            prompt: "a lantern".into(),
            steps,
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
        for descriptor in [ip_adapter_descriptor(), control_descriptor()] {
            let id = descriptor.id;
            let active = |req: &GenerationRequest| {
                nag_report(&descriptor, req)
                    .unwrap()
                    .map(|report| report.active_steps)
            };
            assert_eq!(active(&request(None, Some(1.0))), Some(50), "{id}");
            assert_eq!(active(&request(Some(20), Some(1.0))), Some(20), "{id}");
            assert_eq!(active(&request(Some(0), Some(1.0))), None, "{id}");
            let mut off = request(Some(20), Some(1.0));
            off.features.nag.as_mut().unwrap().alpha = 0.0;
            assert_eq!(active(&off), None, "{id}");
            assert!(
                nag_report(&descriptor, &request(None, None)).is_err(),
                "{id}"
            );
            assert!(
                nag_report(&descriptor, &request(None, Some(5.0))).is_err(),
                "{id}"
            );
        }
    }

    /// The IP-Adapter and ControlNet providers encode the NAG negative caption once, only for an
    /// active setting with CFG off: an inactive setting is the ordinary path (no extra encode), and
    /// an active one under CFG is refused before any encode.
    #[test]
    fn kolors_nag_negative_is_encoded_only_when_active_and_cfg_off() {
        use candle_gen::candle_core::{Device, Tensor};
        let active = gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let encoded = std::cell::RefCell::new(Vec::new());
        let encode = |prompt: &str| {
            encoded.borrow_mut().push(prompt.to_owned());
            let context =
                Tensor::ones((1, 3, 4), candle_gen::candle_core::DType::F32, &Device::Cpu)?;
            let pooled = Tensor::ones((1, 4), candle_gen::candle_core::DType::F32, &Device::Cpu)?;
            Ok((context, pooled))
        };
        let family = "kolors_ip_adapter";
        assert!(
            crate::pipeline::nag_negative_context(None, false, family, encode)
                .unwrap()
                .is_none()
        );
        for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
            let inactive = gen_core::NagConfig {
                phi,
                alpha,
                ..active.clone()
            };
            // Inactive is a bypass even under CFG.
            for use_guide in [false, true] {
                assert!(crate::pipeline::nag_negative_context(
                    Some(&inactive),
                    use_guide,
                    family,
                    encode
                )
                .unwrap()
                .is_none());
            }
        }
        assert!(encoded.borrow().is_empty());
        let refused = crate::pipeline::nag_negative_context(Some(&active), true, family, encode);
        assert!(matches!(
            refused,
            Err(candle_gen::CandleError::Unsupported(_))
        ));
        assert!(encoded.borrow().is_empty());
        let negative = crate::pipeline::nag_negative_context(Some(&active), false, family, encode)
            .unwrap()
            .unwrap();
        assert_eq!(negative.dims(), [1, 3, 4]);
        assert_eq!(*encoded.borrow(), ["blurry"]);
    }
}
