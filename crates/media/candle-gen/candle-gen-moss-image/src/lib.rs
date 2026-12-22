//! Native MOSS-Image Base/SFT, including both explicit published DMD precision policies.
//! Caller-provisioned exact assets only. No acquisition or Python production execution.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

mod adapters;
mod edit;
mod enhancer;
mod loader;
pub mod memory_strategy;
mod pipeline;
mod release;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod test_support;
mod text_encoder;
pub mod training;
mod training_memory;
mod transformer;
pub mod weight_plan;

/// The exact canvas grid of the frozen packed-latent model.
pub const SIZE_MULTIPLE: u32 = 16;

use candle_gen::candle_core::Device;
use candle_gen::gen_core::{self, *};
use candle_gen_flux2::vae::Flux2Vae;
use candle_llm::models::qwen35::Qwen35Model;
use gen_core::generator::{CompletedGeneration, CompletedMossImageAdvanced, ExecutionIdentity};
use gen_core_moss_image::{moss_image::*, moss_image_edit::*};
use loader::Sources;
use release::release_then_sync;
use std::collections::BTreeMap;
use std::sync::Mutex;

fn needs_prompt_encoding(
    inputs: MossImageAdvancedInputs<'_>,
    acceleration: MossImageAcceleration,
    guidance: f32,
    nag: bool,
) -> bool {
    inputs.positive.is_none()
        || nag
        || (!matches!(acceleration, MossImageAcceleration::Dmd(_))
            && guidance != 1.0
            && inputs.negative.is_none())
}

/// PAG and NAG execution reports of one request.
type GuidanceReports = (
    Option<PagExecutionReport>,
    Option<gen_core::NagExecutionReport>,
);

#[derive(Default)]
struct State {
    text: Option<Qwen35Model>,
    renderer: Option<pipeline::Renderer>,
    /// A bare base held only between a mode switch and the next renderer; never with `renderer`.
    backbone: Option<pipeline::Backbone>,
    vae: Option<Flux2Vae>,
    report: Option<MossImageExecutionReport>,
    edit_report: Option<MossImageEditExecutionReport>,
    apply_reports: Vec<AdapterApplyReport>,
    prepared_sources: Vec<(MossImageAcceleration, std::sync::Arc<Sources>)>,
}
impl State {
    /// Before conditioning, free every renderer tensor the request will not run. Of another mode's
    /// renderer only a base equal to `base` survives, without its LoRA, so the old and the new LoRA
    /// never coexist and the request's structural peak still bounds the switch.
    fn release_for_request(
        &mut self,
        mode: MossImageAcceleration,
        edit: bool,
        base: Option<&pipeline::BackboneKey>,
        synchronize: impl FnOnce() -> candle_gen::Result<()>,
    ) -> candle_gen::Result<bool> {
        let renderer = self
            .renderer
            .as_ref()
            .is_some_and(|renderer| edit || renderer.mode != mode);
        let backbone = self
            .backbone
            .as_ref()
            .is_some_and(|backbone| edit || Some(&backbone.key) != base);
        if renderer || backbone {
            self.keep_backbone(|key| !edit && Some(key) == base);
            synchronize()?;
        }
        Ok(renderer || backbone)
    }
    /// Reduce the renderer to its bare base when `keep` accepts it, and drop it otherwise. The caller
    /// must synchronize before observing the freed memory.
    fn keep_backbone(&mut self, keep: impl FnOnce(&pipeline::BackboneKey) -> bool) {
        let held = self
            .renderer
            .take()
            .and_then(pipeline::Renderer::into_backbone)
            .or_else(|| self.backbone.take());
        self.backbone = held.filter(|backbone| keep(&backbone.key));
    }
    fn select_renderer(
        &mut self,
        mode: MossImageAcceleration,
        synchronize: impl FnOnce() -> candle_gen::Result<()>,
        load: impl FnOnce(Option<pipeline::Backbone>) -> candle_gen::Result<pipeline::Renderer>,
    ) -> candle_gen::Result<()> {
        if self.renderer.as_ref().is_none_or(|r| r.mode != mode) {
            release_then_sync(self.renderer.take(), synchronize)?;
            self.renderer = Some(load(self.backbone.take())?);
        }
        Ok(())
    }
    /// Every loaded component, for a release that keeps nothing.
    fn take_weights(&mut self) -> impl Sized {
        (
            self.text.take(),
            self.renderer.take(),
            self.backbone.take(),
            self.vae.take(),
        )
    }
}

/// A serialized generator retaining immutable mode-specific components. Switching mode keeps the
/// transformer only when the next mode runs the same base at the same dtype; otherwise the previous
/// renderer is dropped before the next is constructed. A base is never modified.
pub struct MossImageGenerator {
    descriptor: ModelDescriptor,
    sources: Sources,
    device: Device,
    state: Mutex<State>,
    contract: MemoryProviderContract,
    admission: Mutex<Option<MemoryRunContext>>,
}
impl MossImageGenerator {
    /// Construct on the caller's admitted device. CUDA logical-to-physical ownership belongs to
    /// the process allocator; no physical GPU index is inferred inside this provider.
    pub fn load_on_device(
        variant: MossImageVariant,
        spec: &LoadSpec,
        device: Device,
    ) -> gen_core::Result<Self> {
        if spec.load_shape == LoadShape::DeferredMaterialization && !spec.adapters.is_empty() {
            return Err(gen_core::Error::Unsupported(
                "MOSS DeferredMaterialization does not support runtime adapters".into(),
            ));
        }
        let sources = Sources::new(variant, spec)?;
        Self::from_sources(variant, sources, device)
    }
    pub(crate) fn from_sources(
        variant: MossImageVariant,
        sources: Sources,
        device: Device,
    ) -> gen_core::Result<Self> {
        let contract = memory_strategy::contract_sources(variant, &sources)?;
        Ok(Self {
            descriptor: descriptor(variant),
            sources,
            device,
            state: Mutex::new(State::default()),
            contract,
            admission: Mutex::new(None),
        })
    }
    /// Become the freshly constructed `next`, moving over the loaded components it would read from
    /// the same sealed files. `false`, with nothing changed, when there is no such component.
    fn adopt(&mut self, next: Self) -> gen_core::Result<bool> {
        let keep_text = self.sources.same_component(&next.sources, "text_encoder/");
        let keep_vae = self.sources.same_component(&next.sources, "vae/");
        let sealed: std::collections::BTreeSet<[u8; 32]> = next
            .sources
            .spec
            .prepared_file_pins()
            .iter()
            .filter_map(|(_, pin)| pin.require_content_sha256().ok().copied())
            .collect();
        // Whether the base also fits the requested mode is decided per request.
        let keep_base =
            |key: &pipeline::BackboneKey| key.sources.iter().all(|sha| sealed.contains(sha));

        let state = self
            .state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let base = match &state.renderer {
            Some(renderer) => renderer.backbone.as_ref(),
            None => state.backbone.as_ref().map(|backbone| &backbone.key),
        };
        if !(keep_text && state.text.is_some()
            || keep_vae && state.vae.is_some()
            || base.is_some_and(keep_base))
        {
            return Ok(false);
        }
        state.keep_backbone(keep_base);
        if !keep_text {
            state.text = None;
        }
        if !keep_vae {
            state.vae = None;
        }
        // What remains also fits the current load, so a failed drain leaves that load usable.
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        )?;
        state.prepared_sources.clear();
        state.report = None;
        state.edit_report = None;
        state.apply_reports.clear();
        self.sources = next.sources;
        self.contract = next.contract;
        *self
            .admission
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        Ok(true)
    }
    /// Structural estimate for the actual expanded advanced batch and explicit mode.
    pub fn estimated_peak_bytes(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
    ) -> gen_core::Result<u64> {
        let r = MossImageResolved::resolve(self.variant(), request)?;
        let images = inputs.validate(request, &r)?;
        let mut state = candle_gen::lock_recover(&self.state);
        memory_strategy::estimate(
            self.selected_sources(&mut state, r.acceleration, &request.cancel)?
                .as_ref(),
            &r,
            request,
            images,
            self.staged(request),
        )
    }
    /// Incremental structural demand above the caller's committed budget snapshot. Only this
    /// generator's actual retained tensor weights receive credit; unrelated memory never does.
    pub fn estimated_incremental_peak_bytes(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        budget: MemoryBudget,
    ) -> gen_core::Result<u64> {
        let peak = self.estimated_peak_bytes(request, inputs)?;
        let state = candle_gen::lock_recover(&self.state);
        Ok(peak.saturating_sub(
            self.cached_resident_bytes(&state)?
                .min(budget.committed_bytes),
        ))
    }
    fn cached_resident_bytes(&self, state: &State) -> gen_core::Result<u64> {
        let text = state
            .text
            .as_ref()
            .map_or(0, |t| t.weight_census().total().resident_bytes);
        let renderer = state.renderer.as_ref().map_or(0, |r| {
            r.transformer.resident_bytes()
                + r.dataspace.as_ref().map_or(0, |(q, _)| {
                    (q.elem_count() * q.dtype().size_in_bytes()) as u64
                })
        });
        let backbone = state
            .backbone
            .as_ref()
            .map_or(0, |b| b.transformer.resident_bytes());
        let mut vae = 0u64;
        if state.vae.is_some() {
            for asset in self.sources.ordinary.iter().filter(|a| {
                a.role == MossImageAssetRole::Vae && a.relative.ends_with(".safetensors")
            }) {
                for h in self
                    .sources
                    .headers
                    .get(asset.pin.require_content_sha256()?)
                    .ok_or_else(|| {
                        gen_core::Error::Unsupported(
                            "MOSS missing authenticated VAE residency facts".into(),
                        )
                    })?
                {
                    if h.name.starts_with("decoder.")
                        || h.name.starts_with("post_quant_conv.")
                        || h.name.starts_with("bn.running_")
                    {
                        vae = vae.saturating_add(h.element_count()?.saturating_mul(4));
                    }
                }
            }
        }
        Ok(text
            .saturating_add(renderer)
            .saturating_add(backbone)
            .saturating_add(vae))
    }
    fn selected_sources(
        &self,
        state: &mut State,
        mode: MossImageAcceleration,
        cancel: &CancelFlag,
    ) -> gen_core::Result<std::sync::Arc<Sources>> {
        if cancel.is_cancelled() {
            return Err(gen_core::Error::Canceled);
        }
        self.sources.ensure_unchanged()?;
        if let Some((_, sources)) = state
            .prepared_sources
            .iter()
            .find(|(current, _)| *current == mode)
        {
            sources.ensure_unchanged()?;
            return Ok(std::sync::Arc::clone(sources));
        }
        let sources = if self.sources.selection == Some(mode) {
            self.sources.clone()
        } else {
            Sources::selected_with_cancel(self.variant(), &self.sources.spec, mode, cancel)?
        };
        let sources = std::sync::Arc::new(sources);
        state
            .prepared_sources
            .push((mode, std::sync::Arc::clone(&sources)));
        Ok(sources)
    }
    fn variant(&self) -> MossImageVariant {
        MossImageVariant::from_provider_id(self.descriptor.id).expect("static descriptor")
    }
    /// Drain queued CUDA frees, so that the driver's free memory reflects what was dropped.
    /// The bytes caption generation adds to this request's peak: the head (unless it is already
    /// attached) and the decode workspace. A byte-level BPE token covers at least one byte, so the
    /// chat text's byte length bounds its prompt tokens without tokenizing.
    fn enhancer_bytes(
        &self,
        state: &State,
        plan: Option<&enhancer::Plan>,
        req: &GenerationRequest,
        prompts: usize,
    ) -> u64 {
        let Some(enhancer::Plan::Generate(settings)) = plan else {
            return 0;
        };
        let longest = if prompts > 1 {
            req.prompt_batch.iter().map(String::len).max().unwrap_or(0)
        } else {
            req.prompt.len()
        };
        let chat = enhancer::chat_text(
            settings.system_prompt.as_deref(),
            &" ".repeat(longest),
            settings.thinking,
        )
        .len() as u64;
        enhancer::generation_bytes(
            &self.sources.text_config,
            chat,
            settings.max_new_tokens as u64,
            state.text.as_ref().is_some_and(Qwen35Model::has_lm_head),
        )
    }
    fn sync_device(&self) -> candle_gen::Result<()> {
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        )
    }
    fn staged(&self, r: &GenerationRequest) -> bool {
        r.memory.map_or(
            self.sources.spec.offload_policy == OffloadPolicy::Sequential,
            |m| m.stage_residency,
        )
    }
    fn run(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<MossImageAdvancedOutput> {
        self.run_with_edit(request, inputs, None, on_progress)
    }
    fn run_with_edit(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        edit: Option<MossImageEditInputs<'_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<MossImageAdvancedOutput> {
        self.run_with_execution(request, inputs, edit, on_progress)
            .map(|(output, _, _, _, _)| output)
    }
    #[allow(clippy::type_complexity)]
    fn run_with_execution(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        edit: Option<MossImageEditInputs<'_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<(
        MossImageAdvancedOutput,
        GuidanceReports,
        ExecutionIdentity,
        Option<gen_core::FamilyExecutionReport>,
        Vec<AdapterApplyReport>,
    )> {
        let mut state = candle_gen::lock_recover(&self.state);
        state.report = None;
        state.edit_report = None;
        state.apply_reports.clear();
        let admission = candle_gen::lock_recover(&self.admission).take();
        let result = (|| {
            let normalized;
            let request = if let Some(edit) = edit {
                edit.validate()?;
                edit::check_precision(&self.device)?;
                normalized = edit_request(request)?;
                &normalized
            } else {
                request
            };
            self.run_locked(&mut state, request, inputs, edit, on_progress, admission)
        })();
        let result = result.and_then(|(output, pag)| {
            transformer::check_cancel(&request.cancel)?;
            let mut execution = gen_core_moss_image::execution::completed_identity(
                state.report.as_ref(),
                state.edit_report.as_ref(),
                &self.descriptor,
            )?;
            gen_core_moss_image::execution::record_custom_adapter_policy(
                &mut execution,
                &self.sources.spec.adapters,
                &state.apply_reports,
            )?;
            let family_report = if edit.is_some() {
                state
                    .edit_report
                    .clone()
                    .map(|r| gen_core::FamilyExecutionReport::MossImageEdit(Box::new(r)))
            } else {
                state
                    .report
                    .clone()
                    .map(|r| gen_core::FamilyExecutionReport::MossImage(Box::new(r)))
            };
            let apply_reports = state.apply_reports.clone();
            Ok((output, pag, execution, family_report, apply_reports))
        });
        // Edit renderers and reference K/V never survive a request. CUDA drops enqueue frees:
        // synchronize after release so the next admission sees the recovered driver budget.
        if result.is_err() || edit.is_some() {
            let sync = release_then_sync(state.take_weights(), || self.sync_device());
            if result.is_err() || sync.is_err() {
                state.report = None;
                state.edit_report = None;
                state.apply_reports.clear();
            }
            sync?;
        }
        if result.is_ok() && request.cancel.is_cancelled() {
            state.report = None;
            state.edit_report = None;
            state.apply_reports.clear();
            return Err(gen_core::Error::Canceled);
        }
        result
    }
    fn run_locked(
        &self,
        state: &mut State,
        req: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        edit: Option<MossImageEditInputs<'_>>,
        on_progress: &mut dyn FnMut(Progress),
        admission: Option<MemoryRunContext>,
    ) -> gen_core::Result<(MossImageAdvancedOutput, GuidanceReports)> {
        self.descriptor
            .capabilities
            .validate_request(self.descriptor.id, req)?;
        let r = MossImageResolved::resolve(self.variant(), req)?;
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        if nag.is_some()
            && (r.slg.is_some() || inputs.negative.is_some() || inputs.negative_prompts.is_some())
        {
            return Err(gen_core::Error::Unsupported(
                "MOSS NAG runs without skip-layer guidance and takes its negative caption from \
                 the NAG settings, not supplied negative embeddings or prompts"
                    .into(),
            ));
        }
        let images = inputs.validate(req, &r)?;
        checked_host_elements(req, images)?;
        let prompt_count = req.prompt_batch.len().max(1);
        let enhance = enhancer::plan(req, prompt_count)?;
        if enhance.is_some() && (inputs.positive.is_some() || edit.is_some()) {
            return Err(gen_core::Error::Unsupported(
                "MOSS prompt enhancement rewrites text prompts; it does not take supplied \
                 positive embeddings or edit requests"
                    .into(),
            ));
        }
        let mem_opts = memory_strategy::resolve_request_memory_options(&self.sources.spec, req)?;
        if mem_opts.stream_window_size.is_some() && edit.is_some() {
            return Err(gen_core::Error::Unsupported(
                "MOSS edit requests do not support block-streamed transformer execution".into(),
            ));
        }
        transformer::check_cancel(&req.cancel)?;
        let sources = self.selected_sources(state, r.acceleration, &req.cancel)?;
        let assets = sources.assets(r.acceleration)?;
        let staged = mem_opts.stage_residency;
        let edit_assets = edit
            .map(|_| edit::EditAssets::prepare(&self.sources.spec))
            .transpose()?;
        let estimate = if edit.is_some() {
            memory_strategy::edit_estimate
        } else {
            memory_strategy::estimate
        };
        let peak = estimate(&sources, &r, req, images, staged)?
            .checked_add(
                edit.map(|e| edit::extra_peak(e, req))
                    .transpose()?
                    .unwrap_or(0),
            )
            .and_then(|peak| {
                peak.checked_add(self.enhancer_bytes(state, enhance.as_ref(), req, prompt_count))
            })
            .ok_or_else(|| gen_core::Error::Unsupported("MOSS edit peak overflow".into()))?;
        if let Some(context) = admission {
            let demand = peak.saturating_sub(
                self.cached_resident_bytes(state)?
                    .min(context.budget.committed_bytes),
            );
            if context.geometry.width != req.width
                || context.geometry.height != req.height
                || context.geometry.batch as usize != images
                || context.geometry.reference_count as usize
                    != edit.map_or(0, |e| e.references.len())
                || !context.budget.fits(demand)
            {
                return Err(gen_core::Error::Unsupported(format!("MOSS actual expanded request needs structural upper bound {peak} bytes; admitted geometry/budget does not cover it")));
            }
        }
        // Release a differently keyed renderer before conditioning, so its old residency cannot
        // overlap the new route's conditioning workspace after warm-budget credit is applied.
        state.release_for_request(
            r.acceleration,
            edit.is_some(),
            pipeline::BackboneKey::new(&sources, r.acceleration)?.as_ref(),
            || self.sync_device(),
        )?;
        if staged {
            release_then_sync(state.take_weights(), || self.sync_device())?;
        }
        let prompts = if req.prompt_batch.is_empty() {
            vec![req.prompt.clone()]
        } else {
            req.prompt_batch.clone()
        };
        let need_text = needs_prompt_encoding(inputs, r.acceleration, r.guidance, nag.is_some());
        if need_text && state.text.is_none() {
            if staged {
                on_progress(Progress::Loading(LoadPhase::TextEncoder));
            }
            transformer::check_cancel(&req.cancel)?;
            state.text = Some(self.sources.text(&self.device)?);
        }
        // The head stays attached only while requests keep generating captions, so a resident
        // encoder never carries its 2 GB past the request that last needed it.
        if !matches!(enhance, Some(enhancer::Plan::Generate(_))) {
            if let Some(text) = state.text.as_mut().filter(|t| t.has_lm_head()) {
                text.detach_lm_head();
                self.sync_device()?;
            }
        }
        let (prompts, prompt_enhancement) = match &enhance {
            Some(plan) => {
                let enhanced = enhancer::run(
                    &self.sources,
                    state.text.as_mut().expect("text loaded"),
                    &prompts,
                    plan,
                    &req.cancel,
                    on_progress,
                )?;
                for report in enhanced.reports {
                    candle_gen::execution::emit_prompt_enhancement(&req.prompt_enhancement, report);
                }
                on_progress(Progress::PromptUpsamplingComplete);
                (enhanced.captions, Some(enhanced.receipt))
            }
            None => {
                for prompt in &prompts {
                    candle_gen::execution::emit_prompt_enhancement(
                        &req.prompt_enhancement,
                        PromptEnhancementReport::absent(prompt),
                    );
                }
                (prompts, None)
            }
        };
        let encode = || -> candle_gen::Result<_> {
            let positive = if let Some(e) = inputs.positive {
                text_encoder::supplied(e, &self.device)?
            } else {
                text_encoder::strings(
                    &self.sources,
                    state.text.as_ref().expect("text loaded"),
                    &prompts,
                    r.max_sequence_length,
                    &self.device,
                    &req.cancel,
                )?
            };
            let negative = if let Some(nag) = nag {
                // One encode per render; every prompt row reads the same negative caption.
                let once = text_encoder::strings(
                    &self.sources,
                    state.text.as_ref().expect("text loaded"),
                    std::slice::from_ref(&nag.negative_prompt),
                    r.max_sequence_length,
                    &self.device,
                    &req.cancel,
                )?;
                let rows = positive.rows.len();
                Some(text_encoder::Conditioning {
                    rows: vec![once.rows[0].clone(); rows],
                    receipts: vec![once.receipts[0].clone(); rows],
                })
            } else if !matches!(r.acceleration, MossImageAcceleration::Dmd(_)) && r.guidance != 1.0
            {
                Some(if let Some(e) = inputs.negative {
                    text_encoder::supplied(e, &self.device)?
                } else {
                    let texts = inputs
                        .negative_prompts
                        .map(<[String]>::to_vec)
                        .unwrap_or_else(|| {
                            vec![
                                req.negative_prompt.clone().unwrap_or_default();
                                positive.rows.len()
                            ]
                        });
                    text_encoder::strings(
                        &self.sources,
                        state.text.as_ref().expect("text loaded"),
                        &texts,
                        r.max_sequence_length,
                        &self.device,
                        &req.cancel,
                    )?
                })
            } else {
                None
            };
            Ok((positive, negative))
        };
        let (positive, negative) = if need_text {
            candle_gen::gen_core::with_prompt_encoding(on_progress, encode)?
        } else {
            encode()?
        };
        transformer::check_cancel(&req.cancel)?;
        if staged {
            release_then_sync(state.text.take(), || {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            })?;
        }
        let edit_references = edit
            .map(|e| edit::encode_references(&sources, e, &self.device, &req.cancel))
            .transpose()?;
        if let Some(window) = mem_opts.stream_window_size {
            if staged {
                on_progress(Progress::Loading(LoadPhase::Renderer));
            }
            transformer::check_cancel(&req.cancel)?;
            release_then_sync(state.renderer.take(), || self.sync_device())?;
            release_then_sync(state.backbone.take(), || self.sync_device())?;
            state.renderer = Some(pipeline::Renderer::load_streamed(
                &sources,
                r.acceleration,
                &self.device,
                window,
            )?);
        } else if state
            .renderer
            .as_ref()
            .is_none_or(|p| p.mode != r.acceleration || p.transformer.is_streamed())
        {
            if staged {
                on_progress(Progress::Loading(LoadPhase::Renderer));
            }
            transformer::check_cancel(&req.cancel)?;
            state.select_renderer(
                r.acceleration,
                || self.sync_device(),
                |kept| pipeline::Renderer::load(&sources, r.acceleration, &self.device, kept),
            )?;
        }
        if let Some(assets) = &edit_assets {
            assets.install(
                &mut state
                    .renderer
                    .as_mut()
                    .expect("renderer loaded")
                    .transformer,
                &req.cancel,
            )?;
        }
        // Steps report on completion, so without this boundary a caller shows the whole first step
        // as preparation.
        on_progress(Progress::ConditioningComplete);
        // Every block synchronizes for cancellation; keep its working set mapped between them.
        #[cfg(feature = "cuda")]
        let retained = candle_gen::cuda_mempool::retain(&self.device);
        let sampled = transformer::with_attention_budget(mem_opts.attn_scores_budget, || {
            if let (Some(edit), Some((references, _))) = (edit, edit_references.as_ref()) {
                pipeline::sample_edit(
                    state.renderer.as_ref().expect("renderer loaded"),
                    req,
                    &r,
                    edit,
                    (&positive, negative.as_ref()),
                    references,
                    on_progress,
                )
            } else {
                pipeline::sample(
                    state.renderer.as_ref().expect("renderer loaded"),
                    req,
                    &r,
                    inputs,
                    &positive,
                    negative.as_ref(),
                    on_progress,
                )
            }
        })?;
        #[cfg(feature = "cuda")]
        drop(retained);
        let mut apply_reports = state
            .renderer
            .as_ref()
            .expect("renderer loaded")
            .adapter_reports
            .clone();
        // The sealed source receipt describes only the published unmerged DMD stack.
        // User-trained adapters are reported separately through the provider completion API.
        let adapter_reports = state
            .renderer
            .as_ref()
            .expect("renderer loaded")
            .dmd_report
            .clone()
            .into_iter()
            .collect();
        if staged {
            release_then_sync(state.renderer.take(), || {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            })?;
        }
        transformer::check_cancel(&req.cancel)?;
        let output = match inputs.output {
            MossImageOutputKind::Latents => MossImageAdvancedOutput::Latents {
                values: loader::tensor_f32(&sampled.latents)?,
                shape: [
                    images,
                    128,
                    req.height as usize / 16,
                    req.width as usize / 16,
                ],
            },
            MossImageOutputKind::Images => {
                if state.vae.is_none() {
                    on_progress(Progress::Loading(LoadPhase::Renderer));
                    transformer::check_cancel(&req.cancel)?;
                    state.vae = Some(self.sources.vae(&self.device)?);
                }
                MossImageAdvancedOutput::Images(pipeline::decode(
                    state.vae.as_ref().expect("VAE loaded"),
                    &sampled.latents,
                    req,
                    mem_opts.decode_tiling,
                    on_progress,
                )?)
            }
        };
        if staged {
            state.vae = None;
        }
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        )?;
        transformer::check_cancel(&req.cancel)?;
        let actual_steps = match &sampled.sampling {
            MossImageSamplingReceipt::Euler { sigmas }
            | MossImageSamplingReceipt::Curated { sigmas, .. } => {
                sigmas.len().saturating_sub(1) as u32
            }
            MossImageSamplingReceipt::Dmd { step_codes, .. } => step_codes.len() as u32,
        };
        let pag_report = r.pag.as_ref().map(|pag| pag.execution_report(actual_steps));
        let nag_report = nag.map(|nag| nag.execution_report(actual_steps));
        #[cfg(feature = "test-support")]
        if self.sources.is_fixture() {
            // Synthetic CPU fixtures execute the actual graph but cannot attest published assets.
            state.report = None;
            state.apply_reports = apply_reports;
            return Ok((output, (pag_report, nag_report)));
        }
        let conditioning = positive
            .receipts
            .into_iter()
            .enumerate()
            .map(|(i, positive)| MossImageConditioningReceipt {
                positive,
                // The receipt records CFG conditioning; a NAG negative is reported by `nag`.
                negative: negative
                    .as_ref()
                    .filter(|_| nag.is_none())
                    .map(|n| n.receipts[i].clone()),
            })
            .collect();
        let report = MossImageExecutionReport::new(MossImageExecutionData {
            execution_device: if self.device.is_cpu() {
                MossImageExecutionDevice::Cpu
            } else if self.device.is_cuda() {
                MossImageExecutionDevice::Cuda
            } else {
                MossImageExecutionDevice::Metal
            },
            selected_stream_device: None,
            resolved: r.clone(),
            assets: pipeline::receipts(&assets)?,
            sampling: sampled.sampling,
            samples: sampled.samples,
            conditioning,
            images_per_prompt: req.count,
            latent_shape: [
                images,
                128,
                req.height as usize / 16,
                req.width as usize / 16,
            ],
            output_kind: inputs.output,
            component_dtypes: component_dtypes(r.acceleration, self.device.is_cpu()),
            adapter_reports,
            pag: pag_report.clone(),
            prompt_enhancement,
        })?;
        transformer::check_cancel(&req.cancel)?;
        if let (Some(edit), Some(assets), Some((_, references))) =
            (edit, edit_assets, edit_references)
        {
            assets.ensure_unchanged()?;
            let receipt = MossImageEditExecutionReport {
                base: report,
                adapter_path: assets.path().to_path_buf(),
                edit_contract: EDIT_CONTRACT.into(),
                adapter_repository: EDIT_REPOSITORY.into(),
                adapter_revision: EDIT_REVISION.into(),
                adapter_sha256: EDIT_WEIGHTS_SHA256.into(),
                config_sha256: EDIT_CONFIG_SHA256.into(),
                applied_projections: 252,
                references,
                reference_max_edge: edit.reference_max_edge,
                use_kv_cache: edit.use_kv_cache,
                pag: pag_report.clone(),
            };
            receipt.validate()?;
            transformer::check_cancel(&req.cancel)?;
            apply_reports.push(AdapterApplyReport {
                adapter_path: receipt.adapter_path.clone(),
                applied: receipt.applied_projections,
                skipped: vec![],
            });
            state.edit_report = Some(receipt);
        } else {
            state.report = Some(report);
        }
        state.apply_reports = apply_reports;
        Ok((output, (pag_report, nag_report)))
    }
}
impl MossImageAdvancedGenerator for MossImageGenerator {
    fn generate_moss_advanced(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<MossImageAdvancedOutput> {
        self.run(request, inputs, on_progress)
    }

    fn generate_moss_advanced_with_execution_report(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<CompletedMossImageAdvanced> {
        let (output, _, execution, _, _) =
            self.run_with_execution(request, inputs, None, on_progress)?;
        CompletedMossImageAdvanced::new(output, execution, &self.descriptor)
    }
}
impl MossImageGenerator {
    /// Last-run MOSS-Image execution report for concrete `MossImageAdvancedGenerator` callers.
    /// Generic `Generator` callers receive this directly on `GenerationReport::moss_image_report()`.
    pub fn last_execution_report(&self) -> Option<MossImageExecutionReport> {
        candle_gen::lock_recover(&self.state).report.clone()
    }

    #[cfg(test)]
    pub(crate) fn last_edit_execution_report(&self) -> Option<MossImageEditExecutionReport> {
        candle_gen::lock_recover(&self.state).edit_report.clone()
    }

    /// Last-run adapter apply reports for concrete advanced-generator test harnesses.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn last_adapter_apply_reports(&self) -> Vec<AdapterApplyReport> {
        candle_gen::lock_recover(&self.state).apply_reports.clone()
    }
}
impl Generator for MossImageGenerator {
    fn generate_with_report(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationReport> {
        self.generate_with_execution_report(request, on_progress)
            .map(|completed| completed.generation)
    }
    fn generate_with_execution_report(
        &self,
        request: &GenerationRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<CompletedGeneration> {
        let edit_req = request
            .extensions
            .moss_image
            .as_ref()
            .and_then(|ext| ext.edit.as_ref());
        let (output, pag, execution, family_report, apply_reports) = if let Some(edit_req) =
            edit_req
        {
            let inputs = edit_req.as_inputs();
            self.run_with_execution(request, inputs.advanced, Some(inputs), progress)?
        } else {
            self.run_with_execution(request, MossImageAdvancedInputs::default(), None, progress)?
        };
        let mut report = GenerationReport::from_output(GenerationOutput::from(output));
        (report.pag, report.nag) = pag;
        report.adapter_apply_reports = apply_reports;
        report.family_report = family_report;
        CompletedGeneration::new(report, execution, &self.descriptor)
    }
    fn request_memory_peak(&self, request: &GenerationRequest) -> gen_core::Result<Option<u64>> {
        let Some(edit_req) = request
            .extensions
            .moss_image
            .as_ref()
            .and_then(|ext| ext.edit.as_ref())
        else {
            return Ok(None);
        };
        memory_strategy::edit_request_peak(
            self.variant(),
            &self.sources.spec,
            request,
            edit_req.as_inputs(),
        )
        .map(Some)
    }
    /// An edit's references ride in `extensions.moss_image.edit`, which the shared default never
    /// reads; the guided attention reads them all as a shared span (SW-7522).
    fn request_nag_workspace_bytes(
        &self,
        request: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        gen_core_moss_image::moss_image_edit::request_nag_workspace_bytes(
            self.variant(),
            &self.descriptor.capabilities,
            request,
        )
    }
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
    fn supports_adapter_reconfiguration(&self) -> bool {
        self.sources.spec.prepared_file_pins().is_finalized()
    }

    fn try_reconfigure_adapters(
        &mut self,
        spec: &LoadSpec,
        budget: MemoryBudget,
    ) -> gen_core::Result<bool> {
        if !self.supports_adapter_reconfiguration() || !spec.prepared_file_pins().is_finalized() {
            return Ok(false);
        }
        let mut sources = self.sources.clone();
        sources.spec = self.sources.spec.reconfigured_adapters_from(spec)?;
        sources.adapter_pins = sources
            .spec
            .adapters
            .iter()
            .map(|adapter| {
                sources
                    .spec
                    .prepared_file_pin_for(&adapter.path)?
                    .cloned()
                    .ok_or_else(|| {
                        gen_core::Error::Unsupported("MOSS missing prepared adapter seal".into())
                    })
            })
            .collect::<gen_core::Result<_>>()?;
        // Replacement and current factors may coexist, but the immutable base Tensor handles
        // are shared. No old-adapter credit is needed, and failures retain the original stack.
        let factors = memory_strategy::adapter_bytes(&sources)?;
        let staging = sources
            .adapter_pins
            .iter()
            .map(|p| p.target_fingerprint().size)
            .max()
            .unwrap_or(0);
        if factors.saturating_mul(2).saturating_add(staging) > budget.effective_bytes() {
            return Ok(false);
        }
        let contract = memory_strategy::contract_sources(self.variant(), &sources)?;
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let replacement = state
            .renderer
            .as_ref()
            .map(|current| {
                let mut next = current.clone();
                next.transformer.clear_residuals();
                let reports = adapters::apply(
                    &mut next.transformer,
                    sources.variant,
                    &sources.spec.adapters,
                    &sources.adapter_pins,
                )?;
                next.adapter_reports =
                    pipeline::application_reports(next.dmd_report.as_ref(), reports);
                sources.ensure_unchanged()?;
                Ok::<_, candle_gen::CandleError>(next)
            })
            .transpose()?;
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        )?;
        state.renderer = replacement;
        state.prepared_sources.clear();
        state.report = None;
        state.edit_report = None;
        state.apply_reports.clear();
        self.sources = sources;
        self.contract = contract;
        *self
            .admission
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        Ok(true)
    }

    fn supports_source_reconfiguration(&self) -> bool {
        self.sources.spec.prepared_file_pins().is_finalized()
            && self.sources.spec.offload_policy == OffloadPolicy::Resident
    }

    /// Switch to another load of this provider (another acceleration mode, or an imported
    /// transformer) without reloading what both loads run: the text encoder, the decoder and, when
    /// its shards are sealed by the new load too, the transformer base. Whether that base really
    /// fits the requested mode is decided per request, before conditioning.
    fn try_reconfigure_sources(&mut self, spec: &LoadSpec) -> gen_core::Result<bool> {
        if !self.supports_source_reconfiguration()
            || !spec.prepared_file_pins().is_finalized()
            || spec.offload_policy != OffloadPolicy::Resident
        {
            return Ok(false);
        }
        // Exactly what a cold construction of `spec` builds and checks.
        let next = Self::load_on_device(self.variant(), spec, self.device.clone())?;
        self.adopt(next)
    }

    fn retained_weight_bytes(&self) -> Option<u64> {
        self.state
            .lock()
            .ok()
            .and_then(|state| self.cached_resident_bytes(&state).ok())
    }
    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        Some(&self.contract)
    }
    fn memory_strategy_safety_check(&self, context: &MemoryRunContext) -> MemorySafetyDecision {
        let decision = memory_strategy::safety_check(&self.sources.spec, &self.contract, context);
        *candle_gen::lock_recover(&self.admission) = if decision == MemorySafetyDecision::Accept {
            Some(context.clone())
        } else {
            None
        };
        decision
    }
    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &MemoryRunContext,
        _plan: Option<&RenderPlan>,
    ) -> gen_core::Result<Option<MemoryRunHandle<'_>>> {
        if let MemorySafetyDecision::Reject { reason } = self.memory_strategy_safety_check(context)
        {
            return Err(gen_core::Error::Unsupported(reason));
        }
        memory_strategy::prepare_execution_with_device(
            &self.sources.spec,
            self.device.clone(),
            &self.contract,
            context,
        )
    }
    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        let edit_req = req
            .extensions
            .moss_image
            .as_ref()
            .and_then(|ext| ext.edit.as_ref());
        let normalized;
        let (req, advanced) = if let Some(edit) = edit_req {
            let inputs = edit.as_inputs();
            inputs.validate()?;
            edit::check_precision(&self.device)?;
            normalized = edit_request(req)?;
            (&normalized, inputs.advanced)
        } else {
            (req, MossImageAdvancedInputs::default())
        };
        self.descriptor
            .capabilities
            .validate_request(self.descriptor.id, req)?;
        let r = MossImageResolved::resolve(self.variant(), req)?;
        let images = advanced.validate(req, &r)?;
        checked_host_elements(req, images)?;
        let mem_opts = memory_strategy::resolve_request_memory_options(&self.sources.spec, req)?;
        if mem_opts.stream_window_size.is_some() && edit_req.is_some() {
            return Err(gen_core::Error::Unsupported(
                "MOSS edit requests do not support block-streamed transformer execution".into(),
            ));
        }
        let mut state = candle_gen::lock_recover(&self.state);
        self.selected_sources(&mut state, r.acceleration, &req.cancel)?
            .assets(r.acceleration)?;
        Ok(())
    }
    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| gen_core::Error::Msg("MOSS generation produced no output".into()))
    }
}

fn checked_host_elements(req: &GenerationRequest, images: usize) -> gen_core::Result<usize> {
    images
        .checked_mul(128)
        .and_then(|n| n.checked_mul(req.width as usize / 16))
        .and_then(|n| n.checked_mul(req.height as usize / 16))
        .filter(|n| *n <= isize::MAX as usize / 4)
        .ok_or_else(|| {
            gen_core::Error::Unsupported(
                "MOSS expanded FP32 latent/noise allocation overflows host address space".into(),
            )
        })
}
fn component_dtypes(mode: MossImageAcceleration, cpu: bool) -> BTreeMap<String, MossImageDtype> {
    let mut d: BTreeMap<_, _> = [
        ("transformer", MossImageDtype::Bf16),
        (
            "text_encoder",
            if cpu {
                MossImageDtype::F32
            } else {
                MossImageDtype::Bf16
            },
        ),
        ("vae", MossImageDtype::F32),
        ("latents", MossImageDtype::F32),
        ("time_embedding", MossImageDtype::Bf16),
        ("shared_block_modulation", MossImageDtype::Bf16),
        ("video_head_modulation", MossImageDtype::Bf16),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v))
    .collect();
    if let MossImageAcceleration::Dmd(p) = mode {
        for k in [
            "time_embedding",
            "shared_block_modulation",
            "video_head_modulation",
        ] {
            d.insert(k.into(), MossImageDtype::F32);
        }
        if p == MossDmdPrecision::FullFp32 {
            d.insert("transformer".into(), MossImageDtype::F32);
        }
    }
    if matches!(
        mode,
        MossImageAcceleration::Turbo4Fp32 | MossImageAcceleration::Turbo8Fp32
    ) {
        for key in [
            "transformer",
            "time_embedding",
            "shared_block_modulation",
            "video_head_modulation",
        ] {
            d.insert(key.into(), MossImageDtype::F32);
        }
    }
    if mode.applies_unmerged_lora() {
        d.insert("lora_residual".into(), MossImageDtype::F32);
    }
    d
}
pub(crate) fn route(v: MossImageVariant) -> gen_core::RouteRecord {
    let bindings = match v {
        MossImageVariant::Base => gen_core::RouteBindings::generator(descriptor_base, load_base)
            .with_footprint(footprint_base)
            .with_snapshot_architecture(snapshot_architecture_base)
            .with_memory_runtime_facts(runtime_facts_base)
            .with_memory(contract_base, memory_strategy::safety_check)
            .with_memory_execution_registration(memory_strategy::memory_execution(
                MossImageVariant::Base,
            )),
        MossImageVariant::Sft => gen_core::RouteBindings::generator(descriptor_sft, load_sft)
            .with_footprint(footprint_sft)
            .with_snapshot_architecture(snapshot_architecture_sft)
            .with_memory_runtime_facts(runtime_facts_sft)
            .with_memory(contract_sft, memory_strategy::safety_check)
            .with_memory_execution_registration(memory_strategy::memory_execution(
                MossImageVariant::Sft,
            )),
    };
    gen_core::RouteRecord {
        route_id: v.provider_id(),
        family: "moss_image",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("qwen35", None)],
                // The in-job caption enhancer runs on this encoder with its optional head.
                supports_prompt_enhancement: true,
                max_enhance_tokens: Some(MOSS_PROMPT_ENHANCER_MAX_TOKENS_LIMIT),
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                supports_negative_prompt: true,
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: MOSS_SAMPLERS.to_vec(),
                schedulers: MOSS_SCHEDULERS.to_vec(),
                guidance_methods: vec!["cfg"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("moss_image_dit")
                    .with_pag(moss_image_pag_capability())
                    .with_nag(gen_core_moss_image::moss_image::moss_image_nag_capability())
                    .with_nag_selected_default(
                        gen_core_moss_image::moss_image::MOSS_IMAGE_NAG_SELECTED_DEFAULT,
                    ),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("flux2_vae"),
                output_latent_space: Some(&gen_core::FLUX2_PACKED_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                tiling_law: Some(&gen_core::KL2D_FLUX2_TILING_LAW),
                ..Default::default()
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "moss-image-candle",
                "transformer",
                gen_core::adapter_routing::families::moss_image_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen35"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["moss_image_dit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["flux2_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                required_components: if v == MossImageVariant::Base {
                    &[MOSS_SHARED_SNAPSHOT_COMPONENT]
                } else {
                    &[]
                },
                plan: Some(crate::weight_plan::moss_image_weight_plan(&format!(
                    "{}_candle",
                    v.provider_id()
                ))),
                ..Default::default()
            },
            supported_family_extensions: vec![gen_core::FamilyExtensionKind::MossImage],
            memory_contract: Some(memory_strategy::memory_contract_spec(v)),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: SIZE_MULTIPLE,
            max_size: u32::MAX,
            size_floor: SizeFloor::RangeCheckedOnGrid {
                multiple: SIZE_MULTIPLE,
            },
            supported_steps: StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: u32::MAX,
            supports_prompt_batch: true,
        },
        defaults: gen_core::RouteDefaults {
            sampler: Some("euler"),
            schedule: Some("moss_training_grid"),
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings,
    }
}
fn descriptor(v: MossImageVariant) -> ModelDescriptor {
    route(v).compute_descriptor()
}
/// Frozen Base descriptor.
pub fn descriptor_base() -> ModelDescriptor {
    descriptor(MossImageVariant::Base)
}
/// Frozen SFT descriptor. Eight-step execution remains explicitly opt-in per request.
pub fn descriptor_sft() -> ModelDescriptor {
    descriptor(MossImageVariant::Sft)
}
/// Registry Base loader using the process allocator's admitted logical device.
pub fn load_base(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    Ok(Box::new(MossImageGenerator::load_on_device(
        MossImageVariant::Base,
        spec,
        candle_gen::default_device()?,
    )?))
}
/// Registry SFT loader using the process allocator's admitted logical device.
pub fn load_sft(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    Ok(Box::new(MossImageGenerator::load_on_device(
        MossImageVariant::Sft,
        spec,
        candle_gen::default_device()?,
    )?))
}
fn footprint_base(spec: &LoadSpec) -> gen_core::Result<PerComponentBytes> {
    memory_strategy::footprint_sources(&Sources::new(MossImageVariant::Base, spec)?)
}
fn footprint_sft(spec: &LoadSpec) -> gen_core::Result<PerComponentBytes> {
    memory_strategy::footprint_sources(&Sources::new(MossImageVariant::Sft, spec)?)
}
fn snapshot_architecture_base(_provider_id: &str, spec: &LoadSpec) -> MemoryArchitectureFacts {
    Sources::new(MossImageVariant::Base, spec)
        .map(|sources| memory_strategy::architecture_facts(&sources))
        .unwrap_or_default()
}
fn snapshot_architecture_sft(_provider_id: &str, spec: &LoadSpec) -> MemoryArchitectureFacts {
    Sources::new(MossImageVariant::Sft, spec)
        .map(|sources| memory_strategy::architecture_facts(&sources))
        .unwrap_or_default()
}
fn runtime_facts_base(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::RouteMemoryRuntimeFacts> {
    memory_strategy::runtime_facts(&Sources::new(MossImageVariant::Base, spec)?)
}
fn runtime_facts_sft(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::RouteMemoryRuntimeFacts> {
    memory_strategy::runtime_facts(&Sources::new(MossImageVariant::Sft, spec)?)
}
fn contract_base(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    route(MossImageVariant::Base).memory_contract_for_route(spec)
}
fn contract_sft(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    route(MossImageVariant::Sft).memory_contract_for_route(spec)
}
/// Compose both frozen generator, footprint and memory registrations via one-call
/// [`ProviderRegistryBuilder::register_route`] (`SW-6979`, `REG-1`).
pub fn register_providers(registry: ProviderRegistryBuilder) -> ProviderRegistryBuilder {
    registry
        .register_checkpoint_adapter(gen_core::CheckpointAdapterRegistration {
            backend_bindings: &[gen_core::CheckpointBackendBindingRegistration {
                backend: gen_core::CheckpointBackend::Candle,
                source: gen_core::ImportedModelSource::TransformerFile,
                operation: gen_core::ImportedModelOperation::Generate,
                provider_id: "moss_image_base",
                required_components: None,
                inherit_adapters: true,
            }],
            ..gen_core::MOSS_IMAGE_CHECKPOINT_ADAPTER
        })
        .register_route(route(MossImageVariant::Base))
        .register_route(route(MossImageVariant::Sft))
        .register_trainer(training::BASE_REGISTRATION)
        .register_trainer(training::SFT_REGISTRATION)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
fn verify_numerical_renderer_transitions(
    device: &Device,
    mut build: impl FnMut(MossImageAcceleration) -> transformer::Transformer,
    mut predict: impl FnMut(&transformer::Transformer) -> Vec<f32>,
    mut edit: impl FnMut() -> Vec<f32>,
) {
    let mut state = State::default();
    let expected_edit = edit();
    let mut ordinary = None;
    for mode in [
        MossImageAcceleration::Off,
        MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
        MossImageAcceleration::Off,
    ] {
        state
            .release_for_request(mode, false, None, || Ok(device.synchronize()?))
            .unwrap();
        state
            .select_renderer(
                mode,
                || Ok(device.synchronize()?),
                |_| {
                    Ok(pipeline::Renderer {
                        mode,
                        transformer: build(mode),
                        backbone: None,
                        dataspace: None,
                        adapter_reports: vec![],
                        dmd_report: None,
                    })
                },
            )
            .unwrap();
        let actual = predict(&state.renderer.as_ref().unwrap().transformer);
        assert_eq!(actual, predict(&build(mode)));
        if mode == MossImageAcceleration::Off {
            if let Some(baseline) = &ordinary {
                assert_eq!(&actual, baseline);
            } else {
                ordinary = Some(actual);
            }
        } else {
            assert_ne!(&actual, ordinary.as_ref().unwrap());
        }
        assert!(state
            .release_for_request(MossImageAcceleration::Off, true, None, || Ok(
                device.synchronize()?
            ))
            .unwrap());
        assert!(state.renderer.is_none());
        assert_eq!(edit(), expected_edit);
        assert!(
            state.renderer.is_none(),
            "request-local edit must not become ordinary residency"
        );
    }
}
