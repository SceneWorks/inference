//! Backend-neutral provider lifecycle. One immutable base and bounded cache per load.
use super::{
    generation::{Generator, Session},
    memory::{self, Backend},
    snapshot::{self, Snapshot},
    Tekken, VOCAB_SIZE,
};
use crate::{
    DecodeBackend, Error, GenerationPhase, LoadSpec, Result, StreamEvent, StrictTextLlmOutput,
    TextLlm, TextLlmDescriptor, TextLlmOutput, TextLlmRequest,
};

pub trait Native: Sized {
    const BACKEND: Backend;
    const CHUNK: usize;
    fn headroom(&self) -> Result<u64>;
    fn resident_bytes(&self) -> u64;
    fn cache_bytes(&self) -> u64;
    fn clear(&self);
    fn synchronize(&self) -> Result<()>;
    fn session(&self, limit: u64) -> impl Session + '_;
}

struct Provider<R> {
    engine: R,
    generator: Generator,
    prefix_limit: u64,
    load_budget: u64,
}

pub fn validate_load(spec: &LoadSpec) -> Result<()> {
    spec.check_canceled()?;
    spec.reject_tensor_parallel(super::MODEL_TYPE)?;
    if spec.projector_source.is_some()
        || spec.quantize.is_some()
        || spec.adapter.is_some()
        || spec.draft_source.is_some()
        || spec.block_draft_source.is_some()
        || spec.mtp_head_source.is_some()
        || spec.draft_quantize.is_some()
        || spec.draft_lm_head_quantize.is_some()
        || spec.offload_policy.is_sequential()
        || spec.layer_residency.is_sequential()
    {
        return Err(Error::Unsupported(
            "Nano requires its native resident precision, embedded tower and integrated heads"
                .into(),
        ));
    }
    Ok(())
}

pub fn load<R: Native + 'static>(
    spec: &LoadSpec,
    provider_id: &str,
    headroom: u64,
    make: impl FnOnce(Snapshot, &LoadSpec) -> Result<R>,
) -> Result<Box<dyn TextLlm>> {
    validate_load(spec)?;
    let plan = memory::load_plan(R::BACKEND)?;
    plan.admit(headroom)?;
    let (backend, decode) = match R::BACKEND {
        Backend::Mlx => ("mlx", DecodeBackend::Mlx),
        Backend::Cuda => ("candle", DecodeBackend::CandleCuda),
    };
    let prefix_limit =
        crate::prefix_cache_budget(decode, spec.prefix_cache_bytes, plan.peak_bytes, headroom);
    let snapshot = snapshot::verify(spec)?;
    let observed = crate::training::observe_nemo_chonk_policy_base(&snapshot)
        .ok_or_else(|| Error::InvalidRequest("Nano snapshot changed during verification".into()))?;
    let tokenizer = Tekken::from_file(&spec.source_path().join("tekken.json"))?;
    snapshot.ensure_unchanged()?;
    let generator = Generator::new(tokenizer, provider_id, backend, observed);
    let mut settled = spec.clone();
    settled.prefix_cache_bytes = Some(prefix_limit);
    let engine = make(snapshot, &settled)?;
    crate::error::with_load_failure_fence(
        || engine.synchronize(),
        || {
            spec.check_canceled()?;
            crate::admit_load_memory(engine.resident_bytes(), headroom)
        },
    )?;
    Ok(Box::new(Provider {
        engine,
        generator,
        prefix_limit,
        load_budget: headroom,
    }))
}

impl<R: Native> Provider<R> {
    fn available(&self) -> Result<u64> {
        let used = self
            .engine
            .resident_bytes()
            .saturating_add(self.engine.cache_bytes());
        Ok(self
            .engine
            .headroom()?
            .min(self.load_budget.saturating_sub(used)))
    }

    fn run(
        &self,
        req: &TextLlmRequest,
        events: &mut dyn FnMut(StreamEvent),
    ) -> Result<StrictTextLlmOutput> {
        let _progress = req.install_progress();
        crate::report_generation_phase(GenerationPhase::EncodingPrompt);
        let prompt = self.generator.prompt(req)?;
        let image_patches = super::image_inputs(&prompt, &req.messages)?
            .iter()
            .map(|input| {
                let (h, w) = input.geometry.patch_grid();
                h * w
            })
            .sum();
        req.cancel.check()?;
        let mut memory = memory::Request {
            backend: R::BACKEND,
            prompt_tokens: prompt.ids.len(),
            max_new_tokens: req.max_new_tokens,
            image_patches,
            chunk_tokens: R::CHUNK,
            draft_tokens: 0,
            adapter_bytes: 0,
            live_cache_bytes: self.engine.cache_bytes(),
            device_workspace_bytes: 0,
        };
        let mut available = self.available()?;
        let planned = memory.plan()?;
        if available < planned.required_bytes && memory.live_cache_bytes > 0 {
            self.engine.clear();
            self.engine.synchronize()?;
            memory.live_cache_bytes = self.engine.cache_bytes();
            available = self.available()?;
        }
        let plan = memory.admit(available)?;
        let prefix_bytes = plan.cache_bytes
            + (VOCAB_SIZE * 4 + prompt.ids.len() * 4 + prompt.images.len() * 40 + 256) as u64;
        let limit = self.prefix_limit.min(available - plan.required_bytes);
        let session = self
            .engine
            .session(if prefix_bytes <= limit { limit } else { 0 });
        let result = self.generator.generate(session, prompt, req, events);
        if result.is_err() {
            let _ = self.engine.synchronize();
        }
        result
    }
}

impl<R: Native> TextLlm for Provider<R> {
    fn descriptor(&self) -> &TextLlmDescriptor {
        &self.generator.descriptor
    }
    fn load_report(&self) -> Option<crate::LoadReport> {
        Some(crate::LoadReport {
            prefix_cache_bytes: Some(self.prefix_limit),
            ..Default::default()
        })
    }
    fn validate(&self, req: &TextLlmRequest) -> Result<()> {
        self.generator.prompt(req).map(drop)
    }
    fn synchronize_before_release(&self) -> Result<()> {
        self.engine.synchronize()
    }
    fn clear_prefix_cache(&self) {
        self.engine.clear()
    }
    fn generate(
        &self,
        req: &TextLlmRequest,
        events: &mut dyn FnMut(StreamEvent),
    ) -> Result<TextLlmOutput> {
        Ok(self.run(req, events)?.output)
    }
    fn generate_with_strict_tool_completion(
        &self,
        req: &TextLlmRequest,
        events: &mut dyn FnMut(StreamEvent),
    ) -> Result<StrictTextLlmOutput> {
        self.run(req, events)
    }
}
