//! The shared generation loop owns sampling and protocol state. A session
//! borrows a sealed runtime and retains only its own causal prefix.
use super::{
    prefix::{Identity, Prefixes, Reservation},
    vision::{EncodedImage, Tower},
    weights::Weights,
    Model, State, CHUNK,
};
use candle_core::{Device, Tensor};
use core_llm::{
    nemochonk::{
        chat::Prompt, check_positions, generation::Session, image_inputs, snapshot::Snapshot,
    },
    CancelFlag, Error, LoadSpec, Result, TextLlmRequest,
};

pub(crate) struct Runtime {
    pub(super) model: Model,
    snapshot: Snapshot,
    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(super) last_reused: std::sync::atomic::AtomicUsize,
    prefixes: Prefixes,
}

impl Runtime {
    pub(crate) fn load(snapshot: Snapshot, device: &Device, spec: &LoadSpec) -> Result<Self> {
        spec.check_canceled()?;
        candle_quant_kernels::gated_delta_available(device).map_err(Error::Load)?;
        candle_quant_kernels::block_draft_kernels::available(device).map_err(Error::Load)?;
        let weights = Weights::load(&snapshot, device, spec).map_err(|error| {
            spec.check_canceled()
                .err()
                .unwrap_or_else(|| Error::Load(error.to_string()))
        })?;
        let model = Model::new(weights, snapshot.config());
        let budget = core_llm::requested_prefix_cache_bytes(
            crate::device::decode_backend(device),
            spec.prefix_cache_bytes,
        );
        let runtime = Self {
            model,
            snapshot,
            #[cfg(all(test, feature = "model-inference-proof"))]
            last_reused: Default::default(),
            prefixes: Prefixes::new(budget),
        };
        runtime.synchronize()?;
        spec.check_canceled()?;
        Ok(runtime)
    }

    pub(crate) fn resident_bytes(&self) -> u64 {
        self.model.weights().resident_bytes()
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        self.model
            .weights()
            .device()
            .synchronize()
            .map_err(Error::backend)
    }

    pub(crate) fn clear_prefix_cache(&self) {
        self.prefixes.reset();
    }

    pub(crate) fn live_cache_bytes(&self) -> u64 {
        self.prefixes.bytes()
    }

    fn verify_source(&self) -> Result<()> {
        self.snapshot
            .ensure_unchanged()
            .inspect_err(|_| self.clear_prefix_cache())
    }

    pub(crate) fn session_with_cache_limit(&self, max_new_prefix_bytes: u64) -> impl Session + '_ {
        Request {
            runtime: self,
            state: State::default(),
            reservation: self.prefixes.begin(max_new_prefix_bytes),
        }
    }
}

struct Request<'a> {
    runtime: &'a Runtime,
    state: State,
    reservation: Reservation,
}

fn device_result<T>(result: candle_core::Result<T>, cancel: &CancelFlag) -> Result<T> {
    cancel.check()?;
    result.map_err(Error::backend)
}

fn logits(row: &Tensor, cancel: &CancelFlag) -> Result<Vec<f32>> {
    device_result(row.squeeze(0).and_then(|v| v.to_vec1::<f32>()), cancel)
}

impl Session for Request<'_> {
    fn prefill(&mut self, prompt: &Prompt, request: &TextLlmRequest) -> Result<Vec<f32>> {
        let cancel = &request.cancel;
        self.state.clear();
        self.runtime.verify_source()?;
        cancel.check()?;
        let _scope = crate::decode::cancel::cancel_scope(cancel);
        check_positions(0, prompt.ids.len())?;
        let inputs = image_inputs(prompt, &request.messages)?;
        core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
        let prefixes = &self.runtime.prefixes;
        let identity = Identity::bind(prompt, &inputs, cancel)?;
        let mut state = State::default();
        #[cfg(all(test, feature = "model-inference-proof"))]
        self.runtime
            .last_reused
            .store(0, std::sync::atomic::Ordering::Relaxed);
        if let Some(hit) = identity.restore(prefixes, &self.reservation) {
            cancel.check()?;
            state = hit.state;
            #[cfg(all(test, feature = "model-inference-proof"))]
            self.runtime
                .last_reused
                .store(state.len(), std::sync::atomic::Ordering::Relaxed);
            if state.len() == prompt.ids.len() {
                self.state = state;
                return Ok(hit.logits);
            }
        }
        let processed = state.len();
        let mut images = inputs
            .iter()
            .filter(|img| img.span.end > processed)
            .peekable();
        let mut active: Option<EncodedImage> = None;
        let model = &self.runtime.model;
        let tower = Tower::load(model.weights());
        let mut chunks = prompt.ids[processed..].chunks(CHUNK).peekable();
        while let Some(ids) = chunks.next() {
            cancel.check()?;
            let start = state.len();
            let end = start + ids.len();
            let mut embeddings = device_result(model.embed(ids), cancel)?;
            // At most one image's features survive a chunk. If a chunk crosses
            // multiple markers, merge each overlapping span in rendered order.
            while let Some(image) = images.peek() {
                if image.span.start >= end {
                    break;
                }
                cancel.check()?;
                if active.is_none() {
                    active = Some(tower.encode(image)?);
                }
                if let Some(encoded) = &active {
                    embeddings = encoded.insert(&embeddings, start)?;
                }
                if image.span.end > end {
                    break;
                }
                active = None;
                images.next();
            }
            let canceled = || cancel.is_cancelled();
            if chunks.peek().is_some() {
                device_result(
                    model.prefill_chunk(&embeddings, &mut state, &canceled),
                    cancel,
                )?;
                // Keep queued work and cancellation latency bounded even during
                // a very long prompt with no host-visible intermediate outputs.
                self.runtime.synchronize()?;
                continue;
            }
            let output = device_result(model.forward(&embeddings, &mut state, &canceled), cancel)?;
            let result = logits(&output.logits, cancel)?;
            self.runtime.verify_source()?;
            cancel.check()?;
            identity.publish(prefixes, &self.reservation, &state, &result);
            self.state = state;
            return Ok(result);
        }
        Err(Error::InvalidRequest("empty Nano prompt".into()))
    }

    fn advance(&mut self, id: u32, cancel: &CancelFlag) -> Result<Vec<f32>> {
        cancel.check()?;
        self.runtime.verify_source()?;
        let _scope = crate::decode::cancel::cancel_scope(cancel);
        if self.state.len() == 0 {
            return Err(Error::InvalidRequest(
                "Nano continuation needs a prompt".into(),
            ));
        }
        check_positions(self.state.len(), 1)?;
        let model = &self.runtime.model;
        let embeddings = device_result(model.embed(&[id]), cancel)?;
        let mut next = self.state.clone();
        let output = device_result(
            model.forward(&embeddings, &mut next, &|| cancel.is_cancelled()),
            cancel,
        )?;
        let result = logits(&output.logits, cancel)?;
        self.state = next;
        Ok(result)
    }
}
