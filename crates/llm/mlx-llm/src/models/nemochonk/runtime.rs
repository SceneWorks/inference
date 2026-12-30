//! One verified weight owner, one private decoder cache per completion.
//! Sampling stays in the shared generation loop. Only the last unmasked
//! logit row crosses back from the Metal stream on each step.

use core_llm::nemochonk::{
    chat::Prompt, check_positions, generation::Session, image_inputs, snapshot::Snapshot,
    VOCAB_SIZE,
};
use core_llm::{
    report_generation_phase, text_llm::OwnedExecutionFence, CancelFlag, Error, GenerationPhase,
    LoadSpec, Result, TextLlmRequest,
};
use mlx_rs::{ops::indexing::TryIndexOp, Array, Stream};

use super::{
    decoder::{admit_device, Cache, Decoder, TILE},
    vision::Tower,
    weights::Weights,
};
use crate::{
    decode::cancel::{check_prefill, watch_prefill},
    error::to_core,
    primitives::{nn::to_f32_host, synchronize_stream},
};

pub(crate) struct Runtime {
    decoder: Decoder,
    snapshot: Snapshot,
    fence: OwnedExecutionFence<Stream>,
}

impl Runtime {
    pub(crate) fn load(snapshot: Snapshot, spec: &LoadSpec) -> Result<Self> {
        spec.check_canceled()?;
        admit_device()?;
        let fence = OwnedExecutionFence::new(Stream::cpu(), Stream::task_local_or_default());
        let decoder = core_llm::error::with_load_failure_fence(
            || fence.synchronize(synchronize_stream).map_err(to_core),
            || {
                let weights = Weights::load(&snapshot, spec)?;
                spec.check_canceled()?;
                Ok(Decoder::new(weights, snapshot.config().clone()))
            },
        )?;
        Ok(Self {
            decoder,
            snapshot,
            fence,
        })
    }

    pub(crate) fn session(&self) -> impl Session + '_ {
        Request {
            runtime: self,
            cache: None,
        }
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        self.fence.synchronize(synchronize_stream).map_err(to_core)
    }

    pub(crate) fn resident_bytes(&self) -> u64 {
        self.decoder.weights().resident_bytes()
    }

    fn begin(&self) -> Result<()> {
        admit_device()?;
        self.fence
            .before_execution(Stream::task_local_or_default(), synchronize_stream)
            .map_err(to_core)
    }

    fn settle<T>(&self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            // Preserve the original device/cancellation error while consuming
            // any submitted work which would otherwise leak into the next turn.
            let _ = self.synchronize();
        }
        result
    }
}

struct Request<'a> {
    runtime: &'a Runtime,
    cache: Option<Cache>,
}

impl Session for Request<'_> {
    fn prefill(&mut self, prompt: &Prompt, request: &TextLlmRequest) -> Result<Vec<f32>> {
        self.cache = None;
        request.cancel.check()?;
        check_positions(prompt.ids.len(), request.max_new_tokens as usize)?;
        if prompt.ids.is_empty() || prompt.ids.iter().any(|&id| id as usize >= VOCAB_SIZE) {
            return Err(Error::InvalidRequest(
                "empty prompt or out-of-vocabulary Nano ID".into(),
            ));
        }
        self.runtime.snapshot.ensure_unchanged()?;
        let images = image_inputs(prompt, &request.messages)?;
        self.runtime.begin()?;
        let _watch = watch_prefill(&request.cancel);
        report_generation_phase(GenerationPhase::Prefilling);
        let mut cache = Cache::default();
        let result = (|| {
            let decoder = &self.runtime.decoder;
            let tower = Tower::load(decoder.weights());
            let mut active = None;
            let mut inputs = images.iter().peekable();
            for (part, ids) in prompt.ids.chunks(TILE).enumerate() {
                check_prefill().map_err(to_core)?;
                let offset = part * TILE;
                let end = offset + ids.len();
                let mut embeddings = decoder.embeddings(ids)?;
                // An image can cross many tiles. Process it once, drop it as
                // soon as its final row lands, and keep the row markers intact.
                while let Some(input) = inputs.peek().filter(|input| input.span.start < end) {
                    check_prefill().map_err(to_core)?;
                    let encoded = match active.take() {
                        Some(encoded) => encoded,
                        None => tower.encode(input)?,
                    };
                    embeddings = encoded.insert(&embeddings, offset)?;
                    if input.span.end > end {
                        active = Some(encoded);
                        break;
                    }
                    inputs.next();
                }
                let hidden = decoder.forward(&embeddings, &mut cache, &request.cancel)?;
                if end == prompt.ids.len() {
                    return self.last_logits(&hidden, &request.cancel);
                }
            }
            Err(Error::InvalidRequest(
                "missing final Nano prefill row".into(),
            ))
        })();
        self.commit(cache, result)
    }

    fn advance(&mut self, id: u32, cancel: &CancelFlag) -> Result<Vec<f32>> {
        let mut cache = self.cache.take().ok_or_else(|| {
            Error::InvalidRequest("Nano decode requires a completed prefill".into())
        })?;
        cancel.check()?;
        self.runtime.begin()?;
        let _watch = watch_prefill(cancel);
        report_generation_phase(GenerationPhase::Generating);
        let result = (|| {
            let decoder = &self.runtime.decoder;
            let x = decoder.embeddings(&[id])?;
            let hidden = decoder.forward(&x, &mut cache, cancel)?;
            self.last_logits(&hidden, cancel)
        })();
        self.commit(cache, result)
    }
}

impl Request<'_> {
    fn last_logits(&self, hidden: &Array, cancel: &CancelFlag) -> Result<Vec<f32>> {
        cancel.check()?;
        let rows = hidden.shape()[0];
        let last = hidden
            .try_index((rows - 1..rows, ..))
            .map_err(Error::backend)?;
        let scores = self.runtime.decoder.logits(&last)?;
        if scores.shape() != [1, VOCAB_SIZE as i32] {
            return Err(Error::Load("invalid Nano output projection shape".into()));
        }
        scores.eval().map_err(Error::backend)?;
        cancel.check()?;
        let host = to_f32_host(&scores).map_err(to_core)?;
        cancel.check()?;
        Ok(host)
    }

    /// A failed score fetch is terminal for this cache. This also prevents a
    /// canceled request from advancing another turn through stale model state.
    fn commit(&mut self, cache: Cache, result: Result<Vec<f32>>) -> Result<Vec<f32>> {
        let logits = self.runtime.settle(result)?;
        self.cache = Some(cache);
        Ok(logits)
    }
}
