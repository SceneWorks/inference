//! Nano trunk. A state is a value at a request boundary: all its tensors
//! are immutable. A canceled step can drop the tentative state, and a prefix
//! can branch without allowing subsequent appends to mutate its siblings.
use std::sync::Arc;

use candle_core::{DType, Result, Tensor, D};
use candle_nn::ops::sigmoid;
use core_llm::nemochonk::{
    check_positions, Config, Layer, HIDDEN_SIZE, NUM_LAYERS, RESIDUALS, RMS_NORM_EPS, VOCAB_SIZE,
};

mod delta;
mod native;
pub(crate) use native::load;
mod feed_forward;
mod prefix;
#[cfg(all(feature = "cuda", feature = "model-inference-proof"))]
#[cfg(test)]
mod proof;
mod runtime;
mod sparse;
pub(crate) use runtime::Runtime;
pub(crate) mod vision;
pub(crate) mod weights;

use weights::Weights;

pub(crate) const CHUNK: usize = 128;

pub(crate) struct Model {
    weights: Weights,
    layers: [Layer; NUM_LAYERS],
    owner: Arc<()>,
}

#[derive(Clone)]
enum Cache {
    Delta(delta::Recurrence),
    Sparse(sparse::Cache),
}

#[derive(Default, Clone)]
pub(crate) struct State {
    position: usize,
    owner: Option<Arc<()>>,
    caches: Vec<Cache>,
}

impl State {
    pub(crate) fn len(&self) -> usize {
        self.position
    }

    fn resident_bytes(&self) -> u64 {
        self.caches
            .iter()
            .map(|cache| match cache {
                Cache::Delta(value) => value.resident_bytes(),
                Cache::Sparse(value) => value.resident_bytes(),
            })
            .sum()
    }

    pub(crate) fn clear(&mut self) {
        self.caches.clear();
        self.position = 0;
        self.owner = None;
    }
}

pub(crate) struct Output {
    pub(crate) logits: Tensor,
}

/// The reference records post-projection mixer rows and pre-normalization
/// routing logits. Keep these observations on device until a proof asks for them.
#[cfg(all(test, feature = "cuda", feature = "model-inference-proof"))]
pub(crate) struct Trace {
    pub(crate) gdp_first: Tensor,
    pub(crate) gdp_last: Tensor,
    pub(crate) sparse: Tensor,
    pub(crate) indices: Tensor,
    pub(crate) router: Tensor,
    pub(crate) experts: Tensor,
    pub(crate) weights: Tensor,
}

#[derive(Default)]
struct Observations {
    samples: Option<Tensor>,
    first: Option<Tensor>,
    last: Option<Tensor>,
    sparse: Option<(Tensor, Tensor)>,
    router: Option<feed_forward::Route>,
}

/// CUDA index_select requires a contiguous source even for one sampled row.
/// Only compact the current proof tile. Prefix snapshots and weights stay shared.
fn sample_rows(tile: &Tensor, rows: &Tensor) -> Result<Tensor> {
    tile.contiguous()?.index_select(rows, 0)
}

impl Observations {
    fn observe_delta(&mut self, value: &Tensor) -> Result<()> {
        if let Some(samples) = &self.samples {
            let selected = sample_rows(value, samples)?;
            self.first.get_or_insert_with(|| selected.clone());
            self.last = Some(selected);
        }
        Ok(())
    }

    fn observe_sparse(&mut self, update: &Tensor, indices: &Tensor) -> Result<()> {
        if let (Some(samples), None) = (&self.samples, &self.sparse) {
            self.sparse = Some((
                sample_rows(update, samples)?,
                sample_rows(indices, samples)?,
            ));
        }
        Ok(())
    }

    #[cfg(all(test, feature = "cuda", feature = "model-inference-proof"))]
    fn finish(self) -> Result<Trace> {
        let (Some(gdp_first), Some(gdp_last), Some((sparse, indices)), Some(route)) =
            (self.first, self.last, self.sparse, self.router)
        else {
            candle_core::bail!("missing Nano layer observation")
        };
        Ok(Trace {
            gdp_first,
            gdp_last,
            sparse,
            indices,
            router: route.logits,
            experts: route.ids,
            weights: route.weights,
        })
    }
}

fn check_cancel(cancel: &dyn Fn() -> bool) -> Result<()> {
    crate::decode::cancel::check_canceled().map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    if cancel() {
        candle_core::bail!("NemoChonk evaluation canceled")
    }
    Ok(())
}

fn tensor_bytes(x: &Tensor) -> u64 {
    (x.elem_count() * x.dtype().size_in_bytes()) as u64
}

fn fp32(x: &Tensor) -> Result<Tensor> {
    x.to_dtype(DType::F32)
}

fn bf16(x: &Tensor) -> Result<Tensor> {
    x.to_dtype(DType::BF16)
}

fn rms(x: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let x = fp32(x)?;
    let inverse = x
        .sqr()?
        .mean_keepdim(D::Minus1)?
        .affine(1., RMS_NORM_EPS)?
        .sqrt()?
        .recip()?;
    bf16(&x.broadcast_mul(&inverse)?.broadcast_mul(&fp32(scale)?)?)
}

fn mix(streams: &Tensor, logits: &Tensor) -> Result<Tensor> {
    let gates = bf16(&sigmoid(&fp32(logits)?)?)?;
    let weighted = fp32(streams)?.broadcast_mul(&fp32(&gates)?.reshape((1, RESIDUALS, 1))?)?;
    bf16(&weighted.sum(1)?)
}

fn read(w: &Weights, streams: &Tensor, path: &str) -> Result<Tensor> {
    let x = mix(
        streams,
        &w.get(&format!("{path}_connection.reader.read_logit"))?,
    )?;
    rms(&x, &w.get(&format!("{path}_norm.weight"))?)
}

fn write(w: &Weights, streams: &Tensor, update: &Tensor, path: &str) -> Result<Tensor> {
    let stem = format!("{path}_connection.writer");
    let gate = fp32(&w.get(&format!("{stem}.write_logit"))?)?;
    let keep = fp32(&w.get(&format!("{stem}.discount.retention_logit"))?)?.neg()?;
    let gain = sigmoid(&gate)?.affine(2., 0.)?.reshape((1, RESIDUALS, 1))?;
    let retain = sigmoid(&keep)?
        .affine(-0.1, 1.)?
        .reshape((1, RESIDUALS, 1))?;
    let kept = fp32(streams)?.broadcast_mul(&retain)?;
    let added = fp32(update)?.unsqueeze(1)?.broadcast_mul(&gain)?;
    bf16(&(kept + added)?)
}

impl Model {
    pub(crate) fn new(weights: Weights, config: &Config) -> Self {
        Self {
            weights,
            layers: *config.layers(),
            owner: Arc::new(()),
        }
    }

    pub(crate) fn weights(&self) -> &Weights {
        &self.weights
    }

    pub(crate) fn embed(&self, ids: &[u32]) -> Result<Tensor> {
        if ids.is_empty() || ids.len() > CHUNK || ids.iter().any(|&id| id as usize >= VOCAB_SIZE) {
            candle_core::bail!("invalid NemoChonk embedding IDs or chunk size")
        }
        self.weights
            .embedding(&Tensor::from_slice(ids, ids.len(), self.weights.device())?)
    }

    pub(crate) fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let (rows, width) = hidden.dims2()?;
        if !(1..=CHUNK).contains(&rows) || width != HIDDEN_SIZE {
            candle_core::bail!("invalid NemoChonk vocabulary projection shape")
        }
        self.weights.linear(&fp32(hidden)?, "output")
    }

    pub(crate) fn forward(
        &self,
        embeddings: &Tensor,
        state: &mut State,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Output> {
        self.project(embeddings, state, cancel, &mut Observations::default())
    }

    #[cfg(all(test, feature = "cuda", feature = "model-inference-proof"))]
    pub(crate) fn forward_traced(
        &self,
        embeddings: &Tensor,
        state: &mut State,
        cancel: &dyn Fn() -> bool,
        sample: &[usize],
    ) -> Result<(Output, Trace)> {
        let n = embeddings.dim(0)?;
        if sample.is_empty() || sample.len() > CHUNK || sample.iter().any(|&i| i >= n) {
            candle_core::bail!("NemoChonk witness outside the active chunk")
        }
        let ids: Vec<u32> = sample.iter().map(|&i| i as u32).collect();
        let mut observations = Observations {
            samples: Some(Tensor::from_vec(ids, sample.len(), embeddings.device())?),
            ..Default::default()
        };
        let mut trial = state.clone();
        let output = self.project(embeddings, &mut trial, cancel, &mut observations)?;
        let trace = observations.finish()?;
        *state = trial;
        Ok((output, trace))
    }

    fn prefill_chunk(
        &self,
        embeddings: &Tensor,
        state: &mut State,
        cancel: &dyn Fn() -> bool,
    ) -> Result<()> {
        let _ = self.step(embeddings, state, cancel, &mut Observations::default())?;
        Ok(())
    }

    fn project(
        &self,
        embeddings: &Tensor,
        state: &mut State,
        cancel: &dyn Fn() -> bool,
        observations: &mut Observations,
    ) -> Result<Output> {
        let mut next = state.clone();
        let hidden = self.step(embeddings, &mut next, cancel, observations)?;
        let logits = self.logits(&hidden.narrow(0, hidden.dim(0)? - 1, 1)?)?;
        check_cancel(cancel)?;
        *state = next;
        Ok(Output { logits })
    }

    fn step(
        &self,
        embeddings: &Tensor,
        state: &mut State,
        cancel: &dyn Fn() -> bool,
        observations: &mut Observations,
    ) -> Result<Tensor> {
        let w = &self.weights;
        let (n, width) = embeddings.dims2()?;
        if state
            .owner
            .as_ref()
            .is_some_and(|owner| !Arc::ptr_eq(owner, &self.owner))
        {
            candle_core::bail!("NemoChonk prefix belongs to a different model instance")
        }
        if !(1..=CHUNK).contains(&n)
            || width != HIDDEN_SIZE
            || embeddings.dtype() != DType::BF16
            || !w.device().same_device(embeddings.device())
        {
            candle_core::bail!(
                "NemoChonk requires a device-local BF16 chunk [1..={CHUNK}, {HIDDEN_SIZE}]"
            )
        }
        check_positions(state.position, n).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let mut streams = embeddings
            .unsqueeze(1)?
            .broadcast_as((n, RESIDUALS, width))?;
        let mut next = Vec::with_capacity(self.layers.len());
        for (i, &layer) in self.layers.iter().enumerate() {
            if !matches!(layer, Layer::Gdp | Layer::SparseAttention) {
                continue;
            }
            check_cancel(cancel)?;
            let stem = format!("layers.{i}");
            let path = format!("{stem}.attention");
            let x = read(w, &streams, &path)?;
            let cache = state.caches.get(next.len());
            let update = match layer {
                Layer::Gdp => {
                    let prior = match cache {
                        Some(Cache::Delta(s)) => Some(s),
                        None if state.position == 0 => None,
                        _ => candle_core::bail!("missing delta state at {i}"),
                    };
                    let (update, new) = delta::forward(w, &x, &path, prior)?;
                    observations.observe_delta(&update)?;
                    next.push(Cache::Delta(new));
                    update
                }
                Layer::SparseAttention => {
                    let prior = match cache {
                        Some(Cache::Sparse(s)) => Some(s),
                        None if state.position == 0 => None,
                        _ => candle_core::bail!("missing sparse cache at {i}"),
                    };
                    let (update, indices, new) = sparse::forward(w, &x, &path, prior, cancel)?;
                    observations.observe_sparse(&update, &indices)?;
                    next.push(Cache::Sparse(new));
                    update
                }
                _ => unreachable!(),
            };
            check_cancel(cancel)?;
            let (dense, update) = match self.layers[i + 1] {
                Layer::Dense => {
                    streams = write(w, &streams, &update, &path)?;
                    let dense = format!("layers.{}.ffn", i + 1);
                    let x = read(w, &streams, &dense)?;
                    let update = feed_forward::dense(w, &x, &format!("{dense}.ffn"))?;
                    (dense, update)
                }
                Layer::Moe => {
                    // The router and latent read precede the mixer write. The shared
                    // experts consume the independently normalized post-mixer read.
                    let shortcut = feed_forward::shortcut(w, &streams, &stem)?;
                    streams = write(w, &streams, &update, &path)?;
                    let dense = format!("{stem}.ffn");
                    let x = read(w, &streams, &dense)?;
                    let (update, route) = feed_forward::moe(w, &stem, &shortcut, &x)?;
                    if layer == Layer::SparseAttention && observations.router.is_none() {
                        if let Some(samples) = &observations.samples {
                            observations.router = Some(route.select(samples)?);
                        }
                    }
                    (dense, update)
                }
                _ => {
                    streams = write(w, &streams, &update, &path)?;
                    continue;
                }
            };
            streams = write(w, &streams, &update, &dense)?;
        }
        check_cancel(cancel)?;
        let mixed = mix(&streams, &w.get("wide_residual_readout.read_logit")?)?;
        let hidden = rms(&mixed, &w.get("norm.weight")?)?;
        check_cancel(cancel)?;
        state.owner = Some(self.owner.clone());
        state.caches = next;
        state.position += n;
        Ok(hidden)
    }
}

#[cfg(test)]
mod observation_layout {
    use super::*;

    #[test]
    fn strided_router_and_mixer_rows_keep_position_order() -> Result<()> {
        let device = &candle_core::Device::Cpu;
        let rows = Tensor::from_slice(&[2u32, 0], 2, device)?;
        let full = Tensor::arange(0u32, 12, device)?.reshape((3, 4))?;
        let ids = full.narrow(1, 1, 2)?;
        assert!(!ids.is_contiguous());
        let scores = ids.to_dtype(DType::F32)?;
        let route = feed_forward::Route {
            logits: scores.clone(),
            ids,
            weights: scores.clone(),
        };
        let picked = route.select(&rows)?;
        assert_eq!(picked.ids.to_vec2::<u32>()?, [[9, 10], [1, 2]]);
        assert_eq!(picked.weights.to_vec2::<f32>()?, [[9., 10.], [1., 2.]]);
        let mut taps = Observations {
            samples: Some(rows),
            ..Default::default()
        };
        taps.observe_delta(&scores)?;
        taps.observe_sparse(&scores, &route.ids)?;
        assert_eq!(
            taps.first.unwrap().to_vec2::<f32>()?,
            picked.logits.to_vec2::<f32>()?
        );
        let (output, membership) = taps.sparse.unwrap();
        assert_eq!(output.to_vec2::<f32>()?, picked.weights.to_vec2::<f32>()?);
        assert_eq!(membership.to_vec2::<u32>()?, picked.ids.to_vec2::<u32>()?);
        Ok(())
    }
}
