//! The shared MLX decoder trunk. A request always runs with its own cache.
//! A fork is a complete transaction boundary, including all FIR and GDP rows.

use super::weights::Weights;
use crate::primitives::stream_is_gpu;
use crate::{Error, Result};
use core_llm::{nemochonk::*, CancelFlag};
use mlx_rs::ops::{concatenate_axis, indexing::TryIndexOp};
use mlx_rs::{Array, Dtype, Stream};

mod cache;
mod delta;
mod ff;
pub(crate) mod prefix;
mod sparse;
pub(super) use ff::activation;
mod trace;
pub(crate) use cache::Cache;
use trace::Recorder;
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) use trace::Trace;

/// Bound simultaneous layer work, independently of the provider's prefill chunk.
pub(crate) const TILE: usize = 128;

pub(crate) struct Decoder {
    weights: Weights,
    config: Config,
}

impl Decoder {
    pub(crate) fn new(weights: Weights, config: Config) -> Self {
        Self { weights, config }
    }

    pub(crate) fn weights(&self) -> &Weights {
        &self.weights
    }

    pub(crate) fn embeddings(&self, ids: &[u32]) -> core_llm::Result<Array> {
        admit_device()?;
        if ids.is_empty()
            || ids.len() > MAX_POSITION_EMBEDDINGS
            || ids.iter().any(|&id| id as usize >= VOCAB_SIZE)
        {
            return Err(core_llm::Error::InvalidRequest(
                "invalid Nano embedding IDs".into(),
            ));
        }
        let table = self.weights.get("tok_embeddings.weight")?;
        let indices = Array::from_slice(ids, &[ids.len() as i32]);
        table
            .take_axis(indices, 0)
            .map_err(core_llm::Error::backend)
    }

    /// T normalized BF16 hidden rows. The caller decides which rows to unembed.
    /// On failure no partially advanced layer can escape into the conversation.
    pub(crate) fn forward(
        &self,
        embeddings: &Array,
        cache: &mut Cache,
        cancel: &CancelFlag,
    ) -> core_llm::Result<Array> {
        self.run(embeddings, cache, cancel, &mut Recorder::default())
    }

    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(crate) fn forward_traced(
        &self,
        embeddings: &Array,
        cache: &mut Cache,
        cancel: &CancelFlag,
        samples: &[usize],
    ) -> core_llm::Result<(Array, Trace)> {
        let mut record = Recorder::new(
            samples,
            embeddings.shape().first().copied().unwrap_or(0),
            &self.config,
        )?;
        let hidden = self.run(embeddings, cache, cancel, &mut record)?;
        Ok((hidden, record.finish().map_err(crate::error::to_core)?))
    }

    fn run(
        &self,
        embeddings: &Array,
        cache: &mut Cache,
        cancel: &CancelFlag,
        recorder: &mut Recorder,
    ) -> core_llm::Result<Array> {
        cancel.check()?;
        admit_device()?;
        let shape = embeddings.shape();
        if shape.len() != 2
            || shape[0] <= 0
            || shape[1] != HIDDEN_SIZE as i32
            || embeddings.dtype() != Dtype::Bfloat16
        {
            return Err(core_llm::Error::InvalidRequest(
                "expected BF16 Nano hidden rows [T,3072]".into(),
            ));
        }
        let rows = shape[0] as usize;
        check_positions(cache.position, rows)?;
        // The request owns this state and abandons it on any failure.
        // Keep no redundant handles that disable buffer donation in MLX.
        // Published prefix snapshots own their forks independently.
        let mut staged = std::mem::take(cache);
        let mut outputs = Vec::new();
        for start in (0..rows).step_by(TILE) {
            cancel.check()?;
            let end = (start + TILE).min(rows);
            let input = embeddings
                .try_index((start as i32..end as i32, ..))
                .map_err(core_llm::Error::backend)?;
            recorder.begin(start, end);
            let hidden = self
                .chunk(&input, &mut staged, cancel, recorder)
                .map_err(crate::error::to_core)?;
            staged.materialize(&hidden).map_err(crate::error::to_core)?;
            staged.position += end - start;
            outputs.push(hidden);
        }
        cancel.check()?;
        let hidden = join(outputs).map_err(crate::error::to_core)?;
        *cache = staged;
        Ok(hidden)
    }

    pub(crate) fn logits(&self, hidden: &Array) -> core_llm::Result<Array> {
        admit_device()?;
        if hidden.ndim() != 2 || hidden.shape()[1] != HIDDEN_SIZE as i32 || hidden.shape()[0] == 0 {
            return Err(core_llm::Error::InvalidRequest(
                "expected normalized Nano hidden rows".into(),
            ));
        }
        self.weights.projection(
            "output",
            &hidden
                .as_dtype(Dtype::Float32)
                .map_err(core_llm::Error::backend)?,
        )
    }
}

pub(super) fn admit_device() -> core_llm::Result<()> {
    if !stream_is_gpu(&Stream::task_local_or_default()) {
        return Err(core_llm::Error::Unsupported(
            "NemoChonk requires an MLX Metal stream".into(),
        ));
    }
    Ok(())
}

/// Keep the layer graph in the shared MLX error domain. Preserve typed
/// cancellation, load and capability failures from the verified weight owner.
pub(super) fn native<T>(value: core_llm::Result<T>) -> Result<T> {
    value.map_err(|error| match error {
        core_llm::Error::Canceled => Error::Canceled,
        core_llm::Error::Unsupported(s) => Error::Unsupported(s),
        core_llm::Error::Load(s) => Error::Config(s),
        core_llm::Error::RequestResourceExhausted(e) => Error::ResourceExhausted(e),
        core_llm::Error::FileUnreadable(e) => Error::FileUnreadable(e),
        core_llm::Error::Io(e) => Error::Io(e),
        other => Error::Msg(other.to_string()),
    })
}

fn join(mut parts: Vec<Array>) -> Result<Array> {
    if parts.len() == 1 {
        return Ok(parts.remove(0));
    }
    let refs = parts.iter().collect::<Vec<_>>();
    Ok(concatenate_axis(&refs, 0)?)
}

fn norm(x: &Array, weight: &Array) -> Result<Array> {
    // Preserve the publisher's explicit FP32 normalization and scale order,
    // including GDP's independent, learned scale vector for every value head.
    use mlx_rs::ops::{add, mean_axis, multiply, rsqrt};
    let x = x.as_dtype(Dtype::Float32)?;
    let mean = mean_axis(multiply(&x, &x)?, -1, true)?;
    let inverse = rsqrt(add(mean, Array::from_f32(RMS_NORM_EPS as f32))?)?;
    let unit = multiply(x, inverse)?;
    Ok(multiply(unit, weight.as_dtype(Dtype::Float32)?)?.as_dtype(Dtype::Bfloat16)?)
}

struct Block<'a> {
    weights: &'a Weights,
    path: String,
}

impl Block<'_> {
    fn child(&self, name: &str) -> Self {
        Self {
            weights: self.weights,
            path: format!("{}.{}", self.path, name),
        }
    }

    fn get(&self, name: &str) -> Result<&Array> {
        native(self.weights.get(&format!("{}.{}", self.path, name)))
    }

    fn linear(&self, stem: &str, x: &Array) -> Result<Array> {
        native(
            self.weights
                .projection(&format!("{}.{}", self.path, stem), x),
        )
    }

    fn read(&self, streams: &Array) -> Result<Array> {
        let x = mix(streams, self.get_relative("_connection.reader.read_logit")?)?;
        norm(&x, self.get_relative("_norm.weight")?)
    }

    fn get_relative(&self, suffix: &str) -> Result<&Array> {
        native(self.weights.get(&format!("{}{suffix}", self.path)))
    }

    fn write(&self, streams: &Array, update: &Array) -> Result<Array> {
        use mlx_rs::ops::{add, multiply, sigmoid, subtract};
        let prefix = format!("{}_connection.writer", self.path);
        let gate = |name: &str| -> Result<Array> {
            Ok(native(self.weights.get(&format!("{prefix}.{name}")))?
                .as_dtype(Dtype::Float32)?
                .reshape(&[RESIDUALS as i32, 1])?)
        };
        let write = multiply(sigmoid(gate("write_logit")?)?, Array::from_f32(2.))?;
        let keep = subtract(
            Array::from_f32(1.),
            multiply(
                sigmoid(gate("discount.retention_logit")?.negative()?)?,
                Array::from_f32(0.1),
            )?,
        )?;
        let retained = multiply(streams.as_dtype(Dtype::Float32)?, keep)?;
        let inserted = multiply(update.as_dtype(Dtype::Float32)?.expand_dims(1)?, write)?;
        Ok(add(retained, inserted)?.as_dtype(Dtype::Bfloat16)?)
    }
}

fn mix(streams: &Array, logit: &Array) -> Result<Array> {
    use mlx_rs::ops::{multiply, sigmoid, sum_axis};
    let weights = sigmoid(logit.as_dtype(Dtype::Float32)?)?
        .as_dtype(streams.dtype())?
        .as_dtype(Dtype::Float32)?
        .reshape(&[RESIDUALS as i32, 1])?;
    Ok(sum_axis(
        multiply(streams.as_dtype(Dtype::Float32)?, weights)?,
        1,
        false,
    )?
    .as_dtype(Dtype::Bfloat16)?)
}

impl Decoder {
    fn chunk(
        &self,
        x: &Array,
        cache: &mut Cache,
        cancel: &CancelFlag,
        recorder: &mut Recorder,
    ) -> Result<Array> {
        let layers = self.config.layers();
        let mut streams = mlx_rs::ops::broadcast_to(
            x.expand_dims(1)?,
            &[x.shape()[0], RESIDUALS as i32, HIDDEN_SIZE as i32],
        )?;
        for (index, &kind) in layers.iter().enumerate() {
            if !matches!(kind, Layer::Gdp | Layer::SparseAttention) {
                continue;
            }
            native(cancel.check())?;
            let layer = Block {
                weights: &self.weights,
                path: format!("layers.{index}"),
            };
            let mixer = layer.child("attention");
            let x = mixer.read(&streams)?;
            let update = match kind {
                Layer::Gdp => mixer.gdp(&x, &mut cache.delta[index])?,
                Layer::SparseAttention => mixer.sparse(&x, index, cache, cancel, recorder)?,
                _ => unreachable!(),
            };
            recorder.mixer(index, &update)?;
            // Read the shortcut before the attention write. The shared experts
            // instead consume the normalized streams after this write.
            let following = layers.get(index + 1);
            let shortcut = if following == Some(&Layer::Moe) {
                let s = mix(&streams, layer.get("shortcut_moe_reader.read_logit")?)?;
                Some(norm(&s, layer.get("shortcut_moe_pre_norm.weight")?)?)
            } else {
                None
            };
            streams = mixer.write(&streams, &update)?;
            native(cancel.check())?;
            if let Some(shortcut) = shortcut {
                let ffn = layer.child("ffn");
                let update = layer.moe(&shortcut, &ffn.read(&streams)?, index, recorder, cancel)?;
                streams = ffn.write(&streams, &update)?;
            } else if following == Some(&Layer::Dense) {
                let dense = Block {
                    weights: &self.weights,
                    path: format!("layers.{}.ffn", index + 1),
                };
                let update = dense.feed_forward(&dense.read(&streams)?, "ffn")?;
                streams = dense.write(&streams, &update)?;
            }
        }
        let readout = mix(
            &streams,
            native(self.weights.get("wide_residual_readout.read_logit"))?,
        )?;
        norm(&readout, native(self.weights.get("norm.weight"))?)
    }
}
