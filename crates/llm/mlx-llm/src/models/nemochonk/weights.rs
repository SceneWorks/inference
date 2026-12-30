//! MLX storage for the publisher's mixed-precision snapshot.
//!
//! The shared verifier pins every header and payload. Keep those physical
//! tensors lazy until a single projection (including its scales) is consumed.
//! Expert banks stay packed through dispatch.

use std::collections::{HashMap, HashSet};

use crate::error::to_core;
use crate::primitives::{nn, Weights as Sources};
use core_llm::nemochonk::{
    snapshot::Snapshot, TensorSpec, ACTIVE_EXPERTS, BLOCK_SIZE, EXPERTS, EXPERT_LATENT,
};
use core_llm::{Error, LoadSpec, Result};
use mlx_rs::{ops::indexing::TryIndexOp, Array, Dtype};

mod precision;
#[cfg(test)]
mod tests;
pub(crate) use precision::e4m3;
use precision::{gather_mxfp4, round_weight};

pub(crate) struct Weights {
    tensors: HashMap<String, Array>,
    fp8: HashSet<String>,
}

impl Weights {
    pub(crate) fn load(snapshot: &Snapshot, load: &LoadSpec) -> Result<Self> {
        super::decoder::admit_device()?;
        let _cancel = core_llm::install_load_cancel(load.cancel.clone());
        load.check_canceled()?;
        snapshot.ensure_unchanged()?;
        let shards: Vec<_> = snapshot.shards().map(|p| p.to_owned()).collect();
        crate::load_progress::register_files(&shards);
        // Keep physical U8 data intact. Generic U8 projection detection
        // cannot infer the paired E2M1 / UE8M0 layout from these shard names.
        let mut unopened = HashMap::new();
        for path in &shards {
            load.check_canceled()?;
            let shard = crate::load_progress::load(path)
                .map_err(|e| Error::Load(format!("{}: {e}", path.display())))?;
            unopened.extend(shard);
        }
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::model_input_proof::record_reader_paths(
            "mlx-llm::nemochonk::Weights::load",
            crate::model_input_proof::InputRole::ModelWeights,
            &shards,
        );
        let spec = snapshot.config().tensors();
        if unopened.len() != spec.len() {
            return Err(Error::Load("incomplete NemoChonk inventory".into()));
        }
        let mut banks = HashSet::new();
        let mut fp8 = HashSet::new();
        for (key, tensor) in spec {
            let a = unopened.get(&key).ok_or_else(|| missing(&key))?;
            check_layout(&key, &tensor, a.dtype(), a.shape())?;
            if let Some((path, _)) = key.split_once(".experts.") {
                banks.insert(path.to_owned());
            }
            if let Some(stem) = key.strip_suffix(".qscale_weight") {
                fp8.insert(stem.to_owned());
            }
        }

        let mut tensors = HashMap::new();
        let mut banks: Vec<_> = banks.into_iter().collect();
        banks.sort_unstable();
        for path in banks {
            for name in ["w1", "w2"] {
                load.check_canceled()?;
                let (packed, scales) = stack_bank(&mut unopened, &path, name).map_err(to_core)?;
                tensors.insert(format!("{path}.experts.{name}.weight"), packed);
                tensors.insert(format!("{path}.experts.{name}.weight_scale"), scales);
            }
        }

        // Reuse the shared coherence check and bounded materializer. Retain
        // rounded W8 matrices once in BF16, releasing the original containers
        // and their consumed qscales after each group.
        let mut sources = Sources::from_map(unopened);
        let mut keys: Vec<_> = sources
            .keys()
            .filter(|k| !k.ends_with(".qscale_weight"))
            .map(str::to_owned)
            .collect();
        keys.sort_unstable();
        let mut groups = Vec::new();
        for key in keys {
            load.check_canceled()?;
            let source = sources.require(&key).map_err(to_core)?;
            let w = match key
                .strip_suffix(".weight")
                .filter(|stem| fp8.contains(*stem))
            {
                Some(stem) => {
                    let scale = sources
                        .require(&format!("{stem}.qscale_weight"))
                        .map_err(to_core)?;
                    round_weight(source, scale).map_err(to_core)?
                }
                None => source.clone(),
            };
            tensors.insert(key, w.clone());
            groups.push(vec![w]);
        }
        for group in groups.chunks(8) {
            load.check_canceled()?;
            sources.materialize_groups(group).map_err(to_core)?;
        }
        snapshot.ensure_unchanged()?;
        load.verify_source_pins()?;
        Ok(Self { tensors, fp8 })
    }

    pub(crate) fn resident_bytes(&self) -> u64 {
        self.tensors.values().map(|a| a.nbytes() as u64).sum()
    }

    pub(crate) fn get(&self, key: &str) -> Result<&Array> {
        self.tensors.get(key).ok_or_else(|| missing(key))
    }

    pub(crate) fn projection(&self, stem: &str, x: &Array) -> Result<Array> {
        let w = self.get(&format!("{stem}.weight"))?;
        if stem == "output" {
            return unembed(x, w).map_err(to_core);
        }
        let input = if self.fp8.contains(stem) {
            e4m3(x, BLOCK_SIZE as i32)?
        } else {
            x.clone()
        };
        if stem.starts_with("layers.") {
            // The publisher accumulates the trunk's BF16 operands in FP32
            // and rounds only the projected row. Enforce that boundary even
            // for single-token matrix-vector dispatch on Metal.
            let project = || -> crate::Result<Array> {
                let x = input.as_dtype(Dtype::Float32)?;
                let matrix = w.as_dtype(Dtype::Float32)?;
                let y = nn::linear(&x, &matrix, None)?.as_dtype(Dtype::Bfloat16)?;
                // Bound the widening scratch to one projection, including a
                // decoded token whose graph would otherwise retain all casts.
                mlx_layers::exec_policy::materialize(&y)?;
                Ok(y)
            };
            return project().map_err(to_core);
        }
        nn::linear(&input, w, None).map_err(to_core)
    }

    /// Indices come from the decoder's top-k operation. The first matmul
    /// broadcasts one input per token across the selected expert slots.
    pub(crate) fn experts(&self, path: &str, x: &Array, ids: &Array) -> Result<Array> {
        let t = dispatch_rows(x.shape(), ids.shape())?;
        let k = ACTIVE_EXPERTS as i32;
        let latent = EXPERT_LATENT as i32;
        let matmul = |input: &Array, name: &str| -> Result<Array> {
            let stem = format!("{path}.experts.{name}");
            let input = e4m3(input, BLOCK_SIZE as i32)?;
            gather_mxfp4(
                &input,
                self.get(&format!("{stem}.weight"))?,
                self.get(&format!("{stem}.weight_scale"))?,
                ids,
            )
        };
        let x = x.reshape(&[t, 1, 1, latent]).map_err(Error::backend)?;
        let hidden = super::decoder::activation(&matmul(&x, "w1")?).map_err(to_core)?;
        let out = matmul(&hidden, "w2")?
            .reshape(&[t, k, latent])
            .map_err(Error::backend)?;
        mlx_layers::exec_policy::materialize(&out)
            .map_err(crate::Error::from)
            .map_err(to_core)?;
        Ok(out)
    }
}

fn check_layout(key: &str, spec: &TensorSpec, dtype: Dtype, shape: &[i32]) -> Result<()> {
    let expected = match spec.dtype {
        "U8" => Dtype::Uint8,
        "BF16" => Dtype::Bfloat16,
        "F32" => Dtype::Float32,
        _ => return Err(Error::Load(format!("unsupported storage for {key}"))),
    };
    if dtype != expected
        || !shape
            .iter()
            .map(|&d| d as usize)
            .eq(spec.shape.iter().copied())
    {
        return Err(Error::Load(format!("incorrect MLX layout for {key}")));
    }
    Ok(())
}

fn dispatch_rows(x: &[i32], ids: &[i32]) -> Result<i32> {
    let t = x.first().copied().unwrap_or(0);
    if !(1..=super::decoder::TILE as i32).contains(&t)
        || x != [t, EXPERT_LATENT as i32]
        || ids != [t, ACTIVE_EXPERTS as i32]
    {
        return Err(Error::Load("NemoChonk expert dispatch shape".into()));
    }
    Ok(t)
}

fn missing(key: &str) -> Error {
    Error::Load(format!("missing NemoChonk tensor {key}"))
}

fn stack_bank(
    unopened: &mut HashMap<String, Array>,
    path: &str,
    name: &str,
) -> crate::Result<(Array, Array)> {
    let mut group = HashMap::new();
    for expert in 0..EXPERTS {
        for suffix in ["weight", "weight_scale"] {
            let key = format!("{path}.experts.{expert}.{name}.{suffix}");
            let value = unopened
                .remove(&key)
                .ok_or_else(|| crate::Error::MissingTensor(key.clone()))?;
            group.insert(key, value);
        }
    }
    let mut sources = Sources::from_map(group);
    let stack = |suffix: &str| -> crate::Result<Array> {
        let rows = (0..EXPERTS)
            .map(|id| sources.require(&format!("{path}.experts.{id}.{name}.{suffix}")))
            .collect::<crate::Result<Vec<_>>>()?;
        Ok(mlx_rs::ops::stack_axis(&rows, 0)?)
    };
    let scales = stack("weight_scale")?;
    let packed = precision::packed_words(&stack("weight")?, &scales)?;
    sources.materialize_groups(&[vec![packed.clone(), scales.clone()]])?;
    Ok((packed, scales))
}

/// Cast one vocabulary tile to FP32 at a time. Evaluate
/// each result to drop its temporary cast before constructing the next slice.
fn unembed(x: &Array, w: &Array) -> crate::Result<Array> {
    const ROWS: i32 = 16_384;
    let x = x.as_dtype(Dtype::Float32)?;
    let mut slices = Vec::new();
    for start in (0..w.dim(0)).step_by(ROWS as usize) {
        let rows = w.try_index(start..(start + ROWS).min(w.dim(0)))?;
        let logits = nn::linear(&x, &rows.as_dtype(Dtype::Float32)?, None)?;
        mlx_layers::exec_policy::materialize(&logits)?;
        slices.push(logits);
    }
    Ok(mlx_rs::ops::concatenate_axis(&slices, -1)?)
}
