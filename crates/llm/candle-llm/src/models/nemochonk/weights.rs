//! Physical names come from the sealed, consolidated inventory. Dense W8 matrices
//! are rounded once on upload. Routed matrices stay in transport MXFP4 on device.

use std::collections::{HashMap, HashSet};

use candle_core::{DType, Device, Result, Tensor, D};
use core_llm::{
    nemochonk::{
        snapshot::Snapshot, ACTIVE_EXPERTS, BLOCK_SIZE, EXPERTS, EXPERT_LATENT, HIDDEN_SIZE,
    },
    LoadSpec,
};

#[cfg(feature = "cuda")]
mod cuda;

pub(crate) const SOURCE: candle_quant_kernels::KernelSource = candle_quant_kernels::KernelSource {
    name: "candle_llm_nemochonk_mx_v1",
    src: include_str!("weights/packed.cu"),
    cc_floor: (8, 0),
};

pub(crate) struct Weights {
    device: Device,
    data: HashMap<String, Tensor>,
    fp8: HashSet<String>,
}

impl Weights {
    pub(crate) fn load(snapshot: &Snapshot, device: &Device, spec: &LoadSpec) -> Result<Self> {
        let check = || spec.check_canceled().map_err(candle_core::Error::wrap);
        check()?;
        device.as_cuda_device()?;
        #[cfg(feature = "cuda")]
        SOURCE
            .compiled(device.as_cuda_device()?)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        snapshot
            .ensure_unchanged()
            .map_err(candle_core::Error::wrap)?;
        let mut remaining = snapshot.config().tensors();
        let mut data = HashMap::new();
        let shards: Vec<_> = snapshot.shards().collect();
        let pin = core_llm::nemochonk::snapshot::manifest();
        load_progress::LoadActivityContext::capture().register_files(
            shards
                .iter()
                .zip(&pin.shards)
                .map(|(path, file)| (path.to_path_buf(), file.size)),
        );
        for path in &shards {
            check()?;
            // Open each sealed shard through the checkpoint seam. Nano's validated
            // inventory owns its transport layout, so read the original physical
            // views even if the shared reader recognizes a projection descriptor.
            let source = crate::primitives::weights::Weights::checkpoint_source(
                &[path.to_path_buf()],
                device,
            )
            .map_err(candle_core::Error::wrap)?;
            let shard = match &source {
                Ok(projections) => projections.mmap(),
                Err(raw) => raw,
            };
            for (key, view) in shard.tensors_in_file_order() {
                check()?;
                let physical = remaining.remove(&key).ok_or_else(|| {
                    candle_core::Error::Msg(format!("unexpected NemoChonk tensor {key}"))
                })?;
                let dtype = DType::try_from(view.dtype())?;
                if view.shape() != physical.shape
                    || !dtype.as_str().eq_ignore_ascii_case(physical.dtype)
                {
                    candle_core::bail!("NemoChonk physical geometry changed: {key}")
                }
                // The two 1.5 GiB vocabulary matrices are the largest physical
                // leaves. Bound both staging and cancellation intervals for these
                // uploads. Candle tracks consumption against each mapped range.
                const UPLOAD_BYTES: usize = 32 << 20;
                let tensor = if view.data().len() <= UPLOAD_BYTES {
                    shard.load(&key, device)?
                } else {
                    let output = Tensor::zeros(view.shape(), dtype, device)?;
                    let flat = output.flatten_all()?;
                    let elements = UPLOAD_BYTES / dtype.size_in_bytes();
                    for (i, bytes) in view.data().chunks(UPLOAD_BYTES).enumerate() {
                        check()?;
                        let n = bytes.len() / dtype.size_in_bytes();
                        let piece = Tensor::from_raw_buffer(bytes, dtype, &[n], device)?;
                        flat.slice_set(&piece, 0, i * elements)?;
                    }
                    output
                };
                if let Some((bank, index)) = bank_slot(&key)? {
                    let (rows, bytes) = tensor.dims2()?;
                    let bank = match data.entry(bank) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert(Tensor::zeros((EXPERTS, rows, bytes), DType::U8, device)?)
                        }
                    };
                    bank.slice_set(&tensor.unsqueeze(0)?, 0, index)?;
                } else {
                    data.insert(key, tensor);
                }
            }
        }
        if let Some(name) = remaining.keys().next() {
            candle_core::bail!("missing NemoChonk tensor {name}")
        }

        // Discard each scale grid after applying it. The original BF16 transport
        // matrix is replaced immediately, bounding the conversion to one matrix.
        let mut fp8 = HashSet::new();
        for name in data.keys() {
            if let Some(stem) = name.strip_suffix(".qscale_weight") {
                fp8.insert(stem.to_owned());
            }
        }
        for stem in &fp8 {
            check()?;
            let scales = data
                .remove(&format!("{stem}.qscale_weight"))
                .ok_or_else(|| candle_core::Error::Msg(format!("missing {stem} FP8 scales")))?;
            let key = format!("{stem}.weight");
            let w = data
                .get_mut(&key)
                .ok_or(candle_core::Error::CannotFindTensor { path: key })?;
            *w = rounded(w, BLOCK_SIZE, Some(&scales))?;
        }
        crate::provider::sync_device(device)?;
        snapshot
            .ensure_unchanged()
            .map_err(candle_core::Error::wrap)?;
        check()?;
        #[cfg(all(test, feature = "cuda", feature = "model-inference-proof"))]
        crate::model_input_proof::record_reader_paths(
            "candle-llm::models::nemochonk::weights::Weights::load",
            crate::model_input_proof::InputRole::ModelWeights,
            &shards,
        );
        Ok(Self {
            device: device.clone(),
            data,
            fp8,
        })
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// Physical bytes retained after load, including vision, MTP, grids and all
    /// 512 routed slots. Each map entry owns one distinct CUDA allocation.
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.data
            .values()
            .map(|t| (t.elem_count() * t.dtype().size_in_bytes()) as u64)
            .sum()
    }

    pub(crate) fn get(&self, name: &str) -> Result<Tensor> {
        self.data
            .get(name)
            .cloned()
            .ok_or_else(|| candle_core::Error::CannotFindTensor { path: name.into() })
    }

    pub(crate) fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        let mut shape = ids.dims().to_vec();
        shape.push(HIDDEN_SIZE);
        self.get("tok_embeddings.weight")?
            .index_select(&ids.flatten_all()?, 0)?
            .reshape(shape)
    }

    pub(crate) fn linear(&self, x: &Tensor, stem: &str) -> Result<Tensor> {
        let w = self.get(&format!("{stem}.weight"))?;
        let (rows, cols) = w.dims2()?;
        if x.dim(D::Minus1)? != cols {
            candle_core::bail!(
                "NemoChonk {stem} expected {cols} input columns, got {:?}",
                x.dims()
            )
        }
        let mut shape = x.dims().to_vec();
        shape[x.rank() - 1] = rows;
        let x = x.reshape(((), cols))?;
        if stem == "output" {
            // Avoid a second, expanded vocabulary-sized copy of the LM head.
            let x = x.to_dtype(DType::F32)?;
            let mut logits = Vec::new();
            for start in (0..rows).step_by(16384) {
                let tile = w
                    .narrow(0, start, (rows - start).min(16384))?
                    .to_dtype(DType::F32)?;
                logits.push(x.matmul(&tile.t()?)?);
            }
            return Tensor::cat(&logits, 1)?.reshape(shape);
        }
        let x = if self.fp8.contains(stem) {
            e4m3(&x, BLOCK_SIZE)?
        } else {
            x
        };
        x.matmul(&w.t()?)?.reshape(shape)
    }

    /// Match the oracle's FP32 weighted reduction in selection order. Each
    /// kernel reads the router ids in place and expands just one block per lane
    /// group, so temporary storage depends on tokens and active slots only.
    pub(crate) fn experts(
        &self,
        x: &Tensor,
        path: &str,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<Tensor> {
        let (tokens, width) = x.dims2()?;
        if width != EXPERT_LATENT
            || ids.dims2()? != (tokens, ACTIVE_EXPERTS)
            || weights.dims() != ids.dims()
            || weights.dtype() != DType::F32
        {
            candle_core::bail!("invalid NemoChonk expert dispatch geometry")
        }
        let project = |name: &str, activation: &Tensor| {
            let stem = format!("{path}.experts.{name}");
            let packed = self.get(&format!("{stem}.weight"))?;
            let scales = self.get(&format!("{stem}.weight_scale"))?;
            project_packed(&e4m3(activation, BLOCK_SIZE)?, ids, &packed, &scales)
        };
        let hidden = project("w1", x)?;
        let outputs = project("w2", &hidden)?;
        let selected = outputs
            .reshape((tokens, ACTIVE_EXPERTS, EXPERT_LATENT))?
            .to_dtype(DType::F32)?;
        selected
            .broadcast_mul(&weights.unsqueeze(2)?)?
            .sum(1)?
            .to_dtype(DType::BF16)
    }
}

/// Pack by numeric expert id, independent of shard boundaries or key order.
/// The verified inventory guarantees exactly one upload per slot in each bank.
fn bank_slot(key: &str) -> Result<Option<(String, usize)>> {
    let Some((prefix, rest)) = key.split_once(".experts.") else {
        return Ok(None);
    };
    let Some((id, projection)) = rest.split_once('.') else {
        candle_core::bail!("invalid expert {key}")
    };
    let index = id.parse::<usize>().map_err(candle_core::Error::wrap)?;
    if index >= EXPERTS {
        candle_core::bail!("out-of-range expert {key}")
    }
    Ok(Some((format!("{prefix}.experts.{projection}"), index)))
}

pub(crate) fn e4m3(x: &Tensor, group: usize) -> Result<Tensor> {
    rounded(x, group, None)
}

#[cfg(feature = "cuda")]
use cuda::{project_packed, rounded};

#[cfg(not(feature = "cuda"))]
fn rounded(_: &Tensor, _: usize, _: Option<&Tensor>) -> Result<Tensor> {
    candle_core::bail!("NemoChonk block FP8 requires CUDA")
}

#[cfg(not(feature = "cuda"))]
fn project_packed(_: &Tensor, _: &Tensor, _: &Tensor, _: &Tensor) -> Result<Tensor> {
    candle_core::bail!("NemoChonk MXFP4 requires CUDA")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_uses_physical_expert_ids_including_the_shared_draft_block() -> Result<()> {
        assert_eq!(bank_slot("layers.2.shared_experts.w1.weight")?, None);
        assert_eq!(
            bank_slot("layers.2.experts.511.w2.weight")?,
            Some(("layers.2.experts.w2.weight".into(), 511))
        );
        assert_eq!(
            bank_slot("mtp_layers.0.experts.10.w1.weight_scale")?,
            Some(("mtp_layers.0.experts.w1.weight_scale".into(), 10))
        );
        assert!(bank_slot("layers.2.experts.512.w1.weight").is_err());
        Ok(())
    }
}
