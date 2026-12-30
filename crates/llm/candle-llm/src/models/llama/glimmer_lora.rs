//! Unmerged PEFT residuals on the logical language projections. Neither
//! packed operands nor their scales, embedding, head or vision tower change.
use super::*;
use crate::primitives::lora::{LinearAdapters, LinearFactors};
use core_llm::adapter::{
    glimmer::{Adapter, Projection as Target, Variant},
    lora_scale, ResolvedLoraProjection, SafetensorsDType,
};
use core_llm::glimmer as g;
use std::{collections::BTreeSet, sync::Arc};

type Pair = ResolvedLoraProjection<Target>;
type Slots = LinearAdapters<{ Target::ALL.len() }>;

/// One allocation shared between attention, MLP and any staged copies.
/// A streamed stack recreates the base layers only, never these factors.
#[derive(Clone, Default)]
pub(super) struct Layer(Option<Arc<Slots>>, #[cfg(test)] usize);

impl Layer {
    fn prepared(slots: Slots, _index: usize) -> Self {
        Self(
            slots.active().then(|| Arc::new(slots)),
            #[cfg(test)]
            _index,
        )
    }
    /// Training builds transposes from the current F32 leaves on each replay.
    /// Retaining them across optimizer updates would freeze the previous step.
    pub(super) fn for_replay<'a>(
        factors: impl Iterator<Item = (Target, &'a Tensor, &'a Tensor, f64)>,
        tracked: bool,
    ) -> Result<Self> {
        let mut slots = Slots::default();
        let leaf = |x: &Tensor| if tracked { x.clone() } else { x.detach() };
        for (kind, a, b, scale) in factors {
            slots.insert(
                kind as usize,
                LinearFactors::new(&leaf(a), &leaf(b), DType::F32, scale)?,
            );
        }
        Ok(Self::prepared(slots, usize::MAX))
    }

    #[inline]
    pub(super) fn add(
        &self,
        projection: Target,
        x: &Tensor,
        base: Tensor,
        products: Products,
    ) -> Result<Tensor> {
        match &self.0 {
            None => Ok(base),
            Some(slots) => slots.add_peft(
                projection as usize,
                x,
                base,
                products,
                #[cfg(test)]
                (self.1, projection),
            ),
        }
    }

    pub(super) fn record(&self, census: &mut WeightCensus) {
        if let Some(slots) = &self.0 {
            slots.record(census);
        }
    }
}

impl LlamaLayer {
    /// Check logical dimensions rather than inspecting encoded base weights.
    /// Recheck disk-streamed layers when they materialize.
    pub(super) fn glimmer_slots(&mut self) -> Result<(&mut Layer, &mut Layer)> {
        let (q, h) = Target::SelfAttnQProj.shape();
        let (kv, _) = Target::SelfAttnKProj.shape();
        let (inter, _) = Target::MlpGateProj.shape();
        self.glimmer_slots_for_dims(q, kv, h, inter)
    }

    pub(super) fn glimmer_slots_for_dims(
        &mut self,
        q: usize,
        kv: usize,
        h: usize,
        inter: usize,
    ) -> Result<(&mut Layer, &mut Layer)> {
        let invalid = || Error::Config("incompatible Glimmer LoRA projection layout".into());
        let (Attention::Gqa(a), Ffn::Dense(m)) = (&mut self.attn, &mut self.ffn) else {
            return Err(invalid());
        };
        let qkv = match &a.qkv {
            QkvWeights::Separate(query, Some(pair)) => {
                query.dims() == (q, h)
                    && pair.key().dims() == (kv, h)
                    && pair.value().is_some_and(|v| v.dims() == (kv, h))
            }
            QkvWeights::Fused(p) => p.dims() == (q + 2 * kv, h),
            _ => false,
        };
        let gate_up = match &m.gate_up {
            GateUp::Separate(g, u) => g.dims() == (inter, h) && u.dims() == (inter, h),
            GateUp::Fused(p) => p.dims() == (2 * inter, h),
        };
        if !qkv
            || !gate_up
            || a.kv_share.is_some()
            || a.glimmer_gate.as_ref().map(Projection::dims) != Some((q, h))
            || a.o.dims() != (h, q)
            || m.down.dims() != (h, inter)
        {
            return Err(invalid());
        }
        Ok((&mut a.glimmer_lora, &mut m.glimmer_lora))
    }

    #[cfg(test)]
    pub(super) fn glimmer_slots_for_audit(&mut self) -> Result<(&mut Layer, &mut Layer)> {
        let (Attention::Gqa(a), Ffn::Dense(m)) = (&mut self.attn, &mut self.ffn) else {
            return Err(Error::Config(
                "incompatible Glimmer LoRA projection layout".into(),
            ));
        };
        Ok((&mut a.glimmer_lora, &mut m.glimmer_lora))
    }
}

/// Source and FP32 factors overlap during installation. A narrow factor may
/// additionally need one FP32 conversion before its contiguous transpose.
#[derive(Default)]
struct Bytes {
    source: u64,
    alignment: u64,
    resident: u64,
    conversion: u64,
}

fn factor_bytes(pairs: &[Pair], rslora: bool) -> Result<Bytes> {
    let mut bytes = Bytes::default();
    let mut seen = BTreeSet::new();
    if pairs.is_empty() || pairs.len() > g::NUM_LAYERS * Target::ALL.len() {
        return Err(Error::Config("invalid Glimmer LoRA target count".into()));
    }
    for p in pairs {
        let (out, input) = p.projection.shape();
        if p.layer >= g::NUM_LAYERS
            || !seen.insert((p.layer, p.projection))
            || (p.out_features, p.in_features) != (out, input)
            || p.rank == 0
            || i32::try_from(p.rank).is_err()
            || !(p.scale as f32).is_finite()
            || p.scale as f32 <= 0.
            || p.scale != lora_scale(p.lora_alpha, p.rank, rslora)
        {
            return Err(Error::Config(format!(
                "invalid Glimmer LoRA layer {} {}",
                p.layer,
                p.projection.peft_suffix()
            )));
        }
        // All three extents are bounded above by the fixed model geometry
        // and the signed GEMM rank, with at most 416 distinct pairs.
        let rank = u64::from(p.rank);
        let elements = rank * (out + input) as u64;
        // The safetensors reader can allocate an aligned host copy for
        // one unaligned view while the complete source is still mapped.
        let largest = rank * out.max(input) as u64;
        bytes.alignment = bytes.alignment.max(largest * p.dtype.byte_size());
        bytes.source += elements * p.dtype.byte_size();
        bytes.resident += elements * 4;
        if p.dtype != SafetensorsDType::F32 {
            bytes.conversion = bytes.conversion.max(largest * 4);
        }
    }
    Ok(bytes)
}

fn validate_pair(p: &Pair, a: &Tensor, b: &Tensor, device: &Device) -> Result<()> {
    let dtype = match p.dtype {
        SafetensorsDType::F32 => DType::F32,
        SafetensorsDType::BF16 => DType::BF16,
        SafetensorsDType::F16 => DType::F16,
    };
    if a.dims() != [p.rank as usize, p.in_features]
        || b.dims() != [p.out_features, p.rank as usize]
        || a.dtype() != dtype
        || b.dtype() != dtype
        || !a.device().same_device(device)
        || !b.device().same_device(device)
    {
        return Err(Error::Config(format!(
            "Glimmer LoRA factors differ from validated pair {} / {}",
            p.lora_a_key, p.lora_b_key
        )));
    }
    Ok(())
}

impl CausalLm {
    /// Host staging, device source + scratch, and persistent FP32 bytes.
    pub(crate) fn glimmer_lora_load_bytes(adapter: &Adapter) -> core_llm::Result<(u64, u64, u64)> {
        core_llm::check_load_canceled()?;
        let identity = &adapter.identity;
        let bytes = factor_bytes(&adapter.projections, identity.use_rslora)
            .map_err(crate::error::to_core)?;
        if adapter.geometry.variant() == Variant::MlxQ8
            || identity.base_config_sha256 != adapter.geometry.config_sha256()
            || identity.adapter_weight_bytes != bytes.source
            || identity.mapped_projection_count != adapter.projections.len()
            || identity.tensor_count != 2 * adapter.projections.len()
        {
            return Err(core_llm::Error::Load(
                "inconsistent Glimmer adapter identity".into(),
            ));
        }
        adapter.geometry.ensure_unchanged()?;
        let host = std::fs::metadata(&adapter.weights_path)?
            .len()
            .max(bytes.source)
            .checked_add(bytes.alignment)
            .ok_or_else(|| core_llm::Error::Load("Glimmer adapter staging overflow".into()))?;
        Ok((host, bytes.source + bytes.conversion, bytes.resident))
    }

    /// Only a provider holding the shared sealed base/adapter may bind factors.
    /// No layer changes until all pairs and materialized layers have passed.
    pub(crate) fn apply_glimmer_lora_adapter(&mut self, adapter: &Adapter) -> core_llm::Result<()> {
        if self.cfg.architecture != Architecture::Glimmer
            || self.stack.len() != g::NUM_LAYERS
            || self.dtype != DType::BF16
            || !self.device.is_cuda()
            || self
                .layer_devices
                .iter()
                .any(|d| !d.same_device(&self.device))
            || self.glimmer_lora_workspace_per_row != 0
        {
            return Err(core_llm::Error::Unsupported(
                "Glimmer LoRA requires an unadapted single-device CUDA Glimmer decoder".into(),
            ));
        }
        Self::glimmer_lora_load_bytes(adapter)?;
        let weights = Weights::from_file(&adapter.weights_path, &self.device)
            .map_err(crate::error::to_core)?;
        let layers = prepare(&adapter.projections, &weights).map_err(crate::error::to_core)?;
        core_llm::check_load_canceled()?;
        adapter.geometry.ensure_unchanged()?;
        self.attach_glimmer_lora(layers)
    }

    fn attach_glimmer_lora(&mut self, layers: Vec<Layer>) -> core_llm::Result<()> {
        let workspace = layers
            .iter()
            .filter_map(|l| l.0.as_ref())
            .map(|slots| slots.workspace_per_row())
            .max()
            .unwrap_or(0);
        match &mut self.stack {
            Stack::Resident(base) | Stack::HostStreamed { layers: base, .. } => {
                let slots = base
                    .iter_mut()
                    .map(LlamaLayer::glimmer_slots)
                    .collect::<Result<Vec<_>>>()
                    .map_err(crate::error::to_core)?;
                // One cancellation boundary before the infallible commit.
                // An interrupted preparation must never install a partial stack.
                core_llm::check_load_canceled()?;
                for ((attention, mlp), factors) in slots.into_iter().zip(layers) {
                    *attention = factors.clone();
                    *mlp = factors;
                }
            }
            Stack::Sequential(stack) => {
                core_llm::check_load_canceled()?;
                stack.glimmer_lora = layers;
            }
        }
        self.glimmer_lora_workspace_per_row = workspace;
        Ok(())
    }
}

fn prepare(pairs: &[Pair], weights: &Weights) -> Result<Vec<Layer>> {
    if weights.len() != 2 * pairs.len() {
        return Err(Error::Config(
            "unexpected Glimmer adapter tensor count".into(),
        ));
    }
    let mut slots: Vec<Slots> = (0..g::NUM_LAYERS).map(|_| Slots::default()).collect();
    for p in pairs {
        core_llm::check_load_canceled().map_err(|_| Error::Canceled)?;
        let a = weights.require(&p.lora_a_key)?;
        let b = weights.require(&p.lora_b_key)?;
        validate_pair(p, a, b, weights.device())?;
        slots[p.layer].insert(
            p.projection as usize,
            LinearFactors::new(a, b, DType::F32, p.scale)?,
        );
    }
    Ok(slots
        .into_iter()
        .enumerate()
        .map(|(index, s)| Layer::prepared(s, index))
        .collect())
}

/// Attach random factors of rank 4 for all eight projections of the layers `adapted`.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn attach_random_glimmer_lora(model: &mut CausalLm, adapted: &[usize]) -> Result<()> {
    use crate::primitives::sampler::{SplitMix64, TokenRng};
    let device = model.device().clone();
    let mut rng = SplitMix64::new(7690);
    let mut random = |rows: usize, columns: usize| -> Result<Tensor> {
        let values = (0..rows * columns).map(|_| (2. * rng.next_f32() - 1.) * 0.1);
        Ok(Tensor::from_iter(values, &device)?.reshape((rows, columns))?)
    };
    let mut layers = vec![Layer::default(); model.stack.len()];
    for &layer in adapted {
        let mut slots = Slots::default();
        for target in Target::ALL {
            let (output, input) = target.shape();
            let (a, b) = (random(4, input)?, random(output, 4)?);
            let factors = LinearFactors::new(&a, &b, DType::F32, 0.5)?;
            slots.insert(target as usize, factors);
        }
        layers[layer] = Layer::prepared(slots, layer);
    }
    model
        .attach_glimmer_lora(layers)
        .map_err(|e| Error::Msg(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Resolve the same rank and alpha overrides through the shared PEFT map.
    // Read only the independent fixture headers. No model or factor GEMMs.
    fn pairs() -> Vec<Pair> {
        let job: core_llm::NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../testdata/glimmer/training/supervised_job.json"
        ))
        .unwrap();
        assert!(job.lora.use_rslora);
        job.lora
            .resolve_glimmer_target_specs()
            .unwrap()
            .into_iter()
            .map(|p| Pair {
                layer: p.layer,
                projection: p.projection,
                lora_a_key: p.lora_a_key,
                lora_b_key: p.lora_b_key,
                dtype: SafetensorsDType::F32,
                rank: p.rank,
                lora_alpha: p.alpha,
                scale: p.scale,
                in_features: p.in_features,
                out_features: p.out_features,
            })
            .collect()
    }

    #[test]
    fn all_eight_logical_slots_match_independent_peft_headers() {
        let pairs = pairs();
        assert_eq!(
            pairs.iter().map(|p| p.projection).collect::<BTreeSet<_>>(),
            BTreeSet::from(Target::ALL)
        );
        let bytes = factor_bytes(&pairs, true).unwrap();
        assert_eq!(bytes.source, bytes.resident);
        assert_eq!(bytes.conversion, 0);
        for tier in ["bf16", "int4", "nvfp4"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../testdata/glimmer/peft")
                .join(tier)
                .join("adapter_model.safetensors");
            let header = core_llm::adapter::inspect_safetensors_header(&path).unwrap();
            assert_eq!(header.tensors.len(), 16);
            assert_eq!(bytes.source, header.file_len - header.header_len - 8);
            for p in &pairs {
                let a = &header.tensors[&p.lora_a_key];
                let b = &header.tensors[&p.lora_b_key];
                assert_eq!(a.shape, [p.rank as usize, p.in_features]);
                assert_eq!(b.shape, [p.out_features, p.rank as usize]);
                assert_eq!((a.dtype, b.dtype), (p.dtype, p.dtype));
            }
        }
    }

    /// A continuation adds its residual through the fixed-order kernel, so a block's
    /// rows keep the bits of one-token steps.
    #[test]
    fn fixed_order_products_add_the_residual_row_by_row() -> Result<()> {
        let ramp = |rows: usize, width: usize, seed: usize| -> Result<Tensor> {
            let values = (0..rows * width).map(|i| ((i * seed) % 1013) as f32 / 506.5 - 1.);
            Ok(Tensor::from_iter(values, &Device::Cpu)?.reshape((rows, width))?)
        };
        let (a, b, scale) = (ramp(3, 600, 211)?, ramp(40, 3, 401)?, 0.3);
        let factors = std::iter::once((Target::MlpUpProj, &a, &b, scale));
        let layer = Layer::for_replay(factors, false)?;
        let x = ramp(11, 600, 607)?.reshape((1, 11, 600))?;
        let base = ramp(11, 40, 307)?.reshape((1, 11, 40))?;
        let add = |target, x: &Tensor, base: &Tensor| -> Result<Vec<u32>> {
            let y = layer.add(target, x, base.clone(), Products::FixedOrder)?;
            let values = y.flatten_all()?.to_vec1::<f32>()?;
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        let block = add(Target::MlpUpProj, &x, &base)?;
        let (kernel, _) = candle_quant_kernels::block_gemv::peft_lora(
            &x,
            &base,
            &a.t()?.contiguous()?,
            &b.t()?.contiguous()?,
            scale as f32,
        )?;
        let bits = |v: &f32| v.to_bits();
        let kernel = kernel.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(block, kernel.iter().map(bits).collect::<Vec<_>>());
        for row in 0..11 {
            let one = add(
                Target::MlpUpProj,
                &x.narrow(1, row, 1)?,
                &base.narrow(1, row, 1)?,
            )?;
            assert_eq!(block[row * 40..][..40], one, "row {row}");
        }
        // A projection without factors keeps its base.
        let same = add(Target::MlpGateProj, &x, &base)?;
        let expected = base.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(same, expected.iter().map(bits).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn staged_layers_share_immutable_fp32_storage_and_price_one_live_projection() {
        let mut pairs = pairs();
        for (source, dtype) in [
            (SafetensorsDType::BF16, DType::BF16),
            (SafetensorsDType::F16, DType::F16),
            (SafetensorsDType::F32, DType::F32),
        ] {
            let mut tensors = HashMap::new();
            for p in &mut pairs {
                p.dtype = source;
                let rank = p.rank as usize;
                let zeros = |dims| Tensor::zeros(dims, dtype, &Device::Cpu).unwrap();
                tensors.insert(p.lora_a_key.clone(), zeros((rank, p.in_features)));
                tensors.insert(p.lora_b_key.clone(), zeros((p.out_features, rank)));
            }
            let bytes = factor_bytes(&pairs, true).unwrap();
            let weights = Weights::from_map(tensors, Device::Cpu);
            let layers = prepare(&pairs, &weights).unwrap();
            let mut census = WeightCensus::default();
            let mut peak = 0;
            for layer in &layers {
                layer.record(&mut census);
                if let Some(slots) = &layer.0 {
                    let staged = layer.clone();
                    assert!(Arc::ptr_eq(slots, staged.0.as_ref().unwrap()));
                    peak = peak.max(slots.workspace_per_row());
                }
            }
            assert_eq!(census.other.count, 16);
            assert_eq!(bytes.resident, census.other.resident_bytes);
            assert_eq!(bytes.source, census.other.params * source.byte_size());
            assert_eq!(
                bytes.alignment,
                source.byte_size() * g::INTERMEDIATE_SIZE as u64
            );
            let narrow = source != SafetensorsDType::F32;
            assert_eq!(
                bytes.conversion,
                if narrow {
                    4 * g::INTERMEDIATE_SIZE as u64
                } else {
                    0
                }
            );
            assert_eq!(
                peak,
                4 * (g::HIDDEN_SIZE + 1 + 4 * g::INTERMEDIATE_SIZE) as u64
            );
        }
    }

    #[test]
    fn canceled_preparation_refuses_before_factor_conversion_and_can_retry() {
        let p = pairs().remove(0);
        let dev = Device::Cpu;
        let a = Tensor::zeros((p.rank as usize, p.in_features), DType::F32, &dev).unwrap();
        let b = Tensor::zeros((p.out_features, p.rank as usize), DType::F32, &dev).unwrap();
        let weights = Weights::from_map(
            HashMap::from([(p.lora_a_key.clone(), a), (p.lora_b_key.clone(), b)]),
            dev,
        );
        let cancel = CancelFlag::new();
        let _scope = core_llm::install_load_cancel(Some(cancel.clone()));
        cancel.cancel();
        assert!(matches!(
            prepare(std::slice::from_ref(&p), &weights),
            Err(Error::Canceled)
        ));
        cancel.reset();
        assert!(prepare(&[p], &weights).is_ok());
    }

    #[test]
    fn invalid_targets_scales_and_raw_factors_fail_before_attachment() {
        let mut p = pairs()
            .into_iter()
            .find(|p| p.projection == Target::SelfAttnGateProj)
            .unwrap();
        assert_eq!(p.rank, 2);
        assert!(factor_bytes(&[], true).is_err());
        assert!(factor_bytes(&[p.clone(), p.clone()], true).is_err());
        assert!(factor_bytes(std::slice::from_ref(&p), false).is_err());
        let dev = &Device::Cpu;
        let a = Tensor::zeros((2, g::HIDDEN_SIZE), DType::F32, dev).unwrap();
        let b = Tensor::zeros((g::NUM_HEADS * g::HEAD_DIM, 2), DType::F32, dev).unwrap();
        assert!(validate_pair(&p, &a, &b, dev).is_ok());
        assert!(validate_pair(&p, &a.t().unwrap(), &b, dev).is_err());
        assert!(validate_pair(&p, &a, &b.t().unwrap(), dev).is_err());
        for dtype in [DType::BF16, DType::U8, DType::F64] {
            assert!(validate_pair(&p, &a, &b.to_dtype(dtype).unwrap(), dev).is_err());
        }
        for invalid in [
            Pair {
                layer: g::NUM_LAYERS,
                ..p.clone()
            },
            Pair {
                rank: 0,
                ..p.clone()
            },
            Pair {
                scale: f64::NAN,
                ..p.clone()
            },
            Pair {
                scale: f64::INFINITY,
                ..p.clone()
            },
            Pair {
                projection: Target::MlpGateProj,
                ..p.clone()
            },
        ] {
            assert!(factor_bytes(&[invalid], true).is_err());
        }
        p.rank = u32::MAX;
        p.scale = lora_scale(p.lora_alpha, p.rank, true);
        assert!(factor_bytes(&[p], true).is_err());
    }
}
