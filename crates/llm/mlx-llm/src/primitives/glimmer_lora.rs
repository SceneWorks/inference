//! Sealed Glimmer language LoRA. Factors belong to the decoder, independently
//! of the number of frozen layers kept live by the streaming stack.

use super::{Projection, Weights};
use crate::error::{to_core, Error, Result};
use crate::residency::WeightsSource;
use core_llm::adapter::glimmer::{Adapter, Base, Projection as Target, Variant};
use core_llm::adapter::ResolvedLoraProjection;
use core_llm::glimmer::NUM_LAYERS;
use core_llm::{CancelFlag, Error as CoreError, Result as CoreResult};
use mlx_rs::{Array, Dtype};
use std::collections::{HashMap, HashSet};

type Item = ResolvedLoraProjection<Target>;

/// Incremental allocations on top of the frozen decoder. Load peak includes
/// resident storage. A staged pass borrows the same factors on every visit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Memory {
    resident: u64,
    source: u64,
    per_row: u64,
}

fn overflow() -> CoreError {
    CoreError::Load("Glimmer adapter memory estimate overflow".into())
}

impl Memory {
    #[cfg(test)]
    pub(crate) fn of_row(per_row: u64) -> Self {
        Self {
            resident: 0,
            source: 0,
            per_row,
        }
    }

    pub(crate) fn checked(items: &[Item], payload: u64, tensors: usize) -> CoreResult<Self> {
        let mut seen = HashSet::new();
        let mut rows = [0_u64; NUM_LAYERS];
        let mut bytes = 0_u64;
        let mut fp32 = 0_u64;
        for item in items {
            let scale = item.scale as f32;
            let (output, input) = item.projection.shape();
            if item.layer >= NUM_LAYERS
                || !seen.insert((item.layer, item.projection))
                || (output, input) != (item.out_features, item.in_features)
                || item.rank == 0
                || i32::try_from(item.rank).is_err()
                || !scale.is_finite()
                || scale == 0.0
            {
                return Err(CoreError::Load(format!(
                    "invalid Glimmer adapter target {}",
                    key(item)
                )));
            }
            let rank = u64::from(item.rank);
            // Widths are the fixed, validated language dimensions.
            let elements = (input + output) as u64 * rank;
            fp32 = fp32.checked_add(elements * 4).ok_or_else(overflow)?;
            bytes = bytes
                .checked_add(elements * item.dtype.byte_size())
                .ok_or_else(overflow)?;
            rows[item.layer] = rows[item.layer]
                .checked_add(crate::load_memory::adapter_row_bytes(item).ok_or_else(overflow)?)
                .ok_or_else(overflow)?;
        }
        if items.is_empty() || tensors != 2 * items.len() || payload != bytes {
            return Err(CoreError::Load(
                "inconsistent Glimmer adapter inventory".into(),
            ));
        }
        Ok(Self {
            resident: crate::load_memory::adapter_resident_bytes(fp32, tensors)?,
            source: crate::load_memory::adapter_resident_bytes(payload, tensors)?,
            per_row: rows.into_iter().max().unwrap_or_default(),
        })
    }

    pub fn resident_bytes(self) -> u64 {
        self.resident
    }

    /// Source buffers and verified live factors can coexist during load.
    pub fn load_peak_bytes(self) -> CoreResult<u64> {
        self.resident.checked_add(self.source).ok_or_else(overflow)
    }

    /// Sum active token rows over lanes, including all rows in a verification tile.
    pub fn workspace_bytes(self, active_rows: usize) -> CoreResult<u64> {
        self.per_row
            .checked_mul(active_rows as u64)
            .ok_or_else(overflow)
    }
}

fn projection_key(layer: usize, target: Target) -> String {
    format!(
        "model.language_model.layers.{layer}.{}.weight",
        target.peft_suffix()
    )
}

fn key(item: &Item) -> String {
    projection_key(item.layer, item.projection)
}

type Layer = HashMap<String, Pair>;

#[derive(Debug, Clone)]
struct Pair {
    target: Target,
    a_t: Array,
    b_t: Array,
    scale: f32,
}

fn read_layers(bank: &Weights, items: &[Item]) -> Result<Vec<Layer>> {
    let mut layers = vec![Layer::new(); NUM_LAYERS];
    for item in items {
        let (a, b) = bank.peft_pair(item, item.projection.peft_suffix(), 1)?;
        layers[item.layer].insert(
            key(item),
            Pair {
                target: item.projection,
                // FactorSum casts activations to A's dtype. Widen before the
                // transpose so both products and the scaled sum take FP32
                // arrays. MLX runs a multi-row FP32 GEMM as TF32 on an M5.
                // Transpose views share the compact converted buffers.
                a_t: a.as_dtype(Dtype::Float32)?.t(),
                b_t: b.as_dtype(Dtype::Float32)?.t(),
                scale: item.scale as f32,
            },
        );
    }
    if let Some(unused) = bank.unused_keys().into_iter().min() {
        return Err(Error::Config(format!(
            "unused Glimmer adapter tensor {unused}"
        )));
    }
    Ok(layers)
}

#[derive(Debug, Clone)]
pub(crate) struct Factors {
    pub(crate) base: Base,
    stream: Option<WeightsSource>,
    pub(crate) bank: Bank,
}

#[derive(Debug, Clone)]
pub(crate) struct Bank {
    variant: Variant,
    digest: String,
    layers: Vec<Layer>,
}

impl Factors {
    pub(crate) fn read(
        adapter: &Adapter,
        stream: Option<&WeightsSource>,
        cancel: Option<&CancelFlag>,
    ) -> CoreResult<Self> {
        let bank =
            Weights::from_file_with_cancel(&adapter.weights_path, cancel).map_err(to_core)?;
        let layers = read_layers(&bank, &adapter.projections).map_err(to_core)?;
        bank.verify_accessed_gpu_view_with_cancel(cancel)
            .map_err(to_core)?;
        adapter.geometry.ensure_unchanged()?;
        // Resolve the converted graphs once, with cancellation between layers,
        // before dropping the file-backed source handles.
        let groups: Vec<Vec<Array>> = layers
            .iter()
            .map(|layer| {
                layer
                    .values()
                    .flat_map(|p| [p.a_t.clone(), p.b_t.clone()])
                    .collect()
            })
            .collect();
        super::weights::eval_groups_with_cancel(&groups, cancel).map_err(to_core)?;
        adapter.geometry.ensure_unchanged()?;
        Ok(Self {
            base: adapter.geometry.clone(),
            stream: stream.cloned(),
            bank: Bank {
                variant: adapter.geometry.variant(),
                digest: adapter.identity.adapter_digest.clone(),
                layers,
            },
        })
    }

    pub(crate) fn source(&self) -> Option<&WeightsSource> {
        self.stream.as_ref()
    }

    pub(crate) fn ensure_unchanged(&self) -> Result<()> {
        self.base
            .ensure_unchanged()
            .map_err(|e| Error::Config(e.to_string()))
    }
}

/// Check only the affected physical shards around each lazy layer read.
/// SourceSeal checks path and stat identity without hashing tensor payloads.
pub(crate) fn check_shards(
    seals: &[core_llm::SourceSeal],
    paths: &[std::path::PathBuf],
) -> Result<()> {
    for path in paths {
        let seal = seals
            .iter()
            .find(|s| s.loader_path() == path)
            .ok_or_else(|| Error::Config(format!("unsealed Glimmer shard {}", path.display())))?;
        seal.ensure_unchanged()
            .map_err(|e| Error::Config(e.to_string()))?;
    }
    Ok(())
}

impl Bank {
    pub(crate) fn cache_identity(&self) -> String {
        format!("{:?}:{}", self.variant, self.digest)
    }

    pub(crate) fn for_layer(&self, index: usize) -> Result<Bindings<'_>> {
        let layer = self
            .layers
            .get(index)
            .ok_or_else(|| Error::Config("Glimmer adapter layer out of bounds".into()))?;
        Ok(Bindings {
            variant: self.variant,
            training: false,
            layer,
            bound: std::cell::Cell::new(0),
            #[cfg(test)]
            allow_custom_shapes: false,
        })
    }
}

/// Functional views of this layer's FP32 primals. Creating these views inside
/// the VJP keeps gradients connected to canonical PEFT A and B parameters.
#[derive(Default)]
pub(crate) struct TrainingFactors {
    layer: Layer,
    #[cfg(test)]
    allow_custom_shapes: bool,
}

impl TrainingFactors {
    pub(crate) fn insert(
        &mut self,
        layer: usize,
        target: Target,
        a: &Array,
        b: &Array,
        scale: f32,
    ) -> Result<()> {
        self.insert_with_shape(layer, target, target.shape(), a, b, scale)
    }

    pub(crate) fn insert_with_shape(
        &mut self,
        layer: usize,
        target: Target,
        (n, k): (usize, usize),
        a: &Array,
        b: &Array,
        scale: f32,
    ) -> Result<()> {
        let rank = a.shape().first().copied().unwrap_or(0);
        if rank <= 0
            || a.shape() != [rank, k as i32]
            || b.shape() != [n as i32, rank]
            || a.dtype() != Dtype::Float32
            || b.dtype() != Dtype::Float32
            || !scale.is_finite()
            || scale == 0.0
        {
            return Err(Error::Config("invalid Glimmer training primals".into()));
        }
        if self
            .layer
            .insert(
                projection_key(layer, target),
                Pair {
                    target,
                    a_t: a.t(),
                    b_t: b.t(),
                    scale,
                },
            )
            .is_some()
        {
            return Err(Error::Config(
                "duplicate Glimmer training projection".into(),
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn insert_for_audit(
        &mut self,
        layer: usize,
        target: Target,
        a: &Array,
        b: &Array,
        scale: f32,
    ) -> Result<()> {
        let a_shape = a.shape();
        let b_shape = b.shape();
        let rank = a_shape.first().copied().unwrap_or(0);
        if a_shape.len() != 2
            || b_shape.len() != 2
            || rank <= 0
            || a_shape[1] <= 0
            || b_shape[0] <= 0
            || b_shape[1] != rank
            || a.dtype() != Dtype::Float32
            || b.dtype() != Dtype::Float32
            || !scale.is_finite()
            || scale == 0.0
        {
            return Err(Error::Config("invalid Glimmer training primals".into()));
        }
        self.allow_custom_shapes = true;
        if self
            .layer
            .insert(
                projection_key(layer, target),
                Pair {
                    target,
                    a_t: a.t(),
                    b_t: b.t(),
                    scale,
                },
            )
            .is_some()
        {
            return Err(Error::Config(
                "duplicate Glimmer training projection".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn bindings(&self) -> Bindings<'_> {
        Bindings {
            variant: Variant::Bf16,
            training: true,
            layer: &self.layer,
            bound: std::cell::Cell::new(0),
            #[cfg(test)]
            allow_custom_shapes: self.allow_custom_shapes,
        }
    }
}

/// Binding progress belongs only to this layer construction. Each staged
/// replay must independently consume every target at exactly one projection.
pub(crate) struct Bindings<'a> {
    variant: Variant,
    training: bool,
    layer: &'a Layer,
    bound: std::cell::Cell<u8>,
    #[cfg(test)]
    allow_custom_shapes: bool,
}

impl Bindings<'_> {
    pub(crate) fn is_training(&self) -> bool {
        self.training
    }

    pub(crate) fn bind(&self, key: &str, projection: Projection) -> Result<Projection> {
        let Some(pair) = self.layer.get(key) else {
            return Ok(projection);
        };
        let use_pair_shapes = {
            #[cfg(test)]
            {
                self.training || self.allow_custom_shapes
            }
            #[cfg(not(test))]
            {
                self.training
            }
        };
        let (n, k) = if use_pair_shapes {
            (pair.b_t.shape()[1], pair.a_t.shape()[0])
        } else {
            let (output, input) = pair.target.shape();
            (output as i32, input as i32)
        };
        let retained = self.variant == Variant::MlxQ8
            && key
                .strip_suffix(".weight")
                .and_then(core_llm::glimmer::q8::mlx_retained_projection)
                == Some(pair.target);
        let compatible = match (self.variant, &projection) {
            (variant, Projection::Dense { weight, bias: None })
                if variant == Variant::Bf16 || retained =>
            {
                let dtype_ok = {
                    #[cfg(test)]
                    {
                        weight.dtype() == Dtype::Bfloat16
                            || (self.allow_custom_shapes && weight.dtype() == Dtype::Float32)
                    }
                    #[cfg(not(test))]
                    {
                        weight.dtype() == Dtype::Bfloat16
                    }
                };
                dtype_ok && weight.shape() == [n, k]
            }
            (Variant::MlxQ8, Projection::Quantized(q)) if !retained => {
                q.bias.is_none()
                    && q.bits == 8
                    && q.group_size == mlx_layers::glimmer_q8::GROUP_SIZE
                    && q.weight.dtype() == Dtype::Uint32
                    && q.weight.shape() == [n, k / 4]
                    && [&q.scales, &q.biases]
                        .into_iter()
                        .all(|x| x.dtype() == Dtype::Bfloat16 && x.shape() == [n, k / q.group_size])
            }
            (Variant::Int4, Projection::Native(mlx_layers::NativeProjection::GlimmerInt4(p))) => {
                matches!(p.format_id(), "glimmer-int4-w4a8" | "glimmer-int4-w4a16")
                    && p.bias().is_none()
                    && p.shape() == [n, k]
            }
            _ => false,
        };
        let flag = 1 << pair.target as u8;
        if !compatible || self.bound.get() & flag != 0 {
            return Err(Error::Config(format!(
                "incompatible or repeated Glimmer adapter projection {key}"
            )));
        }
        // Preserve the native packed/dense base. PEFT sees the original input
        // and adds in factor precision before the final cast to base dtype.
        let mut linear = projection.to_adaptable_linear()?;
        if self.training {
            linear.push_glimmer_training_lora_fp32(pair.a_t.clone(), pair.b_t.clone(), pair.scale);
        } else {
            linear.push_peft_lora_fp32(pair.a_t.clone(), pair.b_t.clone(), pair.scale);
        }
        #[cfg(all(test, feature = "model-inference-proof"))]
        linear.observe_peft(
            key.trim_end_matches(".weight").to_owned(),
            crate::provider::glimmer_draft_proof::peft_observe,
        );
        self.bound.set(self.bound.get() | flag);
        Ok(Projection::Adapted(Box::new(linear)))
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.bound.get().count_ones() as usize != self.layer.len() {
            return Err(Error::Config("unbound Glimmer adapter projection".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) use tests::fixture_memory;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::kv_cache::testing::on_cpu;
    use core_llm::adapter::{inspect_safetensors_header, SafetensorsDType};
    use mlx_layers::adapters::Adapter as Residual;
    use std::path::Path;

    fn fixture() -> Vec<Item> {
        let job: core_llm::NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../testdata/glimmer/training/supervised_job.json"
        ))
        .unwrap();
        job.lora
            .resolve_glimmer_target_specs()
            .unwrap()
            .into_iter()
            .map(|t| Item {
                layer: t.layer,
                projection: t.projection,
                lora_a_key: t.lora_a_key,
                lora_b_key: t.lora_b_key,
                rank: t.rank,
                lora_alpha: t.alpha,
                scale: t.scale,
                in_features: t.in_features,
                out_features: t.out_features,
                dtype: SafetensorsDType::F32,
            })
            .collect()
    }

    pub(crate) fn fixture_memory(origin: &str) -> (Memory, u64) {
        let items = fixture();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../testdata/glimmer/peft")
            .join(origin)
            .join("adapter_model.safetensors");
        let header = inspect_safetensors_header(&path).unwrap();
        for item in &items {
            let a = &header.tensors[&item.lora_a_key];
            let b = &header.tensors[&item.lora_b_key];
            assert_eq!((a.dtype, b.dtype), (item.dtype, item.dtype));
            assert_eq!(a.shape, [item.rank as usize, item.in_features]);
            assert_eq!(b.shape, [item.out_features, item.rank as usize]);
        }
        let bytes = header.tensors.values().map(|t| t.payload_bytes()).sum();
        (
            Memory::checked(&items, bytes, header.tensors.len()).unwrap(),
            bytes,
        )
    }

    #[test]
    fn glimmer_inventory_and_memory_match_independent_peft_headers() {
        let items = fixture();
        let (memory, bytes) = fixture_memory("bf16");
        assert_eq!(memory.resident_bytes(), 546_816 + 16 * 16_384);
        assert_eq!(
            memory.load_peak_bytes().unwrap(),
            2 * memory.resident_bytes()
        );
        // Five projections share layer 51, the busiest. All three lanes
        // can be active together, even with a single staged weight window.
        assert_eq!(memory.workspace_bytes(3 * 64).unwrap(), 818_196 * 3 * 64);
        assert!(memory.workspace_bytes(usize::MAX).is_err());
        assert!(Memory::checked(&items, bytes + 1, 16).is_err());
        assert!(Memory::checked(&items, bytes, 15).is_err());
        let mut bad = items.clone();
        bad[1] = bad[0].clone();
        assert!(Memory::checked(&bad, bytes, 16).is_err());
        let mut bad = items.clone();
        bad[0].layer = NUM_LAYERS;
        assert!(Memory::checked(&bad, bytes, 16).is_err());
        bad[0] = items[0].clone();
        bad[0].out_features += 1;
        assert!(Memory::checked(&bad, bytes, 16).is_err());
        for bad_scale in [f64::NAN, 0.0, f64::MAX, f64::MIN_POSITIVE] {
            let mut bad = items.clone();
            bad[0].scale = bad_scale;
            assert!(Memory::checked(&bad, bytes, 16).is_err());
        }
        for bad_rank in [0, u32::MAX] {
            let mut bad = items.clone();
            bad[0].rank = bad_rank;
            assert!(Memory::checked(&bad, bytes, 16).is_err());
        }
    }

    // Shape-only CPU views over zero. No model, learned files or evaluation.
    fn view(dtype: Dtype, n: i32, k: i32) -> Array {
        mlx_rs::ops::broadcast_to(Array::from_f32(0.).as_dtype(dtype).unwrap(), &[n, k]).unwrap()
    }

    fn bank(items: &[Item]) -> Weights {
        Weights::from_map(
            items
                .iter()
                .flat_map(|t| {
                    let dtype = match t.dtype {
                        SafetensorsDType::F32 => Dtype::Float32,
                        SafetensorsDType::F16 => Dtype::Float16,
                        SafetensorsDType::BF16 => Dtype::Bfloat16,
                    };
                    [
                        (
                            t.lora_a_key.clone(),
                            view(dtype, t.rank as i32, t.in_features as i32),
                        ),
                        (
                            t.lora_b_key.clone(),
                            view(dtype, t.out_features as i32, t.rank as i32),
                        ),
                    ]
                })
                .collect(),
        )
    }

    fn dense(item: &Item) -> Projection {
        Projection::Dense {
            weight: view(
                Dtype::Bfloat16,
                item.out_features as i32,
                item.in_features as i32,
            ),
            bias: None,
        }
    }

    #[cfg(feature = "model-inference-proof")]
    #[test]
    fn glimmer_training_primals_preserve_fp32_peft_orientation_for_every_target() {
        on_cpu(|| {
            let items = fixture();
            for i in [0, 51] {
                let mut factors = TrainingFactors::default();
                for t in items.iter().filter(|t| t.layer == i) {
                    let (r, n, k) = (t.rank as i32, t.out_features as i32, t.in_features as i32);
                    let a = view(Dtype::Float32, r, k);
                    let b = view(Dtype::Float32, n, r);
                    for (wrong_a, wrong_b) in [
                        (view(Dtype::Bfloat16, r, k), b.clone()),
                        (a.clone(), view(Dtype::Float16, n, r)),
                        (view(Dtype::Float32, r + 1, k), b.clone()),
                        (a.clone(), view(Dtype::Float32, n + 1, r)),
                    ] {
                        assert!(factors
                            .insert(i, t.projection, &wrong_a, &wrong_b, t.scale as f32)
                            .is_err());
                    }
                    factors
                        .insert(i, t.projection, &a, &b, t.scale as f32)
                        .unwrap();
                    let pair = &factors.layer[&key(t)];
                    assert_eq!(pair.a_t.shape(), [k, r]);
                    assert_eq!(pair.b_t.shape(), [r, n]);
                }
                let bindings = factors.bindings();
                for t in items.iter().filter(|t| t.layer == i) {
                    assert!(matches!(
                        bindings.bind(&key(t), dense(t)).unwrap(),
                        Projection::Adapted(_)
                    ));
                }
                bindings.finish().unwrap();
            }
        });
    }

    #[test]
    fn glimmer_all_eight_residuals_bind_again_on_each_staged_visit() {
        on_cpu(|| {
            let items = fixture();
            let factors = Bank {
                layers: read_layers(&bank(&items), &items).unwrap(),
                variant: Variant::Bf16,
                digest: "first".into(),
            };
            assert_eq!(
                items.iter().map(|t| t.projection).collect::<HashSet<_>>(),
                Target::ALL.into_iter().collect()
            );
            for i in [0, 1, 51, 0, 51] {
                let bindings = factors.for_layer(i).unwrap();
                for t in items.iter().filter(|t| t.layer == i) {
                    let base_key = key(t);
                    assert_eq!(
                        base_key,
                        t.lora_a_key
                            .strip_prefix("base_model.model.")
                            .unwrap()
                            .replace(".lora_A.", ".")
                    );
                    let Projection::Adapted(p) = bindings.bind(&base_key, dense(t)).unwrap() else {
                        panic!("target was skipped")
                    };
                    let [Residual::Lora { a, b, scale }] = p.adapters() else {
                        panic!("expected exactly one residual")
                    };
                    assert_eq!(a.shape(), [t.in_features as i32, t.rank as i32]);
                    assert_eq!(b.shape(), [t.rank as i32, t.out_features as i32]);
                    assert_eq!(*scale, t.scale as f32);
                    assert!(bindings.bind(&base_key, dense(t)).is_err());
                }
                assert!(matches!(
                    bindings.bind("lm_head.weight", dense(&items[0])).unwrap(),
                    Projection::Dense { .. }
                ));
                bindings.finish().unwrap();
            }
            let t = &items[0];
            assert!(factors.for_layer(t.layer).unwrap().finish().is_err());
            let mut other = factors.clone();
            other.digest = "second".into();
            assert_ne!(other.cache_identity(), factors.cache_identity());
            for variant in [Variant::MlxQ8, Variant::Int4] {
                other.variant = variant;
                assert!(other
                    .for_layer(t.layer)
                    .unwrap()
                    .bind(&key(t), dense(t))
                    .is_err());
            }
        });
    }

    #[test]
    fn glimmer_affine_binding_preserves_q8_and_refuses_other_packing() {
        use mlx_layers::llm_projection::QuantizedLinear;
        on_cpu(|| {
            let items = fixture();
            for t in items.iter().filter(|t| t.layer == items[0].layer) {
                let target = std::slice::from_ref(t);
                let factors = Bank {
                    layers: read_layers(&bank(target), target).unwrap(),
                    variant: Variant::MlxQ8,
                    digest: "q8".into(),
                };
                let (n, k) = (t.out_features as i32, t.in_features as i32);
                let packed = |group_size| {
                    Projection::Quantized(QuantizedLinear {
                        weight: view(Dtype::Uint32, n, k / 4),
                        scales: view(Dtype::Bfloat16, n, k / group_size),
                        biases: view(Dtype::Bfloat16, n, k / group_size),
                        bias: None,
                        group_size,
                        bits: 8,
                    })
                };
                let bindings = factors.for_layer(t.layer).unwrap();
                assert!(bindings.bind(&key(t), packed(64)).is_err());
                let retained = matches!(t.projection, Target::SelfAttnOProj | Target::MlpDownProj);
                let bound = if retained {
                    assert!(bindings.bind(&key(t), packed(32)).is_err());
                    bindings.bind(&key(t), dense(t)).unwrap()
                } else {
                    assert!(bindings.bind(&key(t), dense(t)).is_err());
                    bindings.bind(&key(t), packed(32)).unwrap()
                };
                assert_eq!(bound.is_quantized(), !retained);
                assert_eq!(bound.adapter_count(), 1);
                bindings.finish().unwrap();
            }
        });
    }

    #[test]
    fn narrow_glimmer_sources_keep_fp32_factor_shapes_and_pay_for_conversion() {
        on_cpu(|| {
            for dtype in [SafetensorsDType::F16, SafetensorsDType::BF16] {
                let mut items = fixture();
                for item in &mut items {
                    item.dtype = dtype;
                }
                let memory = Memory::checked(&items, 273_408, 16).unwrap();
                assert_eq!(memory.resident_bytes(), 546_816 + 16 * 16_384);
                assert_eq!(
                    memory.load_peak_bytes().unwrap(),
                    546_816 + 273_408 + 32 * 16_384
                );
                assert_eq!(memory.workspace_bytes(64).unwrap(), 818_196 * 64);
                let layers = read_layers(&bank(&items), &items).unwrap();
                for item in &items {
                    let pair = &layers[item.layer][&key(item)];
                    assert_eq!(
                        (pair.a_t.dtype(), pair.b_t.dtype()),
                        (Dtype::Float32, Dtype::Float32)
                    );
                    assert_eq!(
                        pair.a_t.shape(),
                        [item.in_features as i32, item.rank as i32]
                    );
                    assert_eq!(
                        pair.b_t.shape(),
                        [item.rank as i32, item.out_features as i32]
                    );
                }
            }
        });
    }

    #[test]
    fn glimmer_shard_checks_refuse_drift_between_open_and_materialization() {
        let dir = tempfile::tempdir().unwrap();
        let paths = [dir.path().join("first"), dir.path().join("second")];
        for p in &paths {
            std::fs::write(p, b"sealed").unwrap();
        }
        let seals = paths
            .each_ref()
            .map(|p| core_llm::SourceSeal::capture_identity(p).unwrap());
        check_shards(&seals, &paths).unwrap();
        assert!(check_shards(&seals[..1], &paths).is_err());
        std::fs::write(&paths[1], b"replaced before lazy read").unwrap();
        check_shards(&seals, &paths[..1]).unwrap();
        assert!(check_shards(&seals, &paths[1..]).is_err());
        assert!(check_shards(&seals, &paths).is_err());
    }

    #[test]
    fn glimmer_pair_reader_rejects_wrong_rank_width_dtype_or_unconsumed_tensor() {
        on_cpu(|| {
            let items = fixture();
            let weights = bank(&items);
            let mut bad = items.clone();
            bad[0].dtype = SafetensorsDType::BF16;
            assert!(read_layers(&weights, &bad).is_err());
            bad[0] = items[0].clone();
            bad[0].rank += 1;
            assert!(read_layers(&weights, &bad).is_err());
            bad[0] = items[0].clone();
            bad[0].in_features += 1;
            assert!(read_layers(&weights, &bad).is_err());
            assert!(read_layers(&bank(&items), &items[1..]).is_err());
        });
    }
}
