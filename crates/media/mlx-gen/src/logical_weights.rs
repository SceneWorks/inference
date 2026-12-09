//! MLX **mapped logical-weight reader** and the engine's **codec table** (epic 20398, sc-20634;
//! ComfyUI descriptor codecs sc-20385).
//!
//! The shared seam every MLX family provider reads imported checkpoints through:
//!
//! 1. the provider supplies its adapter-owned [`LogicalKeyMapping`] (the same `mapping_id` its
//!    registry adapter row declares);
//! 2. [`plan_logical_weights`] reads the safetensors **header** plus the (small) `.comfy_quant`
//!    descriptor payloads and compiles a [`LogicalWeightPlan`] against [`baseline_codec_registry`]
//!    — an unmapped key, a key collision, a stored format without a registered codec, a malformed
//!    descriptor, a missing/mis-shaped scale companion, or bad MXFP8 block geometry is a typed
//!    refusal naming the exact tensor, before any MLX array exists;
//! 3. [`read_logical_weights`] loads the planned tensors, renames each to its canonical logical
//!    key, runs the planned codec **per layer** (mixed checkpoints dispatch tensor-by-tensor), and
//!    returns a [`LogicalWeightReceipt`] whose resident bytes are measured from the decoded arrays.
//!
//! Codecs are registered **once** per platform catalog via [`register_checkpoint_codecs`]; the
//! registry rows and [`CODEC_IMPLEMENTATION_IDS`] are kept in lockstep by the catalog conformance
//! test, so a declared codec without an implementation (or vice versa) cannot ship.
//!
//! # fp8 files and MLX's loader
//!
//! MLX represents `F8_E4M3`, `F8_E5M2`, and `F8_E8M0` storage as lazy `U8` arrays.
//! The shared native safetensors reader preserves every payload bit and offset while retaining
//! bounded, deferred loading. The planned codec decodes that byte view on device: E4M3 through
//! MLX's `from_fp8`, E5M2 as the high byte of binary16, and E8M0 as `2^(byte - 127)`.
//! Scale application and the final bf16 cast remain the plan's codec responsibility.
//!
//! Native ConvRot projections retain signed codes and F32 scales. Other codec rows use their
//! declared dense fallback. Receipts measure both representations against the admitted plan.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use gen_core::checkpoint_codec::{
    CheckpointCodecRegistration, CodecResidencyPolicy, CodecResidencyReport, LogicalKeyMapping,
    LogicalReadMaterialization, LogicalTensorPlan, LogicalWeightPlan, LogicalWeightReceipt,
    ResidencyMode, ScalarScaleSource, TensorCodecSpec, WeightEncoding, DENSE_BF16_CODEC,
    DENSE_F16_CODEC, DENSE_F32_CODEC, FP8_E4M3_ROWWISE_CODEC, FP8_E4M3_SCALAR_CODEC,
    FP8_E5M2_SCALAR_CODEC, INT8_PER_ROW_CODEC, MXFP8_CODEC, NVFP4_CODEC,
};
use gen_core::checkpoint_facts::ExecutionRepresentation;
use gen_core::ProviderRegistryBuilder;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, Dtype};

use crate::weights::Weights;
use crate::{Error, Result};

/// The codec rows this engine implements and registers. Register through
/// [`register_checkpoint_codecs`]; never per family crate.
pub const BASELINE_CODECS: &[CheckpointCodecRegistration] =
    gen_core::checkpoint_codec::BASELINE_CHECKPOINT_CODECS;

/// The codec ids this engine has a decode implementation for. Must equal the ids of
/// [`BASELINE_CODECS`] (the catalog test proves it).
pub const CODEC_IMPLEMENTATION_IDS: &[&str] = &[
    DENSE_BF16_CODEC.codec_id,
    DENSE_F16_CODEC.codec_id,
    DENSE_F32_CODEC.codec_id,
    FP8_E4M3_SCALAR_CODEC.codec_id,
    FP8_E4M3_ROWWISE_CODEC.codec_id,
    FP8_E5M2_SCALAR_CODEC.codec_id,
    MXFP8_CODEC.codec_id,
    gen_core::convrot_int8::CODEC_ID,
    INT8_PER_ROW_CODEC.codec_id,
    NVFP4_CODEC.codec_id,
];

/// Register the engine's codec table exactly once into a platform catalog.
pub fn register_checkpoint_codecs(mut builder: ProviderRegistryBuilder) -> ProviderRegistryBuilder {
    for codec in BASELINE_CODECS {
        builder = builder.register_checkpoint_codec(*codec);
    }
    builder
}

/// The validated registry the loaders plan against.
pub use mlx_layers::source::{registry as baseline_codec_registry, MlxCodecResidency};

/// Header-plus-descriptors plan for one safetensors file under the given mapping. Refuses before
/// any array is created. Native row-scaled ConvRot projections are priced at stored width.
pub fn plan_logical_weights(
    path: &Path,
    mapping: &dyn LogicalKeyMapping,
) -> Result<LogicalWeightPlan> {
    Ok(gen_core::checkpoint_codec::plan_safetensors(
        path,
        mapping,
        baseline_codec_registry(),
        &MlxCodecResidency,
    )?)
}

/// How a read leaves its payloads.
pub enum LogicalReadMode<'a> {
    /// Evaluate every planned tensor through the supplied materializer and measure what each
    /// codec left resident. Providers apply their adapter-owned shape normalization inside the
    /// closure (a lossless reshape is part of the canonical logical form) and then run their
    /// pin-guarded `Weights::materialize`, so residency is measured on the final resident arrays.
    /// Dequantizing codecs additionally evaluate **per tensor** inside the read, so one
    /// projection's source codes/scales graph is released before the next is decoded (a 12.8 GB
    /// packed DiT never holds source and reconstruction fully resident together).
    Eager(&'a mut dyn FnMut(&mut Weights) -> Result<()>),
    /// Leave payloads lazy; block-window and bounded loaders consume them under their own pin
    /// guards. The receipt reports `Deferred` and no residency rows.
    Deferred,
}

/// The reader's output: logical-keyed weights plus the receipt.
pub struct LogicalWeights {
    pub weights: Weights,
    pub receipt: LogicalWeightReceipt,
}

/// Load exactly the planned tensors from `path`, rename them to their logical keys, decode each
/// through its planned codec, and (eagerly) measure residency.
///
/// The file's tensor set must equal the plan's physical key surface (weights **and** companions):
/// the plan was compiled from this file's header, so any difference means the source changed
/// between planning and reading and the read refuses instead of loading a different checkpoint.
pub fn read_logical_weights(
    path: &Path,
    plan: &LogicalWeightPlan,
    mode: LogicalReadMode<'_>,
) -> Result<LogicalWeights> {
    read_logical_weights_cancelable(path, plan, mode, &gen_core::CancelFlag::new())
}

/// Cancellation-aware counterpart of [`read_logical_weights`]: polls `cancel` before loading, at
/// every tensor decode boundary, and before materialization via
/// [`gen_core::weight_plan::BatchCancelGuard`] while letting `mlx_llm::load_progress::for_file`
/// remain the sole truthful `LoadActivity` emitter for actual disk reads (`WGT-2`, `WGT-5`).
pub fn read_logical_weights_cancelable(
    path: &Path,
    plan: &LogicalWeightPlan,
    mode: LogicalReadMode<'_>,
    cancel: &gen_core::CancelFlag,
) -> Result<LogicalWeights> {
    cancel.check_or(|| Error::Canceled)?;
    // Adapter-declared logical transforms (sc-21547) are a Candle-side capability today: this
    // reader removes each physical tensor from the map as it decodes, so a one-to-many entry would
    // find its source already taken. Refuse by name rather than fail as a missing tensor — a
    // transformed plan is not a plan this engine can honour, and silently reading only the first
    // output would hand the model a fused matrix under a split key's name.
    if let Some(transformed) = plan.tensors.iter().find(|tensor| {
        tensor.transform.is_some()
            && !(tensor.residency.mode == ResidencyMode::Packed
                && matches!(
                    tensor.codec,
                    TensorCodecSpec::ConvRotInt8 { .. }
                        | TensorCodecSpec::RowwiseFp8 { .. }
                        | TensorCodecSpec::ScalarFp8 { .. }
                        | TensorCodecSpec::Mxfp8 { .. }
                ))
    }) {
        return Err(Error::Msg(format!(
            "logical weight read of {}: logical key {:?} is a declared transform of physical \
             tensor {:?}, which this engine's reader does not implement; plan this checkpoint with \
             a mapping that declares no logical transforms",
            path.display(),
            transformed.logical_key,
            transformed.physical_key,
        )));
    }
    // This public reader also accepts externally constructed plans. Verify the execution
    // device and projection semantics before retaining any packed view from that plan.
    for row in plan
        .tensors
        .iter()
        .filter(|r| r.residency.mode == ResidencyMode::Packed)
    {
        let supported = BASELINE_CODECS
            .iter()
            .find(|c| c.codec_id == row.codec_id)
            .is_some_and(|codec| {
                MlxCodecResidency.residency_for_key(&row.logical_key, codec, &row.codec, &row.shape)
                    == ResidencyMode::Packed
            });
        if !supported {
            return Err(Error::Msg(format!("{}: {} has no Packed operator for this device and geometry; replan with a dense residency policy", row.physical_key, row.codec_id)));
        }
    }
    let mut guard = gen_core::weight_plan::BatchCancelGuard::new(cancel);
    guard.checkpoint_or(|| Error::Canceled)?;
    let mut physical = load_planned_file(path)?;
    guard.checkpoint_or(|| Error::Canceled)?;
    let mut on_disk: Vec<&str> = physical.keys().map(String::as_str).collect();
    on_disk.sort_unstable();
    let mut planned: Vec<&str> = plan.all_physical_keys().collect();
    planned.sort_unstable();
    planned.dedup();
    if on_disk != planned {
        let missing = planned
            .iter()
            .filter(|key| on_disk.binary_search(key).is_err())
            .count();
        let unplanned = on_disk
            .iter()
            .filter(|key| planned.binary_search(key).is_err())
            .count();
        return Err(Error::Msg(format!(
            "logical weight read of {}: tensor set changed since planning ({missing} planned \
             tensor(s) missing, {unplanned} unplanned tensor(s) present); refusing to load a \
             different checkpoint",
            path.display(),
        )));
    }

    let eager = matches!(mode, LogicalReadMode::Eager(_));
    let mut logical = Weights::empty();
    logical.source_reads =
        mlx_layers::source::SourceReads::new(Arc::new(plan.clone()), &[path.to_owned()]);
    for tensor in &plan.tensors {
        guard.checkpoint_or(|| Error::Canceled)?;
        let array = if tensor.transform.is_some() {
            physical.get(&tensor.physical_key).cloned()
        } else {
            physical.remove(&tensor.physical_key)
        }
        .ok_or_else(|| Error::MissingTensor(tensor.physical_key.clone()))?;
        if tensor.residency.mode == ResidencyMode::Packed
            && matches!(
                tensor.codec,
                TensorCodecSpec::ScalarFp8 { .. }
                    | TensorCodecSpec::Mxfp8 { .. }
                    | TensorCodecSpec::RowwiseFp8 { .. }
            )
        {
            let base = tensor
                .logical_key
                .strip_suffix(".weight")
                .or_else(|| tensor.logical_key.strip_suffix("_weight"))
                .ok_or_else(|| {
                    Error::Msg(format!(
                        "{}: packed projection requires a weight key",
                        tensor.logical_key
                    ))
                })?;
            let (mut fp8, scale, input) = bind_fp8(tensor, array, &physical)?;
            if let Some(obs) = logical.source_reads.get(&tensor.logical_key) {
                fp8.observe(obs)?;
            }
            if eager {
                fp8.materialize()?;
            }
            logical.insert_fp8(base, fp8, scale, input);
            guard.checkpoint_batch_or(tensor.source_bytes, || Error::Canceled)?;
            continue;
        }
        if let TensorCodecSpec::ConvRotInt8 { scale, geometry } = &tensor.codec {
            let scales = companion(tensor, &physical, scale)?;
            guard_dtype(tensor, &array, Dtype::Int8)?;
            guard_shape(
                tensor,
                &array,
                &[geometry.out_features, geometry.in_features],
            )?;
            guard_dtype(tensor, scales, Dtype::Float32)?;
            guard_shape(tensor, scales, &[geometry.out_features, 1])?;
            if tensor.residency.mode != ResidencyMode::Packed {
                return Err(Error::Msg(format!(
                    "{}: ConvRot requires packed residency",
                    tensor.logical_key
                )));
            }
            let base = tensor
                .logical_key
                .strip_suffix(".weight")
                .or_else(|| tensor.logical_key.strip_suffix("_weight"))
                .ok_or_else(|| {
                    Error::Msg(format!(
                        "{}: native projection must map to a weight",
                        tensor.logical_key
                    ))
                })?;
            let (codes, scales, layout) = if let Some(t) = &tensor.transform {
                let start = t.rows.start;
                let n = t.rows.len;
                if n == 0
                    || start > geometry.out_features
                    || n > geometry.out_features - start
                    || tensor.shape != [n, geometry.in_features]
                    || (t.half_swap && !n.is_multiple_of(2))
                {
                    return Err(Error::Msg(format!(
                        "{}: invalid ConvRot row transform",
                        tensor.logical_key
                    )));
                }
                let slice = |x: &Array| -> Result<Array> {
                    let rows = x.index((start as i32..(start + n) as i32, ..));
                    if t.half_swap {
                        let half = n as i32 / 2;
                        Ok(mlx_rs::ops::concatenate_axis(
                            &[rows.index((half.., ..)), rows.index((..half, ..))],
                            0,
                        )?)
                    } else {
                        Ok(rows)
                    }
                };
                (
                    slice(&array)?,
                    slice(scales)?,
                    gen_core::convrot_int8::ConvRotInt8::from_geometry(
                        geometry.rotation_group,
                        &[n, geometry.in_features],
                        &[n, 1],
                    )
                    .map_err(Error::Msg)?,
                )
            } else {
                (array, scales.clone(), *geometry)
            };
            if let Some(obs) = logical.source_reads.get(&tensor.logical_key) {
                obs.bind(&codes, &scales, None)?;
            }
            if eager {
                codes.eval()?;
                scales.eval()?;
            }
            logical.insert_convrot(base, layout, codes, scales);
            guard.checkpoint_batch_or(tensor.source_bytes, || Error::Canceled)?;
            continue;
        }
        let decoded = decode(tensor, array, &physical)?;
        if eager && !matches!(tensor.codec, TensorCodecSpec::Dense) {
            // MLX is lazy: materialize dequantizing projections one by one so the eager resident
            // load never retains a graph edge to every removed source code/scale buffer (which
            // would keep both the packed source and the dense reconstruction alive at once).
            decoded.eval()?;
        }
        logical.insert(tensor.logical_key.clone(), decoded);
        guard.checkpoint_batch_or(tensor.source_bytes, || Error::Canceled)?;
    }
    drop(physical);

    guard.checkpoint_or(|| Error::Canceled)?;
    let materialization = match mode {
        LogicalReadMode::Eager(materialize) => {
            materialize(&mut logical)?;
            guard.checkpoint_or(|| Error::Canceled)?;
            LogicalReadMaterialization::Materialized
        }
        LogicalReadMode::Deferred => LogicalReadMaterialization::Deferred,
    };
    guard.commit();
    let residency = match materialization {
        LogicalReadMaterialization::Materialized => measure_residency(plan, &logical)?,
        // MLX reads are all-or-nothing at this seam: `Partial` (a candle block-streamed state,
        // sc-11045 fix round) is never produced here, and would carry no measured rows if it were.
        LogicalReadMaterialization::Partial | LogicalReadMaterialization::Deferred => Vec::new(),
    };
    Ok(LogicalWeights {
        weights: logical,
        receipt: LogicalWeightReceipt {
            mapping_id: plan.mapping_id,
            tensor_count: plan.tensors.len(),
            source_bytes: plan.source_bytes,
            materialization,
            residency,
            demotions: Vec::new(),
        },
    })
}

// =================================================================================================
// Per-layer codec decode (MLX ops; lazy until the caller evaluates).
// =================================================================================================

fn bind_fp8(
    t: &LogicalTensorPlan,
    mut codes: Array,
    physical: &HashMap<String, Array>,
) -> Result<(mlx_layers::fp8::Fp8Linear, bool, bool)> {
    use gen_core::comfy_quant::ComfyQuantFormat;
    if let Some(refusal) = t.undeclared_padded_storage_refusal() {
        return Err(Error::Msg(refusal));
    }
    guard_dtype(t, &codes, Dtype::Uint8)?;
    let (format, mut sw, sx) = match &t.codec {
        TensorCodecSpec::ScalarFp8 {
            scale, input_scale, ..
        } => {
            let sw = match scale {
                ScalarScaleSource::Unit => None,
                ScalarScaleSource::Companion { physical_key } => {
                    Some(companion(t, physical, physical_key)?.clone())
                }
            };
            let sx = input_scale
                .as_ref()
                .map(|key| companion(t, physical, key).cloned())
                .transpose()?;
            let encoding = match t.encoding {
                WeightEncoding::Fp8E4M3 => ComfyQuantFormat::Float8E4M3Fn,
                WeightEncoding::Fp8E5M2 => ComfyQuantFormat::Float8E5M2,
                _ => return Err("invalid scalar FP8 storage".into()),
            };
            (encoding, sw, sx)
        }
        TensorCodecSpec::RowwiseFp8 { scale } => {
            let scales = companion(t, physical, scale)?.clone();
            guard_shape(t, &scales, &[codes.shape()[0] as usize])?;
            guard_dtype(t, &scales, Dtype::Float32)?;
            (ComfyQuantFormat::Fp8Rowwise, Some(scales), None)
        }
        TensorCodecSpec::Mxfp8 {
            scale,
            stored_shape,
            ..
        } => {
            guard_shape(t, &codes, stored_shape)?;
            let scales = companion(t, physical, scale)?.clone();
            let grid = gen_core::mxfp8_scale_shape(*stored_shape);
            guard_shape(t, &scales, &grid)?;
            (ComfyQuantFormat::Mxfp8, Some(scales), None)
        }
        _ => unreachable!(),
    };
    if let Some(tx) = &t.transform {
        let start = tx.rows.start;
        let len = tx.rows.len;
        if len == 0
            || start > codes.shape()[0] as usize
            || len > codes.shape()[0] as usize - start
            || (tx.half_swap && !len.is_multiple_of(2))
        {
            return Err("invalid packed FP8 output row transform".into());
        }
        let rows = |a: &Array, lo: usize, hi: usize, swap: bool| -> Result<Array> {
            let view = a.index(lo as i32..hi as i32);
            if !swap {
                return Ok(view);
            }
            let h = ((hi - lo) / 2) as i32;
            Ok(mlx_rs::ops::concatenate_axis(
                &[&view.index(h..), &view.index(..h)],
                0,
            )?)
        };
        codes = rows(&codes, start, start + len, tx.half_swap)?;
        if format == ComfyQuantFormat::Fp8Rowwise {
            let scale = sw.as_ref().expect("validated FP8 row scales");
            sw = Some(rows(scale, start, start + len, tx.half_swap)?);
        }
        if format == ComfyQuantFormat::Mxfp8 {
            if tx.half_swap || !start.is_multiple_of(128) || !len.is_multiple_of(128) {
                return Err(
                    "MXFP8 row transform must preserve complete 128-row scale atoms".into(),
                );
            }
            let scale = sw.as_ref().expect("validated MXFP8 scale");
            sw = Some(rows(scale, start, start + len, false)?);
        }
    }
    let has_scale = sw.is_some();
    let has_input = sx.is_some();
    let fp8 = mlx_layers::fp8::Fp8Linear::from_source(
        format,
        codes,
        sw,
        sx,
        &t.shape,
        None,
        t.codec.full_precision_matrix_mult(),
    )?;
    Ok((fp8, has_scale, has_input))
}

fn guard_shape(tensor: &LogicalTensorPlan, array: &Array, expected: &[usize]) -> Result<()> {
    let expected: Vec<i32> = expected.iter().map(|dim| *dim as i32).collect();
    if array.shape() != expected {
        return Err(Error::Msg(format!(
            "codec {}: tensor {:?} was planned with stored shape {expected:?} but the backend \
             loaded shape {:?}; the file changed between planning and reading",
            tensor.codec_id,
            tensor.physical_key,
            array.shape()
        )));
    }
    Ok(())
}

fn guard_dtype(tensor: &LogicalTensorPlan, array: &Array, expected: Dtype) -> Result<()> {
    if array.dtype() != expected {
        return Err(Error::Msg(format!(
            "codec {}: tensor {:?} was planned as {} but the backend loaded {:?}",
            tensor.codec_id,
            tensor.physical_key,
            tensor.encoding.label(),
            array.dtype()
        )));
    }
    Ok(())
}

fn companion<'a>(
    tensor: &LogicalTensorPlan,
    physical: &'a HashMap<String, Array>,
    key: &str,
) -> Result<&'a Array> {
    physical.get(key).ok_or_else(|| {
        Error::Msg(format!(
            "codec {}: tensor {:?} planned companion {key:?} which the loaded file no longer \
             carries",
            tensor.codec_id, tensor.physical_key
        ))
    })
}

/// Decode E4M3FN bytes (`U8` view) to f32 via MLX's byte-accurate converter — with one repair:
/// MLX's `from_fp8` reads the two all-ones codes `0x7F`/`0xFF` as ±480 (a NaN-free extension of
/// the format), while OCP E4M3**FN** (and `torch.float8_e4m3fn`, the producer of these files)
/// defines them as NaN. A corrupted payload must surface as NaN, not as a plausible ±480 weight,
/// so those two codes are substituted explicitly. Pinned by the 256-code cross-check test against
/// `gen_core::fp8_e4m3fn_to_f32`.
fn e4m3_bytes_to_f32(codes: &Array) -> Result<Array> {
    mlx_layers::fp8::decoded_codes(codes, gen_core::comfy_quant::ComfyQuantFormat::Float8E4M3Fn)
}

/// Decode E5M2 bytes (`U8` view) to f32: E5M2 is IEEE binary16 truncated to its top byte, so
/// `u16(byte) << 8` reinterpreted as f16 is the exact value (inf/NaN codes included).
fn e5m2_bytes_to_f32(codes: &Array) -> Result<Array> {
    mlx_layers::fp8::decoded_codes(codes, gen_core::comfy_quant::ComfyQuantFormat::Float8E5M2)
}

/// Decode E8M0 shared-exponent bytes (`U8` view) to f32: `2^(byte − 127)` = `u32(byte) << 23`
/// reinterpreted as f32, with the spec's byte-0 reading (`2^-127`) substituted where the shifted
/// form would read `0.0` — the same semantics as `gen_core::comfy_quant::e8m0_to_f32`.
fn e8m0_bytes_to_f32(codes: &Array) -> Result<Array> {
    let shifted = mlx_rs::ops::multiply(
        &codes.as_dtype(Dtype::Uint32)?,
        Array::from_slice(&[1_u32 << 23], &[]),
    )?;
    let scales = shifted.view_dtype(Dtype::Float32)?;
    let zero_code = mlx_rs::ops::eq(codes, Array::from_slice(&[0_u8], &[]))?;
    let scales = mlx_rs::ops::r#where(
        &zero_code,
        Array::from_f32(f32::from_bits(0x0040_0000)),
        &scales,
    )?;
    // Code 255 is NaN per the spec; the shifted form reads +inf (exponent 255, mantissa 0).
    let nan_code = mlx_rs::ops::eq(codes, Array::from_slice(&[0xFF_u8], &[]))?;
    Ok(mlx_rs::ops::r#where(
        &nan_code,
        Array::from_f32(f32::NAN),
        &scales,
    )?)
}

/// Un-swizzle a cuBLAS 128×4-tiled MXFP8 block-scale buffer back to `[rows, blocks]` row-major —
/// the exact inverse of `comfy_kitchen.float_utils.to_blocked`, as MLX reshapes/transposes.
fn unswizzle_block_scales(scales: &Array, rows: i32, blocks: i32) -> Result<Array> {
    let padded_rows = (rows + 127) / 128 * 128;
    let padded_cols = (blocks + 3) / 4 * 4;
    let row_tiles = padded_rows / 128;
    let col_tiles = padded_cols / 4;
    // to_blocked: view(rt, 128, ct, 4) → permute(0, 2, 1, 3) → reshape(-1, 4, 32, 4)
    //             → transpose(1, 2) → flatten. Invert step by step.
    let step1 = scales.reshape(&[row_tiles * col_tiles, 32, 4, 4])?;
    let step2 = step1.transpose_axes(&[0, 2, 1, 3])?; // (n, 4, 32, 4)
    let step3 = step2.reshape(&[row_tiles, col_tiles, 128, 4])?;
    let step4 = step3.transpose_axes(&[0, 2, 1, 3])?; // (rt, 128, ct, 4)
    let unblocked = step4.reshape(&[padded_rows, padded_cols])?;
    Ok(unblocked.index((..rows, ..blocks)))
}

/// Run the planned codec on one array — the per-layer dispatch. Dense codecs are byte-preserving:
/// each asserts the backend decoded exactly the stored dtype it planned for and returns the array
/// untouched, so no cast or substitution can hide inside it. Quantized codecs receive the raw `U8`
/// (fp8) or `I8` byte view and decode in f32 with the planned scales, casting once to the codec's
/// resident bf16.
fn decode(
    tensor: &LogicalTensorPlan,
    array: Array,
    physical: &HashMap<String, Array>,
) -> Result<Array> {
    // A block-padded row (MXFP8/NVFP4) whose adapter declared no logical shape would decode its
    // PADDING as weights — see [`LogicalTensorPlan::undeclared_padded_storage`]. Planning such a
    // file stays legal (the padded grid is a conservative pricing over-estimate, and the
    // memory-strategy paths that compile a plan for admission never materialize a tensor);
    // materializing it is not.
    if let Some(refusal) = tensor.undeclared_padded_storage_refusal() {
        return Err(Error::Msg(refusal));
    }
    // Rank floor for the arms below that index the logical shape positionally (`tensor.shape[0]` /
    // `tensor.shape[1]` in the MXFP8, NVFP4 and int8-per-row arms) — see
    // [`LogicalTensorPlan::matrix_rank_refusal`]. Checked before the per-arm `guard_shape` so a
    // wrong-rank plan is diagnosed as the rank defect it is rather than as a stored-shape drift, and
    // before any indexing so it refuses by name instead of panicking out of bounds. The refusal text
    // is gen-core's, so this engine and candle-gen refuse the same plan with the same diagnosis.
    if let Some(refusal) = tensor.matrix_rank_refusal() {
        return Err(Error::Msg(refusal));
    }
    // Packed operators are bound by the caller. Only dense decode arms can reach this point.
    if tensor.residency.mode != ResidencyMode::Dense {
        return Err(Error::Msg(format!(
            "codec {}: tensor {:?} was planned with {:?} residency ({} stored bytes), but this \
             codec uses a dense resident form on this engine; replan with a dense residency \
             policy instead of silently materializing the dense reconstruction where the plan \
             priced the stored packing",
            tensor.codec_id,
            tensor.physical_key,
            tensor.residency.mode,
            tensor.residency.resident_bytes
        )));
    }
    match &tensor.codec {
        TensorCodecSpec::WeightOnly { .. } => Err(Error::Msg(
            "publisher weight-only operator unavailable on MLX".into(),
        )),
        TensorCodecSpec::ConvRotInt8 { .. } => Err(Error::Msg(
            "ConvRot operands cannot be decoded into a dense tensor".into(),
        )),
        TensorCodecSpec::Dense => {
            let expected = match tensor.codec_id {
                id if id == DENSE_BF16_CODEC.codec_id => Dtype::Bfloat16,
                id if id == DENSE_F16_CODEC.codec_id => Dtype::Float16,
                id if id == DENSE_F32_CODEC.codec_id => Dtype::Float32,
                other => {
                    return Err(Error::Msg(format!(
                        "codec {other:?} is registered but this engine has no dense implementation \
                         for it (tensor {:?})",
                        tensor.physical_key
                    )))
                }
            };
            // Shape before dtype: planning and reading are two separate opens of the file, so a
            // same-key same-dtype tensor whose SHAPE changed in between would otherwise decode
            // silently and be handed to a model expecting the planned geometry.
            guard_shape(tensor, &array, &tensor.shape)?;
            guard_dtype(tensor, &array, expected)?;
            Ok(array)
        }
        TensorCodecSpec::RowwiseFp8 { scale } => {
            guard_shape(tensor, &array, &tensor.shape)?;
            let scales = companion(tensor, physical, scale)?;
            guard_shape(tensor, scales, &[tensor.shape[0]])?;
            guard_dtype(tensor, scales, Dtype::Float32)?;
            guard_dtype(tensor, &array, Dtype::Uint8)?;
            Ok(
                mlx_rs::ops::multiply(e4m3_bytes_to_f32(&array)?, scales.reshape(&[-1, 1])?)?
                    .as_dtype(Dtype::Bfloat16)?,
            )
        }
        TensorCodecSpec::ScalarFp8 { scale, .. } => {
            // fp8 arrives as the U8 byte view (MLX has no fp8 dtype; the loader re-presents it).
            guard_shape(tensor, &array, &tensor.shape)?;
            guard_dtype(tensor, &array, Dtype::Uint8)?;
            let values = match tensor.encoding {
                WeightEncoding::Fp8E4M3 => e4m3_bytes_to_f32(&array)?,
                WeightEncoding::Fp8E5M2 => e5m2_bytes_to_f32(&array)?,
                other => {
                    return Err(Error::Msg(format!(
                        "codec {}: tensor {:?} planned scalar-fp8 decode for non-fp8 encoding {}",
                        tensor.codec_id,
                        tensor.physical_key,
                        other.label()
                    )))
                }
            };
            let scaled = match scale {
                ScalarScaleSource::Unit => values,
                ScalarScaleSource::Companion { physical_key } => {
                    let scale = companion(tensor, physical, physical_key)?;
                    if scale.dtype() != Dtype::Float32 {
                        return Err(Error::Msg(format!(
                            "codec {}: companion {:?} must load as F32, got {:?}",
                            tensor.codec_id,
                            physical_key,
                            scale.dtype()
                        )));
                    }
                    // Scalar-fp8 means ONE per-tensor scale. Without this check a companion of any
                    // broadcastable shape multiplies through silently: a `[cols]` scale broadcasts
                    // across rows and a `[rows, 1]` one across columns, so a per-row or per-column
                    // convention mis-read as scalar-fp8 would decode to plausible-looking but wrong
                    // weights rather than refusing. `size()` (not the shape) is the right test —
                    // `[]`, `[1]` and `[1, 1]` are all the one scalar this codec means.
                    if scale.size() != 1 {
                        return Err(Error::Msg(format!(
                            "codec {}: companion {:?} must load as ONE F32 scalar (scalar-fp8 is a \
                             per-tensor scale), got shape {:?} with {} elements; a broadcastable \
                             multi-element scale is a different convention, not this codec",
                            tensor.codec_id,
                            physical_key,
                            scale.shape(),
                            scale.size()
                        )));
                    }
                    mlx_rs::ops::multiply(&values, scale)?
                }
            };
            Ok(scaled.as_dtype(Dtype::Bfloat16)?)
        }
        TensorCodecSpec::Mxfp8 {
            scale,
            stored_shape,
            ..
        } => {
            guard_shape(tensor, &array, stored_shape)?;
            guard_dtype(tensor, &array, Dtype::Uint8)?;
            let scales = companion(tensor, physical, scale)?;
            if scales.dtype() != Dtype::Uint8 {
                return Err(Error::Msg(format!(
                    "codec {}: companion {scale:?} must load as U8 E8M0 bytes, got {:?}",
                    tensor.codec_id,
                    scales.dtype()
                )));
            }
            let rows = stored_shape[0] as i32;
            let cols = stored_shape[1] as i32;
            let blocks = cols / gen_core::MXFP8_BLOCK as i32;
            let block = gen_core::MXFP8_BLOCK as i32;
            let values = e4m3_bytes_to_f32(&array)?.reshape(&[rows, blocks, block])?;
            let block_scales = e8m0_bytes_to_f32(&unswizzle_block_scales(scales, rows, blocks)?)?
                .reshape(&[rows, blocks, 1])?;
            let dense = mlx_rs::ops::multiply(&values, &block_scales)?.reshape(&[rows, cols])?;
            let logical = dense.index((..tensor.shape[0] as i32, ..tensor.shape[1] as i32));
            Ok(logical.as_dtype(Dtype::Bfloat16)?)
        }
        TensorCodecSpec::Nvfp4 {
            block_scale,
            global_scale,
            stored_shape,
            ..
        } => {
            // NVFP4 is decoded on the host through the gen-core reference: MLX has no 4-bit
            // element type to view the packed nibbles as, so the same reference decode both
            // backends share is the honest single implementation rather than a second
            // bit-twiddling path that could drift from it.
            let packed_shape = [stored_shape[0], stored_shape[1] / 2];
            guard_shape(tensor, &array, &packed_shape)?;
            guard_dtype(tensor, &array, Dtype::Uint8)?;
            let scales = companion(tensor, physical, block_scale)?;
            if scales.dtype() != Dtype::Uint8 {
                return Err(Error::Msg(format!(
                    "codec {}: companion {block_scale:?} must load as U8 E4M3 block-scale bytes, \
                     got {:?}",
                    tensor.codec_id,
                    scales.dtype()
                )));
            }
            let global = companion(tensor, physical, global_scale)?;
            if global.dtype() != Dtype::Float32 || global.size() != 1 {
                return Err(Error::Msg(format!(
                    "codec {}: companion {global_scale:?} must load as one F32 scalar, got {:?} \
                     with {} elements",
                    tensor.codec_id,
                    global.dtype(),
                    global.size()
                )));
            }
            let mut values = Vec::new();
            gen_core::decode_nvfp4(
                array.as_slice::<u8>(),
                scales.as_slice::<u8>(),
                global.as_slice::<f32>()[0],
                *stored_shape,
                [tensor.shape[0], tensor.shape[1]],
                &mut values,
            )
            .map_err(|error| {
                Error::Msg(format!(
                    "codec {}: tensor {:?}: {error}",
                    tensor.codec_id, tensor.physical_key
                ))
            })?;
            let dense =
                Array::from_slice(&values, &[tensor.shape[0] as i32, tensor.shape[1] as i32]);
            Ok(dense.as_dtype(Dtype::Bfloat16)?)
        }
        TensorCodecSpec::Int8PerRow { scale, .. } => {
            guard_shape(tensor, &array, &tensor.shape)?;
            guard_dtype(tensor, &array, Dtype::Int8)?;
            let rows = tensor.shape[0] as i32;
            let scale = companion(tensor, physical, scale)?;
            if scale.dtype() != Dtype::Float32 {
                return Err(Error::Msg(format!(
                    "codec {}: companion must load as F32, got {:?}",
                    tensor.codec_id,
                    scale.dtype()
                )));
            }
            // [rows] / [rows, 1] / scalar (single row) → [rows, 1] for the broadcast; the plan
            // validated the stored scale shape against the row count.
            let scale = scale.reshape(&[rows, 1])?;
            let dense = mlx_rs::ops::multiply(&array.as_dtype(Dtype::Float32)?, &scale)?;
            Ok(dense.as_dtype(Dtype::Bfloat16)?)
        }
    }
}

/// Resident bytes per codec, measured from the decoded arrays (dtype × shape after decode), not
/// from the header. Companion source bytes are attributed to their owner's codec row so a codec's
/// `source_bytes` covers everything it consumed.
fn measure_residency(
    plan: &LogicalWeightPlan,
    logical: &Weights,
) -> Result<Vec<CodecResidencyReport>> {
    let mut by_codec: BTreeMap<(&'static str, ExecutionRepresentation), CodecResidencyReport> =
        BTreeMap::new();
    let mut codec_by_owner: BTreeMap<&str, (&'static str, ExecutionRepresentation)> =
        BTreeMap::new();
    // A transformed tensor contributes one plan entry per logical output, all naming the same
    // physical key (sc-21547), and exactly one of them carries `source_bytes` while its siblings
    // carry zero — the plan compiler's convention. So a plain sum totals the file once, and
    // de-duplicating by physical key here would be wrong: `plan.tensors` is sorted by logical key,
    // so the byte-carrying output is not generally the first sighting of a fused key. Tensor
    // counts and resident bytes stay per-logical: each output is separately decoded and separately
    // occupies memory.
    for tensor in &plan.tensors {
        let native = tensor
            .logical_key
            .strip_suffix(".weight")
            .is_some_and(|base| {
                logical.planned_fp8(base).is_some() || logical.planned_convrot(base).is_some()
            });
        let representation = if native {
            ExecutionRepresentation::NativePacked
        } else {
            ExecutionRepresentation::DenseFallback
        };
        let row_key = (tensor.codec_id, representation);
        codec_by_owner.insert(tensor.physical_key.as_str(), row_key);
        let array = logical.require(&tensor.logical_key)?;
        logical
            .source_reads
            .materialized(&tensor.logical_key, array)?;
        let scale_bytes = if matches!(tensor.codec, TensorCodecSpec::ConvRotInt8 { .. }) {
            let base = tensor
                .logical_key
                .strip_suffix(".weight")
                .ok_or_else(|| Error::Msg("ConvRot projection key must end in .weight".into()))?;
            logical.require(&format!("{base}.weight_scale"))?.nbytes()
        } else {
            0
        };
        let scale_bytes = if let Some(base) = tensor
            .logical_key
            .strip_suffix(".weight")
            .filter(|base| logical.planned_fp8(base).is_some())
        {
            [".weight_scale", ".input_scale"]
                .into_iter()
                .filter_map(|suffix| logical.peek(&format!("{base}{suffix}")))
                .map(|a| a.nbytes())
                .sum()
        } else {
            scale_bytes
        };
        let resident_bytes = u64::try_from(array.nbytes() + scale_bytes).map_err(|_| {
            Error::Msg(format!(
                "tensor {:?} resident size overflows u64",
                tensor.logical_key
            ))
        })?;
        let report = by_codec.entry(row_key).or_insert(CodecResidencyReport {
            codec_id: tensor.codec_id,
            representation,
            tensor_count: 0,
            source_bytes: 0,
            resident_bytes: 0,
        });
        report.tensor_count += 1;
        report.source_bytes = report.source_bytes.saturating_add(tensor.source_bytes);
        report.resident_bytes = report.resident_bytes.saturating_add(resident_bytes);
    }
    for companion in &plan.companions {
        let Some(row_key) = codec_by_owner.get(companion.owner_physical_key.as_str()) else {
            continue;
        };
        // Native scales were measured alongside their codes. Other decoders consume their
        // companions and cannot claim resident bytes for them.
        let (codec_id, representation) = row_key;
        if companion.resident_bytes != 0 && *representation != ExecutionRepresentation::NativePacked
        {
            return Err(Error::Msg(format!(
                "companion {:?} (codec {codec_id}) was planned to retain {} resident bytes, but \
                 this backend decodes every codec through its dense fallback and measures no \
                 retained companion; replan with a dense residency policy, or teach \
                 `measure_residency` to measure the retained form",
                companion.physical_key, companion.resident_bytes
            )));
        }
        if let Some(report) = by_codec.get_mut(row_key) {
            report.source_bytes = report.source_bytes.saturating_add(companion.source_bytes);
        }
    }
    Ok(by_codec.into_values().collect())
}

/// Whether a stored encoding (undescribed) has a registered codec on this engine.
pub fn encoding_is_supported(encoding: WeightEncoding) -> bool {
    baseline_codec_registry().for_encoding(encoding).is_some()
}

/// All storage dtypes use the same lazy native reader, including FP8 raw-byte views.
fn load_planned_file(path: &Path) -> Result<HashMap<String, Array>> {
    // Keep the shared contiguous/full-coverage validation: native MLX alone accepts overlapping
    // or gapped ranges. This is a header read, never crediting the untouched tensor payload.
    gen_core::safetensors_file_tensor_locations(path)?;
    let (arrays, _) = crate::weights::load_safetensors_on_cpu(path)?;
    #[cfg(feature = "model-inference-proof")]
    gen_core::model_input_proof::record_reader_paths(
        "mlx-gen::logical_weights::load_planned_file",
        gen_core::model_input_proof::InputRole::ModelWeights,
        &[path],
    );
    Ok(arrays)
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::path::Path;

    /// Write a minimal safetensors file from `(name, dtype, shape, little-endian payload)` rows.
    pub(crate) fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) {
        let mut header_entries = Vec::new();
        let mut body = Vec::new();
        for (name, dtype, shape, payload) in tensors {
            let start = body.len();
            body.extend_from_slice(payload);
            let end = body.len();
            header_entries.push(format!(
                "{:?}:{{\"dtype\":{:?},\"shape\":{:?},\"data_offsets\":[{start},{end}]}}",
                name, dtype, shape
            ));
        }
        let mut header = format!("{{{}}}", header_entries.join(",")).into_bytes();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut file = Vec::with_capacity(8 + header.len() + body.len());
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(&header);
        file.extend_from_slice(&body);
        std::fs::write(path, file).expect("write safetensors fixture");
    }

    pub(crate) fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }
}

#[cfg(test)]
mod fp8_metal_proof;

#[cfg(test)]
mod tests {
    use super::test_support::{bf16_bytes, write_safetensors};
    use super::*;
    use gen_core::checkpoint_codec::{
        CompanionRole, CompanionTensorPlan, PlannedResidency, ResidencyMode,
    };

    #[test]
    fn architecture_crops_raw_mxfp8_at_normal_constructor_and_refuses_descriptor_conflicts() {
        let dir = fixture_dir();
        for (name, desc, conflicting) in [
            ("implicit", br#"{"format":"mxfp8"}"#.as_slice(), false),
            (
                "explicit",
                br#"{"format":"mxfp8","orig_shape":[6,41]}"#.as_slice(),
                true,
            ),
        ] {
            let path = dir.path().join(format!("{name}.safetensors"));
            write_safetensors(
                &path,
                &[
                    ("model.q.weight", "F8_E4M3", &[32, 64], vec![0x38; 32 * 64]),
                    ("model.q.weight_scale", "U8", &[128, 4], vec![127; 128 * 4]),
                    ("model.q.comfy_quant", "U8", &[desc.len()], desc.to_vec()),
                ],
            );
            let mut w = Weights::from_file(&path).unwrap();
            if conflicting {
                assert!(w.declare_projection_shape("model.q", [5, 40]).is_err());
            } else {
                w.declare_projection_shape("model.q", [5, 40]).unwrap();
                if crate::metal_available() {
                    let p = w.source_projection("model.q.weight").unwrap().unwrap();
                    assert_eq!(p.shape(), [5, 40]);
                    assert_eq!(p.operands()[0].1.shape(), [32, 64]);
                } else {
                    assert_eq!(w.require("model.q.weight").unwrap().shape(), [5, 40]);
                }
                assert!(w.declare_projection_shape("model.q", [5, 65]).is_err());
            }
        }
    }

    /// File I/O only: preserve all FP8 storage bits and ordinary tensors without decoding.
    #[test]
    fn shared_lazy_reader_preserves_fp8_storage_bytes_and_mixed_dtypes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mixed.safetensors");
        write_safetensors(
            &path,
            &[
                ("e4m3", "F8_E4M3", &[4], vec![0, 128, 127, 255]),
                ("e5m2", "F8_E5M2", &[4], vec![1, 129, 126, 254]),
                ("e8m0", "F8_E8M0", &[4], vec![2, 130, 125, 253]),
                ("ordinary", "U16", &[2], vec![1, 0, 255, 0]),
            ],
        );
        let arrays = load_planned_file(&path).unwrap();
        mlx_rs::transforms::eval_pending_loads(arrays.values()).unwrap();
        for (key, expected) in [
            ("e4m3", [0, 128, 127, 255]),
            ("e5m2", [1, 129, 126, 254]),
            ("e8m0", [2, 130, 125, 253]),
        ] {
            let array = &arrays[key];
            assert_eq!(array.dtype(), Dtype::Uint8);
            assert_eq!(array.shape(), &[4]);
            assert_eq!(array.as_slice::<u8>(), &expected);
        }
        assert_eq!(arrays["ordinary"].dtype(), Dtype::Uint16);
        assert_eq!(arrays["ordinary"].shape(), &[2]);
        assert_eq!(arrays["ordinary"].as_slice::<u16>(), &[1, 255]);
        // Preserve the old logical-reader refusal even though native MLX accepts these ranges.
        let invalid = dir.path().join("overlap.safetensors");
        let header = br#"{"a":{"dtype":"F8_E5M2","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"F8_E5M2","shape":[1],"data_offsets":[0,1]}}"#;
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header);
        file.extend_from_slice(&[1, 2]);
        std::fs::write(&invalid, file).unwrap();
        assert!(load_planned_file(&invalid).is_err());
    }

    // These reference-decode fixtures specifically exercise the announced dense representation.
    // Native source/direct-constructor tests use the production residency policy.
    fn plan_logical_weights(
        path: &Path,
        mapping: &dyn LogicalKeyMapping,
    ) -> Result<LogicalWeightPlan> {
        Ok(gen_core::checkpoint_codec::plan_safetensors(
            path,
            mapping,
            baseline_codec_registry(),
            &gen_core::checkpoint_codec::DenseResidencyPolicy,
        )?)
    }
    struct StripModel;

    impl LogicalKeyMapping for StripModel {
        fn mapping_id(&self) -> &'static str {
            "strip-model-test"
        }
        fn logical_key(&self, physical_key: &str) -> Option<String> {
            physical_key.strip_prefix("model.").map(str::to_owned)
        }
    }

    /// [`StripModel`] that also **declares** the true logical shape of ONE key.
    ///
    /// A block-padded codec row (MXFP8/NVFP4) is only materializable when the adapter states the
    /// layer's true geometry — otherwise the plan can do nothing but carry the padded stored grid
    /// forward, and decoding it would promote padding to weights (`gen_core` refuses by name,
    /// identically on both engines). The fixtures using this build their padded layer at exactly
    /// the grid declared here, so the declaration is a true statement about the layer.
    struct StripModelDeclaring(&'static str, Vec<usize>);

    impl LogicalKeyMapping for StripModelDeclaring {
        fn mapping_id(&self) -> &'static str {
            "strip-model-declaring-test"
        }
        fn logical_key(&self, physical_key: &str) -> Option<String> {
            physical_key.strip_prefix("model.").map(str::to_owned)
        }
        fn logical_shape(&self, logical_key: &str) -> Option<Vec<usize>> {
            (logical_key == self.0).then(|| self.1.clone())
        }
    }

    fn fixture_dir() -> tempfile::TempDir {
        tempfile::Builder::new()
            .prefix(&format!("logical-weights-{}-", std::process::id()))
            .tempdir()
            .expect("fixture dir")
    }

    /// bf16 value of `x` (round-to-nearest-even) — the reference resident form after an
    /// exactly-rounded f32 computation.
    fn to_bf16(x: f32) -> f32 {
        if x.is_nan() {
            return x;
        }
        let bits = x.to_bits();
        let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000;
        f32::from_bits(rounded)
    }

    fn as_f32(weights: &Weights, key: &str) -> Vec<f32> {
        crate::weights::to_f32(weights.require(key).unwrap())
            .unwrap()
            .as_slice::<f32>()
            .to_vec()
    }

    fn eager_read(path: &Path, plan: &LogicalWeightPlan) -> LogicalWeights {
        let mut materialize = |weights: &mut Weights| weights.materialize();
        read_logical_weights(path, plan, LogicalReadMode::Eager(&mut materialize)).expect("read")
    }

    #[test]
    fn baseline_registry_matches_the_implementation_table() {
        let registry = baseline_codec_registry();
        let mut registered: Vec<&str> = registry.codecs().map(|codec| codec.codec_id).collect();
        registered.sort_unstable();
        let mut implemented = CODEC_IMPLEMENTATION_IDS.to_vec();
        implemented.sort_unstable();
        assert_eq!(registered, implemented);
        assert!(encoding_is_supported(WeightEncoding::DenseBf16));
        // The undescribed fp8 cast is supported since sc-20385; undescribed int8 is not (the
        // int8 codec is descriptor-gated).
        assert!(encoding_is_supported(WeightEncoding::Fp8E4M3));
        assert!(encoding_is_supported(WeightEncoding::Fp8E5M2));
        assert!(!encoding_is_supported(WeightEncoding::Int8));
        assert!(!encoding_is_supported(WeightEncoding::UInt8));
        let catalog = register_checkpoint_codecs(ProviderRegistryBuilder::new())
            .build()
            .expect("codec table registers into an empty catalog");
        assert_eq!(
            catalog
                .checkpoint_codecs()
                .codecs()
                .copied()
                .collect::<Vec<_>>(),
            BASELINE_CODECS
        );
        // The table itself is gen-core's, not this crate's: a codec is a backend-portable
        // declaration, and two hand-kept copies could drift into a checkpoint one engine plans and
        // the other refuses with nothing comparing them (mlx-gen builds only on macOS and
        // candle-gen's quantized legs only under `cuda`, so no compilation sees both lists).
        assert_eq!(
            BASELINE_CODECS,
            gen_core::checkpoint_codec::BASELINE_CHECKPOINT_CODECS
        );
    }

    #[test]
    fn eager_read_renames_decodes_and_measures_resident_bytes_from_the_arrays() {
        let dir = fixture_dir();
        let path = dir.path().join("dense.safetensors");
        write_safetensors(
            &path,
            &[
                (
                    "model.b.weight",
                    "BF16",
                    &[2, 2],
                    bf16_bytes(&[1.0, 2.0, 3.0, 4.0]),
                ),
                (
                    "model.a.weight",
                    "BF16",
                    &[3],
                    bf16_bytes(&[0.5, -1.5, 8.0]),
                ),
            ],
        );
        let plan = plan_logical_weights(&path, &StripModel).expect("plan");
        assert_eq!(
            plan.logical_keys().collect::<Vec<_>>(),
            ["a.weight", "b.weight"]
        );
        assert_eq!(plan.source_bytes, 6 + 8);

        let mut materialized = false;
        let mut materialize = |weights: &mut Weights| {
            materialized = true;
            weights.materialize()
        };
        let LogicalWeights { weights, receipt } =
            read_logical_weights(&path, &plan, LogicalReadMode::Eager(&mut materialize))
                .expect("read");
        assert!(
            materialized,
            "eager mode must run the provider's materializer"
        );
        let mut keys: Vec<&str> = weights.keys().collect();
        keys.sort_unstable();
        assert_eq!(keys, ["a.weight", "b.weight"]);
        assert!(weights.get("model.a.weight").is_none());

        let a = weights.require("a.weight").unwrap();
        assert_eq!(a.dtype(), Dtype::Bfloat16);
        assert_eq!(as_f32(&weights, "a.weight"), [0.5, -1.5, 8.0]);
        let b = weights.require("b.weight").unwrap();
        assert_eq!(b.shape(), [2, 2]);

        assert_eq!(receipt.mapping_id, "strip-model-test");
        assert_eq!(receipt.tensor_count, 2);
        assert_eq!(receipt.source_bytes, 14);
        assert_eq!(
            receipt.materialization,
            LogicalReadMaterialization::Materialized
        );
        assert_eq!(receipt.residency.len(), 1);
        let report = &receipt.residency[0];
        assert_eq!(report.codec_id, "dense-bf16-v1");
        assert_eq!(report.tensor_count, 2);
        assert_eq!(report.source_bytes, 14);
        let measured: usize = weights
            .keys()
            .map(|key| weights.get(key).unwrap().nbytes())
            .sum();
        assert_eq!(report.resident_bytes, measured as u64);
        assert_eq!(report.resident_bytes, 14);
        assert_eq!(receipt.resident_bytes(), 14);
        assert_eq!(receipt.resident_bytes(), plan.resident_bytes());
    }

    /// Golden: the `fp8-e4m3-scalar-v1` codec row. Fixture bytes cover the format's landmark
    /// codes (1.0, max 448, min normal 2^-6, min subnormal 2^-9, negatives, ±0); the expected
    /// resident values are the gen-core reference decode (`e4m3(v) · scale` in f32, cast to bf16)
    /// — spec-derived, never measured off a device. Exact equality: both compute the same
    /// exactly-rounded f32 product, then the same f32→bf16 rounding.
    #[test]
    fn fp8_e4m3_scalar_golden_decodes_exactly_against_the_reference() {
        let dir = fixture_dir();
        let path = dir.path().join("e4m3.safetensors");
        let codes: Vec<u8> = vec![0x38, 0x7E, 0x08, 0x01, 0xB9, 0xC0, 0x00, 0x80];
        let scale = 0.03125_f32; // 2^-5, exact
        let descriptor = br#"{"format": "float8_e4m3fn"}"#;
        write_safetensors(
            &path,
            &[
                ("model.q.weight", "F8_E4M3", &[2, 4], codes.clone()),
                (
                    "model.q.weight_scale",
                    "F32",
                    &[],
                    scale.to_le_bytes().to_vec(),
                ),
                (
                    "model.q.comfy_quant",
                    "U8",
                    &[descriptor.len()],
                    descriptor.to_vec(),
                ),
            ],
        );
        let plan = plan_logical_weights(&path, &StripModel).expect("plan");
        assert_eq!(plan.codec_ids(), ["fp8-e4m3-scalar-v1"]);
        let LogicalWeights { weights, receipt } = eager_read(&path, &plan);
        let got = as_f32(&weights, "q.weight");
        let mut expected = Vec::new();
        gen_core::decode_fp8_e4m3fn_scalar(&codes, scale, &mut expected);
        let expected: Vec<f32> = expected.into_iter().map(to_bf16).collect();
        assert_eq!(got, expected, "e4m3 golden must match the reference decode");
        assert_eq!(
            weights.require("q.weight").unwrap().dtype(),
            Dtype::Bfloat16
        );
        // Residency: 8 fp8 bytes + 4 scale + descriptor consumed → 16 resident bf16 bytes.
        assert_eq!(receipt.resident_bytes(), 16);
        assert_eq!(receipt.resident_bytes(), plan.resident_bytes());
        let report = &receipt.residency[0];
        assert_eq!(report.codec_id, "fp8-e4m3-scalar-v1");
        assert_eq!(
            report.source_bytes,
            8 + 4 + descriptor.len() as u64,
            "the codec's source bytes cover the weight and its companions"
        );
    }

    /// Golden: the `fp8-e5m2-scalar-v1` codec row, plus the undescribed plain-cast form of the
    /// same codec (unit scale) in one file — per-layer dispatch inside one fp8 encoding family.
    #[test]
    fn fp8_e5m2_scalar_and_plain_cast_golden_decode_exactly() {
        let dir = fixture_dir();
        let path = dir.path().join("e5m2.safetensors");
        // E5M2 landmarks: 1.0, max 57344, min normal 2^-14, min subnormal 2^-16, -1.75, ±0, 3.0.
        let codes: Vec<u8> = vec![0x3C, 0x7B, 0x04, 0x01, 0xBF, 0x00, 0x80, 0x42];
        let scale = 0.25_f32;
        let descriptor = br#"{"format": "float8_e5m2"}"#;
        // A second, undescribed plain-cast E5M2 tensor (rank-1, as a cast bias would be).
        let plain: Vec<u8> = vec![0x3C, 0x40, 0xC2, 0x01];
        write_safetensors(
            &path,
            &[
                ("model.k.weight", "F8_E5M2", &[2, 4], codes.clone()),
                (
                    "model.k.weight_scale",
                    "F32",
                    &[1],
                    scale.to_le_bytes().to_vec(),
                ),
                (
                    "model.k.comfy_quant",
                    "U8",
                    &[descriptor.len()],
                    descriptor.to_vec(),
                ),
                ("model.k.bias", "F8_E5M2", &[4], plain.clone()),
            ],
        );
        let plan = plan_logical_weights(&path, &StripModel).expect("plan");
        assert_eq!(plan.codec_ids(), ["fp8-e5m2-scalar-v1"]);
        let by_key: std::collections::BTreeMap<&str, &LogicalTensorPlan> = plan
            .tensors
            .iter()
            .map(|tensor| (tensor.logical_key.as_str(), tensor))
            .collect();
        assert!(matches!(
            &by_key["k.weight"].codec,
            TensorCodecSpec::ScalarFp8 {
                scale: ScalarScaleSource::Companion { .. },
                ..
            }
        ));
        assert!(matches!(
            &by_key["k.bias"].codec,
            TensorCodecSpec::ScalarFp8 {
                scale: ScalarScaleSource::Unit,
                ..
            }
        ));
        let LogicalWeights { weights, receipt } = eager_read(&path, &plan);
        let mut expected = Vec::new();
        gen_core::decode_fp8_e5m2_scalar(&codes, scale, &mut expected);
        let expected: Vec<f32> = expected.into_iter().map(to_bf16).collect();
        assert_eq!(as_f32(&weights, "k.weight"), expected);
        let mut expected_plain = Vec::new();
        gen_core::decode_fp8_e5m2_scalar(&plain, 1.0, &mut expected_plain);
        let expected_plain: Vec<f32> = expected_plain.into_iter().map(to_bf16).collect();
        assert_eq!(as_f32(&weights, "k.bias"), expected_plain);
        assert_eq!(receipt.resident_bytes(), plan.resident_bytes());
    }

    /// Golden: the `mxfp8-v1` codec row — stored [32, 64] (32-padded), logical = stored here, block
    /// scales in the cuBLAS swizzle. Expected values are the gen-core reference decode
    /// (`decode_mxfp8`), which itself is pinned against comfy_kitchen's eager reference. Exact:
    /// power-of-two scaling in f32 is exactly rounded.
    #[test]
    fn mxfp8_golden_unswizzles_scales_and_decodes_blocks_exactly() {
        let dir = fixture_dir();
        let path = dir.path().join("mxfp8.safetensors");
        // 64 rows exercises BOTH 32-row halves of a 128-row swizzle tile (the sub-tile transpose);
        // 96 columns = 3 blocks, so the swizzled scale matrix carries a padded fourth column.
        let stored = [64_usize, 96];
        // Deterministic non-trivial payload: cycle through fp8 codes, avoiding NaN (0x7F/0xFF).
        let values: Vec<u8> = (0..stored[0] * stored[1])
            .map(|index| {
                let byte = (index * 7 + 3) as u8;
                if byte & 0x7F == 0x7F {
                    0x38
                } else {
                    byte
                }
            })
            .collect();
        let scale_shape = gen_core::mxfp8_scale_shape([stored[0], stored[1]]);
        let mut scales = vec![0_u8; scale_shape[0] * scale_shape[1]];
        for row in 0..stored[0] {
            for block in 0..stored[1] / gen_core::MXFP8_BLOCK {
                // Exponents around 1.0: 2^-2 .. 2^2.
                scales[gen_core::mxfp8_swizzled_scale_index([stored[0], stored[1]], row, block)] =
                    125 + ((row + block) % 5) as u8;
            }
        }
        let descriptor = br#"{"format": "mxfp8"}"#;
        write_safetensors(
            &path,
            &[
                ("model.v.weight", "F8_E4M3", &stored, values.clone()),
                (
                    "model.v.weight_scale",
                    "F8_E8M0",
                    &scale_shape,
                    scales.clone(),
                ),
                (
                    "model.v.comfy_quant",
                    "U8",
                    &[descriptor.len()],
                    descriptor.to_vec(),
                ),
            ],
        );
        // The layer IS its stored 32-aligned grid here, and since sc-20651 the adapter has to say
        // so: an undeclared padded grid plans (for pricing) but refuses to materialize, because
        // nothing in the file distinguishes it from a grid with pad rows/columns in it.
        let plan = plan_logical_weights(&path, &StripModelDeclaring("v.weight", stored.to_vec()))
            .expect("plan");
        assert_eq!(plan.codec_ids(), ["mxfp8-v1"]);
        assert_eq!(plan.tensors[0].shape, vec![64, 96]);
        let LogicalWeights { weights, receipt } = eager_read(&path, &plan);
        let mut expected = Vec::new();
        gen_core::decode_mxfp8(
            &values,
            &scales,
            [stored[0], stored[1]],
            [stored[0], stored[1]],
            &mut expected,
        )
        .unwrap();
        let expected: Vec<f32> = expected.into_iter().map(to_bf16).collect();
        assert_eq!(as_f32(&weights, "v.weight"), expected);
        assert_eq!(receipt.resident_bytes(), plan.resident_bytes());
        assert_eq!(receipt.resident_bytes(), (64 * 96 * 2) as u64);
    }

    /// MXFP8 padding/tails: an adapter-declared logical shape [5, 40] inside stored [32, 64] — a
    /// non-block-aligned column tail (40 = one full block + 8 elements of block 1) and padded rows.
    /// Padding carries poison values so a wrong unpad or wrong block/scale pairing shows up.
    #[test]
    fn mxfp8_unpads_declared_logical_shapes_with_non_block_aligned_tails() {
        struct DeclaredShape;
        impl LogicalKeyMapping for DeclaredShape {
            fn mapping_id(&self) -> &'static str {
                "declared-shape-test"
            }
            fn logical_key(&self, physical_key: &str) -> Option<String> {
                physical_key.strip_prefix("model.").map(str::to_owned)
            }
            fn logical_shape(&self, logical_key: &str) -> Option<Vec<usize>> {
                (logical_key == "v.weight").then(|| vec![5, 40])
            }
        }
        let dir = fixture_dir();
        let path = dir.path().join("mxfp8-padded.safetensors");
        let stored = [32_usize, 64];
        let mut values = vec![0x7E_u8; stored[0] * stored[1]]; // 448 poison everywhere
        for row in 0..5 {
            for col in 0..40 {
                values[row * stored[1] + col] = 0x38 + ((row + col) % 4) as u8;
            }
        }
        let scale_shape = gen_core::mxfp8_scale_shape([stored[0], stored[1]]);
        let mut scales = vec![0xFF_u8; scale_shape[0] * scale_shape[1]]; // NaN poison
        for row in 0..5 {
            for block in 0..2 {
                scales[gen_core::mxfp8_swizzled_scale_index([stored[0], stored[1]], row, block)] =
                    126 + ((row + block) % 3) as u8;
            }
        }
        let descriptor = br#"{"format": "mxfp8"}"#;
        write_safetensors(
            &path,
            &[
                ("model.v.weight", "F8_E4M3", &stored, values.clone()),
                ("model.v.weight_scale", "U8", &scale_shape, scales.clone()),
                (
                    "model.v.comfy_quant",
                    "U8",
                    &[descriptor.len()],
                    descriptor.to_vec(),
                ),
            ],
        );
        let plan = plan_logical_weights(&path, &DeclaredShape).expect("plan");
        assert_eq!(plan.tensors[0].shape, vec![5, 40]);
        assert_eq!(
            plan.tensors[0].residency,
            PlannedResidency {
                mode: ResidencyMode::Dense,
                resident_bytes: 5 * 40 * 2
            }
        );
        let LogicalWeights { weights, receipt } = eager_read(&path, &plan);
        let mut expected = Vec::new();
        gen_core::decode_mxfp8(
            &values,
            &scales,
            [stored[0], stored[1]],
            [5, 40],
            &mut expected,
        )
        .unwrap();
        let expected: Vec<f32> = expected.into_iter().map(to_bf16).collect();
        let got = as_f32(&weights, "v.weight");
        assert_eq!(weights.require("v.weight").unwrap().shape(), [5, 40]);
        assert_eq!(got, expected);
        assert!(
            got.iter().all(|value| value.is_finite() && *value < 400.0),
            "poison from the padding region leaked into the logical tensor"
        );
        assert_eq!(receipt.resident_bytes(), plan.resident_bytes());
    }

    /// AC1 (MLX). The NVFP4 golden fixture decodes on the dense fallback to a **hand-derived**
    /// expectation: E2M1 grid value × E4M3 block scale × the `weight_scale_2` global, with both the
    /// grid and the scale values written out literally below rather than obtained from the decoder
    /// under test.
    ///
    /// The fixture is 16-padded on both axes (`[32, 64]` stored, `[20, 50]` declared logical), so
    /// the unpad is on the path and blocks that cover only padding carry NaN poison. It also
    /// exercises MLX's shared raw-byte loader: block scales stored `F8_E4M3` arrive as `U8`.
    #[test]
    fn nvfp4_golden_unswizzles_unpads_and_decodes_to_a_hand_derived_table() {
        struct DeclaredShape;
        impl LogicalKeyMapping for DeclaredShape {
            fn mapping_id(&self) -> &'static str {
                "declared-shape-test"
            }
            fn logical_key(&self, physical_key: &str) -> Option<String> {
                physical_key.strip_prefix("model.").map(str::to_owned)
            }
            fn logical_shape(&self, logical_key: &str) -> Option<Vec<usize>> {
                (logical_key == "n.weight").then(|| vec![20, 50])
            }
        }
        // The E2M1 grid and the E4M3 scale values, written out by hand from the format tables.
        const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        const SCALE_BYTES: [u8; 4] = [0x38, 0x40, 0x30, 0x3C];
        const SCALE_VALUES: [f32; 4] = [1.0, 2.0, 0.5, 1.5];
        const GLOBAL: f32 = 0.25;

        let dir = fixture_dir();
        let path = dir.path().join("nvfp4-padded.safetensors");
        let stored = [32_usize, 64];
        let logical = [20_usize, 50];
        let row_bytes = stored[1] / 2;

        // Real region: column c holds E2M1 code (c % 8). Padding keeps the zero code the format
        // requires; the block scales covering padding-only blocks carry NaN poison instead.
        let mut packed = vec![0_u8; stored[0] * row_bytes];
        for row in 0..logical[0] {
            for col in 0..logical[1] {
                let code = (col % 8) as u8;
                let byte = &mut packed[row * row_bytes + col / 2];
                // ComfyUI packs the even element in the HIGH nibble.
                if col.is_multiple_of(2) {
                    *byte = (*byte & 0x0F) | (code << 4);
                } else {
                    *byte = (*byte & 0xF0) | code;
                }
            }
        }
        let scale_shape = gen_core::nvfp4_scale_shape(stored);
        let mut scales = vec![0x7F_u8; scale_shape[0] * scale_shape[1]]; // E4M3 NaN poison
        for row in 0..logical[0] {
            for block in 0..logical[1].div_ceil(16) {
                scales[gen_core::nvfp4_swizzled_scale_index(stored, row, block)] =
                    SCALE_BYTES[(row + block) % 4];
            }
        }
        write_safetensors(
            &path,
            &[
                (
                    "model.n.weight",
                    "U8",
                    &[stored[0], row_bytes],
                    packed.clone(),
                ),
                ("model.n.weight_scale", "F8_E4M3", &scale_shape, scales),
                (
                    "model.n.weight_scale_2",
                    "F32",
                    &[],
                    GLOBAL.to_le_bytes().to_vec(),
                ),
                (
                    "model.n.comfy_quant",
                    "U8",
                    &[19],
                    br#"{"format": "nvfp4"}"#.to_vec(),
                ),
            ],
        );

        let plan = plan_logical_weights(&path, &DeclaredShape).expect("plan");
        assert_eq!(plan.codec_ids(), vec!["nvfp4-v1"]);
        assert_eq!(plan.tensors[0].shape, logical.to_vec());
        assert_eq!(
            plan.tensors[0].residency,
            PlannedResidency {
                mode: ResidencyMode::Dense,
                resident_bytes: (20 * 50 * 2) as u64
            },
            "MLX has no FP4 matmul on the codec seam: always the dense fallback"
        );

        let LogicalWeights { weights, receipt } = eager_read(&path, &plan);
        assert_eq!(weights.require("n.weight").unwrap().shape(), [20, 50]);
        let got = as_f32(&weights, "n.weight");
        for row in 0..logical[0] {
            for col in 0..logical[1] {
                let expected = to_bf16(E2M1[col % 8] * SCALE_VALUES[(row + col / 16) % 4] * GLOBAL);
                assert_eq!(got[row * logical[1] + col], expected, "row {row} col {col}");
            }
        }
        assert!(
            got.iter().all(|value| value.is_finite()),
            "NaN poison from a padding-only block scale leaked into the logical tensor"
        );
        assert_eq!(receipt.resident_bytes(), plan.resident_bytes());
    }

    /// The int8 per-row codec row — the former bespoke Krea arm's exact math, now engine-level.
    #[test]
    fn int8_per_row_golden_decodes_codes_times_row_scale() {
        let dir = fixture_dir();
        let path = dir.path().join("int8.safetensors");
        let codes: Vec<u8> = vec![1, 0xFE, 3, 0xFC, 5, 0xFA]; // i8: 1, -2, 3, -4, 5, -6
        let scales = [0.5_f32, 2.0];
        let descriptor = br#"{"format": "int8_tensorwise", "per_row": true}"#;
        write_safetensors(
            &path,
            &[
                ("model.o.weight", "I8", &[2, 3], codes.clone()),
                (
                    "model.o.weight_scale",
                    "F32",
                    &[2, 1],
                    scales
                        .iter()
                        .flat_map(|scale| scale.to_le_bytes())
                        .collect(),
                ),
                (
                    "model.o.comfy_quant",
                    "U8",
                    &[descriptor.len()],
                    descriptor.to_vec(),
                ),
            ],
        );
        let plan = plan_logical_weights(&path, &StripModel).expect("plan");
        assert_eq!(plan.codec_ids(), ["int8-per-row-v1"]);
        let LogicalWeights { weights, receipt } = eager_read(&path, &plan);
        assert_eq!(
            as_f32(&weights, "o.weight"),
            [0.5, -1.0, 1.5, -8.0, 10.0, -12.0]
        );
        assert_eq!(receipt.resident_bytes(), plan.resident_bytes());
        assert_eq!(receipt.resident_bytes(), 12);
    }

    /// **sc-20651 feature-end review (major): the matrix arms refuse a non-rank-2 plan BY NAME.**
    ///
    /// The MXFP8, NVFP4 and int8-per-row arms index `tensor.shape[0]` / `tensor.shape[1]`
    /// positionally. [`read_logical_weights`] is a public entry over a caller-supplied
    /// [`LogicalWeightPlan`] whose fields are public, so a plan that did not come from the plan
    /// compiler reaches those arms unchecked — and before
    /// [`LogicalTensorPlan::matrix_rank_refusal`] it PANICKED out of bounds instead of refusing.
    ///
    /// This is the mirror of candle-gen's `matrix_codecs_refuse_a_non_matrix_logical_rank`: same
    /// three codecs, same rank-1 and rank-3 mutations, same refusal text (the message is gen-core's
    /// precisely so the two engines cannot drift — nothing compiles both, mlx-gen being macOS-only
    /// and candle-gen's quantized legs `cuda`-gated).
    #[test]
    fn matrix_codecs_refuse_a_non_matrix_logical_rank() {
        let dir = fixture_dir();

        // int8-per-row: the golden fixture's [2, 3] grid.
        let int8_path = dir.path().join("rank-int8.safetensors");
        let int8_descriptor = br#"{"format": "int8_tensorwise", "per_row": true}"#;
        write_safetensors(
            &int8_path,
            &[
                (
                    "model.o.weight",
                    "I8",
                    &[2, 3],
                    vec![1, 0xFE, 3, 0xFC, 5, 0xFA],
                ),
                (
                    "model.o.weight_scale",
                    "F32",
                    &[2, 1],
                    [0.5_f32, 2.0]
                        .iter()
                        .flat_map(|scale| scale.to_le_bytes())
                        .collect(),
                ),
                (
                    "model.o.comfy_quant",
                    "U8",
                    &[int8_descriptor.len()],
                    int8_descriptor.to_vec(),
                ),
            ],
        );
        let int8_plan = plan_logical_weights(&int8_path, &StripModel).expect("int8 plan");
        assert_eq!(int8_plan.codec_ids(), ["int8-per-row-v1"]);

        // MXFP8: a 32-aligned [32, 32] grid the adapter DECLARES, so the undeclared-padding refusal
        // is not what fires below.
        let mxfp8_path = dir.path().join("rank-mxfp8.safetensors");
        let mxfp8_scale_shape = gen_core::mxfp8_scale_shape([32, 32]);
        let mxfp8_descriptor = br#"{"format": "mxfp8"}"#;
        write_safetensors(
            &mxfp8_path,
            &[
                (
                    "model.v.weight",
                    "F8_E4M3",
                    &[32, 32],
                    vec![0x38_u8; 32 * 32],
                ),
                (
                    "model.v.weight_scale",
                    "U8",
                    &mxfp8_scale_shape,
                    vec![127_u8; mxfp8_scale_shape[0] * mxfp8_scale_shape[1]],
                ),
                (
                    "model.v.comfy_quant",
                    "U8",
                    &[mxfp8_descriptor.len()],
                    mxfp8_descriptor.to_vec(),
                ),
            ],
        );
        let mxfp8_plan =
            plan_logical_weights(&mxfp8_path, &StripModelDeclaring("v.weight", vec![32, 32]))
                .expect("mxfp8 plan");
        assert_eq!(mxfp8_plan.codec_ids(), ["mxfp8-v1"]);

        // NVFP4: the value golden's [32, 64] stored grid, declared UNPADDED so the padding-poison
        // check is not what fires below either — the rank is the only thing under test.
        let nvfp4_path = dir.path().join("rank-nvfp4.safetensors");
        let stored = [32_usize, 64];
        let nvfp4_scale_shape = gen_core::nvfp4_scale_shape(stored);
        let nvfp4_descriptor = br#"{"format": "nvfp4"}"#;
        write_safetensors(
            &nvfp4_path,
            &[
                (
                    "model.n.weight",
                    "U8",
                    &[stored[0], stored[1] / 2],
                    vec![0x12_u8; stored[0] * stored[1] / 2],
                ),
                (
                    "model.n.weight_scale",
                    "F8_E4M3",
                    &nvfp4_scale_shape,
                    vec![0x38_u8; nvfp4_scale_shape[0] * nvfp4_scale_shape[1]],
                ),
                (
                    "model.n.weight_scale_2",
                    "F32",
                    &[],
                    0.25_f32.to_le_bytes().to_vec(),
                ),
                (
                    "model.n.comfy_quant",
                    "U8",
                    &[nvfp4_descriptor.len()],
                    nvfp4_descriptor.to_vec(),
                ),
            ],
        );
        let nvfp4_plan = plan_logical_weights(
            &nvfp4_path,
            &StripModelDeclaring("n.weight", stored.to_vec()),
        )
        .expect("nvfp4 plan");
        assert_eq!(nvfp4_plan.codec_ids(), ["nvfp4-v1"]);

        for (codec, path, plan) in [
            ("int8-per-row-v1", int8_path.as_path(), &int8_plan),
            ("mxfp8-v1", mxfp8_path.as_path(), &mxfp8_plan),
            ("nvfp4-v1", nvfp4_path.as_path(), &nvfp4_plan),
        ] {
            // The control: the unmutated plan reads, so the refusals below are the RANK and not a
            // broken fixture.
            eager_read(path, plan);

            for wrong in [vec![6_usize], vec![1_usize, 2, 3]] {
                let mut forced = plan.clone();
                forced.tensors[0].shape = wrong.clone();
                let error = read_logical_weights(path, &forced, LogicalReadMode::Deferred)
                    .err()
                    .unwrap_or_else(|| panic!("{codec}: a rank-{} plan must refuse", wrong.len()))
                    .to_string();
                assert!(
                    error.contains(&format!("codec {codec}:"))
                        && error.contains("expected rank 2")
                        && error.contains(&format!("observed rank {}", wrong.len())),
                    "{codec}: the rank-{} refusal must name the codec, the expected rank and the \
                     observed rank, got: {error}",
                    wrong.len()
                );
            }
        }
    }

    /// One file, four codecs: dense bf16 + scalar e4m3 + mxfp8 + int8 per row dispatch per layer,
    /// and the receipt reports one residency row per codec with companion bytes attributed.
    #[test]
    fn mixed_checkpoint_dispatches_per_layer_with_one_residency_row_per_codec() {
        let dir = fixture_dir();
        let path = dir.path().join("mixed.safetensors");
        let e4m3_descriptor = br#"{"format": "float8_e4m3fn"}"#;
        let int8_descriptor = br#"{"format": "int8_tensorwise", "per_row": true}"#;
        let mxfp8_descriptor = br#"{"format": "mxfp8"}"#;
        let mx_stored = [32_usize, 32];
        let mx_values = vec![0x38_u8; 32 * 32];
        let mx_scale_shape = gen_core::mxfp8_scale_shape([32, 32]);
        let mut mx_scales = vec![0_u8; mx_scale_shape[0] * mx_scale_shape[1]];
        for row in 0..32 {
            mx_scales[gen_core::mxfp8_swizzled_scale_index([32, 32], row, 0)] = 128;
            // ×2
        }
        write_safetensors(
            &path,
            &[
                ("model.dense.weight", "BF16", &[2], bf16_bytes(&[1.0, -1.0])),
                (
                    "model.q.weight",
                    "F8_E4M3",
                    &[1, 4],
                    vec![0x38, 0x40, 0x48, 0xB8],
                ),
                (
                    "model.q.weight_scale",
                    "F32",
                    &[],
                    2.0_f32.to_le_bytes().to_vec(),
                ),
                (
                    "model.q.comfy_quant",
                    "U8",
                    &[e4m3_descriptor.len()],
                    e4m3_descriptor.to_vec(),
                ),
                ("model.o.weight", "I8", &[1, 2], vec![4, 0xFE]),
                (
                    "model.o.weight_scale",
                    "F32",
                    &[1],
                    0.5_f32.to_le_bytes().to_vec(),
                ),
                (
                    "model.o.comfy_quant",
                    "U8",
                    &[int8_descriptor.len()],
                    int8_descriptor.to_vec(),
                ),
                ("model.v.weight", "F8_E4M3", &mx_stored, mx_values),
                ("model.v.weight_scale", "U8", &mx_scale_shape, mx_scales),
                (
                    "model.v.comfy_quant",
                    "U8",
                    &[mxfp8_descriptor.len()],
                    mxfp8_descriptor.to_vec(),
                ),
            ],
        );
        // The MXFP8 layer is built at its stored 32-aligned grid; the adapter declares it, which
        // sc-20651 requires before a block-padded row may be materialized at all.
        let plan =
            plan_logical_weights(&path, &StripModelDeclaring("v.weight", mx_stored.to_vec()))
                .expect("plan");
        assert_eq!(
            plan.codec_ids(),
            [
                "dense-bf16-v1",
                "fp8-e4m3-scalar-v1",
                "int8-per-row-v1",
                "mxfp8-v1"
            ]
        );
        let LogicalWeights { weights, receipt } = eager_read(&path, &plan);
        assert_eq!(as_f32(&weights, "dense.weight"), [1.0, -1.0]);
        assert_eq!(as_f32(&weights, "q.weight"), [2.0, 4.0, 8.0, -2.0]);
        assert_eq!(as_f32(&weights, "o.weight"), [2.0, -1.0]);
        assert!(as_f32(&weights, "v.weight")
            .iter()
            .all(|value| *value == 2.0));
        assert_eq!(receipt.residency.len(), 4);
        assert_eq!(receipt.resident_bytes(), plan.resident_bytes());
        let by_codec: std::collections::BTreeMap<&str, &gen_core::CodecResidencyReport> = receipt
            .residency
            .iter()
            .map(|report| (report.codec_id, report))
            .collect();
        assert_eq!(by_codec["dense-bf16-v1"].resident_bytes, 4);
        assert_eq!(by_codec["fp8-e4m3-scalar-v1"].resident_bytes, 8);
        assert_eq!(by_codec["int8-per-row-v1"].resident_bytes, 4);
        assert_eq!(by_codec["mxfp8-v1"].resident_bytes, 32 * 32 * 2);
        // Companion bytes belong to their codec's source accounting.
        assert_eq!(
            by_codec["fp8-e4m3-scalar-v1"].source_bytes,
            4 + 4 + e4m3_descriptor.len() as u64
        );
        // Every byte of the data region is a codec's source byte.
        let total: u64 = receipt
            .residency
            .iter()
            .map(|report| report.source_bytes)
            .sum();
        assert_eq!(total, plan.source_bytes);
    }

    #[test]
    fn deferred_read_leaves_payloads_lazy_and_reports_no_residency() {
        let dir = fixture_dir();
        let path = dir.path().join("deferred.safetensors");
        write_safetensors(&path, &[("model.w", "BF16", &[2], bf16_bytes(&[1.0, 2.0]))]);
        let plan = plan_logical_weights(&path, &StripModel).unwrap();
        let LogicalWeights { weights, receipt } =
            read_logical_weights(&path, &plan, LogicalReadMode::Deferred).unwrap();
        assert!(weights.get("w").is_some());
        assert_eq!(
            receipt.materialization,
            LogicalReadMaterialization::Deferred
        );
        assert!(receipt.residency.is_empty());
        assert_eq!(receipt.resident_bytes(), 0);
        assert_eq!(receipt.source_bytes, 4);
    }

    /// A deferred fp8 read stays lazy too: the codec graph is built over the file-backed U8 view
    /// and the payload is not evaluated until a consumer asks — the property the bounded
    /// block-window loaders rely on when they reopen a native file per window.
    #[test]
    fn deferred_fp8_read_still_decodes_correct_values_on_demand() {
        let dir = fixture_dir();
        let path = dir.path().join("deferred-fp8.safetensors");
        write_safetensors(
            &path,
            &[("model.p.weight", "F8_E4M3", &[2], vec![0x38, 0xC0])],
        );
        let plan = plan_logical_weights(&path, &StripModel).unwrap();
        let LogicalWeights { weights, receipt } =
            read_logical_weights(&path, &plan, LogicalReadMode::Deferred).unwrap();
        assert_eq!(
            receipt.materialization,
            LogicalReadMaterialization::Deferred
        );
        assert!(receipt.residency.is_empty());
        assert_eq!(as_f32(&weights, "p.weight"), [1.0, -2.0]);
    }

    #[test]
    fn planning_refuses_foreign_keys_descriptor_defects_and_unregistered_formats() {
        let dir = fixture_dir();
        let foreign = dir.path().join("foreign.safetensors");
        write_safetensors(&foreign, &[("other.w", "BF16", &[1], bf16_bytes(&[1.0]))]);
        let error = plan_logical_weights(&foreign, &StripModel).unwrap_err();
        assert!(
            error.to_string().contains("\"other.w\"")
                && error.to_string().contains("no canonical logical key"),
            "{error}"
        );

        // Packed u8 nibbles (comfy fp4-style) have no codec: refuse naming the format.
        let packed = dir.path().join("packed.safetensors");
        write_safetensors(
            &packed,
            &[
                ("model.ok", "BF16", &[1], bf16_bytes(&[1.0])),
                ("model.packed", "U8", &[4], vec![1, 2, 3, 4]),
            ],
        );
        let error = plan_logical_weights(&packed, &StripModel).unwrap_err();
        assert!(
            error.to_string().contains("\"model.packed\"")
                && error.to_string().contains("uint8")
                && error
                    .to_string()
                    .contains("no checkpoint codec is registered"),
            "{error}"
        );

        // A malformed descriptor names the exact layer and defect, from the payload bytes.
        let bad = dir.path().join("bad-descriptor.safetensors");
        let descriptor = br#"{"format": "int4_awq"}"#;
        write_safetensors(
            &bad,
            &[
                ("model.q.weight", "F8_E4M3", &[1, 2], vec![0x38, 0x40]),
                (
                    "model.q.comfy_quant",
                    "U8",
                    &[descriptor.len()],
                    descriptor.to_vec(),
                ),
            ],
        );
        let error = plan_logical_weights(&bad, &StripModel)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("\"model.q\"") && error.contains("int4_awq"),
            "{error}"
        );

        // sc-20641: `nvfp4` is no longer an unsupported format — it is a registered codec — but a
        // layer that DECLARES nvfp4 while storing an fp8 weight is still refused, by dtype.
        let mismatched = dir.path().join("nvfp4-dtype-mismatch.safetensors");
        let nvfp4_descriptor = br#"{"format": "nvfp4"}"#;
        write_safetensors(
            &mismatched,
            &[
                ("model.q.weight", "F8_E4M3", &[16, 16], vec![0x38; 256]),
                (
                    "model.q.comfy_quant",
                    "U8",
                    &[nvfp4_descriptor.len()],
                    nvfp4_descriptor.to_vec(),
                ),
            ],
        );
        let error = plan_logical_weights(&mismatched, &StripModel)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("model.q.weight")
                && error.contains("nvfp4")
                && error.contains("F8_E4M3"),
            "{error}"
        );

        // An fp8 weight with a scale companion but NO descriptor is the FLUX.2 inline convention.
        let inline = dir.path().join("inline.safetensors");
        write_safetensors(
            &inline,
            &[
                ("model.q.weight", "F8_E4M3", &[1, 2], vec![0x38, 0x40]),
                (
                    "model.q.weight_scale",
                    "F32",
                    &[],
                    1.0_f32.to_le_bytes().to_vec(),
                ),
            ],
        );
        let error = plan_logical_weights(&inline, &StripModel)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("\"model.q.weight_scale\"") && error.contains("inline-scale"),
            "{error}"
        );
    }

    struct Reverse;

    impl LogicalKeyMapping for Reverse {
        fn mapping_id(&self) -> &'static str {
            "reverse-test"
        }
        fn logical_key(&self, physical_key: &str) -> Option<String> {
            match physical_key {
                "model.a" => Some("zeta".to_owned()),
                "model.b" => Some("alpha".to_owned()),
                _ => None,
            }
        }
    }

    #[test]
    fn read_accepts_plans_whose_logical_order_differs_from_physical_order() {
        // The plan is sorted by logical key; the on-disk check must compare physical key SETS, not
        // positions, or a perfectly valid remap refuses as "changed since planning".
        let dir = fixture_dir();
        let path = dir.path().join("reorder.safetensors");
        write_safetensors(
            &path,
            &[
                ("model.a", "BF16", &[1], bf16_bytes(&[1.0])),
                ("model.b", "BF16", &[1], bf16_bytes(&[2.0])),
            ],
        );
        let plan = plan_logical_weights(&path, &Reverse).unwrap();
        assert_eq!(plan.logical_keys().collect::<Vec<_>>(), ["alpha", "zeta"]);
        assert_eq!(
            plan.physical_keys().collect::<Vec<_>>(),
            ["model.b", "model.a"]
        );
        let LogicalWeights { weights, .. } =
            read_logical_weights(&path, &plan, LogicalReadMode::Deferred)
                .expect("a reordering remap is not source drift");
        assert_eq!(as_f32(&weights, "alpha"), [2.0]);
    }

    #[test]
    fn read_refuses_a_foreign_packed_plan_without_a_native_operator() {
        let dir = fixture_dir();
        let path = dir.path().join("packed-plan.safetensors");
        let descriptor = br#"{"format": "int8_tensorwise", "per_row": true}"#;
        write_safetensors(
            &path,
            &[
                ("model.q.weight", "I8", &[2, 4], vec![1; 8]),
                (
                    "model.q.weight_scale",
                    "F32",
                    &[2, 1],
                    1.0_f32.to_le_bytes().repeat(2),
                ),
                (
                    "model.q.comfy_quant",
                    "U8",
                    &[descriptor.len()],
                    descriptor.to_vec(),
                ),
            ],
        );

        // The unrotated per-row I8 matrix has a dense decoder; ConvRot uses a separate operator.
        let dense = plan_logical_weights(&path, &StripModel).expect("plan");
        assert_eq!(dense.tensors[0].residency.mode, ResidencyMode::Dense);
        eager_read(&path, &dense);

        // The same file under a plan that priced the layer PACKED — the stored 8 bytes rather than
        // the 16 bytes of bf16 this engine would materialize.
        let mut packed = dense.clone();
        packed.tensors[0].residency = PlannedResidency {
            mode: ResidencyMode::Packed,
            resident_bytes: 8,
        };
        let mut materialize = |weights: &mut Weights| weights.materialize();
        let error = read_logical_weights(&path, &packed, LogicalReadMode::Eager(&mut materialize))
            .err()
            .expect("the plain per-row format has no native Metal activation/GEMM contract");
        let error = error.to_string();
        assert!(error.contains("model.q.weight"), "{error}");
        assert!(error.contains("Packed"), "{error}");
        assert!(
            error.contains("dense residency policy"),
            "the refusal must name the fix: {error}"
        );
    }

    /// **sc-20651 blocker 5: a scalar-fp8 scale companion must hold exactly one value.**
    ///
    /// `scalar_fp8` means ONE per-tensor scale. The decode multiplied by whatever the companion
    /// held, and MLX broadcasts: a `[cols]` companion would broadcast across rows and a `[rows, 1]`
    /// one across columns, so a per-row or per-column scale convention mis-read as scalar-fp8
    /// decoded to plausible-but-wrong weights instead of refusing. The dtype check that was there
    /// cannot catch it — both conventions are `F32`.
    #[test]
    fn scalar_fp8_refuses_a_multi_element_scale_companion() {
        let dir = fixture_dir();
        let path = dir.path().join("broadcast-scale.safetensors");
        write_safetensors(
            &path,
            &[
                // Undescribed fp8 (the plain cast), so the plan gives it `ScalarScaleSource::Unit`
                // and no companion of its own.
                ("model.q", "F8_E4M3", &[2, 4], vec![0x38; 8]),
                // A per-COLUMN F32 vector that is a legitimate weight of this fixture; the plan
                // names it as an ordinary dense row.
                (
                    "model.zscale",
                    "F32",
                    &[4],
                    [2.0_f32, 2.0, 2.0, 2.0]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                ),
            ],
        );
        let plan = plan_logical_weights(&path, &StripModel).expect("plan");

        // Re-point the fp8 layer's scale at that four-element vector — the shape a per-column
        // convention would have. `zscale` sorts after `q`, so it is still resident when `q`
        // decodes.
        let mut broadcast = plan.clone();
        let fp8 = broadcast
            .tensors
            .iter_mut()
            .find(|tensor| tensor.physical_key == "model.q")
            .expect("the fp8 layer is planned");
        fp8.codec = TensorCodecSpec::ScalarFp8 {
            scale: ScalarScaleSource::Companion {
                physical_key: "model.zscale".to_string(),
            },
            input_scale: None,
            full_precision_matrix_mult: false,
        };

        let mut materialize = |weights: &mut Weights| weights.materialize();
        let error =
            read_logical_weights(&path, &broadcast, LogicalReadMode::Eager(&mut materialize))
                .err()
                .expect("a broadcastable multi-element scale must refuse")
                .to_string();
        assert!(error.contains("model.zscale"), "{error}");
        assert!(error.contains("ONE F32 scalar"), "{error}");
        assert!(error.contains("4 elements"), "{error}");
    }

    /// **sc-20651 major 3: an undeclared block-padded layer plans but must not materialize.**
    ///
    /// The MLX half of the same rule the Candle engine applies, from the same gen-core refusal, so
    /// both engines say the same thing about the same checkpoint. MXFP8 storage is 32-padded on
    /// both axes and the file records no true geometry, so an adapter that declares nothing leaves
    /// the plan carrying the *padded* grid — and decoding it hands the model padding as weights.
    /// Planning still succeeds because a plan is also a pricing artifact.
    #[test]
    fn an_undeclared_block_padded_layer_plans_but_refuses_to_materialize() {
        let dir = fixture_dir();
        let path = dir.path().join("mxfp8-undeclared.safetensors");
        let (rows, cols) = (32_usize, 64_usize);
        let descriptor = br#"{"format": "mxfp8"}"#;
        let scale_shape = gen_core::mxfp8_scale_shape([rows, cols]);
        write_safetensors(
            &path,
            &[
                (
                    "model.q.weight",
                    "F8_E4M3",
                    &[rows, cols],
                    vec![0x38; rows * cols],
                ),
                (
                    "model.q.weight_scale",
                    "U8",
                    &scale_shape,
                    vec![127_u8; scale_shape.iter().product()],
                ),
                (
                    "model.q.comfy_quant",
                    "U8",
                    &[descriptor.len()],
                    descriptor.to_vec(),
                ),
            ],
        );

        let undeclared = plan_logical_weights(&path, &StripModel)
            .expect("an undeclared padded checkpoint still PLANS: pricing is not materialization");
        assert_eq!(
            undeclared.tensors[0].undeclared_padded_storage(),
            Some([rows, cols]),
            "the plan records that its logical shape is only the stored grid"
        );

        let mut materialize = |weights: &mut Weights| weights.materialize();
        let error =
            read_logical_weights(&path, &undeclared, LogicalReadMode::Eager(&mut materialize))
                .err()
                .expect("materializing an undeclared padded grid must be refused")
                .to_string();
        assert!(error.contains("model.q.weight"), "{error}");
        assert!(error.contains("block-padded"), "{error}");
        assert!(error.contains("declares no logical shape"), "{error}");
    }

    #[test]
    fn read_refuses_a_tensor_set_that_changed_since_planning() {
        let dir = fixture_dir();
        let path = dir.path().join("drift.safetensors");
        write_safetensors(&path, &[("model.w", "BF16", &[2], bf16_bytes(&[1.0, 2.0]))]);
        let plan = plan_logical_weights(&path, &StripModel).unwrap();
        write_safetensors(
            &path,
            &[
                ("model.w", "BF16", &[2], bf16_bytes(&[1.0, 2.0])),
                ("model.extra", "BF16", &[1], bf16_bytes(&[3.0])),
            ],
        );
        let error = read_logical_weights(&path, &plan, LogicalReadMode::Deferred)
            .err()
            .expect("a changed tensor set must refuse");
        assert!(
            error
                .to_string()
                .contains("tensor set changed since planning"),
            "{error}"
        );
    }

    #[test]
    fn dense_codec_refuses_a_substituted_dtype() {
        // A plan that claims dense bf16 for a tensor the backend actually loads as f32 must not
        // pass through the codec — the codec guards the representation it reports.
        let dir = fixture_dir();
        let path = dir.path().join("subst.safetensors");
        write_safetensors(
            &path,
            &[("model.w", "F32", &[1], 1.0_f32.to_le_bytes().to_vec())],
        );
        let plan = LogicalWeightPlan {
            mapping_id: "strip-model-test",
            tensors: vec![LogicalTensorPlan {
                logical_key: "w".to_owned(),
                physical_key: "model.w".to_owned(),
                encoding: WeightEncoding::DenseBf16,
                shape: vec![1],
                source_bytes: 4,
                codec_id: DENSE_BF16_CODEC.codec_id,
                resident_encoding: WeightEncoding::DenseBf16,
                codec: TensorCodecSpec::Dense,
                residency: PlannedResidency {
                    mode: ResidencyMode::Dense,
                    resident_bytes: 2,
                },
                transform: None,
            }],
            companions: Vec::new(),
            source_bytes: 4,
        };
        let error = read_logical_weights(&path, &plan, LogicalReadMode::Deferred)
            .err()
            .expect("dtype substitution must refuse");
        assert!(
            error.to_string().contains("planned as dense-bf16"),
            "{error}"
        );
    }

    /// sc-20385 review: `measure_residency` used to add the plan's own `companion.resident_bytes`
    /// into the measured total, so `receipt == plan` was a copy of the plan on that row rather than
    /// a cross-check of it. This backend plans dense only and retains no companion, so the honest
    /// form is to assert the invariant: a plan claiming a retained companion refuses.
    #[test]
    fn a_plan_that_retains_a_companion_refuses_because_this_backend_measures_none() {
        let dir = fixture_dir();
        let path = dir.path().join("retained-companion.safetensors");
        write_safetensors(
            &path,
            &[
                ("model.w", "BF16", &[1], bf16_bytes(&[1.0])),
                (
                    "model.w.weight_scale",
                    "F32",
                    &[],
                    1.0_f32.to_le_bytes().to_vec(),
                ),
            ],
        );
        let plan = LogicalWeightPlan {
            mapping_id: "strip-model-test",
            tensors: vec![LogicalTensorPlan {
                logical_key: "w".to_owned(),
                physical_key: "model.w".to_owned(),
                encoding: WeightEncoding::DenseBf16,
                shape: vec![1],
                source_bytes: 2,
                codec_id: DENSE_BF16_CODEC.codec_id,
                resident_encoding: WeightEncoding::DenseBf16,
                codec: TensorCodecSpec::Dense,
                residency: PlannedResidency {
                    mode: ResidencyMode::Dense,
                    resident_bytes: 2,
                },
                transform: None,
            }],
            companions: vec![CompanionTensorPlan {
                physical_key: "model.w.weight_scale".to_owned(),
                role: CompanionRole::WeightScale,
                owner_physical_key: "model.w".to_owned(),
                source_bytes: 4,
                // A packed policy's answer — which this backend never produces and never measures.
                resident_bytes: 4,
            }],
            source_bytes: 6,
        };
        let mut materialize = |weights: &mut Weights| weights.materialize();
        let error = read_logical_weights(&path, &plan, LogicalReadMode::Eager(&mut materialize))
            .err()
            .expect("a retained companion must refuse, not be echoed back as measured");
        let error = error.to_string();
        assert!(
            error.contains("planned to retain 4 resident bytes")
                && error.contains("model.w.weight_scale"),
            "{error}"
        );

        // The same fixture with the companion consumed reads fine, so the refusal is about the
        // retained bytes and not about the companion's presence.
        let mut consumed = plan.clone();
        consumed.companions[0].resident_bytes = 0;
        let mut materialize = |weights: &mut Weights| weights.materialize();
        let weights =
            read_logical_weights(&path, &consumed, LogicalReadMode::Eager(&mut materialize))
                .expect("a consumed companion reads");
        assert_eq!(
            weights.receipt.resident_bytes(),
            consumed.resident_bytes(),
            "receipt and plan agree once nothing is retained"
        );
    }

    /// sc-20634 review: planning and reading are two separate opens, so a same-key same-dtype
    /// tensor whose SHAPE changed in between must refuse instead of loading silently. The plan's
    /// dtype still matches here, so only the shape check can catch it.
    #[test]
    fn dense_codec_refuses_a_substituted_shape() {
        let dir = fixture_dir();
        let path = dir.path().join("reshaped.safetensors");
        // On disk: 2 bf16 elements. Planned: the same key, the same dense-bf16 encoding, shape [1].
        write_safetensors(
            &path,
            &[("model.w", "BF16", &[2], vec![0x00, 0x3f, 0x00, 0x40])],
        );
        let plan = LogicalWeightPlan {
            mapping_id: "strip-model-test",
            tensors: vec![LogicalTensorPlan {
                logical_key: "w".to_owned(),
                physical_key: "model.w".to_owned(),
                encoding: WeightEncoding::DenseBf16,
                shape: vec![1],
                source_bytes: 2,
                codec_id: DENSE_BF16_CODEC.codec_id,
                resident_encoding: WeightEncoding::DenseBf16,
                codec: TensorCodecSpec::Dense,
                residency: PlannedResidency {
                    mode: ResidencyMode::Dense,
                    resident_bytes: 2,
                },
                transform: None,
            }],
            companions: Vec::new(),
            source_bytes: 2,
        };
        let error = read_logical_weights(&path, &plan, LogicalReadMode::Deferred)
            .err()
            .expect("a shape substitution must refuse");
        let error = error.to_string();
        assert!(
            error.contains("planned with stored shape [1]")
                && error.contains("loaded shape [2]")
                && error.contains("\"model.w\""),
            "{error}"
        );

        // The matching shape is accepted, so the refusal is about the substitution, not the fixture.
        let mut matching = plan.clone();
        matching.tensors[0].shape = vec![2];
        matching.tensors[0].source_bytes = 4;
        matching.tensors[0].residency.resident_bytes = 4;
        matching.source_bytes = 4;
        read_logical_weights(&path, &matching, LogicalReadMode::Deferred)
            .expect("the planned shape loads");
    }

    /// MLX's own converters agree with the gen-core spec decoders on every one of the 256 codes —
    /// independent implementations of the same tables, cross-checked bit for bit (NaN by class).
    #[test]
    fn mlx_device_decoders_agree_with_the_gen_core_references_for_all_256_codes() {
        let codes: Vec<u8> = (0..=255).collect();
        let array = Array::from_slice(&codes, &[256]);
        for (what, decoded, reference) in [
            (
                "e4m3",
                super::e4m3_bytes_to_f32(&array).unwrap(),
                gen_core::fp8_e4m3fn_to_f32 as fn(u8) -> f32,
            ),
            (
                "e5m2",
                super::e5m2_bytes_to_f32(&array).unwrap(),
                gen_core::fp8_e5m2_to_f32,
            ),
            (
                "e8m0",
                super::e8m0_bytes_to_f32(&array).unwrap(),
                gen_core::e8m0_to_f32,
            ),
        ] {
            let decoded = decoded.as_slice::<f32>();
            for (code, got) in codes.iter().zip(decoded) {
                let expected = reference(*code);
                assert!(
                    (got.is_nan() && expected.is_nan()) || got.to_bits() == expected.to_bits(),
                    "{what} code {code:#04x}: mlx {got}, reference {expected}"
                );
            }
        }
    }

    #[test]
    fn logical_weights_cancelable_stops_at_tensor_boundary_clears_activity_and_recovers() {
        use std::sync::{Arc, Mutex};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("transformer.safetensors");
        // Two non-dense FP8 tensors (256 bytes each): in `LogicalReadMode::Eager`, each tensor's
        // `decode` + `eval()` reads its own payload from disk inside the tensor loop, whereas in
        // `LogicalReadMode::Deferred` only the header is read until evaluation.
        let payload0 = vec![0x38u8; 16 * 16]; // 1.0 in F8_E4M3
        let payload1 = vec![0x40u8; 16 * 16]; // 2.0 in F8_E4M3
        write_safetensors(
            &path,
            &[
                ("w0", "F8_E4M3", &[16, 16], payload0),
                ("w1", "F8_E4M3", &[16, 16], payload1),
            ],
        );
        let raw = std::fs::read(&path).unwrap();
        let header_len = 8 + u64::from_le_bytes(raw[..8].try_into().unwrap());
        let file_len = raw.len() as u64;
        assert_eq!(file_len, header_len + 512);

        let plan = LogicalWeightPlan {
            mapping_id: "test-cancel",
            tensors: vec![
                LogicalTensorPlan {
                    logical_key: "w0".into(),
                    physical_key: "w0".into(),
                    shape: vec![16, 16],
                    encoding: WeightEncoding::Fp8E4M3,
                    source_bytes: 256,
                    codec_id: FP8_E4M3_SCALAR_CODEC.codec_id,
                    resident_encoding: WeightEncoding::DenseBf16,
                    codec: TensorCodecSpec::ScalarFp8 {
                        scale: ScalarScaleSource::Unit,
                        input_scale: None,
                        full_precision_matrix_mult: false,
                    },
                    residency: PlannedResidency {
                        mode: ResidencyMode::Dense,
                        resident_bytes: 512,
                    },
                    transform: None,
                },
                LogicalTensorPlan {
                    logical_key: "w1".into(),
                    physical_key: "w1".into(),
                    shape: vec![16, 16],
                    encoding: WeightEncoding::Fp8E4M3,
                    source_bytes: 256,
                    codec_id: FP8_E4M3_SCALAR_CODEC.codec_id,
                    resident_encoding: WeightEncoding::DenseBf16,
                    codec: TensorCodecSpec::ScalarFp8 {
                        scale: ScalarScaleSource::Unit,
                        input_scale: None,
                        full_precision_matrix_mult: false,
                    },
                    residency: PlannedResidency {
                        mode: ResidencyMode::Dense,
                        resident_bytes: 512,
                    },
                    transform: None,
                },
            ],
            companions: Vec::new(),
            source_bytes: 512,
        };

        // 1. Deferred mode must NOT fabricate payload progress before disk I/O happens.
        {
            let deferred_events = Arc::new(Mutex::new(Vec::new()));
            let sink = deferred_events.clone();
            let _observer = gen_core::LoadActivityObserver::new(move |ev| {
                sink.lock().unwrap().push(ev);
            });
            let fresh = gen_core::CancelFlag::new();
            let deferred =
                read_logical_weights_cancelable(&path, &plan, LogicalReadMode::Deferred, &fresh)
                    .expect("deferred logical read must succeed");
            assert_eq!(deferred.receipt.tensor_count, 2);
            let observed = deferred_events.lock().unwrap();
            assert_eq!(observed.last(), Some(&None));
            let max_bytes = observed
                .iter()
                .flatten()
                .map(|a| a.bytes_read)
                .max()
                .unwrap_or(0);
            assert_eq!(
                max_bytes, header_len,
                "Deferred read must only report header bytes ({header_len}), never fabricated payload bytes"
            );
            for a in observed.iter().flatten() {
                assert_eq!(a.total_bytes, Some(file_len));
                assert!(a.bytes_read <= file_len);
            }
        }

        // 2. Eager mode cancels strictly AFTER header parse AND after tensor 0's payload is read
        //    from disk (header_len < bytes_read < file_len), BEFORE tensor 1 is read/decoded.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let sink = events.clone();
            let cancel = gen_core::CancelFlag::new();
            let trigger = cancel.clone();
            let _observer = gen_core::LoadActivityObserver::new(move |ev| {
                if ev.as_ref().is_some_and(|a| {
                    a.phase == gen_core::LoadActivityPhase::Loading
                        && a.bytes_read > header_len
                        && a.bytes_read < file_len
                }) {
                    trigger.cancel();
                }
                sink.lock().unwrap().push(ev);
            });

            let mut materialize_called = false;
            let mut materialize = |weights: &mut Weights| {
                materialize_called = true;
                weights.materialize()
            };
            let err = read_logical_weights_cancelable(
                &path,
                &plan,
                LogicalReadMode::Eager(&mut materialize),
                &cancel,
            )
            .err()
            .expect("mid-tensor cancel must abort logical weight read");
            assert!(
                matches!(err, Error::Canceled),
                "expected Canceled, got {err}"
            );
            assert!(
                !materialize_called,
                "mid-tensor cancel must abort inside the tensor loop before materialize()"
            );
            let observed = events.lock().unwrap();
            assert_eq!(
                observed.last(),
                Some(&None),
                "cancelled logical read must clear LoadActivity"
            );
            let max_bytes = observed
                .iter()
                .flatten()
                .filter(|a| a.phase == gen_core::LoadActivityPhase::Loading)
                .map(|a| a.bytes_read)
                .max()
                .unwrap_or(0);
            assert!(
                max_bytes > header_len && max_bytes < file_len,
                "expected mid-tensor cancel strictly after tensor 0 ({header_len} < {max_bytes} < {file_len})"
            );
        }

        // 3. Recovery run with fresh request (`LoadActivityObserver` + `CancelFlag`) succeeds
        //    cleanly with monotonic per-phase, bounded progress.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let sink = events.clone();
            let _observer = gen_core::LoadActivityObserver::new(move |ev| {
                sink.lock().unwrap().push(ev);
            });
            let fresh = gen_core::CancelFlag::new();
            let mut materialize_ok = |weights: &mut Weights| weights.materialize();
            let loaded = read_logical_weights_cancelable(
                &path,
                &plan,
                LogicalReadMode::Eager(&mut materialize_ok),
                &fresh,
            )
            .expect("subsequent logical read must succeed");
            assert_eq!(loaded.receipt.tensor_count, 2);
            assert_eq!(loaded.weights.len(), 2);
            let observed = events.lock().unwrap();
            assert_eq!(observed.last(), Some(&None));
            for phase in [
                gen_core::LoadActivityPhase::Checking,
                gen_core::LoadActivityPhase::Loading,
            ] {
                let bytes: Vec<u64> = observed
                    .iter()
                    .flatten()
                    .filter(|a| a.phase == phase)
                    .map(|a| a.bytes_read)
                    .collect();
                assert!(
                    bytes.windows(2).all(|w| w[0] <= w[1]),
                    "recovery {phase:?} bytes_read regressed: {bytes:?}"
                );
                if phase == gen_core::LoadActivityPhase::Loading {
                    assert_eq!(bytes.last(), Some(&file_len));
                }
            }
            for a in observed.iter().flatten() {
                assert_eq!(a.total_bytes, Some(file_len));
                assert!(a.bytes_read <= file_len);
                if let Some(comp_total) = a.component_total_bytes {
                    assert!(a.component_bytes_read <= comp_total);
                }
            }
        }
    }
}
