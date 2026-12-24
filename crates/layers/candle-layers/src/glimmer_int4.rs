//! Native operations on the publisher's Glimmer INT4 grid.
use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::linear::NativeLinearWeight;
use candle_quant_kernels::block_gemv::{self, Int4};
use core_llm::glimmer::int4::{Format, Matrix, Plan, KV_GROUP, MIN_SCALE};
use std::ops::Range;

/// Round normalized FP32 quantizer inputs (|x| < 256) to nearest, ties to
/// even. At 1.5 * 2^23 the FP32 spacing on both sides is 1. Candle's
/// `round` instead rounds half-integers away from zero.
pub fn round_ties_even(x: &Tensor) -> Result<Tensor> {
    if x.dtype() != DType::F32 {
        candle_core::bail!("Glimmer quantizer requires F32 ratios")
    }
    const SHIFT: f64 = 12_582_912.;
    (x + SHIFT)? - SHIFT
}

fn unpack(bytes: &Tensor, group: usize) -> Result<Tensor> {
    let packed = bytes.to_dtype(DType::F32)?;
    let hi = (&packed * 0.0625)?.floor()?;
    let lo = (&packed - (&hi * 16.)?)?;
    Tensor::stack(&[lo, hi], 2)?.reshape(((), group))
}

/// Decode the channel groups of one global K or V block, flattened
/// across batch, head and token. The offset is added before scaling.
pub fn decode_fractional(codes: &Tensor, scales: &Tensor, offsets: &Tensor) -> Result<Tensor> {
    let (rows, width) = codes.dims2()?;
    if width != KV_GROUP / 2
        || codes.dtype() != DType::U8
        || [scales, offsets]
            .iter()
            .any(|p| p.dims() != [rows, 1] || p.dtype() != DType::F16)
    {
        candle_core::bail!("invalid Glimmer Q4 KV operands")
    }
    decode(Format::FractionalQ4, KV_GROUP, codes, scales, Some(offsets))
}

fn decode(
    format: Format,
    group: usize,
    codes: &Tensor,
    scales: &Tensor,
    shift: Option<&Tensor>,
) -> Result<Tensor> {
    let scales = scales.to_dtype(DType::F32)?.reshape(((), 1))?;
    let shift = shift
        .map(|p| p.to_dtype(DType::F32)?.reshape(((), 1)))
        .transpose()?;
    let values = match (format, shift) {
        (Format::FractionalQ4, Some(offset)) => unpack(codes, group)?
            .broadcast_add(&offset)?
            .broadcast_mul(&scales)?,
        (Format::AffineQ4, Some(min)) => unpack(codes, group)?
            .broadcast_mul(&scales)?
            .broadcast_add(&min)?,
        (Format::SignedQ8, None) => {
            // Candle has no I8 storage. Preserve the publisher's two's complement
            // bytes unchanged and sign-extend only the requested tile.
            let bytes = codes.to_dtype(DType::F32)?;
            let signed = (&bytes - bytes.ge(128f32)?.to_dtype(DType::F32)?.affine(256., 0.)?)?;
            signed.reshape(((), group))?.broadcast_mul(&scales)?
        }
        _ => candle_core::bail!("wrong Glimmer shift operand"),
    };
    values.to_dtype(DType::BF16)?.reshape((codes.dim(0)?, ()))
}

/// Return I8-valued codes carried in F32 and the rounded F16 scale. A
/// matmul receives the integer codes, then scales the FP32 accumulator
/// per token. Casting the dequantized activation to BF16 first would
/// introduce an extra rounding absent from the QAT recipe.
fn quantize_activation(x: &Tensor) -> Result<(Tensor, Tensor)> {
    let x = x.to_dtype(DType::F32)?;
    let amax = x.abs()?.max_keepdim(D::Minus1)?;
    let divisor = Tensor::new(127f32, x.device())?;
    let scale = amax
        .broadcast_div(&divisor)?
        .maximum(MIN_SCALE)?
        .to_dtype(DType::F16)?;
    let ratio = x.broadcast_div(&scale.to_dtype(DType::F32)?)?;
    Ok((round_ties_even(&ratio)?.clamp(-127f32, 127f32)?, scale))
}

/// Whether a product runs in the fixed order, in which no row's bits depend on the others. Longer
/// inputs are prefill tiles.
fn takes_fixed_order(format: Format, rows: usize) -> bool {
    format == Format::FractionalQ4 && rows <= block_gemv::MAX_ROWS
}

/// The fixed-order product of BF16 rows `x`, with `dynamic` eight-bit activations. Each weight is
/// read once for all rows, and decodes to the BF16 values of the tiled product. `observe` sees the
/// activation codes and the scale of each row.
fn fixed_order(
    weight: Int4<'_>,
    x: &Tensor,
    dynamic: bool,
    observe: impl FnOnce(&Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    if !dynamic {
        return block_gemv::int4(weight, x, None);
    }
    let (codes, scales) = block_gemv::quantize_rows(x)?;
    observe(&codes, &scales)?;
    block_gemv::int4(weight, &codes, Some(&scales))
}

/// Observe the same activation quantizer on a captured diagnostic input.
#[cfg(feature = "model-inference-proof")]
pub fn activation_witness(x: &Tensor) -> Result<(Tensor, Tensor)> {
    quantize_activation(x)
}

/// Module name, integer codes in F32 and F16 scale of one W4A8 projection.
#[cfg(feature = "model-inference-proof")]
pub type W4A8Witness = fn(&str, &Tensor, &Tensor);

#[cfg(feature = "model-inference-proof")]
thread_local! {
    static W4A8: std::cell::Cell<Option<W4A8Witness>> = const { std::cell::Cell::new(None) };
}

/// Observe the codes and scale that each W4A8 projection multiplies.
#[cfg(feature = "model-inference-proof")]
pub fn w4a8_witness(witness: Option<W4A8Witness>) {
    W4A8.with(|slot| assert_ne!(slot.replace(witness).is_some(), witness.is_some()));
}

// Explicit numerical proof scope only. A normal packed operand has no
// activation override, and W4A8 and the vision operands never use this scope.
#[cfg(feature = "model-inference-proof")]
pub mod w4a16_proof {
    use super::Tensor;
    use std::cell::Cell;

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum Arm {
        Stock,
        F32NativeTiles,
        F32ReferenceTiles,
    }

    pub type Witness = fn(&str, usize, &Tensor, &Tensor, &Tensor);
    thread_local! {
        static CONTROL: Cell<Option<(Arm, Witness)>> = const { Cell::new(None) };
    }

    pub fn run(arm: Arm, witness: Witness, f: impl FnOnce()) {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                CONTROL.set(None);
            }
        }
        assert!(CONTROL.get().is_none());
        CONTROL.set(Some((arm, witness)));
        let _reset = Reset;
        f();
    }

    /// Whether an arm replaces the tiled products of every call.
    pub fn active() -> bool {
        CONTROL.get().is_some()
    }

    pub(super) fn control() -> Option<(Arm, Witness)> {
        CONTROL.get()
    }

    #[cfg(test)]
    #[test]
    fn scope_restores_control_after_unwind() {
        fn witness(_: &str, _: usize, _: &Tensor, _: &Tensor, _: &Tensor) {}
        assert!(control().is_none());
        let failed = std::panic::catch_unwind(|| {
            run(Arm::F32NativeTiles, witness, || {
                assert!(matches!(control(), Some((Arm::F32NativeTiles, _))));
                panic!("proof interruption");
            });
        });
        assert!(failed.is_err());
        assert!(control().is_none());
        run(Arm::Stock, witness, || {
            assert!(matches!(control(), Some((Arm::Stock, _))));
        });
        assert!(control().is_none());
    }
}

/// A checkpoint-native projection or embedding. Install the returned
/// operand under `<module>.weight` in `Weights::from_map_with_native`.
pub struct Packed {
    matrix: Matrix,
    #[cfg(feature = "model-inference-proof")]
    module: String,
    codes: Tensor,
    scales: Tensor,
    shift: Option<Tensor>,
}

impl Packed {
    /// Load from the sealed shard reader. Each read names the *actual*
    /// tensor and a byte range relative to its payload. In particular
    /// this bypasses Candle's signed-int conversion for the vision Q8s.
    pub fn load(
        plan: &Plan,
        module: &str,
        device: &Device,
        mut read: impl FnMut(&str, Range<usize>) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let Some(matrix) = plan.matrix(module) else {
            candle_core::bail!("not a Glimmer INT4 operand: {module}")
        };
        let rows = matrix.dims().0;
        let format = matrix.format();
        let mut load = |suffix: &str, dtype: DType, width: usize| -> Result<Tensor> {
            let name = format!("{module}.{suffix}");
            let stride = width * dtype.size_in_bytes();
            let output = Tensor::zeros((rows, width), dtype, device)?;
            for tile in matrix.tiles(rows) {
                core_llm::check_load_canceled().map_err(candle_core::Error::wrap)?;
                let bytes = read(&name, tile.start * stride..tile.end * stride)?;
                if bytes.len() != tile.len() * stride {
                    candle_core::bail!("wrong Glimmer payload length: {name}")
                }
                if format == Format::SignedQ8 && dtype == DType::U8 && bytes.contains(&128) {
                    candle_core::bail!("invalid Glimmer signed code -128: {name}")
                }
                let part = Tensor::from_raw_buffer(&bytes, dtype, &[tile.len(), width], device)?;
                output.slice_set(&part, 0, tile.start)?;
            }
            Ok(output)
        };
        Ok(Self {
            matrix,
            #[cfg(feature = "model-inference-proof")]
            module: module.to_owned(),
            codes: load(format.codes(), DType::U8, matrix.code_width())?,
            scales: load("weight_scale", DType::F16, matrix.groups())?,
            shift: format
                .shift()
                .map(|key| load(key, DType::F16, matrix.groups()))
                .transpose()?,
        })
    }

    fn rows(&self, select: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
        decode(
            self.matrix.format(),
            self.matrix.format().group(),
            &select(&self.codes)?,
            &select(&self.scales)?,
            self.shift.as_ref().map(select).transpose()?.as_ref(),
        )
    }
}

impl NativeLinearWeight for Packed {
    fn forward(&self, x: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        let (rows, cols) = self.dims();
        if self.matrix.embedding()
            || x.dtype() != DType::BF16
            || x.dim(D::Minus1)? != cols
            || bias.is_some() != self.matrix.biased()
            || bias.is_some_and(|b| b.dtype() != DType::BF16 || b.dims() != [rows])
        {
            candle_core::bail!("invalid Glimmer packed linear input or bias")
        }
        let mut output_shape = x.dims().to_vec();
        *output_shape.last_mut().unwrap() = rows;
        let x = x.reshape(((), cols))?.contiguous()?;
        #[cfg(feature = "model-inference-proof")]
        let control = (self.matrix.format() == Format::FractionalQ4
            && !self.matrix.dynamic_input()
            && bias.is_none())
        .then(w4a16_proof::control)
        .flatten();
        #[cfg(feature = "model-inference-proof")]
        let widen = control.is_some_and(|(arm, _)| arm != w4a16_proof::Arm::Stock);
        #[cfg(not(feature = "model-inference-proof"))]
        let widen = false;
        #[cfg(feature = "model-inference-proof")]
        let tiled = control.is_some();
        #[cfg(not(feature = "model-inference-proof"))]
        let tiled = false;
        if let (Some(offsets), false) = (&self.shift, tiled) {
            if takes_fixed_order(self.matrix.format(), x.dim(0)?) {
                let weight = Int4 {
                    codes: &self.codes,
                    scales: &self.scales,
                    offsets,
                };
                let dynamic = self.matrix.dynamic_input();
                let y = fixed_order(weight, &x, dynamic, |_codes, _scales| {
                    #[cfg(feature = "model-inference-proof")]
                    if let Some(observe) = W4A8.with(std::cell::Cell::get) {
                        let scales = _scales.to_dtype(DType::F16)?.reshape(((), 1))?;
                        observe(&self.module, &_codes.to_dtype(DType::F32)?, &scales);
                    }
                    Ok(())
                })?;
                return y.reshape(output_shape);
            }
        }
        let (x, scale) = if self.matrix.dynamic_input() {
            let (codes, scale) = quantize_activation(&x)?;
            #[cfg(feature = "model-inference-proof")]
            if let Some(observe) = W4A8.with(std::cell::Cell::get) {
                observe(&self.module, &codes, &scale);
            }
            (codes, Some(scale.to_dtype(DType::F32)?))
        } else if bias.is_some() || widen {
            // Match the vision addmm epilogue: one BF16 round after bias.
            (x.to_dtype(DType::F32)?, None)
        } else {
            (x, None)
        };
        let mut parts = Vec::new();
        let mut append = |tile: Range<usize>| -> Result<()> {
            let w = self.rows(|t| t.narrow(0, tile.start, tile.len()))?;
            let mut y = x.matmul(&w.to_dtype(x.dtype())?.t()?)?;
            #[cfg(feature = "model-inference-proof")]
            if let Some((w4a16_proof::Arm::Stock, witness)) = control {
                witness(&self.module, tile.start, &x, &w, &y);
            }
            if let Some(s) = &scale {
                y = y.broadcast_mul(s)?;
            }
            if let Some(b) = bias {
                y = y.broadcast_add(&b.narrow(0, tile.start, tile.len())?.to_dtype(DType::F32)?)?;
            }
            parts.push(y.to_dtype(DType::BF16)?);
            Ok(())
        };
        #[cfg(feature = "model-inference-proof")]
        let reference_tiles =
            control.is_some_and(|(arm, _)| arm == w4a16_proof::Arm::F32ReferenceTiles);
        #[cfg(not(feature = "model-inference-proof"))]
        let reference_tiles = false;
        if reference_tiles {
            for first in (0..rows).step_by(1024) {
                append(first..(first + 1024).min(rows))?;
            }
        } else {
            for tile in self.matrix.tiles(rows) {
                append(tile)?;
            }
        }
        Tensor::cat(&parts, 1)?.reshape(output_shape)
    }

    fn dense_weight(&self) -> Result<Tensor> {
        candle_core::bail!("Glimmer packed weights require tiled execution")
    }
    fn supports_embedding_lookup(&self) -> bool {
        self.matrix.embedding()
    }
    fn embedding_lookup(&self, ids: &Tensor, dtype: DType) -> Result<Tensor> {
        if !self.matrix.embedding() || dtype != DType::BF16 || ids.elem_count() == 0 {
            candle_core::bail!("invalid Glimmer embedding request")
        }
        let mut shape = ids.dims().to_vec();
        shape.push(self.dims().1);
        let ids = ids.flatten_all()?.contiguous()?;
        let mut parts = Vec::new();
        for tile in self.matrix.tiles(ids.elem_count()) {
            let idx = ids.narrow(0, tile.start, tile.len())?;
            parts.push(self.rows(|t| t.index_select(&idx, 0))?);
        }
        Tensor::cat(&parts, 0)?.reshape(shape)
    }
    fn checkpoint_bias_dtype(&self) -> Option<DType> {
        self.matrix.biased().then_some(DType::BF16)
    }
    fn format_id(&self) -> &'static str {
        self.matrix.format_id()
    }
    fn resident_bytes(&self) -> u64 {
        self.matrix.packed_bytes()
    }
    fn dims(&self) -> (usize, usize) {
        self.matrix.dims()
    }
    fn device(&self) -> &Device {
        self.codes.device()
    }
}

#[cfg(test)]
#[path = "../../../llm/test-support/glimmer_int4.rs"]
mod oracle;

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    #[test]
    fn published_grids_round_once() -> Result<()> {
        let dev = &Device::Cpu;
        let scales = Tensor::from_slice(&oracle::SCALES, (1, 2), dev)?;
        let shift = Tensor::from_slice(&oracle::SHIFT, (1, 2), dev)?;
        for format in [Format::FractionalQ4, Format::AffineQ4, Format::SignedQ8] {
            let bytes = if format == Format::SignedQ8 {
                oracle::SIGNED.map(|i| i as u8).repeat(8)
            } else {
                oracle::NIBBLES.repeat(format.group() / 8)
            };
            let codes = Tensor::from_slice(&bytes, (1, bytes.len()), dev)?;
            let actual = decode(
                format,
                format.group(),
                &codes,
                &scales,
                format.shift().map(|_| &shift),
            )?;
            let bits = actual
                .flatten_all()?
                .to_vec1::<bf16>()?
                .into_iter()
                .map(bf16::to_bits)
                .collect::<Vec<_>>();
            assert_eq!(bits, oracle::expected(format));
        }
        Ok(())
    }

    /// Only continuations of the fractional format leave the tiled products.
    #[test]
    fn prompts_and_vision_keep_the_tiled_products() {
        for (format, rows, fixed) in [
            (Format::FractionalQ4, 1, true),
            (Format::FractionalQ4, 8, true),
            (Format::FractionalQ4, 9, false),
            (Format::AffineQ4, 1, false),
            (Format::SignedQ8, 1, false),
        ] {
            assert_eq!(takes_fixed_order(format, rows), fixed, "{format:?} {rows}");
        }
    }

    /// The fixed-order product decodes the weights and activations of the tiled one. Here every
    /// sum is exact, so the two orders agree to the last bit.
    #[test]
    fn fixed_order_products_use_the_tiled_operands() -> Result<()> {
        let dev = &Device::Cpu;
        let (n, k) = (3, 512);
        let codes = (0..n * k / 2).map(|i| (i * 73 + i / 5) as u8);
        let codes = Tensor::from_iter(codes, dev)?.reshape((n, k / 2))?;
        let params = |v: [f32; 6]| Tensor::from_slice(&v.map(f16::from_f32), (n, 2), dev);
        let scales = params([0.5, 1., 0.25, 2., 1., 0.5])?;
        let offsets = params([-7., -8., 0., -4., -7.5, 1.])?;
        let weight = Int4 {
            codes: &codes,
            scales: &scales,
            offsets: &offsets,
        };
        let dense = decode(Format::FractionalQ4, 256, &codes, &scales, Some(&offsets))?;
        let dense = dense.to_dtype(DType::F32)?.t()?;
        // Integers with a largest magnitude of 127, 254 and 63.5: scales 1, 2 and 0.5.
        let x = (0..3 * k).map(|i| match (i / k, i % k) {
            (row, 0) => [127., -254., 63.5][row],
            (_, i) => ((i * 37 + i / 3) % 41) as f32 - 20.,
        });
        let x = Tensor::from_iter(x, dev)?
            .reshape((3, k))?
            .to_dtype(DType::BF16)?;
        let unseen = |_: &Tensor, _: &Tensor| candle_core::bail!("a BF16 input has no codes");
        let plain = fixed_order(weight, &x, false, unseen)?;
        let expected = x
            .to_dtype(DType::F32)?
            .matmul(&dense)?
            .to_dtype(DType::BF16)?;
        assert_eq!(plain.to_vec2::<bf16>()?, expected.to_vec2::<bf16>()?);
        let (codes, scale) = quantize_activation(&x)?;
        assert_eq!(
            scale.flatten_all()?.to_vec1::<f16>()?,
            [1., 2., 0.5].map(f16::from_f32)
        );
        let mut seen = false;
        let dynamic = fixed_order(weight, &x, true, |c, s| {
            seen = true;
            assert_eq!(
                c.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                codes.to_vec2::<f32>()?
            );
            assert_eq!(s.to_vec1::<f32>()?, [1., 2., 0.5]);
            Ok(())
        })?;
        assert!(seen);
        let expected = codes
            .matmul(&dense)?
            .broadcast_mul(&scale.to_dtype(DType::F32)?)?;
        let expected = expected.to_dtype(DType::BF16)?;
        assert_eq!(dynamic.to_vec2::<bf16>()?, expected.to_vec2::<bf16>()?);
        Ok(())
    }

    #[test]
    fn rtne_per_token_fp16_floor_and_saturation() -> Result<()> {
        let x = Tensor::from_slice(&oracle::tokens(), (2, 2, 8), &Device::Cpu)?
            .to_dtype(DType::BF16)?;
        let (codes, scales) = quantize_activation(&x)?;
        assert_eq!(
            codes.flatten_all()?.to_vec1::<f32>()?,
            oracle::ACTIVATION.map(f32::from)
        );
        assert_eq!(
            scales
                .flatten_all()?
                .to_vec1::<f16>()?
                .into_iter()
                .map(f16::to_bits)
                .collect::<Vec<_>>(),
            oracle::TOKEN_SCALES
        );
        Ok(())
    }
}
