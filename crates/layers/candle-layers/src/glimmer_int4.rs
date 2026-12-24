//! Native operations on the publisher's Glimmer INT4 grid.
use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::linear::NativeLinearWeight;
use candle_quant_kernels::block_gemv::{self, Int4};
use core_llm::glimmer::int4::{Format, Matrix, Plan, KV_GROUP};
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

/// Whether a product runs in the fixed order, in which no row's bits depend on the others. Two
/// launches cover the rows of a drafter's block. Longer inputs are prefill tiles.
fn takes_fixed_order(format: Format, rows: usize) -> bool {
    format == Format::FractionalQ4 && rows <= 2 * block_gemv::MAX_ROWS
}

/// Bytes of one decoded weight tile of a prompt's product. A tile holds whole output rows, so
/// no tile splits a sum.
const PROMPT_TILE_BYTES: usize = 64 << 20;

/// The output rows of each decoded tile, of at most `bytes`, of an `rows x cols` matrix.
fn prompt_tiles(
    (rows, cols): (usize, usize),
    dtype: DType,
    bytes: usize,
) -> impl Iterator<Item = Range<usize>> {
    let stride = (bytes / (cols * dtype.size_in_bytes())).max(1);
    (0..rows)
        .step_by(stride)
        .map(move |first| first..(first + stride).min(rows))
}

/// The product of BF16 rows `x`, or of eight-bit codes and the scale of each row. A continuation
/// reads each weight once for all its rows, in the fixed order.
fn text_product(weight: Int4<'_>, x: &Tensor, scales: Option<&Tensor>) -> Result<Tensor> {
    #[cfg(feature = "model-inference-proof")]
    if fp64_proof::active() {
        return fp64_proof::product(weight, x, scales);
    }
    if takes_fixed_order(Format::FractionalQ4, x.dim(0)?) {
        block_gemv::int4(weight, x, scales)
    } else {
        prompt_product(weight, x, scales, PROMPT_TILE_BYTES)
    }
}

/// The product of a prompt. One launch decodes a tile of the same BF16 weights, and cuBLAS
/// multiplies it by all the rows.
fn prompt_product(
    weight: Int4<'_>,
    x: &Tensor,
    scales: Option<&Tensor>,
    tile_bytes: usize,
) -> Result<Tensor> {
    let tokens = x.dim(0)?;
    // Eight-bit codes multiply in FP32: their sum is scaled before it rounds to BF16.
    let dtype = if scales.is_some() {
        DType::F32
    } else {
        DType::BF16
    };
    let x = x.to_dtype(dtype)?;
    let scales = scales.map(|s| s.reshape((tokens, 1))).transpose()?;
    let (rows, width) = weight.codes.dims2()?;
    let parts = prompt_tiles((rows, 2 * width), dtype, tile_bytes)
        .map(|tile| {
            let part = |t: &Tensor| t.narrow(0, tile.start, tile.len());
            let (codes, factors) = (part(weight.codes)?, part(weight.scales)?);
            let tile = Int4 {
                codes: &codes,
                scales: &factors,
                offsets: &part(weight.offsets)?,
            };
            let y = x.matmul(&block_gemv::decode_int4(tile, dtype)?.t()?)?;
            match &scales {
                Some(s) => y.broadcast_mul(s)?.to_dtype(DType::BF16),
                None => Ok(y),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts, 1)
}

/// The kernel probe's reference for the rounding of both routes.
#[cfg(feature = "model-inference-proof")]
pub mod fp64_proof {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
    }

    /// Run `f`, whose INT4 text products add up in FP64 and stay in FP64.
    pub fn run<T>(f: impl FnOnce() -> T) -> T {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                ACTIVE.set(false);
            }
        }
        assert!(!ACTIVE.replace(true));
        let _reset = Reset;
        f()
    }

    pub(super) fn active() -> bool {
        ACTIVE.get()
    }

    pub(super) fn product(weight: Int4<'_>, x: &Tensor, scales: Option<&Tensor>) -> Result<Tensor> {
        let x = x.to_dtype(DType::F64)?;
        let (rows, width) = weight.codes.dims2()?;
        let parts = prompt_tiles((rows, 2 * width), DType::F64, PROMPT_TILE_BYTES)
            .map(|tile| {
                let part = |t: &Tensor| t.narrow(0, tile.start, tile.len());
                let (codes, factors) = (part(weight.codes)?, part(weight.scales)?);
                let tile = Int4 {
                    codes: &codes,
                    scales: &factors,
                    offsets: &part(weight.offsets)?,
                };
                let w = block_gemv::decode_int4(tile, DType::F32)?.to_dtype(DType::F64)?;
                x.matmul(&w.t()?)
            })
            .collect::<Result<Vec<_>>>()?;
        let y = Tensor::cat(&parts, 1)?;
        match scales {
            Some(s) => y.broadcast_mul(&s.to_dtype(DType::F64)?.reshape(((), 1))?),
            None => Ok(y),
        }
    }
}

/// The I8-valued codes, carried in F32, and the rounded F16 scale of each token, from Candle
/// operations alone. Diagnostics compare [`block_gemv::quantize_rows`] with them.
#[cfg(any(test, feature = "model-inference-proof"))]
pub fn activation_witness(x: &Tensor) -> Result<(Tensor, Tensor)> {
    let x = x.to_dtype(DType::F32)?;
    let amax = x.abs()?.max_keepdim(candle_core::D::Minus1)?;
    let divisor = Tensor::new(127f32, x.device())?;
    let scale = amax
        .broadcast_div(&divisor)?
        .maximum(core_llm::glimmer::int4::MIN_SCALE)?
        .to_dtype(DType::F16)?;
    let ratio = x.broadcast_div(&scale.to_dtype(DType::F32)?)?;
    Ok((round_ties_even(&ratio)?.clamp(-127f32, 127f32)?, scale))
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
        if let (Format::FractionalQ4, Some(offsets), false) =
            (self.matrix.format(), &self.shift, tiled)
        {
            let weight = Int4 {
                codes: &self.codes,
                scales: &self.scales,
                offsets,
            };
            if !self.matrix.dynamic_input() {
                return text_product(weight, &x, None)?.reshape(output_shape);
            }
            let (codes, scales) = block_gemv::quantize_rows(&x)?;
            #[cfg(feature = "model-inference-proof")]
            if let Some(observe) = W4A8.with(std::cell::Cell::get) {
                let scales = scales.to_dtype(DType::F16)?.reshape(((), 1))?;
                observe(&self.module, &codes.to_dtype(DType::F32)?, &scales);
            }
            return text_product(weight, &codes, Some(&scales))?.reshape(output_shape);
        }
        let x = if bias.is_some() || widen {
            // Match the vision addmm epilogue: one BF16 round after bias.
            x.to_dtype(DType::F32)?
        } else {
            x
        };
        let mut parts = Vec::new();
        let mut append = |tile: Range<usize>| -> Result<()> {
            let w = self.rows(|t| t.narrow(0, tile.start, tile.len()))?;
            let mut y = x.matmul(&w.to_dtype(x.dtype())?.t()?)?;
            #[cfg(feature = "model-inference-proof")]
            if let Some((w4a16_proof::Arm::Stock, witness)) = control {
                witness(&self.module, tile.start, &x, &w, &y);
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

    /// Only continuations of the fractional format take the fixed order.
    #[test]
    fn prompts_and_vision_keep_their_products() {
        for (format, rows, fixed) in [
            (Format::FractionalQ4, 1, true),
            (Format::FractionalQ4, 16, true),
            (Format::FractionalQ4, 17, false),
            (Format::AffineQ4, 1, false),
            (Format::SignedQ8, 1, false),
        ] {
            assert_eq!(takes_fixed_order(format, rows), fixed, "{format:?} {rows}");
        }
    }

    #[test]
    fn prompt_tiles_hold_whole_rows_within_their_bytes() {
        let sizes = |dims, dtype| {
            let tiles: Vec<_> = prompt_tiles(dims, dtype, PROMPT_TILE_BYTES).collect();
            assert_eq!(tiles.first().unwrap().start, 0);
            assert_eq!(tiles.last().unwrap().end, dims.0);
            assert!(tiles.windows(2).all(|t| t[0].end == t[1].start));
            let largest = tiles.iter().map(|t| t.len()).max().unwrap();
            assert!(largest * dims.1 * dtype.size_in_bytes() <= PROMPT_TILE_BYTES);
            tiles.len()
        };
        // The query, gate and down matrices, for BF16 inputs and for eight-bit codes.
        for (dims, plain, dynamic) in [
            ((4096, 6656), 1, 2),
            ((19_968, 6656), 4, 8),
            ((6656, 19_968), 4, 8),
        ] {
            assert_eq!(sizes(dims, DType::BF16), plain, "{dims:?}");
            assert_eq!(sizes(dims, DType::F32), dynamic, "{dims:?}");
        }
        // A row wider than a tile still has a tile of its own.
        assert_eq!(prompt_tiles((3, 64), DType::F32, 8).count(), 3);
    }

    /// Both routes multiply the stored weights and the activation codes of the publisher. Here
    /// every sum is exact, so the two orders agree to the last bit.
    #[test]
    fn prompts_and_continuations_use_the_published_operands() -> Result<()> {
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
        let expected = x
            .to_dtype(DType::F32)?
            .matmul(&dense)?
            .to_dtype(DType::BF16)?
            .to_vec2::<bf16>()?;
        let bits = |y: Tensor| y.to_vec2::<bf16>();
        assert_eq!(bits(text_product(weight, &x, None)?)?, expected);
        let (codes, scale) = activation_witness(&x)?;
        assert_eq!(
            scale.flatten_all()?.to_vec1::<f16>()?,
            [1., 2., 0.5].map(f16::from_f32)
        );
        let (c, s) = block_gemv::quantize_rows(&x)?;
        assert_eq!(
            c.to_dtype(DType::F32)?.to_vec2::<f32>()?,
            codes.to_vec2::<f32>()?
        );
        assert_eq!(s.to_vec1::<f32>()?, [1., 2., 0.5]);
        // A scale that is no power of two shows a sum that rounds before it is scaled.
        for scales in [s, Tensor::new(&[0.3f32, 1.7, 0.9], dev)?] {
            let expected = codes
                .matmul(&dense)?
                .broadcast_mul(&scales.reshape((3, 1))?)?
                .to_dtype(DType::BF16)?
                .to_vec2::<bf16>()?;
            assert_eq!(bits(text_product(weight, &c, Some(&scales))?)?, expected);
            #[cfg(feature = "model-inference-proof")]
            {
                let exact = fp64_proof::run(|| text_product(weight, &c, Some(&scales)))?;
                let sums = codes.matmul(&dense)?.to_dtype(DType::F64)?;
                let scales = scales.reshape((3, 1))?.to_dtype(DType::F64)?;
                assert_eq!(
                    exact.to_vec2::<f64>()?,
                    sums.broadcast_mul(&scales)?.to_vec2::<f64>()?
                );
                assert!(!fp64_proof::active());
            }
            // One, two and all three output rows in a tile. The CPU multiplies no BF16
            // matrices, so only the GPU probe covers a prompt without codes.
            for tile in [4 * k, 8 * k, PROMPT_TILE_BYTES] {
                assert_eq!(
                    bits(prompt_product(weight, &c, Some(&scales), tile)?)?,
                    expected
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rtne_per_token_fp16_floor_and_saturation() -> Result<()> {
        let x = Tensor::from_slice(&oracle::tokens(), (2, 2, 8), &Device::Cpu)?
            .to_dtype(DType::BF16)?;
        let (codes, scales) = activation_witness(&x)?;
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
