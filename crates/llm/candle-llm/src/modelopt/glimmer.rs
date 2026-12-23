//! Native mixed Glimmer load. Supply the same source-sealed reader as
//! the header plan, and install each operator under `<module>.weight`
//! via Weights::from_map_with_native. Vision biases stay in the dense map.

use candle_core::{Device, Result};
#[cfg(any(feature = "cuda", test))]
use candle_core::{Tensor, D};
use candle_quant_kernels::{cublaslt::CUBLASLT_WORKSPACE_BYTES, Nvfp4Tensor};
use core_llm::modelopt::glimmer::{Format, Matrix};

/// One cuBLASLt workspace shared by every projection on a device.
pub const WORKSPACE_BYTES: usize = CUBLASLT_WORKSPACE_BYTES;
/// Bound quantizer scratch even for very long prefill. No tile splits K.
pub const MAX_ACTIVATION_ROWS: usize = 1024;

/// Device storage including atom padding. Each Fp8Linear also holds
/// a four-byte unit scale. NVFP4 globals and static inputs stay on host.
/// Bias and BF16 tensors are accounted for by their dense owner.
pub fn resident_bytes(matrix: Matrix) -> usize {
    let (n, k) = matrix.dims();
    match matrix.format() {
        Format::MxFp8 => n * k + n.next_multiple_of(128) * (k / 32).next_multiple_of(4) + 4,
        _ => n * (k / 2) + Nvfp4Tensor::scale_tensor_len(n, k),
    }
}

/// Upper bound on transient device tensor bytes besides input, final output
/// and shared workspace. Gather may compact U32 IDs and checks one status
/// word. Projection includes one BF16 layout copy, any padded activation,
/// F32 pack input, codes, scale atoms and tile outputs for assembly or bias.
/// W4A16 unpacks only in registers.
pub fn scratch_bytes(matrix: Matrix, tokens: usize) -> usize {
    if matrix.embedding() {
        return tokens.saturating_add(1).saturating_mul(4);
    }
    let (n, k) = matrix.dims();
    let m = tokens.min(MAX_ACTIVATION_ROWS);
    2 * m * k
        + match matrix.format() {
            Format::W4A4 { .. } => {
                let mp = m.next_multiple_of(candle_quant_kernels::NVFP4_M_ALIGN);
                mp * k * 6 + mp * k / 2 + Nvfp4Tensor::scale_tensor_len(mp, k) + 4 * mp * n
            }
            Format::MxFp8 => {
                let mp = m.next_multiple_of(32);
                5 * mp * k + mp.next_multiple_of(128) * (k / 32).next_multiple_of(4) + 4 * mp * n
            }
            Format::W4A16 { .. } if matrix.biased() => 4 * m * n,
            Format::W4A16 { .. } => 2 * m * n * usize::from(tokens > MAX_ACTIVATION_ROWS),
        }
}

/// Narrow before reshaping: Candle copies a strided reshape, and W4A16
/// vector loads need a 16-byte aligned start. Only a contiguous, aligned
/// W4A16 matrix without bias can write all rows directly in one launch.
#[cfg(any(feature = "cuda", test))]
fn project_rows(
    x: &Tensor,
    n: usize,
    direct_w4a16: bool,
    project: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let k = x.dim(D::Minus1)?;
    let m = x.elem_count() / k;
    let mut shape = x.dims().to_vec();
    *shape.last_mut().unwrap() = n;
    let aligned = |v: &Tensor| v.is_contiguous() && v.layout().start_offset().is_multiple_of(8);
    let run = |tile: &Tensor| {
        let tile = if aligned(tile) {
            tile.clone()
        } else {
            tile.force_contiguous()?
        };
        project(&tile.reshape((tile.elem_count() / k, k))?)
    };
    if m <= MAX_ACTIVATION_ROWS || direct_w4a16 && aligned(x) {
        return run(x)?.reshape(shape);
    }
    let x = if x.is_contiguous() {
        x.reshape((m, k))?
    } else {
        x.clone()
    };
    let out = Tensor::zeros((m, n), x.dtype(), x.device())?;
    let rows = x.dim(D::Minus2)?;
    for batch in 0..m / rows {
        // Keep singleton axes: even Tensor::get can reshape and copy
        // the entire strided batch before its token axis is narrowed.
        let mut view = x.clone();
        let mut index = batch;
        for axis in (0..x.rank() - 2).rev() {
            let size = x.dim(axis)?;
            view = view.narrow(axis, index % size, 1)?;
            index /= size;
        }
        for start in (0..rows).step_by(MAX_ACTIVATION_ROWS) {
            let part = view.narrow(D::Minus2, start, (rows - start).min(MAX_ACTIVATION_ROWS))?;
            out.slice_set(&run(&part)?, 0, batch * rows + start)?;
        }
    }
    out.reshape(shape)
}

pub struct Loader {
    #[cfg(feature = "cuda")]
    context: candle_quant_kernels::nvfp4_weight::MixedModelOptContext,
    #[cfg(not(feature = "cuda"))]
    _never: std::convert::Infallible,
}

impl Loader {
    pub fn require(device: &Device) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            Ok(Self {
                context: candle_quant_kernels::nvfp4_weight::MixedModelOptContext::require(device)?,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            candle_core::bail!(
                "Glimmer NVFP4 requires CUDA Blackwell sm_120+, got {:?}",
                device.location()
            );
        }
    }
}

#[cfg(any(feature = "cuda", test))]
mod import {
    use super::*;
    use std::ops::Range;

    pub(super) fn tile(
        rows: Range<usize>,
        cols: usize,
        global: f32,
        allow_zero_block_scales: bool,
        mut read: impl FnMut(&str, Range<usize>) -> Result<Vec<u8>>,
    ) -> Result<Nvfp4Tensor> {
        let bytes = |width| rows.start * width..rows.end * width;
        let scales = read("weight_scale", bytes(cols / 16))?;
        // E4M3FN 0x7f is NaN. The serving package uses strictly
        // positive text scales; vision may encode zero-valued blocks.
        if scales
            .iter()
            .any(|&s| s > 0x7e || (!allow_zero_block_scales && s == 0))
        {
            candle_core::bail!("invalid NVFP4 block scale");
        }
        let codes = read("weight", bytes(cols / 2))?;
        Nvfp4Tensor::from_modelopt_parts(&codes, &scales, global, rows.len(), cols)
    }

    pub(super) fn mx(
        rows: usize,
        cols: usize,
        mut read: impl FnMut(&str, Range<usize>) -> Result<Vec<u8>>,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let scales = candle_quant_kernels::nvfp4::modelopt_mxfp8_scales(
            &read("weight_scale_inv", 0..rows * (cols / 32))?,
            [rows, cols],
        )?;
        let codes = read("weight", 0..rows * cols)?;
        if codes.len() != rows * cols || codes.iter().any(|&b| b & 0x7f == 0x7f) {
            candle_core::bail!("invalid MXFP8 E4M3FN weight");
        }
        Ok((codes, scales))
    }
}

#[cfg(feature = "cuda")]
pub use cuda::Packed;

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_core::DType;
    use candle_nn::linear::NativeLinearWeight;
    use candle_quant_kernels::{fp8_linear::Fp8Linear, Nvfp4Weight};
    use core_llm::modelopt::glimmer::Plan;
    use std::ops::Range;

    enum Operand {
        Nv(Box<Nvfp4Weight>),
        Mx(Box<Fp8Linear>),
    }

    pub struct Packed {
        matrix: Matrix,
        weight: Operand,
    }

    impl Loader {
        /// Shared handle for the native proof's compute capability and
        /// selected_nvfp4_algorithm_identity observations.
        pub fn handle(&self) -> &candle_quant_kernels::CublasLt {
            self.context.handle()
        }

        /// Read tensor-relative byte ranges. The largest MXFP8 tensor
        /// is 1536 x 8960 bytes. NVFP4 vocabularies stream directly into
        /// their final allocation in complete 128-row scale atoms.
        pub fn load(
            &self,
            plan: &Plan,
            module: &str,
            mut read: impl FnMut(&str, Range<usize>) -> Result<Vec<u8>>,
        ) -> Result<Packed> {
            let Some(matrix) = plan.matrix(module) else {
                candle_core::bail!("unknown Glimmer mixed operand {module}");
            };
            let (n, k) = matrix.dims();
            let mut read_part = |suffix: &str, range: Range<usize>| {
                core_llm::check_load_canceled().map_err(candle_core::Error::wrap)?;
                read(&format!("{module}.{suffix}"), range)
            };
            let weight = match matrix.format() {
                Format::W4A4 { global, .. } | Format::W4A16 { global } => Operand::Nv(Box::new(
                    self.context.stage_nvfp4(n, k, global, |rows| {
                        import::tile(
                            rows,
                            k,
                            global,
                            matrix.allow_zero_block_scales(),
                            &mut read_part,
                        )
                    })?,
                )),
                Format::MxFp8 => {
                    let (codes, scales) = import::mx(n, k, &mut read_part)?;
                    let lt = self.context.handle();
                    let device = lt.device();
                    let codes = Tensor::from_raw_buffer(&codes, DType::F8E4M3, &[n, k], &device)?;
                    let scales = Tensor::from_vec(
                        scales,
                        (n.next_multiple_of(128), (k / 32).next_multiple_of(4)),
                        &device,
                    )?;
                    Operand::Mx(Box::new(Fp8Linear::from_mxfp8_parts(
                        codes,
                        scales,
                        (n, k),
                        None,
                        lt.clone(),
                    )?))
                }
            };
            Ok(Packed { matrix, weight })
        }
    }

    impl NativeLinearWeight for Packed {
        fn forward(&self, x: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
            let (n, k) = self.dims();
            if self.matrix.embedding()
                || x.dtype() != DType::BF16
                || x.elem_count() == 0
                || x.dim(D::Minus1)? != k
                || !self.device().same_device(x.device())
                || self.matrix.biased() != bias.is_some()
                || bias.is_some_and(|b| {
                    b.dtype() != DType::BF16
                        || b.dims() != [n]
                        || !self.device().same_device(b.device())
                })
            {
                candle_core::bail!("invalid Glimmer NVFP4 projection input, bias or device");
            }
            let direct = matches!(self.matrix.format(), Format::W4A16 { .. }) && bias.is_none();
            #[cfg(all(test, feature = "model-inference-proof"))]
            if crate::glimmer_witness::draft_arithmetic(
                crate::glimmer_witness::DraftArithmetic::Packed,
            ) {
                // Only the explicitly scoped official assistant witness can
                // enter this control. Preserve the complete activation row
                // geometry of the frozen independent full-K GEMM.
                assert!(direct && self.matrix.allow_zero_block_scales());
                assert!(!self.matrix.embedding() && !self.matrix.biased());
                let Operand::Nv(w) = &self.weight else {
                    panic!("expected original NVFP4 draft projection")
                };
                crate::glimmer_witness::count_draft_arithmetic();
                return w
                    .draft_w4a16_f32_control(x)
                    .map_err(candle_core::Error::wrap);
            }
            project_rows(x, n, direct, |tile| {
                let y = match (&self.weight, self.matrix.format()) {
                    (Operand::Nv(w), Format::W4A4 { input, .. }) => {
                        w.forward_modelopt_static(tile, input)?
                    }
                    (Operand::Nv(w), Format::W4A16 { .. }) => {
                        w.forward_w4a16(tile).map_err(candle_core::Error::wrap)?
                    }
                    (Operand::Mx(w), Format::MxFp8) => w.forward(tile)?,
                    _ => candle_core::bail!("wrong Glimmer NVFP4 operand"),
                };
                // vLLM's packed vision projections add the BF16 bias to
                // the rounded result, outside the quantized matmul.
                match bias {
                    Some(b) => y.broadcast_add(b),
                    None => Ok(y),
                }
            })
        }
        fn dense_weight(&self) -> Result<Tensor> {
            candle_core::bail!("Glimmer NVFP4 does not permit dense weight expansion")
        }
        fn supports_embedding_lookup(&self) -> bool {
            self.matrix.embedding()
        }
        fn embedding_lookup(&self, ids: &Tensor, dtype: DType) -> Result<Tensor> {
            if let Operand::Nv(weight) = &self.weight {
                if self.matrix.embedding() && dtype == DType::BF16 {
                    return weight.embedding_bf16(ids).map_err(candle_core::Error::wrap);
                }
            }
            candle_core::bail!("invalid Glimmer NVFP4 vocabulary lookup")
        }
        fn checkpoint_bias_dtype(&self) -> Option<DType> {
            self.matrix.biased().then_some(DType::BF16)
        }
        fn dims(&self) -> (usize, usize) {
            self.matrix.dims()
        }
        fn format_id(&self) -> &'static str {
            self.matrix.format_id()
        }
        fn device(&self) -> &Device {
            match &self.weight {
                Operand::Nv(w) => w.device(),
                Operand::Mx(w) => w.device(),
            }
        }
        fn resident_bytes(&self) -> u64 {
            match &self.weight {
                Operand::Nv(w) => w.resident_bytes() as u64,
                Operand::Mx(w) => w.resident_bytes() + 4,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_quant_kernels::{nvfp4::modelopt_tiles, nvfp4_shape_refusal};

    const K: usize = 32;
    const ROWS: usize = MAX_ACTIVATION_ROWS + 1;

    fn activation_views(device: &Device) -> Result<[Tensor; 2]> {
        let len = 2 * ROWS * (K + 1);
        let data: Vec<_> = (0..len).map(|i| ((i / 7) % 5) as f32).collect();
        let storage = Tensor::from_vec(data, len, device)?.to_dtype(candle_core::DType::BF16)?;
        let strided = storage.reshape((2, ROWS, K + 1))?.narrow(2, 1, K)?;
        let offset = storage.narrow(0, 1, 2 * ROWS * K)?.reshape((2, ROWS, K))?;
        assert!(!strided.is_contiguous());
        assert!(offset.is_contiguous() && offset.layout().start_offset() == 1);
        Ok([strided, offset])
    }

    #[test]
    fn layout_copies_stay_within_one_tile_and_preserve_row_order() -> Result<()> {
        for x in activation_views(&Device::Cpu)? {
            for direct in [true, false] {
                let calls = std::cell::Cell::new(0);
                let y = project_rows(&x, K, direct, |tile| {
                    assert!(tile.is_contiguous() && tile.layout().start_offset() == 0);
                    assert!(tile.dim(0)? <= MAX_ACTIVATION_ROWS);
                    calls.set(calls.get() + 1);
                    Ok(tile.clone())
                })?;
                assert!(calls.get() >= 3);
                assert_eq!(y.dims(), x.dims());
                let values = |v: &Tensor| {
                    v.flatten_all()?
                        .to_dtype(candle_core::DType::F32)?
                        .to_vec1::<f32>()
                };
                assert_eq!(values(&x)?, values(&y)?);
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nvfp4_embedding_retry_and_projection_views() -> Result<()> {
        use candle_core::DType;
        let device = crate::device::new_cuda_for_test().unwrap();
        let loader = Loader::require(&device)?;
        // Alternate rows of ones and twos, with unit block and global scales.
        let weight = loader.context.stage_nvfp4(16, K, 1., |rows| {
            import::tile(rows, K, 1., false, |name, bytes| {
                Ok(match name {
                    "weight" => bytes
                        .map(|i| {
                            if (i / (K / 2)).is_multiple_of(2) {
                                0x22
                            } else {
                                0x44
                            }
                        })
                        .collect(),
                    "weight_scale" => vec![0x38; bytes.len()],
                    _ => unreachable!(),
                })
            })
        })?;
        for bad in [16, u32::MAX] {
            let ids = Tensor::new(&[0u32, bad, 15], &device)?;
            let err = weight.embedding_bf16(&ids).unwrap_err();
            assert!(err.to_string().contains(&format!("token ID {bad}")));
            let ids = Tensor::new(&[[15u32, 0, 15]], &device)?;
            let y = __model_proof_output!(weight.embedding_bf16(&ids)).unwrap();
            assert_eq!(y.dims(), &[1, 3, K]);
            assert_eq!(
                y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                [vec![2.; K], vec![1.; K], vec![2.; K]].concat()
            );
        }
        for x in activation_views(&device)? {
            let y = project_rows(&x, 16, true, |tile| {
                assert!(tile.dim(0)? <= MAX_ACTIVATION_ROWS);
                __model_proof_output!(weight.forward_w4a16(tile)).map_err(candle_core::Error::wrap)
            })?;
            assert_eq!(y.dims(), &[2, ROWS, 16]);
            let input = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let output = y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for (row, result) in input.chunks_exact(K).zip(output.chunks_exact(16)) {
                let sum = row.iter().sum::<f32>();
                for pair in result.chunks_exact(2) {
                    assert_eq!(pair, [sum, 2. * sum]);
                }
            }
        }
        device.synchronize()?;
        println!("\nMODEL_INFERENCE_BODY_COMPLETED modelopt::glimmer::tests::nvfp4_embedding_retry_and_projection_views");
        Ok(())
    }

    #[test]
    fn refuses_cpu_and_unsupported_devices_before_loading() {
        assert!(Loader::require(&Device::Cpu).is_err());
        assert!(candle_quant_kernels::nvfp4_refusal_for_compute_cap((10, 0)).is_some());
        assert!(candle_quant_kernels::nvfp4_refusal_for_compute_cap((12, 0)).is_none());
    }

    #[test]
    fn preserves_codes_and_scales_across_a_partial_vocabulary_tile() -> Result<()> {
        let (n, k) = (202048, 6656);
        nvfp4_shape_refusal(n, k).unwrap();
        let mut packed = 0;
        let mut scales = 0;
        for tile in modelopt_tiles(n) {
            assert!(tile.len() <= 1024 && tile.start % 128 == 0);
            packed += tile.len() * (k / 2);
            scales += Nvfp4Tensor::scale_tensor_len(tile.len(), k);
        }
        assert_eq!(packed, 672_415_744);
        assert_eq!(scales, Nvfp4Tensor::scale_tensor_len(n, k));
        assert_eq!(scales - 84_051_968, 64 * 416);

        // Distinct rows and blocks cross two 128-row atoms and a tail.
        let (n, k) = (1088, 96);
        let codes: Vec<_> = (0..n * k / 2).map(|i| i as u8).collect();
        let scales: Vec<_> = (0..n * k / 16).map(|i| 1 + (i % 126) as u8).collect();
        let mut all_codes = Vec::new();
        let mut all_scales = Vec::new();
        for rows in modelopt_tiles(n) {
            let tile = import::tile(rows, k, 0.25, false, |name, range| {
                Ok(match name {
                    "weight" => codes[range].to_vec(),
                    "weight_scale" => scales[range].to_vec(),
                    _ => panic!("{name}"),
                })
            })?;
            all_codes.extend(tile.packed);
            all_scales.extend(tile.scales);
        }
        assert_eq!(all_codes, codes);
        let expected = Nvfp4Tensor::from_modelopt_parts(&codes, &scales, 0.25, n, k)?;
        assert_eq!(expected.scales, all_scales);
        Ok(())
    }

    #[test]
    fn mx_preserves_sign_and_raw_e8m0_with_neutral_padding() -> Result<()> {
        let (n, k) = (160, 160);
        let values = [0, 1, 126, 127, 128, 254];
        let (codes, scales) = import::mx(n, k, |name, range| {
            Ok(match name {
                "weight" => vec![0xfe; range.len()],
                "weight_scale_inv" => values.into_iter().cycle().take(range.len()).collect(),
                _ => panic!("{name}"),
            })
        })?;
        assert_eq!(codes, vec![0xfe; n * k]);
        assert_eq!(scales.len(), 256 * 8);
        for row in 0..256 {
            for block in 0..8 {
                let off = (row / 128 * 2 + block / 4) * 512
                    + (row % 32) * 16
                    + (row % 128) / 32 * 4
                    + block % 4;
                let expected = if row < n && block < 5 {
                    values[(row * 5 + block) % 6]
                } else {
                    127
                };
                assert_eq!(scales[off], expected);
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_corrupt_or_incomplete_planes() {
        for byte in [0, 0x7f, 0x80, 0xb8, 0xff] {
            assert!(import::tile(0..16, 32, 1., false, |_, r| Ok(vec![byte; r.len()])).is_err());
        }
        assert!(import::tile(0..16, 32, 1., true, |_, r| Ok(vec![0; r.len()])).is_ok());
        for (suffix, byte) in [
            ("weight", 0xff),
            ("weight", 0x7f),
            ("weight_scale_inv", 255),
        ] {
            let read = |name: &str, r: std::ops::Range<usize>| {
                Ok(vec![if name == suffix { byte } else { 126 }; r.len()])
            };
            assert!(import::mx(32, 32, read).is_err());
        }
        let short = |bad: &'static str| {
            move |name: &str, r: std::ops::Range<usize>| {
                Ok(vec![1; r.len() - usize::from(name == bad)])
            }
        };
        for bad in ["weight", "weight_scale_inv"] {
            assert!(import::mx(32, 32, short(bad)).is_err());
        }
        for bad in ["weight", "weight_scale"] {
            assert!(import::tile(0..16, 32, 1., false, short(bad)).is_err());
        }
    }
}
