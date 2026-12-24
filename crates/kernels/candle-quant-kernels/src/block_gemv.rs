//! Fixed-order matrix products for one to eight activation rows (SW-7689), nvrtc-compiled from
//! [`SOURCE`].
//!
//! cuBLAS picks a kernel, and with it a rounding order, from the row count of a product. A block
//! of drafted tokens multiplied that way does not repeat the bits of one-token decoding. Here one
//! launch reads each weight once and gives every activation row its own accumulator, in an order
//! fixed by the element index. A row's result therefore cannot depend on how many rows share the
//! launch or on what they hold (see the row contract in `block_gemv.cu`).
//!
//! [`dense`] and [`q8_0`] take any number of rows and launch at most [`MAX_ROWS`] at a time.
//! [`peft_lora`] adds an FP32 LoRA residual under the same contract. Another weight format needs
//! one struct in `block_gemv.cu` and one [`Format`] here.
//!
//! On a CPU tensor the same functions run the kernel's exact arithmetic on the host.

use crate::nvrtc::KernelSource;
use candle_core::{quantized::QTensor, DType, Device, Result, Tensor};
use half::f16;

/// The kernel source; compiled once per device on first use.
pub const SOURCE: KernelSource = KernelSource {
    name: "candle_quant_kernels_block_gemv",
    #[cfg(not(feature = "model-inference-proof"))]
    src: include_str!("block_gemv.cu"),
    // The proof also observes the FP32 sums before their rounding.
    #[cfg(feature = "model-inference-proof")]
    src: concat!(
        include_str!("block_gemv.cu"),
        "BLOCK_GEMV_ENTRIES(block_gemv_q8_0_f32, Q8Blocks, float)\n"
    ),
    cc_floor: (8, 0),
};

/// Most activation rows one launch serves.
pub const MAX_ROWS: usize = 8;
/// The row counts the kernels are compiled for.
#[cfg(any(feature = "cuda", test))]
const VARIANTS: [usize; 4] = [1, 2, 4, 8];
/// Outputs one block serves (`BLOCK_GEMV_WARPS * BLOCK_GEMV_OUTPUTS`).
#[cfg(any(feature = "cuda", test))]
const OUTPUTS_PER_BLOCK: usize = 16;
/// Threads of a LoRA block (`BLOCK_LORA_THREADS`).
const LORA_THREADS: usize = 256;

/// How the weights are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    /// BF16 `[n, k]`.
    Bf16,
    /// GGML Q8_0 blocks of 32 elements.
    Q8_0,
}

impl Format {
    /// Consecutive elements one lane owns (`SPAN`). `k` is a multiple of it.
    const fn span(self) -> usize {
        match self {
            Self::Bf16 => 8,
            Self::Q8_0 => 32,
        }
    }

    #[cfg(feature = "cuda")]
    const fn entry(self) -> &'static str {
        match self {
            Self::Bf16 => "block_gemv_bf16",
            Self::Q8_0 => "block_gemv_q8_0",
        }
    }
}

/// The launches of `rows` rows: `(first row, rows, compiled variant)`.
#[cfg(any(feature = "cuda", test))]
fn launches(rows: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..rows).step_by(MAX_ROWS).map(move |first| {
        let count = (rows - first).min(MAX_ROWS);
        let variant = VARIANTS.into_iter().find(|&m| m >= count);
        (first, count, variant.expect("at most eight rows"))
    })
}

/// Rows and output shape of `x: [.., k]` against an `n x k` matrix.
fn geometry(format: Format, (n, k): (usize, usize), x: &Tensor) -> Result<(usize, Vec<usize>)> {
    let fits = |v: usize| v > 0 && i32::try_from(v).is_ok();
    if !fits(n) || !fits(k) || !k.is_multiple_of(format.span()) {
        candle_core::bail!("fixed-order product: unsupported {format:?} matrix {n} x {k}")
    }
    if x.dims().last() != Some(&k) || x.elem_count() == 0 || x.track_op() {
        candle_core::bail!(
            "fixed-order product: expected untracked rows of width {k}, got {:?}",
            x.dims()
        )
    }
    let mut shape = x.dims().to_vec();
    *shape.last_mut().unwrap() = n;
    Ok((x.elem_count() / k, shape))
}

/// `x @ weightᵀ` for a dense `[n, k]` weight and `x: [.., k]` of the same dtype (BF16 on CUDA).
pub fn dense(weight: &Tensor, x: &Tensor) -> Result<Tensor> {
    let (n, k) = weight.dims2()?;
    let (rows, shape) = geometry(Format::Bf16, (n, k), x)?;
    if weight.dtype() != x.dtype() || !weight.device().same_device(x.device()) {
        candle_core::bail!("fixed-order product: weight and activation differ in dtype or device")
    }
    if !weight.is_contiguous() {
        candle_core::bail!("fixed-order product: the weight must be contiguous")
    }
    match x.device() {
        Device::Cpu => {
            let w = host(weight)?;
            reference(Format::Bf16, (n, k, rows), |i| w[i], x)?.reshape(shape)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => {
            cuda_impl::dense(dev, weight, (n, k, rows), &cuda_impl::aligned(x)?)?.reshape(shape)
        }
        other => candle_core::bail!("fixed-order product: no kernel for {other:?}"),
    }
}

/// `x @ weightᵀ` for a Q8_0 matrix and BF16 `x: [.., k]`. The weights are dequantized in FP32 and
/// the sum rounds once to BF16.
pub fn q8_0(weight: &QTensor, x: &Tensor) -> Result<Tensor> {
    let dims = q8_dims(weight, x)?;
    let (_, shape) = geometry(Format::Q8_0, (dims.0, dims.1), x)?;
    match x.device() {
        Device::Cpu => q8_reference(weight, dims, x)?
            .to_dtype(DType::BF16)?
            .reshape(shape),
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => {
            cuda_impl::q8_0::<half::bf16>(dev, weight, dims, &cuda_impl::aligned(x)?, "")?
                .reshape(shape)
        }
        other => candle_core::bail!("fixed-order product: no kernel for {other:?}"),
    }
}

/// The FP32 sums that [`q8_0`] rounds.
#[cfg(feature = "model-inference-proof")]
pub fn q8_0_unrounded(weight: &QTensor, x: &Tensor) -> Result<Tensor> {
    let dims = q8_dims(weight, x)?;
    let (_, shape) = geometry(Format::Q8_0, (dims.0, dims.1), x)?;
    match x.device() {
        Device::Cpu => q8_reference(weight, dims, x)?.reshape(shape),
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => {
            cuda_impl::q8_0::<f32>(dev, weight, dims, &cuda_impl::aligned(x)?, "_f32")?
                .reshape(shape)
        }
        other => candle_core::bail!("fixed-order product: no kernel for {other:?}"),
    }
}

fn q8_dims(weight: &QTensor, x: &Tensor) -> Result<(usize, usize, usize)> {
    let (n, k) = weight.shape().dims2()?;
    if weight.dtype() != candle_core::quantized::GgmlDType::Q8_0
        || x.dtype() != DType::BF16
        || !weight.device().same_device(x.device())
    {
        candle_core::bail!("fixed-order product: expected a Q8_0 weight and BF16 activations")
    }
    let (rows, _) = geometry(Format::Q8_0, (n, k), x)?;
    Ok((n, k, rows))
}

fn q8_reference(weight: &QTensor, dims: (usize, usize, usize), x: &Tensor) -> Result<Tensor> {
    let blocks = weight.data()?;
    let value = |i: usize| {
        let block = &blocks[i / 32 * 34..][..34];
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        f32::from(block[2 + i % 32] as i8) * scale
    };
    reference(Format::Q8_0, dims, value, &x.to_dtype(DType::F32)?)
}

/// PEFT's LoRA sum on a rounded base product: `residual = (x @ a_t @ b_t) * scale` in FP32 and
/// `BF16(base + residual)`, rounded once. Returns `(sum, residual)`.
///
/// `x: [.., k]` and `base: [.., n]` share a dtype (BF16 on CUDA). `a_t: [k, rank]` and
/// `b_t: [rank, n]` are FP32.
pub fn peft_lora(
    x: &Tensor,
    base: &Tensor,
    a_t: &Tensor,
    b_t: &Tensor,
    scale: f32,
) -> Result<(Tensor, Tensor)> {
    let ((k, rank), (b_rank, n)) = (a_t.dims2()?, b_t.dims2()?);
    let rows = x.elem_count() / k.max(1);
    let fits = |v: usize| v > 0 && i32::try_from(v).is_ok();
    if ![k, rank, n, rows].into_iter().all(fits)
        || b_rank != rank
        || x.dims().last() != Some(&k)
        || base.dims().last() != Some(&n)
        || base.elem_count() != rows * n
        || x.dtype() != base.dtype()
        || (a_t.dtype(), b_t.dtype()) != (DType::F32, DType::F32)
        || ![base, a_t, b_t]
            .iter()
            .all(|t| t.device().same_device(x.device()))
        || !(a_t.is_contiguous() && b_t.is_contiguous())
        || x.track_op()
        || base.track_op()
    {
        candle_core::bail!(
            "fixed-order LoRA: incompatible x {:?}, base {:?}, a {:?}, b {:?}",
            x.dims(),
            base.dims(),
            a_t.dims(),
            b_t.dims()
        )
    }
    let (sum, residual) = match x.device() {
        Device::Cpu => lora_reference(x, base, (a_t, b_t, scale), (k, rank, n, rows))?,
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => {
            cuda_impl::peft_lora(dev, x, base, (a_t, b_t, scale), (k, rank, n, rows))?
        }
        other => candle_core::bail!("fixed-order LoRA: no kernel for {other:?}"),
    };
    Ok((sum.reshape(base.dims())?, residual.reshape(base.dims())?))
}

fn host(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
}

/// Lane 0 of the xor-shuffle tree over a warp.
fn warp_sum(mut lanes: [f32; 32]) -> f32 {
    for offset in [16, 8, 4, 2, 1] {
        let before = lanes;
        for (lane, v) in lanes.iter_mut().enumerate() {
            *v += before[lane ^ offset];
        }
    }
    lanes[0]
}

/// The kernel's arithmetic, element for element. `weight` gives element `i` of the `n x k` matrix.
fn reference(
    format: Format,
    (n, k, rows): (usize, usize, usize),
    weight: impl Fn(usize) -> f32,
    x: &Tensor,
) -> Result<Tensor> {
    let values = host(x)?;
    let mut out = Vec::with_capacity(rows * n);
    for row in values.chunks_exact(k) {
        for output in 0..n {
            let mut lanes = [0f32; 32];
            for (i, &v) in row.iter().enumerate() {
                let lane = &mut lanes[i / format.span() % 32];
                *lane = weight(output * k + i).mul_add(v, *lane);
            }
            out.push(warp_sum(lanes));
        }
    }
    Tensor::from_vec(out, (rows, n), x.device())?.to_dtype(x.dtype())
}

fn lora_reference(
    x: &Tensor,
    base: &Tensor,
    (a, b, scale): (&Tensor, &Tensor, f32),
    (k, rank, n, rows): (usize, usize, usize, usize),
) -> Result<(Tensor, Tensor)> {
    let (x_h, base_h, a, b) = (host(x)?, host(base)?, host(a)?, host(b)?);
    let mut residual = Vec::with_capacity(rows * n);
    for row in x_h.chunks_exact(k) {
        let down: Vec<f32> = (0..rank)
            .map(|r| {
                let mut threads = [0f32; LORA_THREADS];
                for (i, &v) in row.iter().enumerate() {
                    let thread = &mut threads[i % LORA_THREADS];
                    *thread = a[i * rank + r].mul_add(v, *thread);
                }
                let warps = threads
                    .chunks_exact(32)
                    .map(|warp| warp_sum(warp.try_into().expect("one warp")));
                warps.reduce(|sum, warp| sum + warp).expect("eight warps")
            })
            .collect();
        residual.extend((0..n).map(|o| {
            let ranks = down.iter().enumerate();
            ranks.fold(0f32, |sum, (r, &v)| b[r * n + o].mul_add(v, sum)) * scale
        }));
    }
    let sum: Vec<f32> = base_h.iter().zip(&residual).map(|(y, r)| y + r).collect();
    Ok((
        Tensor::from_vec(sum, (rows, n), x.device())?.to_dtype(x.dtype())?,
        Tensor::from_vec(residual, (rows, n), x.device())?,
    ))
}

/// Compile the kernels before a load starts.
#[cfg(feature = "cuda")]
pub fn require(dev: &candle_core::CudaDevice) -> Result<()> {
    SOURCE
        .compiled(dev)
        .map(|_| ())
        .map_err(candle_core::Error::wrap)
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::{
        CudaFunction, CudaSlice, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg,
    };
    use candle_core::cuda_backend::CudaDType;
    use candle_core::{op::BackpropOp, CudaDevice, CudaStorage, Storage};
    use half::bf16;
    use std::{
        collections::HashMap,
        sync::{Mutex, OnceLock},
    };

    /// The compiled function, looked up once per device and name.
    fn function(dev: &CudaDevice, name: &str, variant: usize) -> Result<CudaFunction> {
        type Table = Mutex<HashMap<(usize, String), CudaFunction>>;
        static FUNCTIONS: OnceLock<Table> = OnceLock::new();
        let table = FUNCTIONS.get_or_init(Default::default);
        let key = (
            dev.cuda_stream().context().ordinal(),
            format!("{name}_{variant}"),
        );
        if let Some(found) = crate::lock_recover(table).get(&key) {
            return Ok(found.clone());
        }
        let found = SOURCE
            .compiled(dev)
            .map_err(candle_core::Error::wrap)?
            .function(&key.1)
            .map_err(candle_core::Error::wrap)?;
        Ok(crate::lock_recover(table)
            .entry(key)
            .or_insert(found)
            .clone())
    }

    fn cuda(storage: &Storage) -> Result<&CudaStorage> {
        match storage {
            Storage::Cuda(storage) => Ok(storage),
            _ => candle_core::bail!("fixed-order product: expected CUDA storage"),
        }
    }

    /// The kernels read activations 16 bytes at a time.
    pub(super) fn aligned(x: &Tensor) -> Result<Tensor> {
        if x.dtype() != DType::BF16 {
            candle_core::bail!("fixed-order product: expected BF16 activations")
        }
        let x = x.contiguous()?;
        if (x.layout().start_offset() * 2).is_multiple_of(16) {
            Ok(x)
        } else {
            x.force_contiguous()
        }
    }

    fn wrap<T: CudaDType>(
        out: CudaSlice<T>,
        dev: &CudaDevice,
        rows: usize,
        width: usize,
    ) -> Tensor {
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            (rows, width),
            BackpropOp::none(),
            false,
        )
    }

    /// `weights` is the device address of the first weight. The caller keeps it alive.
    fn launch<Out: CudaDType + DeviceRepr>(
        dev: &CudaDevice,
        entry: &str,
        weights: u64,
        (n, k, rows): (usize, usize, usize),
        x: &Tensor,
    ) -> Result<Tensor> {
        let (storage, layout) = x.storage_and_layout();
        let x = cuda(&storage)?
            .as_cuda_slice::<bf16>()?
            .slice(layout.start_offset()..);
        // SAFETY: the launches below write every output of every row.
        let mut out = unsafe { dev.alloc::<Out>(rows * n) }?;
        let (n_i, k_i) = (n as i32, k as i32);
        for (first, count, variant) in launches(rows) {
            let function = function(dev, entry, variant)?;
            let x = x.slice(first * k..(first + count) * k);
            let mut y = out.slice_mut(first * n..(first + count) * n);
            let count = count as i32;
            // SAFETY: the arguments match `block_gemv_*`, whose reads and writes stay inside the
            // checked matrix, activation rows and output rows.
            unsafe {
                dev.cuda_stream()
                    .launch_builder(&function)
                    .arg(&weights)
                    .arg(&x)
                    .arg(&mut y)
                    .arg(&n_i)
                    .arg(&k_i)
                    .arg(&count)
                    .launch(LaunchConfig {
                        grid_dim: (n.div_ceil(OUTPUTS_PER_BLOCK) as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
            }
            .map_err(candle_core::Error::wrap)?;
        }
        Ok(wrap(out, dev, rows, n))
    }

    pub(super) fn dense(
        dev: &CudaDevice,
        weight: &Tensor,
        dims: (usize, usize, usize),
        x: &Tensor,
    ) -> Result<Tensor> {
        let (storage, layout) = weight.storage_and_layout();
        let weights = cuda(&storage)?
            .as_cuda_slice::<bf16>()?
            .slice(layout.start_offset()..);
        let stream = dev.cuda_stream();
        let (address, _in_use) = weights.device_ptr(&stream);
        if !address.is_multiple_of(16) {
            candle_core::bail!("fixed-order product: the weight is not 16-byte aligned")
        }
        launch::<bf16>(dev, Format::Bf16.entry(), address, dims, x)
    }

    pub(super) fn q8_0<Out: CudaDType + DeviceRepr>(
        dev: &CudaDevice,
        weight: &QTensor,
        dims: (usize, usize, usize),
        x: &Tensor,
        output: &str,
    ) -> Result<Tensor> {
        let entry = format!("{}{output}", Format::Q8_0.entry());
        launch::<Out>(dev, &entry, weight.device_ptr()? as u64, dims, x)
    }

    pub(super) fn peft_lora(
        dev: &CudaDevice,
        x: &Tensor,
        base: &Tensor,
        (a, b, scale): (&Tensor, &Tensor, f32),
        (k, rank, n, rows): (usize, usize, usize, usize),
    ) -> Result<(Tensor, Tensor)> {
        let (x, base) = (x.contiguous()?, base.contiguous()?);
        let ((xs, xl), (ys, yl)) = (x.storage_and_layout(), base.storage_and_layout());
        let ((a_s, al), (b_s, bl)) = (a.storage_and_layout(), b.storage_and_layout());
        let x = cuda(&xs)?
            .as_cuda_slice::<bf16>()?
            .slice(xl.start_offset()..);
        let base = cuda(&ys)?
            .as_cuda_slice::<bf16>()?
            .slice(yl.start_offset()..);
        let a = cuda(&a_s)?
            .as_cuda_slice::<f32>()?
            .slice(al.start_offset()..);
        let b = cuda(&b_s)?
            .as_cuda_slice::<f32>()?
            .slice(bl.start_offset()..);
        // SAFETY: the launches below write every element of all three buffers.
        let (mut down, mut residual, mut out) = unsafe {
            (
                dev.alloc::<f32>(MAX_ROWS.min(rows) * rank)?,
                dev.alloc::<f32>(rows * n)?,
                dev.alloc::<bf16>(rows * n)?,
            )
        };
        let (k_i, rank_i, n_i) = (k as i32, rank as i32, n as i32);
        let config = |blocks: usize| LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (LORA_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        for (first, count, variant) in launches(rows) {
            let functions = (
                function(dev, "block_lora_down", variant)?,
                function(dev, "block_lora_up", variant)?,
            );
            let x = x.slice(first * k..(first + count) * k);
            let outputs = first * n..(first + count) * n;
            let base = base.slice(outputs.clone());
            let mut residual = residual.slice_mut(outputs.clone());
            let mut out = out.slice_mut(outputs);
            let count = count as i32;
            let stream = dev.cuda_stream();
            // SAFETY: the arguments match `block_lora_down_*` and `block_lora_up_*`, whose reads
            // and writes stay inside the checked factors and rows.
            unsafe {
                stream
                    .launch_builder(&functions.0)
                    .arg(&x)
                    .arg(&a)
                    .arg(&mut down)
                    .arg(&k_i)
                    .arg(&rank_i)
                    .arg(&count)
                    .launch(config(rank))
                    .map_err(candle_core::Error::wrap)?;
                stream
                    .launch_builder(&functions.1)
                    .arg(&down)
                    .arg(&b)
                    .arg(&base)
                    .arg(&mut residual)
                    .arg(&mut out)
                    .arg(&scale)
                    .arg(&n_i)
                    .arg(&rank_i)
                    .arg(&count)
                    .launch(config(n.div_ceil(LORA_THREADS)))
                    .map_err(candle_core::Error::wrap)?;
            }
        }
        Ok((wrap(out, dev, rows, n), wrap(residual, dev, rows, n)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    /// Fixed pseudo-random BF16 values whose sums round differently in another order.
    fn values(count: usize, seed: u32) -> Vec<bf16> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bf16::from_f32((state >> 8) as f32 / (1 << 23) as f32 - 1.)
            })
            .collect()
    }

    pub(super) fn tensor(rows: usize, width: usize, seed: u32) -> Result<Tensor> {
        Tensor::from_vec(values(rows * width, seed), (rows, width), &Device::Cpu)
    }

    pub(super) fn bits(t: &Tensor) -> Result<Vec<u32>> {
        Ok(host(t)?.into_iter().map(f32::to_bits).collect())
    }

    /// Stored blocks of an `n x 32 * blocks` Q8_0 matrix.
    pub(super) fn q8_fixture(n: usize, blocks: usize) -> Result<QTensor> {
        let mut raw = Vec::new();
        for (i, v) in values(n * blocks, 5).into_iter().enumerate() {
            raw.extend(f16::from_f32(v.to_f32() / 100.).to_le_bytes());
            raw.extend((0..32).map(|j| (i * 37 + j * 11) as u8));
        }
        QTensor::new(
            candle_core::quantized::QStorage::from_data(
                raw.into(),
                &Device::Cpu,
                candle_core::quantized::GgmlDType::Q8_0,
            )?,
            (n, 32 * blocks),
        )
    }

    #[test]
    fn launches_cover_every_row_once_and_at_most_eight_at_a_time() {
        for (rows, expected) in [
            (1, vec![(0, 1, 1)]),
            (2, vec![(0, 2, 2)]),
            (3, vec![(0, 3, 4)]),
            (8, vec![(0, 8, 8)]),
            (9, vec![(0, 8, 8), (8, 1, 1)]),
            (21, vec![(0, 8, 8), (8, 8, 8), (16, 5, 8)]),
        ] {
            assert_eq!(launches(rows).collect::<Vec<_>>(), expected, "{rows} rows");
        }
    }

    /// The order the kernel documents: lanes own whole spans, add in ascending index order with
    /// one rounding per element, and join through the xor tree.
    #[test]
    fn the_reference_follows_the_documented_lane_order() -> Result<()> {
        for (format, k) in [(Format::Bf16, 520), (Format::Q8_0, 2080)] {
            let (w, x) = (values(k, 1), values(k, 2));
            let mut tree: Vec<f32> = (0..32)
                .map(|lane| {
                    let mut sum = 0f32;
                    let mut start = lane * format.span();
                    while start < k {
                        for i in start..start + format.span() {
                            sum = w[i].to_f32().mul_add(x[i].to_f32(), sum);
                        }
                        start += 32 * format.span();
                    }
                    sum
                })
                .collect();
            while tree.len() > 1 {
                let half = tree.len() / 2;
                tree = (0..half).map(|i| tree[i] + tree[i + half]).collect();
            }
            let row = Tensor::from_vec(x.clone(), (1, k), &Device::Cpu)?.to_dtype(DType::F32)?;
            let actual = reference(format, (1, k, 1), |i| w[i].to_f32(), &row)?;
            assert_eq!(bits(&actual)?, [tree[0].to_bits()], "{format:?}");
            // Adding the same products front to back rounds differently.
            let plain = w.iter().zip(&x);
            let plain = plain.fold(0f32, |s, (w, x)| w.to_f32().mul_add(x.to_f32(), s));
            assert_ne!(tree[0].to_bits(), plain.to_bits(), "{format:?}");
        }
        Ok(())
    }

    /// Every row equals the one-row product, whatever its position and neighbours.
    #[test]
    fn rows_do_not_depend_on_the_block() -> Result<()> {
        let (n, k, rank) = (19, 64, 3);
        let w = tensor(n, k, 7)?;
        let q = q8_fixture(n, k / 32)?;
        let a = tensor(k, rank, 9)?.to_dtype(DType::F32)?;
        let b = tensor(rank, n, 10)?.to_dtype(DType::F32)?;
        let x = tensor(11, k, 8)?;
        let x = Tensor::cat(&[&x, &(&x * 1e6)?], 0)?;
        let base = dense(&w, &x)?;
        type Product<'a> = Box<dyn Fn(usize, usize) -> Result<Tensor> + 'a>;
        let products: [(&str, Product<'_>); 4] = [
            ("dense", Box::new(|at, n| dense(&w, &x.narrow(0, at, n)?))),
            ("q8", Box::new(|at, n| q8_0(&q, &x.narrow(0, at, n)?))),
            (
                "lora sum",
                Box::new(|at, n| {
                    let (x, base) = (x.narrow(0, at, n)?, base.narrow(0, at, n)?);
                    Ok(peft_lora(&x, &base, &a, &b, 0.3)?.0)
                }),
            ),
            (
                "lora residual",
                Box::new(|at, n| {
                    let (x, base) = (x.narrow(0, at, n)?, base.narrow(0, at, n)?);
                    Ok(peft_lora(&x, &base, &a, &b, 0.3)?.1)
                }),
            ),
        ];
        for (name, product) in products {
            let one = (0..22)
                .map(|row| bits(&product(row, 1)?))
                .collect::<Result<Vec<_>>>()?;
            for rows in [2, 4, 8, 22] {
                for at in 0..=22 - rows {
                    let block = bits(&product(at, rows)?)?;
                    assert_eq!(block, one[at..at + rows].concat(), "{name} {rows} at {at}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn products_keep_leading_axes_and_refuse_foreign_operands() -> Result<()> {
        let (w, x) = (tensor(5, 64, 1)?, tensor(6, 64, 2)?);
        let flat = dense(&w, &x)?;
        let shaped = dense(&w, &x.reshape((2, 3, 64))?)?;
        assert_eq!(shaped.dims(), [2, 3, 5]);
        assert_eq!(bits(&shaped)?, bits(&flat)?);
        assert!(dense(&w, &x.narrow(1, 0, 32)?).is_err());
        assert!(dense(&w, &x.to_dtype(DType::F32)?).is_err());
        // Lanes own eight elements, so the width is a multiple of eight.
        let narrow = |t: &Tensor| t.narrow(1, 0, 60)?.contiguous();
        assert!(dense(&narrow(&w)?, &narrow(&x)?).is_err());
        assert!(dense(&w.t()?.contiguous()?.t()?, &x).is_err());
        assert!(dense(&w, candle_core::Var::from_tensor(&x)?.as_tensor()).is_err());
        let q = q8_fixture(5, 2)?;
        assert_eq!(q8_0(&q, &x.reshape((2, 3, 64))?)?.dims(), [2, 3, 5]);
        assert!(q8_0(&q, &x.to_dtype(DType::F32)?).is_err());
        let (a, b) = (
            Tensor::zeros((64, 2), DType::F32, &Device::Cpu)?,
            Tensor::zeros((2, 5), DType::F32, &Device::Cpu)?,
        );
        let (sum, residual) = peft_lora(&x, &flat, &a, &b, 1.)?;
        assert_eq!((sum.dims(), residual.dims()), (flat.dims(), flat.dims()));
        assert_eq!((sum.dtype(), residual.dtype()), (DType::BF16, DType::F32));
        assert!(peft_lora(&x, &flat.narrow(0, 0, 5)?, &a, &b, 1.).is_err());
        assert!(peft_lora(&x, &flat, &a, &b.narrow(0, 0, 1)?, 1.).is_err());
        Ok(())
    }

    /// The host geometry and the source agree, and no operation is left to the compiler to fuse.
    #[test]
    fn the_source_matches_the_host_geometry() {
        assert!(crate::NVRTC_SOURCES.contains(&SOURCE));
        let constant = |name: &str| -> usize {
            let line = format!("#define {name} ");
            let rest = SOURCE.src.split_once(&line).expect(name).1;
            rest.split_whitespace().next().unwrap().parse().unwrap()
        };
        assert_eq!(
            constant("BLOCK_GEMV_WARPS") * constant("BLOCK_GEMV_OUTPUTS"),
            OUTPUTS_PER_BLOCK
        );
        assert_eq!(constant("BLOCK_LORA_THREADS"), LORA_THREADS);
        for (name, format) in [("DenseBf16", Format::Bf16), ("Q8Blocks", Format::Q8_0)] {
            let body = SOURCE.src.split_once(&format!("struct {name} {{")).unwrap();
            let span = format!("static const int SPAN = {};", format.span());
            assert!(body.1.trim_start().starts_with(&span), "{name}");
        }
        for m in VARIANTS {
            assert!(SOURCE.src.contains(&format!("BLOCK_LORA_ENTRIES({m})")));
            assert!(SOURCE.src.contains(&format!("W, OUT, {m})")));
        }
        assert_eq!(
            SOURCE.src.contains("block_gemv_q8_0_f32"),
            cfg!(feature = "model-inference-proof")
        );
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::tests::{bits, q8_fixture, tensor};
    use super::*;

    /// The kernels repeat the CPU reference bit for bit at every row count, also where a launch
    /// holds fewer rows than its compiled variant. The outputs span blocks with a partial warp.
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn kernels_repeat_the_reference_bits() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (n, k, rank) = (300, 2080, 11);
        let (w, x) = (tensor(n, k, 7)?, tensor(13, k, 8)?);
        let q = q8_fixture(n, k / 32)?;
        let blocks = QTensor::new(
            candle_core::quantized::QStorage::from_data(q.data()?, &dev, q.dtype())?,
            (n, k),
        )?;
        let a = tensor(k, rank, 9)?.to_dtype(DType::F32)?;
        let b = tensor(rank, n, 10)?.to_dtype(DType::F32)?;
        let base = tensor(13, n, 11)?;
        let on = |t: &Tensor| t.to_device(&dev);
        for rows in 1..=13 {
            let (x, base) = (x.narrow(0, 0, rows)?, base.narrow(0, 0, rows)?);
            let same = |kernel: &Tensor, reference: &Tensor, name: &str| -> Result<()> {
                assert_eq!(bits(kernel)?, bits(reference)?, "{name}, {rows} rows");
                Ok(())
            };
            same(&dense(&on(&w)?, &on(&x)?)?, &dense(&w, &x)?, "dense")?;
            same(&q8_0(&blocks, &on(&x)?)?, &q8_0(&q, &x)?, "Q8_0")?;
            let kernel = peft_lora(&on(&x)?, &on(&base)?, &on(&a)?, &on(&b)?, 0.3)?;
            let reference = peft_lora(&x, &base, &a, &b, 0.3)?;
            same(&kernel.0, &reference.0, "LoRA sum")?;
            same(&kernel.1, &reference.1, "LoRA residual")?;
        }
        Ok(())
    }
}
