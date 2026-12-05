//! Fused **elementwise chains of a DiT block**, compiled once per device from
//! [`DIT_ELEMENTWISE_SRC`] through the nvrtc seam:
//!
//! - [`situ`]: the `(tanh(gate / 4) * 4) * sigmoid(gate) * (tanh(hidden / 25) * 25)` feed-forward
//!   gate (MOSS-Image), nine candle launches and eight full-size intermediates as one launch;
//! - [`add_scaled`]: `x + y * gate` with the promotion / rounding chain spelled out, for a gated
//!   residual (`gate` a modulation row) and a low-rank delta (`gate` a scalar).
//!
//! Both replay candle's own per-op rounding (the contract at the top of `dit_elementwise.cu`), so
//! they are bit-identical to the reference op chains they replace, which also serve every CPU,
//! Metal, training and refused call.

use candle_core::{DType, Result, Tensor};

use crate::adaln::OperandMeta;
use crate::fused_path::{Attempt, FusedKernelPath, PathReason};
use crate::nvrtc::KernelSource;

/// The fused DiT elementwise source; compiled once per device on first use.
pub const DIT_ELEMENTWISE_SRC: KernelSource = KernelSource {
    name: "candle_quant_kernels_dit_elementwise_v1",
    src: include_str!("dit_elementwise.cu"),
    // f32 arithmetic, `ex2.approx` / `div.approx`, software bf16 rounding below sm_80.
    cc_floor: (7, 0),
};

/// The fused `situ` gate's path record.
pub static SITU_PATH: FusedKernelPath = FusedKernelPath::new("situ", "CANDLE_FUSED_SITU");

/// The fused scaled residual add's path record.
pub static ADD_SCALED_PATH: FusedKernelPath =
    FusedKernelPath::new("add_scaled", "CANDLE_FUSED_ADD_SCALED");

/// Largest result either kernel launches; larger ones take the reference.
pub const DIT_ELEMENTWISE_MAX_ELEMS: usize = i32::MAX as usize;

/// Why the fused kernels do not serve a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitElementwiseRefusal {
    /// An operand is not on one CUDA device.
    NotCuda,
    /// Only `F32` and `BF16`, in the combinations a promoted residual produces.
    Dtype(DType),
    /// A gradient could flow through the call.
    Autograd,
    /// Operand shapes disagree, or the result is empty.
    Shape,
    /// The last axis is not unit-stride, or the leading axes are not one uniform row stride.
    Layout,
    /// More than [`DIT_ELEMENTWISE_MAX_ELEMS`] elements.
    TooLarge(usize),
}

impl DitElementwiseRefusal {
    /// The fused-path reason this refusal is counted under.
    pub fn reason(&self) -> PathReason {
        match self {
            Self::NotCuda => PathReason::NotCuda,
            Self::Dtype(d) => PathReason::Dtype(*d),
            Self::Autograd => PathReason::Autograd,
            Self::Shape => PathReason::Shape,
            Self::Layout => PathReason::Layout,
            Self::TooLarge(_) => PathReason::IndexOverflow,
        }
    }
}

/// A view as rows of its last axis: `rows` rows of `n` contiguous values, `stride` elements apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowView {
    /// Rows (the product of the leading axes).
    pub rows: usize,
    /// Columns (the last axis).
    pub n: usize,
    /// Elements between consecutive rows.
    pub stride: usize,
}

/// `meta` as one uniformly strided list of rows, or why it is not.
pub fn row_view(meta: &OperandMeta<'_>) -> std::result::Result<RowView, DitElementwiseRefusal> {
    let Some((&n, lead)) = meta.dims.split_last() else {
        return Err(DitElementwiseRefusal::Shape);
    };
    let rows: usize = lead.iter().product();
    if rows == 0 || n == 0 {
        return Err(DitElementwiseRefusal::Shape);
    }
    if n > 1 && meta.stride[lead.len()] != 1 {
        return Err(DitElementwiseRefusal::Layout);
    }
    // Fold the leading axes, fastest first: each must continue the one before it.
    let mut stride = None;
    let mut span = 1usize;
    for (&d, &s) in lead.iter().zip(meta.stride).rev() {
        if d == 1 {
            continue;
        }
        match stride {
            None => stride = Some(s),
            Some(first) if s == first * span => {}
            Some(_) => return Err(DitElementwiseRefusal::Layout),
        }
        span *= d;
    }
    Ok(RowView {
        rows,
        n,
        stride: stride.unwrap_or(n),
    })
}

fn check_common(
    operands: &[&OperandMeta<'_>],
    elems: usize,
) -> std::result::Result<(), DitElementwiseRefusal> {
    if operands.iter().any(|m| !m.on_device) {
        return Err(DitElementwiseRefusal::NotCuda);
    }
    if operands.iter().any(|m| m.tracked) {
        return Err(DitElementwiseRefusal::Autograd);
    }
    if elems > DIT_ELEMENTWISE_MAX_ELEMS {
        return Err(DitElementwiseRefusal::TooLarge(elems));
    }
    Ok(())
}

/// [`situ`]'s input check (pure; every lane runs it): the hidden and gate row views.
pub fn check_situ(
    hidden: &OperandMeta<'_>,
    gate: &OperandMeta<'_>,
) -> std::result::Result<(RowView, RowView), DitElementwiseRefusal> {
    if hidden.dims != gate.dims {
        return Err(DitElementwiseRefusal::Shape);
    }
    check_common(&[hidden, gate], hidden.dims.iter().product())?;
    if !matches!(hidden.dtype, DType::F32 | DType::BF16) {
        return Err(DitElementwiseRefusal::Dtype(hidden.dtype));
    }
    if gate.dtype != hidden.dtype {
        return Err(DitElementwiseRefusal::Dtype(gate.dtype));
    }
    Ok((row_view(hidden)?, row_view(gate)?))
}

/// The multiplier of [`add_scaled`].
#[derive(Clone, Copy, Debug)]
pub enum AddScale<'a> {
    /// A modulation row: `[.., n]` with every other axis 1, in the product dtype.
    Row(&'a Tensor),
    /// One value (candle's `affine(value, 0)`).
    Scalar(f64),
}

/// [`add_scaled`]'s launch geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddScaledPlan {
    /// `x` by rows.
    pub x: RowView,
    /// `y` by rows.
    pub y: RowView,
    /// The kernel entry for this dtype combination.
    pub function: &'static str,
}

/// [`add_scaled`]'s input check (pure; every lane runs it). `gate` is the row multiplier's
/// metadata, `None` for a scalar.
pub fn check_add_scaled(
    x: &OperandMeta<'_>,
    y: &OperandMeta<'_>,
    gate: Option<&OperandMeta<'_>>,
    product: DType,
    out: DType,
) -> std::result::Result<AddScaledPlan, DitElementwiseRefusal> {
    use DType::{BF16, F32};
    if x.dims != y.dims {
        return Err(DitElementwiseRefusal::Shape);
    }
    let elems = x.dims.iter().product();
    match gate {
        Some(g) => check_common(&[x, y, g], elems)?,
        None => check_common(&[x, y], elems)?,
    }
    let function = match (x.dtype, y.dtype, product, out) {
        (F32, F32, F32, F32) => "dit_add_scaled_x0_y0_p0_o0",
        (F32, BF16, F32, F32) => "dit_add_scaled_x0_y1_p0_o0",
        (F32, BF16, BF16, F32) => "dit_add_scaled_x0_y1_p1_o0",
        (BF16, F32, F32, F32) => "dit_add_scaled_x1_y0_p0_o0",
        (BF16, BF16, F32, F32) => "dit_add_scaled_x1_y1_p0_o0",
        (BF16, F32, F32, BF16) => "dit_add_scaled_x1_y0_p0_o1",
        (BF16, BF16, BF16, BF16) => "dit_add_scaled_x1_y1_p1_o1",
        _ => {
            let odd = [x.dtype, y.dtype, product, out]
                .into_iter()
                .find(|d| !matches!(d, F32 | BF16))
                .unwrap_or(out);
            return Err(DitElementwiseRefusal::Dtype(odd));
        }
    };
    let (xv, yv) = (row_view(x)?, row_view(y)?);
    if let Some(g) = gate {
        if g.dtype != product {
            return Err(DitElementwiseRefusal::Dtype(g.dtype));
        }
        let gv = row_view(g)?;
        if gv.rows != 1 || gv.n != xv.n {
            return Err(DitElementwiseRefusal::Shape);
        }
    }
    Ok(AddScaledPlan {
        x: xv,
        y: yv,
        function,
    })
}

/// The reference [`situ`] op chain.
pub fn situ_reference(hidden: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let a = ((gate / 4.0)?.tanh()? * 4.0)?;
    let s = candle_nn::ops::sigmoid(gate)?;
    a.mul(&s)?.mul(&((hidden / 25.0)?.tanh()? * 25.0)?)
}

/// `(tanh(gate / 4) * 4) * sigmoid(gate) * (tanh(hidden / 25) * 25)` over two same-shape views.
pub fn situ(hidden: &Tensor, gate: &Tensor) -> Result<Tensor> {
    SITU_PATH.dispatch(
        || situ_attempt(hidden, gate),
        || situ_reference(hidden, gate),
    )
}

/// The reference [`add_scaled`] op chain.
pub fn add_scaled_reference(
    x: &Tensor,
    y: &Tensor,
    gate: AddScale<'_>,
    product: DType,
    out: DType,
) -> Result<Tensor> {
    let y = y.to_dtype(product)?;
    let scaled = match gate {
        AddScale::Row(g) => y.broadcast_mul(&g.to_dtype(product)?)?,
        AddScale::Scalar(v) => (y * v)?,
    };
    x.to_dtype(out)?.add(&scaled.to_dtype(out)?)
}

/// `out(x) + out(product(y) * product(gate))`: the scaled residual, each op rounded once to the
/// dtype it runs in (`product` for the multiply, `out` for the sum).
pub fn add_scaled(
    x: &Tensor,
    y: &Tensor,
    gate: AddScale<'_>,
    product: DType,
    out: DType,
) -> Result<Tensor> {
    ADD_SCALED_PATH.dispatch(
        || add_scaled_attempt(x, y, gate, product, out),
        || add_scaled_reference(x, y, gate, product, out),
    )
}

#[cfg(not(feature = "cuda"))]
fn situ_attempt(_hidden: &Tensor, _gate: &Tensor) -> Result<Attempt<Tensor>> {
    // Never called: `dispatch` records `cuda_feature_off` before any attempt without `cuda`.
    Ok(Attempt::Reference(PathReason::CudaFeatureOff))
}

#[cfg(not(feature = "cuda"))]
fn add_scaled_attempt(
    _x: &Tensor,
    _y: &Tensor,
    _gate: AddScale<'_>,
    _product: DType,
    _out: DType,
) -> Result<Attempt<Tensor>> {
    Ok(Attempt::Reference(PathReason::CudaFeatureOff))
}

#[cfg(feature = "cuda")]
use cuda_impl::{add_scaled_attempt, situ_attempt};
#[cfg(feature = "cuda")]
pub(crate) use cuda_impl::{launch_output, operand_address};

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use crate::adaln_chain::chain_affine_operand;
    use crate::nvrtc::KernelCompileError;
    use candle_core::cuda_backend::cudarc::driver::{
        CudaFunction, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
    };
    use candle_core::op::BackpropOp;
    use candle_core::{CudaDevice, CudaStorage, Device, Shape, Storage};
    use std::collections::HashMap;
    use std::sync::{Arc, OnceLock, RwLock};

    const THREADS: u32 = 256;

    /// The device address of `t`'s first element.
    pub(crate) fn operand_address(t: &Tensor, stream: &Arc<CudaStream>) -> Result<u64> {
        let (storage, layout) = t.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            candle_core::bail!("fused kernel operand is not on CUDA")
        };
        let base = match t.dtype() {
            DType::F32 => c.as_cuda_slice::<f32>()?.device_ptr(stream).0,
            DType::BF16 => c.as_cuda_slice::<half::bf16>()?.device_ptr(stream).0,
            DType::F16 => c.as_cuda_slice::<half::f16>()?.device_ptr(stream).0,
            DType::I32 => c.as_cuda_slice::<i32>()?.device_ptr(stream).0,
            DType::U8 => c.as_cuda_slice::<u8>()?.device_ptr(stream).0,
            other => candle_core::bail!("fused kernel operand dtype {other:?}"),
        };
        Ok(base + (layout.start_offset() * t.dtype().size_in_bytes()) as u64)
    }

    /// Allocate an uninitialized `dtype` result, run `launch` with its device address, and wrap it.
    /// `launch` must enqueue a kernel that writes every element.
    pub(crate) fn launch_output(
        dev: &CudaDevice,
        shape: Shape,
        dtype: DType,
        launch: impl FnOnce(u64) -> Result<()>,
    ) -> Result<Tensor> {
        let n = shape.elem_count();
        let stream = dev.cuda_stream();
        macro_rules! run {
            ($ty:ty) => {{
                // SAFETY: the caller's kernel writes every element before anything reads it.
                let out = unsafe { dev.alloc::<$ty>(n) }?;
                let ptr = out.device_ptr(&stream).0;
                launch(ptr)?;
                CudaStorage::wrap_cuda_slice(out, dev.clone())
            }};
        }
        let storage = match dtype {
            DType::F32 => run!(f32),
            DType::BF16 => run!(half::bf16),
            DType::F16 => run!(half::f16),
            other => candle_core::bail!("fused kernel output dtype {other:?}"),
        };
        Ok(Tensor::from_storage(
            Storage::Cuda(storage),
            shape,
            BackpropOp::none(),
            false,
        ))
    }

    /// One device's entry point, resolved once; a compile failure stays cached in the seam.
    fn function(
        dev: &CudaDevice,
        name: &'static str,
    ) -> std::result::Result<&'static CudaFunction, KernelCompileError> {
        type Table = RwLock<HashMap<(usize, &'static str), &'static CudaFunction>>;
        static TABLE: OnceLock<Table> = OnceLock::new();
        let table = TABLE.get_or_init(Default::default);
        let key = (dev.cuda_stream().context().ordinal(), name);
        if let Some(f) = table.read().unwrap_or_else(|p| p.into_inner()).get(&key) {
            return Ok(f);
        }
        let f = DIT_ELEMENTWISE_SRC.compiled(dev)?.function(name)?;
        let mut table = table.write().unwrap_or_else(|p| p.into_inner());
        Ok(*table.entry(key).or_insert_with(|| Box::leak(Box::new(f))))
    }

    fn drv(e: impl std::fmt::Debug) -> candle_core::Error {
        candle_core::Error::Cuda(format!("fused dit elementwise: {e:?}").into())
    }

    fn config(rows: usize) -> Result<LaunchConfig> {
        let grid = u32::try_from(rows)
            .ok()
            .filter(|r| *r <= i32::MAX as u32)
            .ok_or_else(|| candle_core::Error::Msg(format!("dit elementwise: {rows} rows")))?;
        Ok(LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        })
    }

    pub(super) fn situ_attempt(hidden: &Tensor, gate: &Tensor) -> Result<Attempt<Tensor>> {
        let (hv, gv) = match check_situ(
            &OperandMeta::of(hidden, hidden),
            &OperandMeta::of(gate, hidden),
        ) {
            Ok(views) => views,
            Err(refusal) => return Ok(Attempt::Reference(refusal.reason())),
        };
        let Device::Cuda(dev) = hidden.device() else {
            return Ok(Attempt::Reference(PathReason::NotCuda));
        };
        let dtype = hidden.dtype();
        let bf = dtype == DType::BF16;
        let name = if bf { "dit_situ_bf16" } else { "dit_situ_f32" };
        let func = match function(dev, name) {
            Ok(f) => f,
            Err(e) => return Ok(Attempt::Reference(e.into())),
        };
        let stream = dev.cuda_stream();
        let (h, g) = (
            operand_address(hidden, &stream)?,
            operand_address(gate, &stream)?,
        );
        let (hs, gs, n) = (hv.stride as i64, gv.stride as i64, hv.n as i32);
        // candle's `x / v` is `affine(1 / v, 0)`.
        let (quarter, twenty_fifth) = (
            chain_affine_operand(1. / 4., bf),
            chain_affine_operand(1. / 25., bf),
        );
        let cfg = config(hv.rows)?;
        launch_output(dev, hidden.shape().clone(), dtype, |out| {
            let mut b = stream.launch_builder(func);
            b.arg(&h).arg(&g).arg(&out).arg(&hs).arg(&gs).arg(&n);
            b.arg(&quarter).arg(&twenty_fifth);
            // SAFETY: the argument list matches the kernel and the checked operands outlive it.
            unsafe { b.launch(cfg) }.map(drop).map_err(drv)
        })
        .map(Attempt::Fused)
    }

    pub(super) fn add_scaled_attempt(
        x: &Tensor,
        y: &Tensor,
        gate: AddScale<'_>,
        product: DType,
        out: DType,
    ) -> Result<Attempt<Tensor>> {
        let cast;
        let (row, scalar) = match gate {
            AddScale::Row(g) => {
                cast = g.to_dtype(product)?;
                (Some(&cast), 0f32)
            }
            AddScale::Scalar(v) => (None, chain_affine_operand(v, product == DType::BF16)),
        };
        let plan = match check_add_scaled(
            &OperandMeta::of(x, x),
            &OperandMeta::of(y, x),
            row.map(|g| OperandMeta::of(g, x)).as_ref(),
            product,
            out,
        ) {
            Ok(plan) => plan,
            Err(refusal) => return Ok(Attempt::Reference(refusal.reason())),
        };
        let Device::Cuda(dev) = x.device() else {
            return Ok(Attempt::Reference(PathReason::NotCuda));
        };
        let func = match function(dev, plan.function) {
            Ok(f) => f,
            Err(e) => return Ok(Attempt::Reference(e.into())),
        };
        let stream = dev.cuda_stream();
        let (xp, yp) = (operand_address(x, &stream)?, operand_address(y, &stream)?);
        // A null gate pointer selects the scalar.
        let gp = match row {
            Some(g) => operand_address(g, &stream)?,
            None => 0,
        };
        let (xs, ys, n) = (plan.x.stride as i64, plan.y.stride as i64, plan.x.n as i32);
        let cfg = config(plan.x.rows)?;
        launch_output(dev, x.shape().clone(), out, |o| {
            let mut b = stream.launch_builder(func);
            b.arg(&xp).arg(&yp).arg(&gp).arg(&scalar).arg(&o);
            b.arg(&xs).arg(&ys).arg(&n);
            // SAFETY: the argument list matches the kernel and the checked operands outlive it.
            unsafe { b.launch(cfg) }.map(drop).map_err(drv)
        })
        .map(Attempt::Fused)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fused_path::media_fused_policy_guard;
    use candle_core::Device;

    fn meta<'a>(dtype: DType, dims: &'a [usize], stride: &'a [usize]) -> OperandMeta<'a> {
        OperandMeta {
            dtype,
            dims,
            stride,
            on_device: true,
            tracked: false,
        }
    }

    #[test]
    fn row_views_follow_uniform_strides_only() {
        // A half of a fused `[1, S, 2F]` projection: rows 2F apart, columns contiguous.
        assert_eq!(
            row_view(&meta(DType::BF16, &[1, 5, 8], &[80, 16, 1])),
            Ok(RowView {
                rows: 5,
                n: 8,
                stride: 16
            })
        );
        assert_eq!(
            row_view(&meta(DType::BF16, &[2, 5, 8], &[80, 16, 1])),
            Ok(RowView {
                rows: 10,
                n: 8,
                stride: 16
            })
        );
        // A modulation row, and a vector.
        for (dims, stride) in [(&[1usize, 1, 8][..], &[48usize, 8, 1][..]), (&[8], &[1])] {
            assert_eq!(
                row_view(&meta(DType::F32, dims, stride)),
                Ok(RowView {
                    rows: 1,
                    n: 8,
                    stride: 8
                })
            );
        }
        // A transposed view, and a batch that does not continue the row stride.
        assert_eq!(
            row_view(&meta(DType::F32, &[5, 8], &[1, 5])),
            Err(DitElementwiseRefusal::Layout)
        );
        assert_eq!(
            row_view(&meta(DType::F32, &[2, 5, 8], &[100, 16, 1])),
            Err(DitElementwiseRefusal::Layout)
        );
        assert_eq!(
            row_view(&meta(DType::F32, &[0, 8], &[8, 1])),
            Err(DitElementwiseRefusal::Shape)
        );
    }

    #[test]
    fn plans_refuse_what_the_kernels_do_not_serve() {
        let (dims, stride) = ([1usize, 4, 8], [32usize, 8, 1]);
        let ok = meta(DType::BF16, &dims, &stride);
        assert!(check_situ(&ok, &ok).is_ok());
        let wide = meta(DType::F32, &dims, &stride);
        assert_eq!(
            check_situ(&ok, &wide),
            Err(DitElementwiseRefusal::Dtype(DType::F32))
        );
        let half = meta(DType::F16, &dims, &stride);
        assert_eq!(
            check_situ(&half, &half),
            Err(DitElementwiseRefusal::Dtype(DType::F16))
        );
        let tracked = OperandMeta {
            tracked: true,
            ..ok
        };
        assert_eq!(
            check_situ(&ok, &tracked),
            Err(DitElementwiseRefusal::Autograd)
        );
        let host = OperandMeta {
            on_device: false,
            ..ok
        };
        assert_eq!(check_situ(&ok, &host), Err(DitElementwiseRefusal::NotCuda));
        let (big, bs) = ([1usize << 20, 1 << 12], [1usize << 12, 1]);
        let big = meta(DType::BF16, &big, &bs);
        assert_eq!(
            check_situ(&big, &big),
            Err(DitElementwiseRefusal::TooLarge(1 << 32))
        );

        let (gd, gs) = ([1usize, 1, 8], [48usize, 8, 1]);
        let gate = meta(DType::F32, &gd, &gs);
        // A wide product into a bf16 stream is served only for an FP32 delta.
        assert_eq!(
            check_add_scaled(&ok, &ok, Some(&gate), DType::F32, DType::F32)
                .unwrap()
                .function,
            "dit_add_scaled_x1_y1_p0_o0"
        );
        assert_eq!(
            check_add_scaled(&ok, &wide, None, DType::F32, DType::BF16)
                .unwrap()
                .function,
            "dit_add_scaled_x1_y0_p0_o1"
        );
        assert_eq!(
            check_add_scaled(&ok, &ok, Some(&gate), DType::BF16, DType::BF16),
            Err(DitElementwiseRefusal::Dtype(DType::F32)),
            "the gate must be in the product dtype"
        );
        assert!(check_add_scaled(&half, &ok, None, DType::BF16, DType::BF16).is_err());
        let per_token = meta(DType::F32, &dims, &stride);
        assert_eq!(
            check_add_scaled(&ok, &ok, Some(&per_token), DType::F32, DType::F32),
            Err(DitElementwiseRefusal::Shape)
        );
    }

    /// Every entry the plan can name exists in the source.
    #[test]
    fn plan_entries_exist_in_the_source() {
        let (dims, stride) = ([4usize, 8], [8usize, 1]);
        let dt = [DType::F32, DType::BF16];
        let mut served = 0;
        for x in dt {
            for y in dt {
                for p in dt {
                    for o in dt {
                        let (x, y) = (meta(x, &dims, &stride), meta(y, &dims, &stride));
                        if let Ok(plan) = check_add_scaled(&x, &y, None, p, o) {
                            assert!(DIT_ELEMENTWISE_SRC
                                .src
                                .contains(&format!("DIT_ADD_ENTRY({},", plan.function)));
                            served += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(served, 7);
    }

    /// The dispatchers run the reference chain on the CPU, and it is the op chain the MOSS block
    /// carried before the fused kernels.
    #[test]
    fn cpu_runs_the_op_chains() -> Result<()> {
        let _policy = media_fused_policy_guard(None);
        let dev = Device::Cpu;
        let v = |n: usize, k: f32| {
            Tensor::from_vec(
                (0..n)
                    .map(|i| (i as f32 * k).sin() * 9.)
                    .collect::<Vec<_>>(),
                (2, n / 2),
                &dev,
            )
        };
        let (h, g) = (v(64, 0.7)?, v(64, 1.3)?);
        let a = ((&g / 4.0)?.tanh()? * 4.0)?.mul(&candle_nn::ops::sigmoid(&g)?)?;
        let want = a.mul(&((&h / 25.0)?.tanh()? * 25.0)?)?;
        assert_eq!(situ(&h, &g)?.to_vec2::<f32>()?, want.to_vec2::<f32>()?);
        let row = v(64, 0.1)?.narrow(0, 0, 1)?;
        let want = h.add(&g.broadcast_mul(&row)?)?;
        let got = add_scaled(&h, &g, AddScale::Row(&row), DType::F32, DType::F32)?;
        assert_eq!(got.to_vec2::<f32>()?, want.to_vec2::<f32>()?);
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    //! GPU bit identity of the fused elementwise chains against their candle op chains on the same
    //! device. Declared tolerance: **0 ulp**. `#[ignore]`d CUDA compute, registered in
    //! `scripts/ci/test_suites.json`.
    use super::*;
    use candle_core::Device;

    fn bits(t: &Tensor) -> Result<Vec<u32>> {
        Ok(t.to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            // A NaN's payload is not part of the contract.
            .map(|v| {
                if v.is_nan() {
                    f32::NAN.to_bits()
                } else {
                    v.to_bits()
                }
            })
            .collect())
    }

    fn fused(attempt: Attempt<Tensor>) -> Tensor {
        match attempt {
            Attempt::Fused(t) => t,
            Attempt::Reference(r) => panic!("the fused kernel declined: {r}"),
        }
    }

    fn assert_same(what: &str, got: &Tensor, want: &Tensor) -> Result<()> {
        assert_eq!(got.dtype(), want.dtype(), "{what}");
        let (g, w) = (bits(got)?, bits(want)?);
        let bad = g.iter().zip(&w).filter(|(a, b)| a != b).count();
        assert_eq!(bad, 0, "{what}: {bad} of {} values differ", g.len());
        Ok(())
    }

    fn noise(dev: &Device, dims: &[usize], seed: u64, amp: f32) -> Result<Tensor> {
        let mut s = seed | 1;
        let v: Vec<f32> = (0..dims.iter().product())
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * amp
            })
            .collect();
        Tensor::from_vec(v, dims, dev)
    }

    /// All 65536 bf16 values through each operand of `situ` (against several values of the other),
    /// and f32 over a wide range, on the strided halves of one fused buffer.
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn fused_situ_gpu_is_bit_identical_to_the_op_chain() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let all: Vec<half::bf16> = (0..=u16::MAX).map(half::bf16::from_bits).collect();
        let sweep = Tensor::from_vec(all, (16, 4096), &dev)?;
        for other in [0.0f32, -0.0, 1.0, -0.37, 5.5, -19.0, 88.0, 3.0e38] {
            let fixed = Tensor::full(half::bf16::from_f32(other), (16, 4096), &dev)?;
            for (what, h, g) in [("gate", &fixed, &sweep), ("hidden", &sweep, &fixed)] {
                assert_same(
                    &format!("bf16 {what} sweep against {other}"),
                    &fused(situ_attempt(h, g)?),
                    &situ_reference(h, g)?,
                )?;
            }
        }
        for dtype in [DType::BF16, DType::F32] {
            for amp in [1.0f32, 12.0, 300.0] {
                let hg = noise(&dev, &[2, 33, 2 * 515], 7, amp)?.to_dtype(dtype)?;
                let (h, g) = (hg.narrow(2, 0, 515)?, hg.narrow(2, 515, 515)?);
                assert_same(
                    &format!("{dtype:?} halves x{amp}"),
                    &fused(situ_attempt(&h, &g)?),
                    &situ_reference(&h.contiguous()?, &g.contiguous()?)?,
                )?;
            }
        }
        Ok(())
    }

    /// Every served dtype combination, row and scalar multipliers, strided operands.
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn fused_add_scaled_gpu_is_bit_identical_to_the_op_chain() -> Result<()> {
        use DType::{BF16, F32};
        let dev = Device::new_cuda(0)?;
        let (b, s, n) = (2usize, 37, 771);
        let x32 = noise(&dev, &[b, s, n], 3, 40.0)?;
        let y32 = noise(&dev, &[b, s, n + 5], 5, 9.0)?.narrow(2, 5, n)?;
        let m32 = noise(&dev, &[1, 6, n], 9, 2.0)?;
        let mut served = 0;
        for x in [F32, BF16] {
            for y in [F32, BF16] {
                for p in [F32, BF16] {
                    for o in [F32, BF16] {
                        let (x, y) = (x32.to_dtype(x)?, y32.to_dtype(y)?);
                        let row = m32.narrow(1, 2, 1)?.to_dtype(p)?;
                        for gate in [AddScale::Row(&row), AddScale::Scalar(0.7312)] {
                            let Attempt::Fused(got) = add_scaled_attempt(&x, &y, gate, p, o)?
                            else {
                                continue;
                            };
                            served += 1;
                            assert_same(
                                &format!("{:?} {:?} {p:?} {o:?} {gate:?}", x.dtype(), y.dtype()),
                                &got,
                                &add_scaled_reference(&x, &y.contiguous()?, gate, p, o)?,
                            )?;
                        }
                    }
                }
            }
        }
        assert_eq!(served, 14);
        Ok(())
    }
}
