//! Native operations on the publisher's Glimmer INT4 grid.
use crate::{exec_policy::Unfinished, KernelLaunch, MlxWeightSource, Result};
use core_llm::glimmer::int4::{Format, Matrix, KV_GROUP, MIN_SCALE};
use mlx_rs::{
    fast::MetalKernel,
    ops::{addmm, clip, concatenate_axis, indexing::TryIndexOp, matmul, maximum, stack_axis},
    Array, Dtype,
};

/// Round normalized FP32 quantizer inputs (|x| < 256) to nearest, ties to
/// even. At 1.5 * 2^23 the FP32 spacing on both sides is 1.
pub fn round_ties_even(x: &Array) -> Result<Array> {
    if x.dtype() != Dtype::Float32 {
        return Err("Glimmer quantizer requires F32 ratios".into());
    }
    let shift = Array::from_f32(12_582_912.);
    Ok(x.add(&shift)?.subtract(&shift)?)
}

#[cfg(feature = "model-inference-proof")]
thread_local! {
    static BY_OPERATIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with the packed operands unpacked by MLX's own operations and a wait after every tile, as
/// on the CPU. Only a proof that compares the two routes calls this.
#[cfg(feature = "model-inference-proof")]
pub fn by_operations<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            BY_OPERATIONS.set(self.0);
        }
    }
    let _restore = Restore(BY_OPERATIONS.replace(true));
    f()
}

/// Whether the kernels that read packed operands run here. The CPU has none.
fn kernels() -> bool {
    #[cfg(feature = "model-inference-proof")]
    if BY_OPERATIONS.get() {
        return false;
    }
    crate::prism::stream_is_gpu(&mlx_rs::Stream::task_local_or_default())
}

/// How many tiles a caller may leave unfinished: `most`, or none where MLX's operations unpack them,
/// which hold several arrays for each value.
pub fn tiles_ahead(most: usize) -> usize {
    if kernels() {
        most
    } else {
        0
    }
}

fn unpack(bytes: &Array, group: i32) -> Result<Array> {
    let packed = bytes.as_dtype(Dtype::Float32)?;
    let hi = packed.multiply(Array::from_f32(0.0625))?.floor()?;
    let lo = packed.subtract(hi.multiply(Array::from_f32(16.))?)?;
    Ok(stack_axis(&[lo, hi], 2)?.reshape(&[-1, group])?)
}

/// Decode the channel groups of one global K or V block, flattened
/// across batch, head and token. The offset is added before scaling.
pub fn decode_fractional(codes: &Array, scales: &Array, offsets: &Array) -> Result<Array> {
    if codes.ndim() != 2
        || codes.shape()[1] != (KV_GROUP / 2) as i32
        || codes.dtype() != Dtype::Uint8
        || [scales, offsets]
            .iter()
            .any(|p| p.shape() != [codes.shape()[0], 1] || p.dtype() != Dtype::Float16)
    {
        return Err("invalid Glimmer Q4 KV operands".into());
    }
    let format = Format::FractionalQ4;
    unpacked(
        (format, KV_GROUP),
        [codes, scales],
        Some(offsets),
        Dtype::Bfloat16,
    )
}

#[cfg(any(test, feature = "model-inference-proof"))]
thread_local! {
    static TILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The weight tiles this thread has unpacked for products.
#[cfg(any(test, feature = "model-inference-proof"))]
pub fn tiles_unpacked() -> usize {
    TILES.get()
}

/// The values of packed operands, rounded to BF16 and stored in `dtype`: that, or FP32.
fn unpacked(
    (format, group): (Format, usize),
    [codes, scales]: [&Array; 2],
    shift: Option<&Array>,
    dtype: Dtype,
) -> Result<Array> {
    // MLX binds an input of fewer than eight elements in another address space.
    if kernels() && scales.size() >= 8 {
        unpack_kernel((format, group), [codes, scales], shift, dtype)
    } else {
        Ok(decode(format, group, codes, scales, shift)?.as_dtype(dtype)?)
    }
}

/// [`decode`] in one launch that moves no intermediate array.
fn unpack_kernel(
    (format, group): (Format, usize),
    [codes, scales]: [&Array; 2],
    shift: Option<&Array>,
    dtype: Dtype,
) -> Result<Array> {
    const NAME: &str = "sceneworks_glimmer_unpack";
    thread_local! {
        static KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
            const { std::cell::OnceCell::new() };
    }
    let (id, code, per_byte) = match format {
        Format::FractionalQ4 => (0, Dtype::Uint8, 2),
        Format::AffineQ4 => (1, Dtype::Uint8, 2),
        Format::SignedQ8 => (2, Dtype::Int8, 1),
    };
    let values = codes.size() * per_byte;
    let table = |a: &Array| a.dtype() == Dtype::Float16 && a.size() * group == values;
    if codes.dtype() != code
        || codes.ndim() != 2
        || !table(scales)
        || shift.is_some() != format.shift().is_some()
        || !shift.is_none_or(table)
        || !matches!(dtype, Dtype::Bfloat16 | Dtype::Float32)
    {
        return Err("invalid packed Glimmer operands".into());
    }
    let shape = vec![codes.shape()[0], codes.shape()[1] * per_byte as i32];
    // A format without a shift reads none.
    let inputs = [codes, scales, shift.unwrap_or(scales)];
    let threads = i32::try_from(codes.size() / 4).map_err(|_| "a packed tile is too large")?;
    KERNEL.with(|cell| {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    NAME,
                    &["codes", "scales", "shifts"],
                    &["out"],
                    "unpack<F, G>(codes, scales, shifts, out, thread_position_in_grid.x);",
                    include_str!("glimmer_int4.metal"),
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| crate::Error::Msg(format!("{NAME}: {e}")))?;
        kernel
            .apply()
            .inputs(inputs)
            .output_shape(shape, dtype)
            .template_arg("F", id)
            .template_arg("G", group as i32)
            .launch(NAME, &inputs, [threads, 1, 1], [threads.min(256), 1, 1])?
            .run_device(mlx_rs::Stream::task_local_or_default())?
            .pop()
            .ok_or_else(|| crate::Error::Msg(format!("{NAME}: no output")))
    })
}

/// The tiles of a prefill's matrix that may be unfinished while the next one is built. A tile's
/// weights take 16 MiB in FP32, and the price holds eight times that.
pub const TILES_AHEAD: usize = 3;

fn decode(
    format: Format,
    group: usize,
    codes: &Array,
    scales: &Array,
    shift: Option<&Array>,
) -> Result<Array> {
    let group = group as i32;
    let param = |p: &Array| p.as_dtype(Dtype::Float32)?.reshape(&[-1, 1]);
    let scales = param(scales)?;
    let values = match (format, shift) {
        (Format::FractionalQ4, Some(offset)) => unpack(codes, group)?
            .add(param(offset)?)?
            .multiply(&scales)?,
        (Format::AffineQ4, Some(min)) => {
            unpack(codes, group)?.multiply(&scales)?.add(param(min)?)?
        }
        (Format::SignedQ8, None) => codes
            .as_dtype(Dtype::Float32)?
            .reshape(&[-1, group])?
            .multiply(&scales)?,
        _ => return Err("wrong Glimmer shift operand".into()),
    };
    Ok(values
        .as_dtype(Dtype::Bfloat16)?
        .reshape(&[codes.shape()[0], -1])?)
}

/// Carry the signed codes and FP16 token scales separately through the
/// FP32 dot product, to avoid rounding a dequantized activation to BF16.
fn quantize_activation(x: &Array) -> Result<(Array, Array)> {
    let x = x.as_dtype(Dtype::Float32)?;
    let amax = x.abs()?.max_axis(-1, true)?;
    let scale = maximum(
        amax.divide(Array::from_f32(127.))?,
        Array::from_f32(MIN_SCALE),
    )?
    .as_dtype(Dtype::Float16)?;
    let ratio = x.divide(scale.as_dtype(Dtype::Float32)?)?;
    Ok((
        clip(&round_ties_even(&ratio)?, (-127f32, 127f32))?.as_dtype(Dtype::Int8)?,
        scale,
    ))
}

/// A packed matrix referencing only unmodified publisher arrays. The
/// source's ordinary access tracking and materialization apply to all
/// operands, including offset or minimum.
#[derive(Clone, Debug)]
pub struct Packed {
    matrix: Matrix,
    codes: Array,
    scales: Array,
    shift: Option<Array>,
    bias: Option<Array>,
    /// See [`Packed::read_in_place`].
    in_place: usize,
}

/// A manual proof can inspect the *actual* W4A8 GEMM inputs and output.
/// Nothing is read back in ordinary inference.
#[cfg(feature = "model-inference-proof")]
pub type W4A8Observer = fn(&Packed, &Array, &Array, &Array, &Array);

#[cfg(feature = "model-inference-proof")]
thread_local! {
    static W4A8_OBSERVER: std::cell::Cell<Option<W4A8Observer>> = const { std::cell::Cell::new(None) };
}

#[cfg(feature = "model-inference-proof")]
pub fn observe_w4a8(observer: Option<W4A8Observer>) {
    W4A8_OBSERVER.with(|slot| slot.set(observer));
}

impl Packed {
    pub(crate) fn load(
        w: &(impl MlxWeightSource + ?Sized),
        base: &str,
        matrix: Matrix,
        bias: bool,
    ) -> Result<Self> {
        let rows = matrix.dims().0 as i32;
        let format = matrix.format();
        let operand = |suffix: &str, dtype: Dtype, width: usize| -> Result<Array> {
            let name = format!("{base}.{suffix}");
            let a = w.require(&name)?;
            if a.dtype() != dtype || a.shape() != [rows, width as i32] {
                return Err(format!("invalid Glimmer operand {name}").into());
            }
            Ok(a.clone())
        };
        let dtype = if format == Format::SignedQ8 {
            Dtype::Int8
        } else {
            Dtype::Uint8
        };
        let mut p = Self {
            matrix,
            codes: operand(format.codes(), dtype, matrix.code_width())?,
            scales: operand("weight_scale", Dtype::Float16, matrix.groups())?,
            shift: format
                .shift()
                .map(|s| operand(s, Dtype::Float16, matrix.groups()))
                .transpose()?,
            bias: None,
            in_place: 0,
        };
        if bias {
            p.set_bias(w.require(&format!("{base}.bias"))?.clone())?;
        }
        Ok(p)
    }

    /// Synthetic operands: codes `[n, k / 2]`, FP16 scales and offsets `[n, k / 256]`.
    #[cfg(any(test, feature = "test-support", feature = "model-inference-proof"))]
    pub fn synthetic(
        execution: core_llm::glimmer::int4::Execution,
        [codes, scales, offsets]: [Array; 3],
    ) -> Self {
        let [n, bytes] = [codes.shape()[0], codes.shape()[1]].map(|i| i as usize);
        let matrix = Matrix::synthetic([n, 2 * bytes], execution);
        let table = [n as i32, matrix.groups() as i32];
        assert_eq!(codes.dtype(), Dtype::Uint8);
        for a in [&scales, &offsets] {
            assert_eq!((a.shape(), a.dtype()), (&table[..], Dtype::Float16));
        }
        Self {
            matrix,
            codes,
            scales,
            shift: Some(offsets),
            bias: None,
            in_place: 0,
        }
    }

    pub fn format_id(&self) -> &'static str {
        self.matrix.format_id()
    }
    pub fn shape(&self) -> [i32; 2] {
        let (n, k) = self.matrix.dims();
        [n as i32, k as i32]
    }
    pub fn operands(&self) -> Vec<(&'static str, &Array)> {
        let format = self.matrix.format();
        let mut result = vec![
            (format.codes(), &self.codes),
            ("weight_scale", &self.scales),
        ];
        result.extend(format.shift().zip(self.shift.as_ref()));
        result
    }
    pub fn base_arrays(&self) -> Vec<&Array> {
        self.operands()
            .into_iter()
            .map(|(_, a)| a)
            .chain(self.bias.as_ref())
            .collect()
    }
    pub fn nbytes(&self) -> usize {
        self.matrix.packed_bytes() as usize + self.bias.as_ref().map_or(0, Array::nbytes)
    }
    pub fn materialize(&self) -> Result<()> {
        mlx_rs::transforms::eval(self.base_arrays())?;
        Ok(())
    }
    pub fn bias(&self) -> Option<&Array> {
        self.bias.as_ref()
    }
    pub fn set_bias(&mut self, bias: Array) -> Result<()> {
        if !self.matrix.biased()
            || bias.dtype() != Dtype::Bfloat16
            || bias.shape() != [self.shape()[0]]
        {
            return Err("invalid Glimmer vision bias".into());
        }
        self.bias = Some(bias);
        Ok(())
    }
    fn decode_rows(
        &self,
        dtype: Dtype,
        select: impl Fn(&Array) -> mlx_rs::error::Result<Array>,
    ) -> Result<Array> {
        let format = self.matrix.format();
        unpacked(
            (format, format.group()),
            [&select(&self.codes)?, &select(&self.scales)?],
            self.shift.as_ref().map(select).transpose()?.as_ref(),
            dtype,
        )
    }
    pub fn rows_as(&self, ids: &Array, dtype: Dtype) -> Result<Array> {
        if !self.matrix.embedding() || dtype != Dtype::Bfloat16 || ids.size() == 0 {
            return Err("invalid Glimmer embedding request".into());
        }
        let mut shape = ids.shape().to_vec();
        shape.push(self.shape()[1]);
        let ids = ids.reshape(&[-1])?;
        self.read_pending()?;
        let mut parts = Vec::new();
        for tile in self.matrix.tiles(ids.size()) {
            let idx = ids.try_index(tile.start as i32..tile.end as i32)?;
            let rows = self.decode_rows(dtype, |p| p.take_axis(&idx, 0))?;
            if !kernels() {
                rows.eval()?;
            }
            parts.push(rows);
        }
        Ok(concatenate_axis(&parts, 0)?.reshape(&shape)?)
    }
    pub fn forward(&self, x: &Array) -> Result<Array> {
        if (1..=self.in_place).contains(&(x.size() / self.shape()[1] as usize)) {
            return self.forward_rows(x);
        }
        self.forward_with_bias(x, self.bias.as_ref())
    }
    /// Let [`Self::forward`] take [`Self::forward_rows`] for at most `rows` rows. Unpacking the matrix
    /// costs more than the product of so few. A target chooses by the kind of its pass instead.
    pub fn read_in_place(&mut self, rows: usize) {
        self.in_place = rows;
    }
    /// The rows of [`Self::read_in_place`].
    pub fn rows_in_place(&self) -> usize {
        self.in_place
    }
    pub fn forward_with_bias(&self, x: &Array, bias: Option<&Array>) -> Result<Array> {
        self.product(x, bias, false)
    }
    /// The product of `x: [batch, rows, k]` with a matrix without a bias. Every row has the bits it
    /// has alone. On the GPU one kernel reads the packed weights and nothing is evaluated here. The
    /// CPU has no such kernel: there the rows share one decoding of each weight tile.
    pub fn forward_rows(&self, x: &Array) -> Result<Array> {
        if self.bias.is_some() || x.ndim() != 3 {
            return Err("invalid Glimmer packed rows".into());
        }
        if !kernels() {
            return self.product(x, None, true);
        }
        self.check(x, None)?;
        let offsets = self.shift.as_ref().ok_or("missing Glimmer offsets")?;
        let operands = [&self.codes, &self.scales, offsets];
        if !self.matrix.dynamic_input() {
            return crate::block_gemv::fractional_as(operands, x, Dtype::Bfloat16);
        }
        let (codes, scale) = quantize_activation(x)?;
        let scale = scale.as_dtype(Dtype::Float32)?;
        // BF16 holds the codes, at most 127, exactly.
        let input = codes.as_dtype(Dtype::Bfloat16)?;
        let output = crate::block_gemv::fractional_as(operands, &input, Dtype::Float32)?
            .multiply(&scale)?
            .as_dtype(Dtype::Bfloat16)?;
        #[cfg(feature = "model-inference-proof")]
        self.observe(x, &codes, &scale, &output)?;
        Ok(output)
    }
    /// THE ACCURACY RULE of the draft's products, fixed before their first Metal run. For the rows
    /// `x: [rows, k]` of zero-mean values, the root of the mean squared error of the FP32 sums against
    /// FP64 is at most one and a half times what independent roundings give in the kernel's order, and
    /// the result is each sum rounded once to BF16. A lane adds `k / 32` products and the lanes join in
    /// five additions, so a sum whose squared products add to `s` has the variance
    /// `(k / 64 + 5) s u^2 / 3` at most, with `u = 2^-24`. One chain over all `k` products would give
    /// about 5.7 times the deviation. The errors of the operations are only printed.
    ///
    /// The rule bounds the error. It does not verify the order of the sums: another order with errors
    /// as small passes too. That a row alone and in a block has the same bits is checked apart.
    #[cfg(feature = "model-inference-proof")]
    pub fn check_sums(&self, x: &Array) -> Result<()> {
        let [n, k] = self.shape().map(|i| i as usize);
        let fp = Dtype::Float32;
        let offsets = self.shift.as_ref().ok_or("missing Glimmer offsets")?;
        let weights = self.decode_rows(fp, |p| Ok(p.clone()))?;
        let now = if kernels() {
            crate::block_gemv::fractional_as([&self.codes, &self.scales, offsets], x, fp)?
        } else {
            let weights = weights.as_dtype(Dtype::Bfloat16)?;
            crate::block_gemv::dense_rows_as(&weights, &x.expand_dims(0)?, fp)?
        };
        let host = |a: &Array| -> Result<Vec<f32>> {
            let a = a.reshape(&[-1])?.as_dtype(fp)?;
            a.eval()?;
            Ok(a.as_slice::<f32>().to_vec())
        };
        let rounded = host(&now.as_dtype(Dtype::Bfloat16)?)?;
        let out = host(&self.forward_rows(&x.expand_dims(0)?)?)?;
        // The CPU has no kernel, and its BF16 product is another one.
        let differ = rounded
            .iter()
            .zip(&out)
            .any(|(a, b)| a.to_bits() != b.to_bits());
        if kernels() && differ {
            return Err("a packed product does not round once".into());
        }
        let before = host(&matmul(x.as_dtype(fp)?, weights.t())?)?;
        let (now, w, x) = (host(&now)?, host(&weights)?, host(x)?);
        let (mut squares, mut products) = ([0f64; 2], 0f64);
        for (row, x) in x.chunks_exact(k).enumerate() {
            for (output, w) in w.chunks_exact(k).enumerate() {
                let mut sum = 0f64;
                for (w, x) in w.iter().zip(x) {
                    let product = f64::from(*w) * f64::from(*x);
                    sum += product;
                    products += product * product;
                }
                let at = row * n + output;
                let errors = [now[at], before[at]].map(|y| (f64::from(y) - sum).abs());
                squares = [0, 1].map(|i| squares[i] + errors[i] * errors[i]);
            }
        }
        let count = now.len() as f64;
        let [now, before] = squares.map(|s| (s / count).sqrt());
        let unit = f64::from(f32::EPSILON) / 2.;
        let limit = 1.5 * unit * ((k as f64 / 64. + 5.) * products / count / 3.).sqrt();
        println!(
            "glimmer_step draft error k={k}: rms {now:.3e} of at most {limit:.3e}, operations {before:.3e}"
        );
        if now.is_nan() || now > limit {
            return Err("a packed product has a larger error than its order of additions".into());
        }
        Ok(())
    }
    /// A read inside a command buffer could outlast the GPU watchdog.
    fn read_pending(&self) -> Result<()> {
        crate::exec_policy::materialize_pending_loads(self.base_arrays())
    }
    fn check(&self, x: &Array, bias: Option<&Array>) -> Result<()> {
        let [n, k] = self.shape();
        if self.matrix.embedding()
            || x.dtype() != Dtype::Bfloat16
            || x.shape().last() != Some(&k)
            || bias.is_some() != self.matrix.biased()
            || bias.is_some_and(|b| b.dtype() != Dtype::Bfloat16 || b.shape() != [n])
        {
            return Err("invalid Glimmer packed linear input or bias".into());
        }
        Ok(())
    }
    #[cfg(feature = "model-inference-proof")]
    fn observe(&self, x: &Array, codes: &Array, scale: &Array, output: &Array) -> Result<()> {
        if let Some(observe) = W4A8_OBSERVER.get() {
            observe(self, x, &codes.as_dtype(Dtype::Float32)?, scale, output);
        }
        Ok(())
    }
    /// [`Self::forward`] for several inputs, which share one unpacking of each weight tile. Every input
    /// keeps a product of its own, so its bits are those of a call of its own.
    pub fn forward_each(&self, xs: &[Array]) -> Result<Vec<Array>> {
        if self.in_place > 0 {
            return xs.iter().map(|x| self.forward(x)).collect();
        }
        self.products(xs, self.bias.as_ref(), false)
    }
    /// `by_row` takes the fixed-order kernel in place of MLX's.
    fn product(&self, x: &Array, bias: Option<&Array>, by_row: bool) -> Result<Array> {
        let mut out = self.products(std::slice::from_ref(x), bias, by_row)?;
        Ok(out.remove(0))
    }
    fn products(&self, xs: &[Array], bias: Option<&Array>, by_row: bool) -> Result<Vec<Array>> {
        let n = self.shape()[0];
        let inputs = xs
            .iter()
            .map(|x| {
                self.check(x, bias)?;
                if !self.matrix.dynamic_input() {
                    return Ok((x.clone(), None));
                }
                let (codes, s) = quantize_activation(x)?;
                let codes = codes.as_dtype(Dtype::Float32)?;
                Ok((codes, Some(s.as_dtype(Dtype::Float32)?)))
            })
            .collect::<Result<Vec<_>>>()?;
        self.read_pending()?;
        // MLX's product with FP32 codes takes FP32 weights.
        let dtype = if self.matrix.dynamic_input() && !by_row {
            Dtype::Float32
        } else {
            Dtype::Bfloat16
        };
        let mut parts = vec![Vec::new(); xs.len()];
        let mut unfinished = Unfinished::new(tiles_ahead(TILES_AHEAD));
        for tile in self.matrix.tiles(n as usize) {
            let range = tile.start as i32..tile.end as i32;
            #[cfg(any(test, feature = "model-inference-proof"))]
            TILES.set(TILES.get() + 1);
            let w = self.decode_rows(dtype, |p| p.try_index((range.clone(), ..)))?;
            let ys = inputs
                .iter()
                .map(|(input, scale)| {
                    Ok(match (bias, scale) {
                        (Some(b), _) => addmm(b.try_index(range.clone())?, input, w.t(), 1., 1.)?,
                        (_, Some(s)) => {
                            let sums = if by_row {
                                // BF16 holds the weights and the codes, at most 127, exactly.
                                let codes = input.as_dtype(Dtype::Bfloat16)?;
                                crate::block_gemv::dense_rows_as(&w, &codes, Dtype::Float32)?
                            } else {
                                matmul(input, w.t())?
                            };
                            sums.multiply(s)?.as_dtype(Dtype::Bfloat16)?
                        }
                        _ if by_row => crate::block_gemv::dense_rows(&w, input)?,
                        _ => matmul(input, w.t())?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            // Break the lazy graph at tile boundaries. Otherwise the full
            // expanded lm_head (and every intermediate) can remain live.
            if let Some(last) = ys.last() {
                unfinished.submit(&ys, last)?;
            }
            for (parts, y) in parts.iter_mut().zip(ys) {
                parts.push(y);
            }
        }
        // The price holds the tiles and the rows' scratch of one matrix.
        unfinished.finish()?;
        let outputs = parts
            .iter()
            .map(|parts| Ok(concatenate_axis(parts, -1)?))
            .collect::<Result<Vec<_>>>()?;
        #[cfg(feature = "model-inference-proof")]
        for ((x, (input, scale)), output) in xs.iter().zip(&inputs).zip(&outputs) {
            if let Some(s) = scale {
                self.observe(x, input, s, output)?;
            }
        }
        Ok(outputs)
    }
}

/// Raw operands only. The kernel gives every value the bits of the CPU's operations: every code
/// under scales and shifts that reach the ends of FP16, with ties and subnormals between them.
#[cfg(any(test, feature = "model-inference-proof"))]
pub fn check_unpacking() -> Result<()> {
    use half::f16;
    let values: Vec<f16> = [1u16, 0x0003, 0x03ff, 0x0400, 0x3c01, 0x3aab, 0x7bff, 0x4155]
        .into_iter()
        .flat_map(|bits| [bits, bits | 0x8000])
        .map(f16::from_bits)
        .collect();
    // Every scale meets every shift.
    let groups = values.len() * values.len();
    let table = |of: &dyn Fn(usize) -> usize| {
        let values: Vec<f16> = (0..groups).map(|i| values[of(i)]).collect();
        Array::from_slice(&values, &[groups as i32, 1])
    };
    let (scales, shifts) = (table(&|i| i % 16), table(&|i| i / 16));
    for format in [Format::FractionalQ4, Format::AffineQ4, Format::SignedQ8] {
        let group = format.group();
        let signed = format == Format::SignedQ8;
        let width = if signed { group } else { group / 2 };
        let byte = |i: usize| (i * 0x1d + i / width * 0x35) as u8;
        let bytes: Vec<u8> = (0..groups * width).map(byte).collect();
        let shape = [groups as i32, width as i32];
        let codes = if signed {
            let bytes: Vec<i8> = bytes.iter().map(|b| *b as i8).collect();
            Array::from_slice(&bytes, &shape)
        } else {
            Array::from_slice(&bytes, &shape)
        };
        let shift = format.shift().map(|_| &shifts);
        for dtype in [Dtype::Bfloat16, Dtype::Float32] {
            let run = |stream| {
                mlx_rs::with_new_default_stream(stream, || -> Result<Vec<u32>> {
                    let grid = (format, group);
                    let y = unpacked(grid, [&codes, &scales], shift, dtype)?;
                    assert_eq!(y.dtype(), dtype);
                    let y = y.as_dtype(Dtype::Float32)?;
                    y.eval()?;
                    Ok(y.as_slice::<f32>().iter().map(|v| v.to_bits()).collect())
                })
            };
            let expected = run(mlx_rs::Stream::cpu())?;
            assert_eq!(
                run(mlx_rs::Stream::gpu())?,
                expected,
                "{format:?} {dtype:?}"
            );
        }
    }
    Ok(())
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
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let scales = Array::from_slice(&oracle::SCALES, &[1, 2]);
            let shift = Array::from_slice(&oracle::SHIFT, &[1, 2]);
            for format in [Format::FractionalQ4, Format::AffineQ4, Format::SignedQ8] {
                let codes = if format == Format::SignedQ8 {
                    Array::from_slice(&oracle::SIGNED.repeat(8), &[1, 64])
                } else {
                    Array::from_slice(
                        &oracle::NIBBLES.repeat(format.group() / 8),
                        &[1, format.group() as i32],
                    )
                };
                let shift = format.shift().map(|_| &shift);
                let grid = (format, format.group());
                let actual = unpacked(grid, [&codes, &scales], shift, Dtype::Bfloat16)?;
                let wide = unpacked(grid, [&codes, &scales], shift, Dtype::Float32)?;
                assert_eq!(wide.dtype(), Dtype::Float32);
                assert!(wide
                    .array_eq(actual.as_dtype(Dtype::Float32)?, None)?
                    .item::<bool>());
                let bits = actual
                    .as_slice::<bf16>()
                    .iter()
                    .copied()
                    .map(bf16::to_bits)
                    .collect::<Vec<_>>();
                assert_eq!(bits, oracle::expected(format));
            }
            Ok(())
        })
    }

    #[test]
    fn unpacking_on_metal_repeats_the_operations() -> Result<()> {
        if crate::test_device::without_metal() {
            return Ok(());
        }
        check_unpacking()
    }

    /// On the CPU both routes multiply one row alike, so the fixed-order route
    /// must keep the codes, the FP32 sums and the token scales. The
    /// count of fixed-order products tells the two apart.
    #[test]
    fn rows_repeat_the_product_of_one_row() -> Result<()> {
        use crate::block_gemv::DENSE_CALLS;
        use core_llm::glimmer::int4::Execution;
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let codes: Vec<u8> = (0..3 * 256u32).map(|i| (i * 37 % 251) as u8).collect();
            let table = |v: [f32; 6]| Array::from_slice(&v, &[3, 2]).as_dtype(Dtype::Float16);
            let x: Vec<f32> = (0..4 * 512).map(|i| ((i * 29) % 83) as f32 - 40.).collect();
            let x = Array::from_slice(&x, &[2, 2, 512]).as_dtype(Dtype::Bfloat16)?;
            let bits = |a: &Array| {
                let a = a.as_slice::<bf16>().iter().map(|x| x.to_bits());
                a.collect::<Vec<_>>()
            };
            for execution in [Execution::W4A8, Execution::W4A16] {
                let packed = Packed::synthetic(
                    execution,
                    [
                        Array::from_slice(&codes, &[3, 256]),
                        table([0.3, -0.7, 0.01, 1.1, 0.9, -0.2])?,
                        table([-7.5, -6.1, -8.2, -7.9, -3.3, -9.4])?,
                    ],
                );
                DENSE_CALLS.set(0);
                let rows = packed.forward_rows(&x)?;
                assert_eq!(DENSE_CALLS.get(), 1, "one weight tile");
                assert_eq!(rows.shape(), [2, 2, 3]);
                let alone = crate::glimmer_q8::each_row(&x, |_, row| packed.forward(row))?;
                assert_eq!(bits(&rows), bits(&alone));
                assert_eq!(DENSE_CALLS.get(), 1, "the other route takes none");
                assert!(packed.forward_rows(&x.reshape(&[4, 512])?).is_err());
                // A matrix that reads in place does so up to its number of rows.
                for (limit, taken) in [(3, 0), (4, 1)] {
                    let mut packed = packed.clone();
                    packed.read_in_place(limit);
                    DENSE_CALLS.set(0);
                    packed.forward(&x)?;
                    assert_eq!(DENSE_CALLS.get(), taken, "{limit}");
                }
            }
            Ok(())
        })
    }

    /// Inputs of several lengths unpack a matrix once between them, and each one keeps its own bits,
    /// with and without a LoRA. A matrix that reads in place unpacks nothing to share.
    #[test]
    fn several_inputs_share_one_unpacking() -> Result<()> {
        use crate::block_gemv::projection_each;
        use crate::{AdaptableLinear, NativeProjection, Projection};
        use core_llm::glimmer::int4::Execution;
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let noise = |shape: &[i32], step: i32| {
                let n = shape.iter().product::<i32>();
                let v: Vec<f32> = (0..n)
                    .map(|i| ((i * step) % 83) as f32 / 40. - 1.)
                    .collect();
                Array::from_slice(&v, shape)
            };
            let bits = |a: &Array| {
                let a = a.as_slice::<bf16>().iter().map(|x| x.to_bits());
                a.collect::<Vec<_>>()
            };
            let xs = [3, 1, 4].map(|rows| noise(&[1, rows, 512], 17 + rows));
            let xs = xs.map(|x| x.as_dtype(Dtype::Bfloat16).unwrap());
            for execution in [Execution::W4A8, Execution::W4A16] {
                let codes: Vec<u8> = (0..3 * 256u32).map(|i| (i * 37 % 251) as u8).collect();
                let table = |step| noise(&[3, 2], step).as_dtype(Dtype::Float16);
                let codes = Array::from_slice(&codes, &[3, 256]);
                let mut packed = Packed::synthetic(execution, [codes, table(29)?, table(31)?]);
                let native = |p: &Packed| NativeProjection::GlimmerInt4(Box::new(p.clone()));
                let mut adapted = AdaptableLinear::from_native(native(&packed));
                adapted.push_peft_lora_fp32(noise(&[512, 2], 7), noise(&[2, 3], 11), 1.);
                for p in [
                    Projection::Native(native(&packed)),
                    Projection::Adapted(Box::new(adapted)),
                ] {
                    let start = tiles_unpacked();
                    let alone = xs.each_ref().map(|x| p.forward(x).unwrap());
                    assert_eq!(tiles_unpacked() - start, 3);
                    let together = projection_each(&p, &xs)?.expect("an INT4 matrix");
                    assert_eq!(tiles_unpacked() - start, 4);
                    for (a, b) in alone.iter().zip(&together) {
                        assert_eq!(a.shape(), b.shape());
                        assert_eq!(bits(a), bits(b));
                    }
                }
                packed.read_in_place(4);
                let one = packed.forward_each(&xs)?;
                for (x, y) in xs.iter().zip(&one) {
                    assert_eq!(bits(&packed.forward(x)?), bits(y));
                }
            }
            let dense = Projection::Dense {
                weight: noise(&[3, 512], 5),
                bias: None,
            };
            assert!(projection_each(&dense, &xs)?.is_none());
            Ok(())
        })
    }

    #[test]
    fn rtne_per_token_fp16_floor_and_saturation() -> Result<()> {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let x = Array::from_slice(&oracle::tokens(), &[2, 2, 8]).as_dtype(Dtype::Bfloat16)?;
            let (codes, scales) = quantize_activation(&x)?;
            assert_eq!(codes.as_slice::<i8>(), oracle::ACTIVATION);
            assert_eq!(
                scales
                    .as_slice::<f16>()
                    .iter()
                    .copied()
                    .map(f16::to_bits)
                    .collect::<Vec<_>>(),
                oracle::TOKEN_SCALES
            );
            Ok(())
        })
    }
}
