//! Shared cumulative MLX native-allocator operand law (`SW-7015` / `MEM-6`).
//!
//! Single implementation for `mlx-gen-iris`, `mlx-gen-sdxl`, and `mlx-gen-sana`:
//! every operand allocation request passes independently through [`backing_upper`]
//! (page-rounded above one VM page with operand-local cache reuse slack), and
//! CPU/Metal matmul, QMM, reduction, normalization, SDPA, and conv2d workspace
//! rules follow the pinned MLX C++ lowering predicates verbatim.

use crate::{Error, Result};

/// Lowered execution stream family for MLX native workspace rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeBackend {
    Cpu,
    Metal,
}

fn overflow_err(context: &str) -> Error {
    Error::Unsupported(format!(
        "{context} cumulative native allocation arithmetic overflow"
    ))
}

fn invalid_err(context: &str, what: &str) -> Error {
    Error::Unsupported(format!("{context} native ledger: {what}"))
}

pub fn checked_product(dims: &[u64], context: &str) -> Result<u64> {
    dims.iter().try_fold(1u64, |a, &b| {
        a.checked_mul(b).ok_or_else(|| overflow_err(context))
    })
}

pub fn checked_sum(a: u64, b: u64, context: &str) -> Result<u64> {
    a.checked_add(b).ok_or_else(|| overflow_err(context))
}

pub fn checked_ceil_div(n: u64, d: u64, context: &str) -> Result<u64> {
    if d == 0 {
        return Err(overflow_err(context));
    }
    (n / d)
        .checked_add(u64::from(!n.is_multiple_of(d)))
        .ok_or_else(|| overflow_err(context))
}

fn float_width(width: u64, context: &str) -> Result<()> {
    if matches!(width, 2 | 4) {
        Ok(())
    } else {
        Err(invalid_err(context, "expected F16/BF16/F32 byte width"))
    }
}

/// Allocator request/reuse upper for a single operand of `n` bytes (`U(0) = 0`, otherwise
/// `r + min(r, 2 * page)` where `r = n` when `n <= page` else `ceil(n / page) * page`).
pub fn backing_upper(n: u64, page: u64, context: &str) -> Result<u64> {
    if !page.is_power_of_two() {
        return Err(invalid_err(context, "invalid Metal VM page"));
    }
    if n == 0 {
        return Ok(0);
    }
    let r = if n <= page {
        n
    } else {
        checked_product(&[checked_ceil_div(n, page, context)?, page], context)?
    };
    let slack = checked_product(&[2, page], context)?;
    checked_sum(r, r.min(slack), context)
}

/// Affine pack grid geometry `(elements, packed_u32_words, group_count)`.
pub fn quant_grid(
    rows: u64,
    input: u64,
    group: u64,
    bits: u64,
    context: &str,
) -> Result<(u64, u64, u64)> {
    if rows == 0
        || input == 0
        || group == 0
        || !input.is_multiple_of(group)
        || !matches!(bits, 4 | 8)
        || !input.is_multiple_of(32 / bits)
    {
        return Err(invalid_err(context, "invalid Q4/Q8 affine pack grid"));
    }
    let n = checked_product(&[rows, input], context)?;
    Ok((
        n,
        checked_product(&[rows, input / (32 / bits)], context)?,
        n / group,
    ))
}

/// Cumulative MLX native-allocator backing ledger parameterized by VM page, backend, and family
/// context string.
#[derive(Clone, Debug)]
pub struct NativeLedger {
    pub page: u64,
    pub backend: NativeBackend,
    pub total: u64,
    pub context: &'static str,
}

impl NativeLedger {
    pub fn new(page: u64, backend: NativeBackend, context: &'static str) -> Result<Self> {
        backing_upper(0, page, context)?;
        Ok(Self {
            page,
            backend,
            total: 0,
            context,
        })
    }

    pub fn p(&self, dims: &[u64]) -> Result<u64> {
        checked_product(dims, self.context)
    }

    pub fn plus(&self, a: u64, b: u64) -> Result<u64> {
        checked_sum(a, b, self.context)
    }

    pub fn ceil(&self, n: u64, d: u64) -> Result<u64> {
        checked_ceil_div(n, d, self.context)
    }

    pub fn bytes(&mut self, bytes: u64) -> Result<()> {
        let upper = backing_upper(bytes, self.page, self.context)?;
        self.total = self.plus(self.total, upper)?;
        Ok(())
    }

    pub fn array(&mut self, width: u64, elements: u64) -> Result<()> {
        let b = self.p(&[width, elements])?;
        self.bytes(b)
    }

    pub fn repeated(&mut self, width: u64, elements: u64, count: u64) -> Result<()> {
        let b = self.p(&[width, elements])?;
        let one = backing_upper(b, self.page, self.context)?;
        let term = self.p(&[one, count])?;
        self.total = self.plus(self.total, term)?;
        Ok(())
    }

    pub fn scalar(&mut self, width: u64) -> Result<()> {
        self.array(width, 1)
    }

    pub fn cast(&mut self, n: u64, from: u64, to: u64) -> Result<()> {
        if from != to {
            self.array(to, n)?;
        }
        Ok(())
    }

    pub fn op(&mut self, width: u64, n: u64) -> Result<()> {
        self.array(width, n)
    }

    pub fn reshape_copy(&mut self, width: u64, n: u64) -> Result<()> {
        self.array(width, n)
    }

    pub fn concat(&mut self, width: u64, n: u64, parts: u64) -> Result<()> {
        if parts == 0 {
            return Err(invalid_err(self.context, "concatenate has no inputs"));
        }
        if parts > 1 {
            self.array(width, n)?;
        }
        Ok(())
    }

    pub fn matmul(&mut self, width: u64, batch: u64, m: u64, n: u64, k: u64) -> Result<()> {
        float_width(width, self.context)?;
        let out_elems = self.p(&[batch, m, n])?;
        self.array(width, out_elems)?;
        if batch == 0 || m == 0 || n == 0 || k == 0 {
            if self.backend == NativeBackend::Metal {
                self.scalar(width)?;
            }
            return Ok(());
        }
        let a_elems = self.p(&[batch, m, k])?;
        let b_elems = self.p(&[batch, k, n])?;
        self.array(width, a_elems)?;
        self.array(width, b_elems)?;
        if self.backend == NativeBackend::Metal {
            let mm_m = self.p(&[batch, m])?;
            self.metal_mm_workspace(mm_m, n, k)?;
        }
        Ok(())
    }

    pub fn metal_mm_workspace(&mut self, m: u64, n: u64, k: u64) -> Result<()> {
        if m <= 1 || n <= 1 {
            return Ok(());
        }
        self.metal_steel_workspace(m, n, k)
    }

    pub fn metal_steel_workspace(&mut self, m: u64, n: u64, k: u64) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let tiles16 = self.p(&[self.ceil(m, 16)?, self.ceil(n, 16)?])?;
        if tiles16 <= 2048 && k / 16 >= 8 && k >= m.max(n) {
            let tiles32 = self.p(&[self.ceil(m, 32)?, self.ceil(n, 32)?])?;
            let split = (k / 16 / tiles32)
                .checked_next_power_of_two()
                .ok_or_else(|| overflow_err(self.context))?
                .clamp(2, 32);
            let split_elems = self.p(&[split, m, n])?;
            self.array(4, split_elems)?;
        }
        let edge = m.max(n);
        let three_edge = self.p(&[3, edge])?;
        let two_edge = self.p(&[2, edge])?;
        if k >= three_edge || (edge <= 1024 && k > two_edge) {
            let step = if k <= 1024 {
                k / 2
            } else if k <= 2048 {
                1024
            } else if k <= 4096 {
                2048
            } else {
                4096
            };
            let split_k = self.ceil(k, step)?;
            let elems = self.p(&[split_k, m, n])?;
            self.array(4, elems)?;
        }
        Ok(())
    }

    pub fn qmm(
        &mut self,
        width: u64,
        rows: u64,
        input: u64,
        out: u64,
        packed: [u64; 3],
    ) -> Result<()> {
        let [codes, scales, group] = packed;
        float_width(width, self.context)?;
        if input == 0 || out == 0 || group == 0 || !input.is_multiple_of(group) {
            return Err(invalid_err(self.context, "invalid affine QMM geometry"));
        }
        let ro = self.p(&[rows, out])?;
        let ri = self.p(&[rows, input])?;
        self.array(width, ro)?;
        self.array(width, ri)?;
        self.array(4, codes)?;
        self.repeated(width, scales, 2)?;
        if self.backend == NativeBackend::Metal && rows >= 6 {
            let denom = self.p(&[self.ceil(out, 32)?, self.ceil(rows, 32)?])?;
            let mut parts = (512 / denom).max(1).min(input / group);
            while parts > 1 && !input.is_multiple_of(self.p(&[parts, group])?) {
                parts -= 1;
            }
            if parts > 1 {
                let split_elems = self.p(&[parts, rows, out])?;
                self.array(width, split_elems)?;
            }
        }
        Ok(())
    }

    pub fn quantize(
        &mut self,
        width: u64,
        rows: u64,
        input: u64,
        group: u64,
        bits: u64,
    ) -> Result<()> {
        float_width(width, self.context)?;
        let (n, words, groups) = quant_grid(rows, input, group, bits, self.context)?;
        self.array(width, n)?;
        self.array(4, words)?;
        self.repeated(width, groups, 2)
    }

    pub fn softmax(&mut self, width: u64, n: u64) -> Result<()> {
        float_width(width, self.context)?;
        self.array(width, n)
    }

    pub fn reduce(
        &mut self,
        width: u64,
        input: u64,
        output: u64,
        extent: u64,
        last_axis: bool,
    ) -> Result<()> {
        float_width(width, self.context)?;
        if output == 0 || extent == 0 || self.p(&[output, extent])? != input {
            return Err(invalid_err(self.context, "invalid reduction geometry"));
        }
        if self.backend == NativeBackend::Cpu {
            return self.array(width, output);
        }
        let min_bytes = self.p(&[width, output])?.max(4);
        self.bytes(min_bytes)?;
        if output == 1 && input > 4096 {
            let rows = if self.p(&[width, input])? <= (1 << 26) {
                128
            } else {
                4096
            };
            self.array(width, rows)?;
        }
        if !last_axis {
            self.array(width, input)?;
            if extent >= 1024 {
                let outer = if extent >= 32768 { 128 } else { 32 };
                let outer_out = self.p(&[outer, output])?;
                self.array(width, outer_out)?;
            }
            if extent > 256 && output / 32 < 1024 {
                let part = self.p(&[32, output])?;
                self.array(width, part)?;
            }
        }
        Ok(())
    }

    pub fn mean(
        &mut self,
        width: u64,
        input: u64,
        output: u64,
        extent: u64,
        last_axis: bool,
    ) -> Result<()> {
        self.reduce(width, input, output, extent, last_axis)?;
        self.scalar(width)?;
        self.op(width, output)
    }

    pub fn layernorm(
        &mut self,
        n: u64,
        rows: u64,
        input_width: u64,
        output_width: u64,
        gain_width: u64,
        bias_width: u64,
    ) -> Result<()> {
        float_width(input_width, self.context)?;
        float_width(output_width, self.context)?;
        if rows == 0 || n == 0 || !n.is_multiple_of(rows) {
            return Err(invalid_err(self.context, "invalid LayerNorm rows"));
        }
        let dim = n / rows;
        for w in [gain_width, bias_width] {
            if w == 0 {
                self.scalar(output_width)?;
            } else {
                float_width(w, self.context)?;
                self.cast(dim, w, output_width)?;
            }
        }
        match self.backend {
            NativeBackend::Metal => {
                self.cast(n, input_width, output_width)?;
                self.array(output_width, n)?;
            }
            NativeBackend::Cpu => {
                self.cast(n, input_width, 4)?;
                self.mean(4, n, rows, dim, true)?;
                self.op(4, n)?;
                self.op(4, n)?;
                self.mean(4, n, rows, dim, true)?;
                self.scalar(4)?;
                self.repeated(4, rows, 2)?;
                self.op(4, n)?;
                self.cast(n, 4, output_width)?;
                if gain_width != 0 {
                    self.op(output_width, n)?;
                }
                if bias_width != 0 {
                    self.op(output_width, n)?;
                }
            }
        }
        Ok(())
    }

    pub fn groupnorm(
        &mut self,
        width: u64,
        shape: [u64; 4],
        groups: u64,
        affine: [u64; 2],
    ) -> Result<()> {
        let [b, h, w, channels] = shape;
        let [gain_width, bias_width] = affine;
        float_width(width, self.context)?;
        float_width(gain_width, self.context)?;
        float_width(bias_width, self.context)?;
        if groups == 0 || channels == 0 || !channels.is_multiple_of(groups) {
            return Err(invalid_err(
                self.context,
                "invalid GroupNorm channel groups",
            ));
        }
        let n = self.p(&[b, h, w, channels])?;
        let bg = self.p(&[b, groups])?;
        self.reshape_copy(width, n)?;
        self.reshape_copy(width, n)?;
        self.layernorm(n, bg, width, width, 0, 0)?;
        self.reshape_copy(width, n)?;
        let mul_width = width.max(gain_width);
        self.cast(n, width, mul_width)?;
        self.cast(channels, gain_width, mul_width)?;
        self.op(mul_width, n)?;
        let out_width = mul_width.max(bias_width);
        self.cast(n, mul_width, out_width)?;
        self.cast(channels, bias_width, out_width)?;
        self.op(out_width, n)?;
        if self.backend == NativeBackend::Metal {
            self.repeated(width, n, 3)?;
            self.array(gain_width, channels)?;
            self.array(bias_width, channels)?;
        }
        Ok(())
    }

    pub fn silu(&mut self, width: u64, n: u64) -> Result<()> {
        self.repeated(width, n, 2)
    }

    pub fn sdpa_with_options(
        &mut self,
        shape: [u64; 7],
        mask: bool,
        causal: bool,
        check_full_mask_for_fused: bool,
        bool_mask_scalar: bool,
    ) -> Result<()> {
        let [width, b, heads, kv_heads, q, k, dim] = shape;
        float_width(width, self.context)?;
        if b == 0
            || heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || q == 0
            || k == 0
            || dim == 0
        {
            return Err(invalid_err(self.context, "invalid SDPA head geometry"));
        }
        let qn = self.p(&[b, heads, q, dim])?;
        let kn = self.p(&[b, kv_heads, k, dim])?;
        let scores = self.p(&[b, heads, q, k])?;
        let full_mask = !check_full_mask_for_fused || !causal || mask || q <= k;
        let group_q = self.p(&[q, heads / kv_heads])?;
        let fused = self.backend == NativeBackend::Metal
            && ((q > 8 && matches!(dim, 64 | 80 | 128) && full_mask)
                || (q <= 8 && q <= k && matches!(dim, 64 | 96 | 128 | 256) && group_q <= 32));
        if fused {
            self.array(width, qn)?;
            self.repeated(width, kn, 2)?;
            if mask {
                self.array(width, scores)?;
            }
            self.array(width, qn)?;
            if q <= 8 && k >= 1024 {
                let simds = self.p(&[heads / kv_heads, q])?;
                let s_blocks: u64 = if k > 1024 && simds > 4 {
                    if k <= 8192 {
                        128
                    } else if k <= 32768 {
                        256
                    } else if k <= 65536 {
                        512
                    } else {
                        1024
                    }
                } else {
                    64
                };
                let d_blocks = if simds <= 2 && k > 8192 {
                    256
                } else if simds >= 6 && k >= 65536 {
                    1024
                } else if simds >= 6 && k >= 16384 {
                    512
                } else {
                    128
                };
                let blocks = s_blocks.max(d_blocks).max(if simds >= 4 { 64 } else { 32 });
                let partial = self.p(&[b, heads, q, blocks])?;
                let partial_dim = self.p(&[partial, dim])?;
                self.array(width, partial_dim)?;
                self.repeated(4, partial, 2)?;
            }
            return Ok(());
        }
        self.scalar(width)?;
        self.op(width, qn)?;
        let bh = self.p(&[b, heads])?;
        self.matmul(width, bh, q, k, dim)?;
        if causal {
            self.array(4, k)?;
            self.array(4, q)?;
            let qk = self.p(&[q, k])?;
            self.op(1, qk)?;
            self.scalar(width)?;
            self.op(width, scores)?;
        } else if mask {
            if bool_mask_scalar {
                self.scalar(width)?;
            }
            self.op(width, scores)?;
        }
        self.softmax(width, scores)?;
        self.matmul(width, bh, q, dim, k)
    }

    pub fn sdpa(&mut self, shape: [u64; 7], mask: bool, causal: bool) -> Result<()> {
        self.sdpa_with_options(shape, mask, causal, true, true)
    }

    pub fn conv2d(
        &mut self,
        shape: [u64; 10],
        stride: [u64; 2],
        pad: [u64; 2],
        dilation: [u64; 2],
        groups: u64,
    ) -> Result<()> {
        let [width, b, ih, iw, cin, cout, kh, kw, oh, ow] = shape;
        let [stride_h, stride_w] = stride;
        let [pad_h, pad_w] = pad;
        let [dilation_h, dilation_w] = dilation;
        float_width(width, self.context)?;
        if b == 0
            || ih == 0
            || iw == 0
            || cin == 0
            || cout == 0
            || kh == 0
            || kw == 0
            || stride_h == 0
            || stride_w == 0
            || dilation_h == 0
            || dilation_w == 0
            || groups == 0
            || !cin.is_multiple_of(groups)
            || !cout.is_multiple_of(groups)
        {
            return Err(invalid_err(self.context, "invalid conv2d geometry"));
        }
        let ph = self.plus(ih, self.p(&[2, pad_h])?)?;
        let pw = self.plus(iw, self.p(&[2, pad_w])?)?;
        let effective_h = self.plus(self.p(&[kh - 1, dilation_h])?, 1)?;
        let effective_w = self.plus(self.p(&[kw - 1, dilation_w])?, 1)?;
        let eh = ph
            .checked_sub(effective_h)
            .ok_or_else(|| invalid_err(self.context, "conv2d kernel exceeds padded input"))?;
        let ew = pw
            .checked_sub(effective_w)
            .ok_or_else(|| invalid_err(self.context, "conv2d kernel exceeds padded input"))?;
        if oh != self.plus(eh / stride_h, 1)? || ow != self.plus(ew / stride_w, 1)? {
            return Err(invalid_err(self.context, "conv2d output geometry mismatch"));
        }
        let output = self.p(&[b, oh, ow, cout])?;
        let weight = self.p(&[cout, kh, kw, cin / groups])?;
        self.array(width, output)?;
        if self.backend == NativeBackend::Cpu {
            if dilation_h == 1 && dilation_w == 1 && groups == 1 {
                self.scalar(4)?;
                let in_pad = self.p(&[b, ph, pw, cin])?;
                let im2col = self.p(&[b, oh, ow, kh, kw, cin])?;
                self.array(4, in_pad)?;
                self.array(4, im2col)?;
                self.array(4, weight)?;
                if width != 4 {
                    self.array(4, output)?;
                }
            }
            return Ok(());
        }
        let in_elems = self.p(&[b, ih, iw, cin])?;
        self.array(width, in_elems)?;
        self.array(width, weight)?;
        let cpg = cin / groups;
        let opg = cout / groups;
        let implicit_group =
            (cpg <= 4 || cpg.is_multiple_of(16)) && (opg <= 16 || opg.is_multiple_of(16));
        if groups > 1 {
            let depthwise = cpg == 1
                && opg == 1
                && dilation_h == 1
                && dilation_w == 1
                && kh <= 7
                && kw <= 7
                && stride_h <= 2
                && stride_w <= 2
                && cin.is_multiple_of(16)
                && cin == cout;
            if !depthwise && !implicit_group {
                let unfold = self.p(&[b, oh, ow, kh, kw, cin])?;
                self.array(width, unfold)?;
                self.array(width, weight)?;
            }
            return Ok(());
        }
        let spatial = self.p(&[b, ih, iw])?;
        let c_sum = self.plus(cin, cout)?;
        let winograd = stride_h == 1
            && stride_w == 1
            && dilation_h == 1
            && dilation_w == 1
            && kh == 3
            && kw == 3
            && cin.is_multiple_of(32)
            && cout.is_multiple_of(32)
            && spatial >= 4096
            && c_sum >= 256;
        if winograd {
            let ph_sub = ph
                .checked_sub(2)
                .ok_or_else(|| overflow_err(self.context))?;
            let pw_sub = pw
                .checked_sub(2)
                .ok_or_else(|| overflow_err(self.context))?;
            let padded_h = self.plus(self.p(&[6, self.ceil(ph_sub, 6)?])?, 2)?;
            let padded_w = self.plus(self.p(&[6, self.ceil(pw_sub, 6)?])?, 2)?;
            self.scalar(width)?;
            let p_in = self.p(&[b, padded_h, padded_w, cin])?;
            let w64 = self.p(&[64, cin, cout])?;
            self.array(width, p_in)?;
            self.array(width, w64)?;
            let tiles = self.p(&[b, self.ceil(oh, 6)?, self.ceil(ow, 6)?])?;
            let t_in = self.p(&[64, tiles, cin])?;
            let t_out = self.p(&[64, tiles, cout])?;
            self.array(width, t_in)?;
            self.array(width, t_out)?;
            return Ok(());
        }
        let implicit =
            (cin <= 4 || cin.is_multiple_of(16)) && (cout <= 16 || cout.is_multiple_of(16));
        let general =
            (cin.is_multiple_of(16) && cout.is_multiple_of(16)) || self.p(&[b, oh, ow])? >= 256;
        if !implicit && !general {
            let m = self.p(&[b, oh, ow])?;
            let k = self.p(&[kh, kw, cin])?;
            let mk = self.p(&[m, k])?;
            self.array(width, mk)?;
            self.metal_steel_workspace(m, cout, k)?;
        }
        Ok(())
    }

    /// Float32 `random::normal` cumulative native allocation upper.
    pub fn random_normal(&mut self, elements: u64) -> Result<()> {
        self.array(4, 2)?;
        self.array(4, 4)?;
        self.repeated(4, 1, 6)?;
        self.array(4, elements)?;
        self.array(4, elements)?;
        self.repeated(4, elements, 6)
    }

    /// Same-dtype float cumulative product / sum native allocation upper.
    pub fn cumprod(&mut self, width: u64, elements: u64) -> Result<()> {
        float_width(width, self.context)?;
        self.array(width, elements)?;
        if self.backend == NativeBackend::Cpu {
            self.array(width, elements)?;
        }
        Ok(())
    }
}
