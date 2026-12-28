//! NVFP4 weight container + offline packer + CPU dequant reference (sc-11040, epic 11037).
//!
//! NVFP4 is the FP4 storage/compute format for consumer Blackwell (sm_120). A weight is stored as a
//! **two-level** quantization:
//!
//! 1. **4-bit E2M1 elements** ([`E2M1_LUT`]) packed two-per-byte over **16-element blocks**
//!    ([`NVFP4_BLOCK`]) along the contraction (K / `in_features`) axis.
//! 2. One **FP8 E4M3** *micro-scale* per 16-element block (the finer block + real FP8 scale is what
//!    buys NVFP4 its near-FP8 accuracy vs MXFP4's block-32 power-of-two `E8M0` scale).
//! 3. One **FP32 per-tensor** scale ([`Nvfp4Tensor::global_scale`]), the second level, consumed by the
//!    sc-11039 cuBLASLt GEMM via `alpha` (the master-gate spike found `D_SCALE_POINTER` is
//!    `NOT_SUPPORTED` for a bf16 output, so the per-tensor scale folds into `alpha`).
//!
//! Effective footprint: 4 bits/element (E2M1) + 8 bits per 16-element block (E4M3) = **4.5 effective
//! bits/weight**, plus a negligible 32 bits/tensor.
//!
//! Dequant of element `(r, c)` in block `b = c / 16`:
//!
//! ```text
//! value = E2M1_LUT[nibble] * e4m3(block_scale[r, b]) * global_scale
//! ```
//!
//! # Canonical byte / scale layout (the sc-11039 cuBLASLt GEMM reads this)
//!
//! This is the **canonical, cuBLASLt-consumable** layout for a `[rows = out_features, cols =
//! in_features]` weight (the master-gate spike sc-11038 confirmed cuBLASLt-primary on sm_120; the
//! hand-rolled MMQ warp-MMA `ue4m3` fallback is not the shipping path). sc-11039 relies on the exact
//! layout documented here.
//!
//! ## Packed E2M1 nibbles ([`Nvfp4Tensor::packed`])
//!
//! Row-major `[rows, cols_padded / 2]` bytes. The dense packer pads K to a multiple of 32, the
//! verified cuBLASLt alignment, which is two 16-element quantization blocks.
//! Two E2M1 codes per byte, **little-endian nibble order**: logical column `2j` is the **low** nibble
//! of byte `j`, column `2j+1` the **high** nibble (`packed[j] = (code[2j+1] << 4) | code[2j]`). This
//! matches the vendored MXFP4 kernel unpack convention (`mmq_common.cuh`: `byte & 0x0f` is element 0,
//! `byte >> 4` is element 1) and `CUDA_R_4F_E2M1`.
//!
//! ## UE4M3 block scales ([`Nvfp4Tensor::scales`]) — padded 128×4 swizzle
//!
//! One FP8 E4M3 byte per (row, 16-block). Emitted in the **CUTLASS `Sm1xxBlockScaledConfig`
//! scale-factor atom** layout (`getScaleTensorSize`) so cuBLASLt's `VEC16` `UE4M3` block-scale mode
//! consumes them directly. The logical scale grid is `[rows, n_blocks]` with `n_blocks = cols_padded /
//! 16`; it is tiled by a **128 (rows) × 4 (block-cols) atom** and padded to that atom:
//!
//! - `sf_rows = round_up(rows, 128)`, `sf_cols = round_up(n_blocks, 4)`; total `scales.len() = sf_rows
//!   * sf_cols` bytes (== CUTLASS `getScaleTensorSize`).
//! - **Intra-atom** offset for a row `mr ∈ [0,128)`, block-col `kc ∈ [0,4)` (the CUTLASS SF atom
//!   `((32,4),4):((16,4),1)`): `intra = (mr % 32) * 16 + (mr / 32) * 4 + kc`  — a bijection onto
//!   `[0,512)`.
//! - **Atom tiling** over the `(sf_rows/128, sf_cols/4)` atom grid is **row-major** (k-atom
//!   fastest): `atom_index = k_atom + (sf_cols / 4) * m_atom`, and the byte lands at
//!   `atom_index * 512 + intra`.
//! - See [`Nvfp4Tensor::scale_offset`]. Padded rows/blocks (rows ≥ `rows`, block-cols ≥ `n_blocks`)
//!   hold E4M3 `0x00` and are never read for a valid output.
//!
//! Both the intra-atom swizzle and row-major atom order match the live cuBLASLt matrix-scale layout.
//!
//! ## FP32 per-tensor scale ([`Nvfp4Tensor::global_scale`])
//!
//! Stored as a plain `f32`. cuBLASLt consumes it via `alpha` (for the weight operand) — not through
//! `D_SCALE_POINTER`.
//!
//! # Padding policy
//!
//! - **K not a multiple of 32**: dense K is padded up to `cols_padded = round_up(cols, 32)`.
//!   Padded columns hold E2M1 `0` and do not participate in any block's amax (they are pure
//!   zeros), so they contribute nothing to the dequantized real columns. [`Nvfp4Tensor::dequantize`]
//!   returns the **logical** `[rows, cols]` (padding dropped).
//! - **Scale-tensor 128×4 padding**: rows padded to 128 and block-cols to 4 as above; padded scale
//!   bytes are `0x00`.
//! - **Rows (M)**: the packed nibble data itself is *not* row-padded (cuBLASLt accepts an arbitrary M
//!   for the operand); only the scale tensor is padded to the 128-row atom.
//!
//! # Relation to the MMQ `block_nvfp4` kernel struct (fallback only)
//!
//! The vendored MMQ struct `block_nvfp4 { uint8_t d[QK_NVFP4/QK_NVFP4_SUB]; uint8_t qs[QK_NVFP4/2]; }`
//! (`mmq_common.cuh:143`, `QK_NVFP4 = 64`, `QK_NVFP4_SUB = 16`) groups **four** 16-element sub-blocks
//! into a 64-element super-block: 4 UE4M3 sub-scales `d[4]` + 32 nibble bytes `qs[32]`. That is the
//! same 16-element micro-scale granularity as this container, re-tiled into 64-wide super-blocks. The
//! MMQ path also uses a *bespoke* `ggml_cuda_ue4m3_to_fp32` decode (bias 8, `/2`, `0x7F`→0) that
//! differs from the standard OCP E4M3 this container emits for cuBLASLt; reconciling the two is
//! sc-11039's concern **iff** the MMQ fallback is ever revived (the spike deprecated it).

use candle_core::{DType, Device, Result, Tensor};

/// E2M1 elements per FP8 micro-scale block (the NVFP4 block size along K).
pub const NVFP4_BLOCK: usize = 16;

/// Max magnitude representable in E2M1 (`0b0111` = 6.0).
pub const E2M1_MAX: f32 = 6.0;

/// Max finite magnitude representable in OCP FP8 E4M3 (`S.1111.110` = 448.0).
pub const E4M3_MAX: f32 = 448.0;

/// CUTLASS `Sm1xxBlockScaledConfig` scale-factor atom: 128 rows.
pub const SF_ATOM_ROWS: usize = 128;

/// CUTLASS `Sm1xxBlockScaledConfig` scale-factor atom: 4 block-columns.
pub const SF_ATOM_COLS: usize = 4;

/// E2M1 (FP4) code → value. Codes `0..8` are `+`, `8..16` are `-` (sign in bit 3). Identical to the
/// vendored MXFP4 `FP4_LUT` (candle-gen-lens `text_encoder.rs`) — the same E2M1 grid.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// The 8 non-negative E2M1 magnitudes (codes `0..8`), for nearest-magnitude quantization.
const E2M1_MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

#[inline]
fn round_up(x: usize, m: usize) -> usize {
    x.div_ceil(m) * m
}

/// The **one** non-finite refusal message this container emits, shared by every f32 input gate so a
/// NaN/inf is named the same way wherever it enters: the ComfyUI Kitchen importer's per-tensor scale
/// (`Nvfp4KitchenExt::from_kitchen_parts`, candle-gen) and [`Nvfp4Tensor::pack_from_slice`]'s weight
/// elements. Public because that importer lives outside the codec (sc-24135).
///
/// Both entry points must refuse rather than absorb: `e2m1_from_f32`/`e4m3_from_f32` map NaN to code
/// `0`, and `f32::max` (the amax fold) *drops* NaN operands entirely, so a NaN weight would pack as a
/// silent zero and an `inf` weight would drive `global_scale` to `inf` and zero the **whole tensor**.
pub fn non_finite_msg(what: &str, value: f32) -> String {
    format!("nvfp4 {what} must be finite, got {value}")
}

/// Decode one OCP FP8 **E4M3** byte to f32 (bias 7; subnormals at `E==0`; `S.1111.111` is NaN, max
/// finite 448 at `S.1111.110`). Block scales are always non-negative, so only codes `0x00..=0x7E`
/// occur in [`Nvfp4Tensor::scales`], but this decodes the full 8-bit space.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as i32;
    if exp == 0 {
        // Subnormal: man * 2^-6 / 8 = man * 2^-9.
        sign * (man as f32) * 2f32.powi(-9)
    } else if exp == 0x0F && man == 0x07 {
        f32::NAN
    } else {
        sign * (1.0 + man as f32 / 8.0) * 2f32.powi(exp - 7)
    }
}

/// Encode a **non-negative** scale to the nearest OCP FP8 E4M3 code (round-to-nearest, ties-to-even),
/// clamped to `[0, 448]`. Non-positive / NaN inputs map to `0x00`. Subnormals use the exact
/// E4M3 grid spacing of 2^-9. For normal values, retain three mantissa bits and round the
/// discarded bits to nearest-even, with carries naturally advancing the exponent.
pub fn e4m3_from_f32(v: f32) -> u8 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    if v >= E4M3_MAX {
        return 0x7e;
    }
    if v < 1.0 / 64.0 {
        return (v * 512.0).round_ties_even() as u8;
    }
    let bits = v.to_bits();
    let exponent = ((bits >> 23) & 0xff) - 120; // Bias 127 -> bias 7.
    let mut code = (exponent << 3) | ((bits >> 20) & 7);
    let remainder = bits & ((1 << 20) - 1);
    let halfway = 1 << 19;
    if remainder > halfway || (remainder == halfway && code & 1 != 0) {
        code += 1;
    }
    code.min(0x7e) as u8
}

/// Encode a signed value to the nearest E2M1 (FP4) code (round-to-nearest-even over the 8 magnitudes,
/// sign in bit 3), saturating at ±6. Returns a nibble in `0..16`.
pub fn e2m1_from_f32(v: f32) -> u8 {
    if v.is_nan() {
        return 0;
    }
    let sign: u8 = if v.is_sign_negative() { 0x08 } else { 0x00 };
    let mag = v.abs().min(E2M1_MAX);
    let (mut best, mut best_d) = (0usize, f32::INFINITY);
    for (i, &m) in E2M1_MAGS.iter().enumerate() {
        let d = (m - mag).abs();
        // Ties-to-even: prefer the even-index magnitude (mantissa LSB 0).
        if d < best_d || (d == best_d && i.is_multiple_of(2)) {
            best_d = d;
            best = i;
        }
    }
    sign | best as u8
}

/// A weight packed in the canonical NVFP4 container (see the [module docs](self) for the exact byte /
/// scale layout the sc-11039 cuBLASLt GEMM consumes).
#[derive(Clone, Debug)]
pub struct Nvfp4Tensor {
    /// Logical row count (`out_features`).
    pub rows: usize,
    /// Logical column count (`in_features`), before any dense-packer K alignment.
    pub cols: usize,
    /// Physical contraction width. The dense packer aligns to 32, external imports retain their
    /// stored whole-block width.
    pub cols_padded: usize,
    /// Row-major `[rows, cols_padded / 2]` E2M1 nibble bytes (two codes/byte, low = even column).
    pub packed: Vec<u8>,
    /// Padded, 128×4-swizzled UE4M3 block scales — `sf_rows * sf_cols` bytes. See the module docs and
    /// [`Self::scale_offset`].
    pub scales: Vec<u8>,
    /// Scale-tensor rows: `round_up(rows, 128)`.
    pub sf_rows: usize,
    /// Scale-tensor block-columns: `round_up(cols_padded / 16, 4)`.
    pub sf_cols: usize,
    /// The FP32 second-level per-tensor scale (consumed by cuBLASLt via `alpha`).
    pub global_scale: f32,
}

/// Streaming ModelOpt imports preserve complete 128-row scale atoms.
/// Even at K=19968 the largest source code tile is under 10 MiB.
pub fn modelopt_tiles(rows: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    const TILE: usize = 8 * SF_ATOM_ROWS;
    (0..rows)
        .step_by(TILE)
        .map(move |start| start..start.saturating_add(TILE).min(rows))
}

/// Import ModelOpt's linear [N,K/32] E8M0 bytes. Despite the publisher
/// name weight_scale_inv these are already the dequantization scales.
pub fn modelopt_mxfp8_scales(scales: &[u8], stored: [usize; 2]) -> Result<Vec<u8>> {
    let [rows, cols] = stored;
    if stored.contains(&0)
        || !stored.iter().all(|n| n.is_multiple_of(32))
        || rows
            .checked_mul(cols)
            .is_none_or(|size| size > i32::MAX as usize)
        || scales.len() != rows * (cols / 32)
        || scales.contains(&255)
    {
        candle_core::bail!("invalid ModelOpt MXFP8 scale grid {stored:?}");
    }
    let [sr, sc] = gen_core::mxfp8_scale_shape(stored);
    let mut out = vec![127; sr * sc];
    for (r, line) in scales.chunks_exact(cols / 32).enumerate() {
        for (block, &value) in line.iter().enumerate() {
            out[gen_core::mxfp8_swizzled_scale_index(stored, r, block)] = value;
        }
    }
    Ok(out)
}

impl Nvfp4Tensor {
    /// A contiguous **row slice** of this container, without dequantizing anything (sc-21547).
    ///
    /// This is what a fused-QKV checkpoint needs: one stored `[3·d, d]` NVFP4 matrix becomes three
    /// `[d, d]` operands, each still packed. The nibble payload is row-major, so its slice is a
    /// contiguous byte range. The row-major scale-factor atom order also gives aligned row slices
    /// a contiguous scale range.
    ///
    /// `start` and `len` must both be multiples of [`SF_ATOM_ROWS`]. That is not a convenience
    /// restriction: a slice that cut a scale-factor atom in half would leave the source's scale
    /// bytes split across two padded destination tensors whose sizes no longer sum to the source's,
    /// so the residency the plan priced and the residency the reader measures would disagree by the
    /// padding. A tile-aligned slice takes whole atoms and the sizes partition exactly. The plan
    /// compiler refuses a misaligned slice before any payload is read
    /// (`LogicalTransformError::PackedSliceAlignment`); this is the container's own restatement of
    /// the same rule, because the container is public and its callers are not all the reader.
    pub fn slice_rows(&self, start: usize, len: usize) -> Result<Self> {
        if len == 0 || start.saturating_add(len) > self.rows {
            return Err(candle_core::Error::Msg(format!(
                "nvfp4 row slice [{start}, {start}+{len}) is out of bounds for a {}-row tensor",
                self.rows
            )));
        }
        if !start.is_multiple_of(SF_ATOM_ROWS) || !len.is_multiple_of(SF_ATOM_ROWS) {
            return Err(candle_core::Error::Msg(format!(
                "nvfp4 row slice [{start}, {start}+{len}) must start and end on a multiple of \
                 {SF_ATOM_ROWS} (the cuBLAS block-scale row tile) so it takes whole scale-factor \
                 atoms"
            )));
        }
        let row_bytes = self.cols_padded / 2;
        let packed = self.packed[start * row_bytes..(start + len) * row_bytes].to_vec();
        let sf_rows = round_up(len, SF_ATOM_ROWS);
        let scale_start = start * self.sf_cols;
        let scales = self.scales[scale_start..scale_start + sf_rows * self.sf_cols].to_vec();
        Ok(Self {
            rows: len,
            cols: self.cols,
            cols_padded: self.cols_padded,
            packed,
            scales,
            sf_rows,
            sf_cols: self.sf_cols,
            global_scale: self.global_scale,
        })
    }

    /// Number of 16-element blocks per row (`cols_padded / 16`).
    #[inline]
    pub fn blocks_per_row(&self) -> usize {
        self.cols_padded / NVFP4_BLOCK
    }

    /// Byte offset of the UE4M3 scale for logical row `r` and 16-block `blk` within [`Self::scales`],
    /// per the CUTLASS `Sm1xxBlockScaledConfig` 128×4 atom (intra-atom `((32,4),4):((16,4),1)`,
    /// row-major atom tiling). See the module docs.
    #[inline]
    pub fn scale_offset(&self, r: usize, blk: usize) -> usize {
        Self::scale_offset_for(r, blk, self.sf_cols)
    }

    /// [`Self::scale_offset`] without needing an instance (used by the packer before the struct
    /// exists). `sf_cols` must be the padded block-column count.
    #[inline]
    pub fn scale_offset_for(r: usize, blk: usize, sf_cols: usize) -> usize {
        let m_atom = r / SF_ATOM_ROWS;
        let k_atom = blk / SF_ATOM_COLS;
        let num_k_atoms = sf_cols / SF_ATOM_COLS;
        let atom_index = k_atom + num_k_atoms * m_atom;
        let mr = r % SF_ATOM_ROWS;
        let kc = blk % SF_ATOM_COLS;
        let intra = (mr % 32) * 16 + (mr / 32) * 4 + kc;
        atom_index * (SF_ATOM_ROWS * SF_ATOM_COLS) + intra
    }

    /// The padded scale-tensor byte length for a `[rows, cols]` weight — CUTLASS `getScaleTensorSize`:
    /// `round_up(rows, 128) * round_up(ceil(cols / 16), 4)`.
    pub fn scale_tensor_len(rows: usize, cols: usize) -> usize {
        let n_blocks = round_up(cols, NVFP4_BLOCK) / NVFP4_BLOCK;
        round_up(rows, SF_ATOM_ROWS) * round_up(n_blocks, SF_ATOM_COLS)
    }

    /// Build the canonical container from a **ModelOpt** NVFP4 checkpoint triple (`quant_method:
    /// modelopt`, `quant_algo: NVFP4`, group 16 — the layout NVIDIA ModelOpt exports and SGLang /
    /// vLLM read): `<stem>.weight` U8 `[rows, cols / 2]`, `<stem>.weight_scale` F8_E4M3
    /// `[rows, cols / 16]` and the F32 scalar `<stem>.weight_scale_2`.
    ///
    /// No weight or scale is requantized; two facts make this a byte-level import:
    ///
    /// 1. **Nibble order.** ModelOpt packs `(q[2j+1] << 4) | q[2j]` — the even K element in the
    ///    **low** nibble, the container's own order — so the payload is copied verbatim.
    /// 2. **Block scales.** ModelOpt stores them **linear row-major** `[rows, cols / 16]` (the
    ///    serving engines swizzle at load). They are written through [`Self::scale_offset_for`]
    ///    into the container's padded 128×4 atom layout.
    ///
    /// `weight_scale_2` is the dequant multiplier (`w = e2m1 · e4m3(scale) · weight_scale_2`), the
    /// same convention as [`Self::global_scale`]. The activation `input_scale` ModelOpt also stores
    /// is not consumed: the W4A4 forward quantizes activations with their own per-call scale.
    ///
    /// Strict, because an imported checkpoint is untrusted input: every length must match the
    /// shape, `cols` must be a whole number of 16-element blocks and the scale must be finite and
    /// non-negative.
    pub fn from_modelopt_parts(
        packed: &[u8],
        linear_scales: &[u8],
        weight_scale_2: f32,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_BLOCK) {
            return Err(candle_core::Error::Msg(format!(
                "nvfp4 ModelOpt weight shape must be non-zero with whole 16-element blocks, got \
                 [{rows}, {cols}]"
            )));
        }
        let packed_len = rows
            .checked_mul(cols / 2)
            .ok_or_else(|| candle_core::Error::Msg("nvfp4 ModelOpt weight size overflow".into()))?;
        if packed.len() != packed_len {
            return Err(candle_core::Error::Msg(format!(
                "nvfp4 ModelOpt packed weight has {} bytes, expected {packed_len} for [{rows}, \
                 {cols}]",
                packed.len()
            )));
        }
        let blocks = cols / NVFP4_BLOCK;
        if linear_scales.len() != rows * blocks {
            return Err(candle_core::Error::Msg(format!(
                "nvfp4 ModelOpt block scales have {} bytes, expected {} ([{rows}, {blocks}])",
                linear_scales.len(),
                rows * blocks
            )));
        }
        if !weight_scale_2.is_finite() {
            return Err(candle_core::Error::Msg(non_finite_msg(
                "ModelOpt weight_scale_2",
                weight_scale_2,
            )));
        }
        if weight_scale_2 < 0.0 {
            return Err(candle_core::Error::Msg(format!(
                "nvfp4 ModelOpt weight_scale_2 must be non-negative, got {weight_scale_2}"
            )));
        }
        let sf_rows = round_up(rows, SF_ATOM_ROWS);
        let sf_cols = round_up(blocks, SF_ATOM_COLS);
        let mut scales = vec![0u8; sf_rows * sf_cols];
        for r in 0..rows {
            for blk in 0..blocks {
                scales[Self::scale_offset_for(r, blk, sf_cols)] = linear_scales[r * blocks + blk];
            }
        }
        Ok(Self {
            rows,
            cols,
            cols_padded: cols,
            packed: packed.to_vec(),
            scales,
            sf_rows,
            sf_cols,
            global_scale: weight_scale_2,
        })
    }

    /// Offline pack a dense `[rows, cols]` weight tensor (bf16 or f32, any device) to NVFP4. The tensor
    /// is materialized to CPU f32; `bf16` inputs are upcast exactly.
    pub fn pack(weight: &Tensor) -> Result<Self> {
        let (rows, cols) = weight.dims2()?;
        let data = weight
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Self::pack_from_slice(&data, rows, cols)
    }

    /// Offline pack a row-major `[rows, cols]` f32 slice to NVFP4. Panics if `data.len() != rows *
    /// cols`. See the [module docs](self) for the numeric recipe:
    ///
    /// - per-tensor amax → `global_scale = amax / (6 * 448)` (maps the largest block scale to E4M3 448);
    /// - per-block amax → UE4M3 `block_scale ≈ amax_blk / (6 * global_scale)`;
    /// - per-element E2M1 code = round(value / (e4m3(block_scale) * global_scale)).
    ///
    /// **Refuses a non-finite input** naming the offending element, the same gate (and the same
    /// `non_finite_msg` wording) `from_kitchen_parts` applies to its per-tensor scale. Without it the
    /// packer absorbs the bad value instead of reporting it: the `f32::max` amax fold silently drops a
    /// NaN (which then packs as E2M1 code `0`), and a single `inf` makes `global_scale` infinite, which
    /// zeroes **every** element of the tensor. A checkpoint with one poisoned weight would otherwise
    /// import as a plausible-looking all-zero layer.
    pub fn pack_from_slice(data: &[f32], rows: usize, cols: usize) -> Result<Self> {
        assert_eq!(data.len(), rows * cols, "data length must be rows * cols");
        if let Some(i) = data.iter().position(|x| !x.is_finite()) {
            return Err(candle_core::Error::Msg(non_finite_msg(
                &format!("weight element {i} (row {}, col {})", i / cols, i % cols),
                data[i],
            )));
        }
        let cols_padded = round_up(cols, crate::cublaslt::NVFP4_K_ALIGN);
        let n_blocks = cols_padded / NVFP4_BLOCK;
        let sf_rows = round_up(rows, SF_ATOM_ROWS);
        let sf_cols = round_up(n_blocks, SF_ATOM_COLS);

        // Per-tensor amax over the real elements.
        let amax = data.iter().fold(0f32, |m, &x| m.max(x.abs()));
        // All-zero tensor: keep a finite non-zero scale so nothing divides by zero (every code is 0
        // regardless). Otherwise map the largest possible block scale to E4M3's 448.
        let global_scale = if amax > 0.0 {
            amax / (E2M1_MAX * E4M3_MAX)
        } else {
            1.0
        };

        let row_bytes = cols_padded / 2;
        let mut packed = vec![0u8; rows * row_bytes];
        let mut scales = vec![0u8; sf_rows * sf_cols];

        for r in 0..rows {
            let row = &data[r * cols..r * cols + cols];
            for blk in 0..n_blocks {
                let c0 = blk * NVFP4_BLOCK;
                let c1 = (c0 + NVFP4_BLOCK).min(cols); // real columns in this block
                                                       // Block amax over the real (non-padding) columns.
                let a_blk = if c0 < cols {
                    row[c0..c1].iter().fold(0f32, |m, &x| m.max(x.abs()))
                } else {
                    0.0
                };
                // UE4M3 block scale that maps a_blk → 6.0, expressed relative to the per-tensor scale.
                let sf_real = if global_scale > 0.0 {
                    a_blk / (E2M1_MAX * global_scale)
                } else {
                    0.0
                };
                let sf_byte = e4m3_from_f32(sf_real);
                scales[Self::scale_offset_for(r, blk, sf_cols)] = sf_byte;

                // Effective per-element dequant scale for this block.
                let elem_scale = e4m3_to_f32(sf_byte) * global_scale;
                for j in 0..NVFP4_BLOCK {
                    let c = c0 + j;
                    let v = if c < cols { row[c] } else { 0.0 };
                    let code = if elem_scale > 0.0 {
                        e2m1_from_f32(v / elem_scale)
                    } else {
                        0
                    };
                    let byte_idx = r * row_bytes + c / 2;
                    if c.is_multiple_of(2) {
                        packed[byte_idx] = (packed[byte_idx] & 0xF0) | code;
                    } else {
                        packed[byte_idx] = (packed[byte_idx] & 0x0F) | (code << 4);
                    }
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            cols_padded,
            packed,
            scales,
            sf_rows,
            sf_cols,
            global_scale,
        })
    }

    /// CPU dequant reference → a row-major `[rows, cols]` f32 `Vec` (the **logical** shape; the
    /// K-padding is dropped). `value = E2M1_LUT[nibble] * e4m3(block_scale) * global_scale`. This is the
    /// reference the round-trip test and the non-Blackwell fallback use.
    pub fn dequantize_to_vec(&self) -> Vec<f32> {
        let row_bytes = self.cols_padded / 2;
        let mut out = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            for blk in 0..self.blocks_per_row() {
                let sf_byte = self.scales[self.scale_offset(r, blk)];
                let elem_scale = e4m3_to_f32(sf_byte) * self.global_scale;
                let c0 = blk * NVFP4_BLOCK;
                for j in 0..NVFP4_BLOCK {
                    let c = c0 + j;
                    if c >= self.cols {
                        break; // padding column — not part of the logical tensor
                    }
                    let byte = self.packed[r * row_bytes + c / 2];
                    let code = if c.is_multiple_of(2) {
                        byte & 0x0F
                    } else {
                        byte >> 4
                    };
                    out[r * self.cols + c] = E2M1_LUT[code as usize] * elem_scale;
                }
            }
        }
        out
    }

    /// [`Self::dequantize_to_vec`] as a `[rows, cols]` CPU f32 [`Tensor`].
    pub fn dequantize(&self) -> Result<Tensor> {
        Tensor::from_vec(
            self.dequantize_to_vec(),
            (self.rows, self.cols),
            &Device::Cpu,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random f32 in roughly `[-1, 1)` (xorshift → unit) — no `rand` dep.
    fn prng(seed: &mut u64) -> f32 {
        let mut x = *seed;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *seed = x;
        ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn rel_rms(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0f64;
        let mut den = 0f64;
        for (x, y) in a.iter().zip(b.iter()) {
            num += ((*x - *y) as f64).powi(2);
            den += (*x as f64).powi(2);
        }
        (num / (den + 1e-30)).sqrt() as f32
    }

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
    }

    // ---- E4M3 / E2M1 primitive round-trips ---------------------------------------------------

    #[test]
    fn e4m3_known_values() {
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0x38), 1.0); // exp=7 (bias) man=0 → 1.0
        assert_eq!(e4m3_to_f32(0x7E), 448.0); // max finite
        assert!(e4m3_to_f32(0x7F).is_nan()); // reserved NaN
        assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9)); // min subnormal
                                                      // Encode picks the nearest representable code.
        assert_eq!(e4m3_from_f32(1.0), 0x38);
        assert_eq!(e4m3_from_f32(448.0), 0x7E);
        assert_eq!(e4m3_from_f32(1e9), 0x7E); // saturates, never NaN
        assert_eq!(e4m3_from_f32(0.0), 0x00);
        assert_eq!(e4m3_from_f32(-3.0), 0x00); // negatives → 0 (scales are non-negative)
    }

    #[test]
    fn constant_time_e4m3_matches_the_previous_nearest_grid_scan() {
        fn scan(value: f32) -> u8 {
            if value.is_nan() || value <= 0.0 {
                return 0;
            }
            let value = value.min(E4M3_MAX);
            let (mut best, mut distance) = (0u8, f32::INFINITY);
            for code in 0..=0x7e {
                let delta = (e4m3_to_f32(code) - value).abs();
                if delta < distance || (delta == distance && code.is_multiple_of(2)) {
                    best = code;
                    distance = delta;
                }
            }
            best
        }
        let verify = |value| {
            assert_eq!(e4m3_from_f32(value), scan(value), "value {value:?}");
        };
        for code in 0..0x7e {
            let midpoint = (e4m3_to_f32(code) + e4m3_to_f32(code + 1)) / 2.0;
            for value in [
                midpoint.next_down(),
                midpoint,
                midpoint.next_up(),
                e4m3_to_f32(code),
            ] {
                verify(value);
            }
        }
        for value in [
            f32::NAN,
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
            448.0,
            449.0,
            f32::INFINITY,
        ] {
            verify(value);
        }
        let mut bits = 0x37ad_b219u32;
        for _ in 0..4096 {
            bits ^= bits << 13;
            bits ^= bits >> 17;
            bits ^= bits << 5;
            verify(f32::from_bits(bits));
        }
    }

    #[test]
    fn e2m1_grid_and_ties() {
        // Every grid magnitude encodes to itself.
        for (i, &m) in E2M1_MAGS.iter().enumerate() {
            assert_eq!(e2m1_from_f32(m), i as u8);
            assert_eq!(e2m1_from_f32(-m) & 0x07, i as u8);
        }
        assert_eq!(E2M1_LUT[e2m1_from_f32(6.0) as usize], 6.0);
        assert_eq!(E2M1_LUT[e2m1_from_f32(100.0) as usize], 6.0); // saturates
                                                                  // Sign preserved.
        assert_eq!(e2m1_from_f32(-1.0) & 0x08, 0x08);
        // Ties-to-even at 2.5 (between 2.0@idx4 and 3.0@idx5) → even index 4 → 2.0.
        assert_eq!(E2M1_LUT[e2m1_from_f32(2.5) as usize], 2.0);
    }

    /// sc-21547. A fused checkpoint stores one matrix where the model wants several, so the
    /// container must be sliceable **without dequantizing**: each slice keeps its own nibbles and
    /// its own re-emitted block scales, and the slices' padded scale surfaces partition the
    /// source's rather than duplicating it. A boundary that cut a scale-factor atom would break
    /// that partition, so it refuses.
    ///
    /// The fixture spans several row and column atoms. A tile-aligned row slice must keep its
    /// logical scales and the exact contiguous bytes for those rows.
    #[test]
    fn a_row_slice_is_lossless_and_refuses_a_boundary_that_cuts_a_scale_atom() -> Result<()> {
        let values = |rows: usize, cols: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|index| ((index % 97) as f32 - 48.0) / 16.0)
                .collect()
        };
        let (rows, cols) = (256_usize, 128_usize);
        let data = values(rows, cols);
        let tensor = Nvfp4Tensor::pack_from_slice(&data, rows, cols)?;
        assert_eq!(
            tensor.sf_cols, 8,
            "the fixture must span more than one k-atom column"
        );
        let whole = tensor.dequantize_to_vec();

        let top = tensor.slice_rows(0, 128)?;
        let bottom = tensor.slice_rows(128, 128)?;
        assert_eq!((top.rows, top.cols), (128, cols));
        assert_eq!(top.global_scale, tensor.global_scale);
        assert_eq!(
            top.scales.len() + bottom.scales.len(),
            tensor.scales.len(),
            "tile-aligned slices take whole atoms, so their padded scale surfaces partition the \
             source's"
        );
        assert_eq!(
            top.packed.len() + bottom.packed.len(),
            tensor.packed.len(),
            "and the nibble payload partitions with them"
        );
        assert_eq!(top.dequantize_to_vec(), whole[..128 * cols]);
        assert_eq!(bottom.dequantize_to_vec(), whole[128 * cols..]);

        assert_eq!(top.scales, tensor.scales[..top.scales.len()]);
        assert_eq!(bottom.scales, tensor.scales[top.scales.len()..]);
        for (slice, source_start) in [(&top, 0_usize), (&bottom, 128_usize)] {
            for row in [0_usize, 1, 33, 127] {
                for blk in [0_usize, 3, 4, 7] {
                    assert_eq!(
                        slice.scales[Nvfp4Tensor::scale_offset_for(row, blk, tensor.sf_cols)],
                        tensor.scales[tensor.scale_offset(source_start + row, blk)],
                        "slice from row {source_start}: scale for (row {row}, block {blk}) must be \
                         preserved at the slice's atom index"
                    );
                }
            }
        }

        // A middle slice of a 3-m-atom tensor: source m-atom 1, neither first nor last.
        let (mid_rows, mid_cols) = (384_usize, 128_usize);
        let mid_data = values(mid_rows, mid_cols);
        let mid_tensor = Nvfp4Tensor::pack_from_slice(&mid_data, mid_rows, mid_cols)?;
        let mid_whole = mid_tensor.dequantize_to_vec();
        let middle = mid_tensor.slice_rows(128, 128)?;
        assert_eq!((middle.rows, middle.sf_rows), (128, 128));
        assert_eq!(
            middle.dequantize_to_vec(),
            mid_whole[128 * mid_cols..256 * mid_cols],
            "the middle slice dequantizes to exactly its rows of the source"
        );
        for row in [0_usize, 1, 33, 127] {
            for blk in [0_usize, 3, 4, 7] {
                assert_eq!(
                    middle.scales[Nvfp4Tensor::scale_offset_for(row, blk, mid_tensor.sf_cols)],
                    mid_tensor.scales[mid_tensor.scale_offset(128 + row, blk)],
                    "middle slice: scale for (row {row}, block {blk}) must be preserved at the \
                     slice's atom index"
                );
            }
        }

        for (start, len) in [(0, 64), (64, 128), (0, 0)] {
            let error = tensor
                .slice_rows(start, len)
                .expect_err("a misaligned or empty slice must refuse")
                .to_string();
            assert!(error.contains("nvfp4 row slice"), "{error}");
        }
        assert!(tensor.slice_rows(128, 256).is_err(), "out of bounds");
        Ok(())
    }

    // ---- container shape / size (the ~4.5-bit + padded scale-tensor expectation) --------------

    #[test]
    fn packed_size_matches_4p5_bits() {
        let (rows, cols) = (256, 512); // cols already a multiple of 16
        let mut seed = 0x1234_5678u64;
        let data: Vec<f32> = (0..rows * cols).map(|_| prng(&mut seed)).collect();
        let t = Nvfp4Tensor::pack_from_slice(&data, rows, cols).unwrap();

        assert_eq!(t.cols_padded, cols);
        // Nibble bytes: rows * cols/2.
        assert_eq!(t.packed.len(), rows * cols / 2);
        // Scale tensor: round_up(256,128)=256 rows × round_up(512/16=32, 4)=32 cols.
        assert_eq!(t.sf_rows, 256);
        assert_eq!(t.sf_cols, 32);
        assert_eq!(t.scales.len(), 256 * 32);
        assert_eq!(t.scales.len(), Nvfp4Tensor::scale_tensor_len(rows, cols));

        // Effective bits/weight on the block-16 basis: 4 (E2M1) + 8/16 (E4M3) = 4.5.
        let nibble_bits = (t.packed.len() * 8) as f64;
        let scale_bits = (rows * (cols / NVFP4_BLOCK) * 8) as f64; // logical (unpadded) scale count
        let eff = (nibble_bits + scale_bits) / (rows * cols) as f64;
        assert!((eff - 4.5).abs() < 1e-9, "effective bits/weight = {eff}");
    }

    // ---- round-trip within NVFP4 quantization error -------------------------------------------

    #[test]
    fn roundtrip_within_tolerance_with_outliers_and_zeros() {
        let (rows, cols) = (128, 256);
        let mut seed = 0xC0FF_EE00u64;
        let mut data: Vec<f32> = (0..rows * cols)
            .map(|_| prng(&mut seed) * 0.5) // bulk ~ N(0, ~0.3)
            .collect();
        // Inject a few massive-activation-style outliers (the sc-7702 / spike outlier class).
        for k in 0..8 {
            data[k * 37 % (rows * cols)] = if k % 2 == 0 { 50.0 } else { -40.0 };
        }
        // Force one entire near-zero block (row 3, block 1) → must dequant to ~0, not NaN.
        for c in 16..32 {
            data[3 * cols + c] = 1e-6 * prng(&mut seed);
        }

        let t = Nvfp4Tensor::pack_from_slice(&data, rows, cols).unwrap();
        let back = t.dequantize_to_vec();
        assert!(
            back.iter().all(|v| v.is_finite()),
            "no NaN/Inf from dequant"
        );

        let rr = rel_rms(&data, &back);
        assert!(rr < 0.12, "rel-RMS {rr} exceeds NVFP4 tolerance");

        // The near-zero block reconstructs near zero (the rel-RMS bound already covers the outliers,
        // which land within one E2M1 step of their block scale rather than being silently zeroed).
        let zblk = &back[3 * cols + 16..3 * cols + 32];
        assert!(
            zblk.iter().all(|v| v.abs() < 1e-4),
            "near-zero block did not collapse to ~0"
        );
    }

    #[test]
    fn roundtrip_bf16_tensor_path() -> Result<()> {
        let (rows, cols) = (64, 128);
        let mut seed = 0xABCD_1234u64;
        let data: Vec<f32> = (0..rows * cols).map(|_| prng(&mut seed)).collect();
        let w =
            Tensor::from_vec(data.clone(), (rows, cols), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let t = Nvfp4Tensor::pack(&w)?;
        let back = t.dequantize()?;
        assert_eq!(back.dims(), &[rows, cols]);
        // Compare against the bf16-rounded reference (bf16 is the packer's actual input).
        let bf16_ref = w.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let back_v = back.flatten_all()?.to_vec1::<f32>()?;
        let rr = rel_rms(&bf16_ref, &back_v);
        assert!(rr < 0.12, "bf16 round-trip rel-RMS {rr}");
        // Max-abs bound: inputs ∈ [-1,1) → per-block scale ≤ ~1/6, largest E2M1 step ≤ 2·scale, so a
        // single-element error stays well under 0.2 (no outliers in this fixture).
        let ma = max_abs_err(&bf16_ref, &back_v);
        assert!(ma < 0.2, "bf16 round-trip max-abs {ma}");
        Ok(())
    }

    // ---- padding policy: non-multiple-of-32 K -------------------------------------------------

    #[test]
    fn non_multiple_of_32_k_padding() {
        let (rows, cols) = (32, 40); // 40 pads to a legal K=64
        let mut seed = 0x5EED_5EEDu64;
        let data: Vec<f32> = (0..rows * cols).map(|_| prng(&mut seed)).collect();
        let t = Nvfp4Tensor::pack_from_slice(&data, rows, cols).unwrap();

        assert_eq!(t.cols_padded, 64);
        assert_eq!(t.blocks_per_row(), 4);
        assert_eq!(t.packed.len(), rows * 64 / 2);
        for row in 0..rows {
            assert_eq!(t.scales[t.scale_offset(row, 3)], 0);
            assert!(t.packed[row * 32 + 20..(row + 1) * 32]
                .iter()
                .all(|&byte| byte == 0));
        }

        // Dequant returns the logical [32, 40] and round-trips the real columns.
        let back = t.dequantize_to_vec();
        assert_eq!(back.len(), rows * cols);
        assert!(back.iter().all(|v| v.is_finite()));
        let rr = rel_rms(&data, &back);
        assert!(rr < 0.12, "padded-K round-trip rel-RMS {rr}");
    }

    // ---- padding policy: 128×4 scale swizzle --------------------------------------------------

    #[test]
    fn scale_swizzle_padding_and_bijection() {
        // rows=64 (< 128 → pad to 128), cols=32 → 2 blocks (< 4 → pad to 4). One 128×4 atom = 512 B.
        let (rows, cols) = (64, 32);
        let mut seed = 0x0BAD_F00Du64;
        let data: Vec<f32> = (0..rows * cols).map(|_| prng(&mut seed)).collect();
        let t = Nvfp4Tensor::pack_from_slice(&data, rows, cols).unwrap();

        assert_eq!(t.sf_rows, 128);
        assert_eq!(t.sf_cols, 4);
        assert_eq!(t.scales.len(), 512);
        assert_eq!(t.scales.len(), Nvfp4Tensor::scale_tensor_len(rows, cols));

        // The swizzle is a bijection over the full padded (row, block) grid onto [0, 512).
        let mut seen = vec![false; 512];
        for r in 0..t.sf_rows {
            for blk in 0..t.sf_cols {
                let off = Nvfp4Tensor::scale_offset_for(r, blk, t.sf_cols);
                assert!(off < 512, "offset {off} out of atom");
                assert!(
                    !seen[off],
                    "collision at offset {off} for (r={r}, blk={blk})"
                );
                seen[off] = true;
            }
        }
        assert!(seen.iter().all(|&s| s), "swizzle did not cover every byte");

        // Padded scale bytes (rows >= 64, or block-cols >= 2) are untouched zeros.
        for r in 64..128 {
            for blk in 0..4 {
                assert_eq!(
                    t.scales[Nvfp4Tensor::scale_offset_for(r, blk, t.sf_cols)],
                    0
                );
            }
        }
        for r in 0..64 {
            for blk in 2..4 {
                assert_eq!(
                    t.scales[Nvfp4Tensor::scale_offset_for(r, blk, t.sf_cols)],
                    0
                );
            }
        }

        // And the real data still round-trips.
        let rr = rel_rms(&data, &t.dequantize_to_vec());
        assert!(rr < 0.12, "swizzle round-trip rel-RMS {rr}");
    }

    // ---- scale swizzle: ORDER, pinned to the external producer --------------------------------

    // ---- non-finite inputs are refused, not absorbed -------------------------------------------

    /// sc-20651 review (minor). A NaN weight would be dropped by the `f32::max` amax fold and then
    /// pack as E2M1 code `0`; a single `+inf` would make `global_scale` infinite and zero **every**
    /// element. Both are silent — the container comes back well-formed and wrong, which for an
    /// imported checkpoint is an all-zero layer that renders black rather than a load error.
    #[test]
    fn pack_from_slice_refuses_non_finite_inputs() {
        let (rows, cols) = (2_usize, 16_usize);

        for (label, bad, at) in [("NaN", f32::NAN, 3_usize), ("inf", f32::INFINITY, 17)] {
            let mut data = vec![0.25_f32; rows * cols];
            data[at] = bad;
            let err = Nvfp4Tensor::pack_from_slice(&data, rows, cols)
                .expect_err("a non-finite weight element must be refused");
            let msg = err.to_string();
            // The refusal names the offending element and its value — not a bare "invalid input".
            assert!(
                msg.contains(&format!("weight element {at}")),
                "{label}: refusal must name the element index, got {msg}"
            );
            assert!(
                msg.contains(&format!("row {}, col {}", at / cols, at % cols)),
                "{label}: refusal must name the (row, col), got {msg}"
            );
            assert!(
                msg.contains("must be finite"),
                "{label}: refusal must name the violated property, got {msg}"
            );
        }

        // -inf too, and the all-finite fixture still packs (the gate is not a blanket refusal).
        let mut data = vec![0.25_f32; rows * cols];
        data[0] = f32::NEG_INFINITY;
        assert!(Nvfp4Tensor::pack_from_slice(&data, rows, cols).is_err());
        data[0] = 0.25;
        assert!(Nvfp4Tensor::pack_from_slice(&data, rows, cols).is_ok());
    }

    // ---- nibble packing convention ------------------------------------------------------------

    #[test]
    fn nibble_low_high_order_matches_mxfp4() {
        // Column 0 → low nibble of byte 0, column 1 → high nibble of byte 0.
        let (rows, cols) = (1, 16);
        // Values chosen so codes differ between even/odd columns.
        let mut data = vec![0f32; cols];
        data[0] = 6.0; // will map to the block-max magnitude
        data[1] = -6.0;
        let t = Nvfp4Tensor::pack_from_slice(&data, rows, cols).unwrap();
        let byte0 = t.packed[0];
        let (low, high) = (byte0 & 0x0F, byte0 >> 4);
        assert_eq!(low & 0x08, 0x00, "col 0 (+6) low nibble positive");
        assert_eq!(high & 0x08, 0x08, "col 1 (-6) high nibble negative");
    }

    // ---- ModelOpt NVFP4 import ----------------------------------------------------------------

    /// A hand-built ModelOpt triple dequantizes to `e2m1 · e4m3(scale) · weight_scale_2`, reading
    /// the low nibble as the even column and the linear `[rows, cols / 16]` scale grid by row.
    #[test]
    fn modelopt_parts_dequantize_by_hand() -> Result<()> {
        let (rows, cols) = (2, 32);
        let mut packed = vec![0u8; rows * cols / 2];
        // Row 0, columns 0/1: codes 0x2 (+1.0) low, 0xB (-1.5) high.
        packed[0] = 0xB2;
        // Row 1, columns 16/17 (second block): codes 0x7 (+6.0) low, 0x1 (+0.5) high.
        packed[16 + 8] = 0x17;
        // Linear scales: row 0 = [2.0, 1.0], row 1 = [1.0, 0.5] (E4M3 0x40 = 2.0, 0x38 = 1.0,
        // 0x30 = 0.5).
        let scales = [0x40, 0x38, 0x38, 0x30];
        let t = Nvfp4Tensor::from_modelopt_parts(&packed, &scales, 0.25, rows, cols)?;
        assert_eq!((t.sf_rows, t.sf_cols, t.cols_padded), (128, 4, cols));
        assert_eq!(
            t.packed, packed,
            "the nibble payload is already the container's order"
        );
        let w = t.dequantize_to_vec();
        assert_eq!(w[0], 1.0 * 2.0 * 0.25);
        assert_eq!(w[1], -1.5 * 2.0 * 0.25);
        assert_eq!(w[cols + 16], 6.0 * 0.5 * 0.25);
        assert_eq!(w[cols + 17], 0.5 * 0.5 * 0.25);
        let nonzero = w.iter().filter(|v| **v != 0.0).count();
        assert_eq!(nonzero, 4, "every other element is code 0");
        Ok(())
    }

    /// A multi-atom grid (two row atoms × two block atoms) lands every linear scale at its own
    /// swizzled offset: re-packing the dequantized ModelOpt weight is a byte-identical round trip
    /// through the codec's own packer only if the layouts agree, so compare scale by scale instead.
    #[test]
    fn modelopt_linear_scales_land_on_the_swizzled_grid() -> Result<()> {
        let (rows, cols) = (256, 128);
        let blocks = cols / NVFP4_BLOCK;
        let packed: Vec<u8> = (0..rows * cols / 2).map(|i| (i % 251) as u8).collect();
        let linear: Vec<u8> = (0..rows * blocks).map(|i| (i % 0x7E) as u8).collect();
        let t = Nvfp4Tensor::from_modelopt_parts(&packed, &linear, 1.0, rows, cols)?;
        for r in [0, 1, 31, 32, 127, 128, 200, 255] {
            for blk in 0..blocks {
                assert_eq!(t.scales[t.scale_offset(r, blk)], linear[r * blocks + blk]);
            }
        }
        Ok(())
    }

    #[test]
    fn modelopt_parts_refuse_malformed_input() {
        let ok = |p: &[u8], s: &[u8], g: f32, r: usize, c: usize| {
            Nvfp4Tensor::from_modelopt_parts(p, s, g, r, c)
        };
        let packed = vec![0u8; 16];
        let scales = vec![0x38u8; 2];
        assert!(ok(&packed, &scales, 1.0, 1, 32).is_ok());
        assert!(ok(&packed, &scales, 1.0, 1, 24).is_err(), "partial block");
        assert!(
            ok(&packed[..15], &scales, 1.0, 1, 32).is_err(),
            "short payload"
        );
        assert!(
            ok(&packed, &scales[..1], 1.0, 1, 32).is_err(),
            "short scales"
        );
        assert!(ok(&packed, &scales, f32::NAN, 1, 32).is_err(), "NaN scale");
        assert!(ok(&packed, &scales, -1.0, 1, 32).is_err(), "negative scale");
    }
}
