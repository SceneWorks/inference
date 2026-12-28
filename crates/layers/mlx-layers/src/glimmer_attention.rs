//! Glimmer's attention over its packed Q4 K/V (SW-7683), and that of decode steps over BF16 K/V
//! (SW-7690), read in place with FP32 sums.
//!
//! Every query row of a decode step, a verified block or a group attends the keys of its own step in an
//! order that only their count fixes (see the row contract in `glimmer_attention.metal`). So a row has
//! the bits it has alone. A prompt's pieces take [`crate::prompt_attention`].

use std::cell::OnceCell;
use std::thread::LocalKey;

use core_llm::glimmer::{
    int4::{KV_GROUP, KV_METADATA},
    HEAD_DIM, KV_HEADS, NUM_HEADS,
};
use mlx_rs::ops::{concatenate_axis, indexing::TryIndexOp as _};
use mlx_rs::{fast::MetalKernel, Array, Dtype, Stream};

use crate::{exec_policy::Unfinished, Error, KernelLaunch, Result};

const HEADER: &str = include_str!("glimmer_attention.metal");
/// As in the kernel's source: the parts a row's keys are dealt to, what a part keeps for each head, and
/// the heads of one SIMD group.
const PARTS: usize = 128;
const STATE: usize = HEAD_DIM + 2;
const SHARED: usize = 4;
const _: () = assert!(NUM_HEADS == 32 && KV_HEADS == 2 && HEAD_DIM == 128 && KV_GROUP == 32);

/// What one row holds between the kernel's two launches.
pub const ROW_BYTES: usize = NUM_HEADS * PARTS * STATE * size_of::<f32>();

/// The pairs of a row and a key that one launch may take. Over packed K/V that took 22 ms on an M5 Max (run
/// 51785482814). Over BF16 K/V five rows of 1,048,576 keys, in launches of four and of one, took 33 ms there,
/// and one row 7 ms (run 51791938173). A base chip should stay below 0.2 s, which is an estimate.
///
/// The rest is about packed K/V. MLX ends a command buffer once its inputs pass 40 Mi elements on a base or
/// Pro chip and 50 Mi on a Max or Ultra chip. A token of the view counts as 288 elements, so the view alone
/// passes them from about 146 Ki and 182 Ki tokens. Launches near this limit read more than that and do not
/// share a buffer. Those of fewer tokens can, and are short.
const LAUNCH_PAIRS: usize = 4 << 20;

type KernelCell = OnceCell<std::result::Result<MetalKernel, String>>;

thread_local! {
    static PART: KernelCell = const { OnceCell::new() };
    static DENSE_PART: KernelCell = const { OnceCell::new() };
    static JOIN: KernelCell = const { OnceCell::new() };
}

#[cfg(feature = "model-inference-proof")]
thread_local! {
    static BY_TILES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PAIRS: std::cell::Cell<usize> = const { std::cell::Cell::new(LAUNCH_PAIRS) };
}

/// Run `f` with the attention that this kernel and [`crate::prompt_attention`] replaced: over unpacked key
/// tiles for packed K/V, and MLX's fused one for BF16 K/V. Only a proof that compares them calls this.
#[cfg(feature = "model-inference-proof")]
pub fn by_tiles<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            BY_TILES.set(self.0);
        }
    }
    let _restore = Restore(BY_TILES.replace(true));
    f()
}

/// Whether [`attention`] runs here. The CPU has no such kernel.
pub fn available() -> bool {
    #[cfg(feature = "model-inference-proof")]
    if BY_TILES.get() {
        return false;
    }
    crate::prism::stream_is_gpu(&Stream::task_local_or_default())
}

/// A block of BF16 rows submits as many layers at a time as have this many rows, or one. MLX can still hold
/// the sums of one finished layer beside them. That makes at most 40 rows, those of five layers of eight or
/// four of ten: 85 MB. `short_requests_hold_their_attention_sums_inside_the_price` counts them for every
/// block up to 13 rows.
pub const STEP_ROWS: usize = 32;

/// The launches of `rows` rows whose last one sees `keys` keys. Each has a power of two rows, so launches
/// of steps with other row counts reuse the buffers that MLX keeps.
pub fn step_launches(keys: usize, rows: usize) -> Vec<std::ops::Range<i32>> {
    let most = launch_rows(keys, rows);
    let mut parts = Vec::new();
    let mut first = 0;
    while first < rows {
        let fit = most.min(rows - first);
        let n = 1 << fit.ilog2();
        parts.push(first as i32..(first + n) as i32);
        first += n;
    }
    parts
}

/// Whether [`step_attention`] holds these queries and keys: the heads of Glimmer 1.5 30B. The small
/// reference checkpoint has others.
pub fn step_holds(q: &Array, k: &Array) -> bool {
    let (heads, kv_heads, dim) = (NUM_HEADS as i32, KV_HEADS as i32, HEAD_DIM as i32);
    matches!((q.shape(), k.shape()), (&[_, h, _, d], &[_, kv, _, kd])
        if [h, kv, d, kd] == [heads, kv_heads, dim, dim])
}

/// The attention of a decode step's BF16 queries `[batch, heads, rows, dim]` over BF16 K/V
/// `[batch, K/V heads, tokens, dim]`. The last row sees the last `window` tokens, and each row before it
/// those that end one token earlier. A row has the same bits in every block and group. `check` runs
/// before each launch. If the keys do not allow one launch for all rows, each is submitted before the next
/// check, with at most one unfinished.
pub fn step_attention(
    q: &Array,
    [k, v]: [&Array; 2],
    scale: f32,
    window: i32,
    check: impl Fn() -> Result<()>,
) -> Result<Array> {
    let (heads, kv_heads, dim) = (NUM_HEADS as i32, KV_HEADS as i32, HEAD_DIM as i32);
    let &[batch, _, rows, _] = q.shape() else {
        return Err("invalid Glimmer attention operands".into());
    };
    let tokens = k.shape().get(2).copied().unwrap_or(0);
    if batch <= 0
        || rows <= 0
        || rows > tokens
        || window <= 0
        || q.shape() != [batch, heads, rows, dim]
        || [k, v]
            .iter()
            .any(|a| a.shape() != [batch, kv_heads, tokens, dim])
        || [q, k, v].iter().any(|a| a.dtype() != Dtype::Bfloat16)
    {
        return Err("invalid Glimmer attention operands".into());
    }
    let scale = Array::from_f32(scale);
    let window_tokens = Array::from_int(window);
    let keys = tokens.min(window.saturating_add(rows - 1));
    let long = launch_rows(keys as usize, rows as usize) < rows as usize;
    let mut unfinished = Unfinished::new(1);
    let mut sequences = Vec::new();
    for i in 0..batch {
        let mut outs = Vec::new();
        for part in step_launches(keys as usize, rows as usize) {
            check()?;
            let n = part.end - part.start;
            let end = tokens - rows + part.end;
            let seen = |a: &Array| a.try_index((i..i + 1, .., ..end, ..));
            let q = q.try_index((i..i + 1, .., part, ..))?;
            let parts = launch(
                &DENSE_PART,
                "sceneworks_glimmer_attention_dense_part",
                (
                    &["q", "k", "v", "scale", "window"],
                    &[&q, &seen(k)?, &seen(v)?, &scale, &window_tokens],
                ),
                "attention_part(q, q_strides, DenseStore{k, v, k_strides, v_strides}, scale, \
                 q_shape[2], k_shape[2], window, out, int(thread_position_in_grid.z) % PARTS, \
                 int(thread_position_in_grid.y), int(thread_position_in_grid.z) / PARTS, \
                 ushort(thread_index_in_simdgroup));",
                (vec![n, heads, PARTS as i32, STATE as i32], Dtype::Float32),
                [32, heads / SHARED as i32, n * PARTS as i32],
                [32, heads / SHARED as i32, 1],
            )?;
            let out = join(&parts, n, Dtype::Bfloat16)?;
            if long {
                unfinished.submit([&out], &out)?;
            }
            outs.push(out);
        }
        sequences.push(concatenate(outs, 2)?);
    }
    concatenate(sequences, 0)
}

fn concatenate(mut arrays: Vec<Array>, axis: i32) -> Result<Array> {
    if arrays.len() == 1 {
        return Ok(arrays.remove(0));
    }
    Ok(concatenate_axis(&arrays.iter().collect::<Vec<_>>(), axis)?)
}

/// The rows of one launch whose last row sees `keys` keys, at most `most`.
pub fn launch_rows(keys: usize, most: usize) -> usize {
    #[cfg(feature = "model-inference-proof")]
    let pairs = PAIRS.get();
    #[cfg(not(feature = "model-inference-proof"))]
    let pairs = LAUNCH_PAIRS;
    (pairs / keys.max(1)).clamp(1, most.max(1))
}

/// Run `f` with launches of at most `pairs` pairs. Only a proof calls this: it stops a step between two
/// launches without a long context.
#[cfg(feature = "model-inference-proof")]
pub fn with_launch_pairs<T>(pairs: usize, f: impl FnOnce() -> T) -> T {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            PAIRS.set(self.0);
        }
    }
    let _restore = Restore(PAIRS.replace(pairs));
    f()
}

/// The attention of BF16 queries `[1, heads, rows, dim]` over the packed K/V of `tokens` positions: codes
/// `[1, K/V heads, tokens, dim]` and the FP16 scale and offset of each group. The last row sees every
/// position and each row before it one less. The result is rounded to `dtype`: BF16, or FP32 for the
/// quotients themselves.
pub fn attention(
    q: &Array,
    codes: &Array,
    table: &Array,
    scale: f32,
    dtype: Dtype,
) -> Result<Array> {
    let (heads, kv_heads, dim) = (NUM_HEADS as i32, KV_HEADS as i32, HEAD_DIM as i32);
    let rows = q.shape().get(2).copied().unwrap_or(0);
    let tokens = codes.shape().get(2).copied().unwrap_or(0);
    if rows <= 0
        || rows > tokens
        || q.shape() != [1, heads, rows, dim]
        || codes.shape() != [1, kv_heads, tokens, dim]
        || table.shape() != [1, kv_heads, tokens, KV_METADATA as i32]
        || (q.dtype(), codes.dtype(), table.dtype())
            != (Dtype::Bfloat16, Dtype::Uint8, Dtype::Float16)
        || !matches!(dtype, Dtype::Bfloat16 | Dtype::Float32)
    {
        return Err("invalid packed Glimmer attention operands".into());
    }
    let scale = Array::from_f32(scale);
    let parts = launch(
        &PART,
        "sceneworks_glimmer_attention_part",
        (
            &["q", "codes", "metadata", "scale"],
            &[q, codes, table, &scale],
        ),
        "attention_part(q, q_strides, PackedStore{codes, metadata, codes_strides, metadata_strides}, \
         scale, q_shape[2], codes_shape[2], codes_shape[2], out, \
         int(thread_position_in_grid.z) % PARTS, \
         int(thread_position_in_grid.y), int(thread_position_in_grid.z) / PARTS, \
         ushort(thread_index_in_simdgroup));",
        (
            vec![rows, heads, PARTS as i32, STATE as i32],
            Dtype::Float32,
        ),
        // The SIMD groups of a thread group read the same keys.
        [32, heads / SHARED as i32, rows * PARTS as i32],
        [32, heads / SHARED as i32, 1],
    )?;
    join(&parts, rows, dtype)
}

/// The rows' results from the sums of their parts.
fn join(parts: &Array, rows: i32, dtype: Dtype) -> Result<Array> {
    let (heads, dim) = (NUM_HEADS as i32, HEAD_DIM as i32);
    launch(
        &JOIN,
        "sceneworks_glimmer_attention_join",
        (&["parts"], &[parts]),
        "attention_join(parts, out, parts_shape[0], int(thread_position_in_grid.y), \
         int(thread_position_in_grid.z) % HEADS, int(thread_position_in_grid.z) / HEADS, \
         ushort(thread_index_in_simdgroup));",
        (vec![1, heads, rows, dim], dtype),
        [32, 4, rows * heads],
        [32, 4, 1],
    )
}

/// One launch on the current stream. The inputs keep their strides: K and V are a view of a buffer
/// with room for later tokens, and a copy would cost what the kernel saves.
fn launch(
    cell: &'static LocalKey<KernelCell>,
    name: &'static str,
    (names, inputs): (&[&'static str], &[&Array]),
    body: &'static str,
    (shape, dtype): (Vec<i32>, Dtype),
    grid: [i32; 3],
    group: [i32; 3],
) -> Result<Array> {
    cell.with(|cell| {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(name, names, &["out"], body, HEADER, false, false)
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("{name}: {e}")))?;
        kernel
            .apply()
            .inputs(inputs.iter().copied())
            .output_shape(shape, dtype)
            .launch(name, inputs, grid, group)?
            .run_device(Stream::task_local_or_default())?
            .pop()
            .ok_or_else(|| Error::Msg(format!("{name}: no output")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_contexts_split_a_block_into_bounded_launches() {
        assert_eq!(ROW_BYTES, 2_129_920);
        for (keys, most, rows) in [
            (1, 13, 13),
            (17_161, 13, 13),
            (1 << 19, 13, 8),
            (1 << 20, 13, 4),
            (1 << 30, 13, 1),
            (9, 0, 1),
        ] {
            assert_eq!(launch_rows(keys, most), rows, "{keys} {most}");
        }
    }

    #[test]
    fn a_step_splits_its_rows_into_powers_of_two() {
        for (keys, rows, expected) in [
            (17_161, 1, &[1][..]),
            (17_161, 4, &[4]),
            (17_161, 13, &[8, 4, 1]),
            (1 << 20, 13, &[4, 4, 4, 1]),
            (1 << 30, 2, &[1, 1]),
        ] {
            let parts = step_launches(keys, rows);
            let found: Vec<_> = parts.iter().map(|p| p.end - p.start).collect();
            assert_eq!(found, expected, "{keys} {rows}");
            assert_eq!(
                (parts[0].start, parts.last().unwrap().end),
                (0, rows as i32)
            );
            assert!(parts.windows(2).all(|p| p[0].end == p[1].start));
        }
    }

    #[test]
    fn the_kernel_has_the_same_constants() {
        for (name, value) in [
            ("HEADS", NUM_HEADS),
            ("KV_HEADS", KV_HEADS),
            ("DIM", HEAD_DIM),
            ("GROUP", KV_GROUP),
            ("PARTS", PARTS),
            ("SHARED", SHARED),
        ] {
            let line = format!("constant constexpr int {name} = {value};");
            assert!(HEADER.contains(&line), "{line}");
        }
        assert!(HEADER.contains("int STATE = DIM + 2;"));
    }

    #[test]
    fn a_step_refuses_operands_of_another_layout() -> Result<()> {
        let bf = |shape: &[i32]| Array::zeros::<half::bf16>(shape);
        let (q, k) = (bf(&[2, 32, 3, 128])?, bf(&[2, 2, 9, 128])?);
        assert!(step_holds(&q, &k));
        assert!(!step_holds(&bf(&[1, 4, 1, 16])?, &bf(&[1, 2, 9, 16])?));
        assert!(!step_holds(&q, &bf(&[2, 4, 9, 128])?));
        let run = |q: &Array, k: &Array, v: &Array, window| {
            step_attention(q, [k, v], 1., window, || Err("reached a launch".into()))
                .unwrap_err()
                .to_string()
        };
        assert!(run(&q, &k, &k, 4).contains("reached a launch"));
        let wide = k.as_dtype(Dtype::Float32)?;
        for (q, k, v, window) in [
            (&q, &k, &k, 0),
            (&q, &wide, &k, 4),
            (&q, &k, &bf(&[2, 2, 8, 128])?, 4),
            (&q, &bf(&[1, 2, 9, 128])?, &k, 4),
            (&bf(&[2, 32, 10, 128])?, &k, &k, 4),
        ] {
            assert!(run(q, k, v, window).contains("operands"));
        }
        Ok(())
    }

    /// Every operand is checked before the stream is, so this runs nothing.
    #[test]
    fn operands_of_another_layout_are_refused() -> Result<()> {
        let q = |shape: &[i32]| Array::zeros::<half::bf16>(shape);
        let codes = Array::zeros::<u8>(&[1, 2, 5, 128])?;
        let table = Array::zeros::<half::f16>(&[1, 2, 5, 16])?;
        let bf16 = Dtype::Bfloat16;
        for shape in [
            [1, 32, 6, 128],
            [2, 32, 1, 128],
            [1, 16, 1, 128],
            [1, 32, 1, 64],
        ] {
            assert!(attention(&q(&shape)?, &codes, &table, 1., bf16).is_err());
        }
        let q = q(&[1, 32, 1, 128])?;
        assert!(attention(&q, &table, &codes, 1., bf16).is_err());
        assert!(attention(&q, &codes, &table, 1., Dtype::Float16).is_err());
        Ok(())
    }
}
