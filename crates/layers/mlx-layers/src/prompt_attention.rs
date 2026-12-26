//! The attention of a Glimmer prompt piece over BF16 or packed Q4 K/V, with FP32 sums on every Mac
//! (SW-7690).
//!
//! MLX's fused attention takes the neural accelerators of an M5, whose products keep less than FP32
//! precision, and MLX offers no choice for one call. The kernel in `prompt_attention.metal` keeps the
//! arithmetic that MLX's fused attention has on older Macs. The caller is
//! [`crate::attention::AttentionOp::attend_prompt`].

use std::cell::OnceCell;
use std::thread::LocalKey;

use core_llm::glimmer::int4::KV_METADATA;
use mlx_rs::{fast::MetalKernel, Array, Dtype, Stream};

use crate::{Error, KernelLaunch, Result};

const HEADER: &str = include_str!("prompt_attention.metal");
/// As in the kernel's source.
const DIM: i32 = 128;
const QUERIES: i32 = 32;

/// The pairs of a row and a key that one launch may take, unless a block of rows has more. A block alone
/// passes it above 262,144 keys.
///
/// On an M5 Max 265 rows of 17,161 keys took 9.9 ms in one launch over BF16 K/V and 8.6 ms over packed
/// ones, and 512 rows of 17,408 keys 16 and 14 ms in two. One block at 1,048,576 keys took 142 ms over BF16
/// K/V, and two over packed ones 170 ms (runs 51774955232 and 51788371517). No slower chip was measured. By
/// cores and clock, a block over that many packed keys should take 0.3 to 1 s on a base chip.
///
/// Fewer rows would not shorten that launch: a thread group reads and adds every key for 32 rows, however
/// many of them it returns, so the piece would only take more launches of the same length.
const LAUNCH_PAIRS: usize = 8 << 20;

#[cfg(feature = "model-inference-proof")]
thread_local! {
    static PAIRS: std::cell::Cell<usize> = const { std::cell::Cell::new(LAUNCH_PAIRS) };
    static LAUNCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Run `f` with launches of at most `pairs` pairs. Returns its result and the launches that it built. Only
/// a proof calls this: the CPU has no launches, and a route that left the kernel has none either.
#[cfg(feature = "model-inference-proof")]
pub fn count_launches<T>(pairs: Option<usize>, f: impl FnOnce() -> T) -> (T, u64) {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            PAIRS.set(self.0);
        }
    }
    let _restore = Restore(PAIRS.replace(pairs.unwrap_or(LAUNCH_PAIRS)));
    let before = LAUNCHES.get();
    let out = f();
    (out, LAUNCHES.get() - before)
}

/// The rows of one launch over `keys` keys: whole blocks, so that no row changes its place in one.
pub(crate) fn launch_rows(keys: i32) -> i32 {
    #[cfg(feature = "model-inference-proof")]
    let pairs = PAIRS.get();
    #[cfg(not(feature = "model-inference-proof"))]
    let pairs = LAUNCH_PAIRS;
    let blocks = pairs / (keys.max(1) as usize * QUERIES as usize);
    blocks.clamp(1, (i32::MAX / QUERIES) as usize) as i32 * QUERIES
}

type KernelCell = OnceCell<std::result::Result<MetalKernel, String>>;

thread_local! {
    static KERNEL: KernelCell = const { OnceCell::new() };
    static PACKED: KernelCell = const { OnceCell::new() };
}

/// The stored K/V of a piece and of the tokens before it, `[1, K/V heads, tokens, ..]` each.
#[derive(Clone, Copy)]
pub(crate) enum Stored<'a> {
    /// K and V in BF16, 128 elements wide.
    Dense([&'a Array; 2]),
    /// The codes of K and V, and the FP16 scale and offset of each 32 elements, as a Glimmer cache packs
    /// them. The kernel unpacks them to the BF16 values that the cache would give.
    Packed([&'a Array; 2]),
}

impl Stored<'_> {
    pub(crate) fn arrays(&self) -> [&Array; 2] {
        match *self {
            Self::Dense(arrays) | Self::Packed(arrays) => arrays,
        }
    }

    fn valid(&self, kv: i32, tokens: i32) -> bool {
        let is =
            |a: &Array, width, dtype| a.shape() == [1, kv, tokens, width] && a.dtype() == dtype;
        match self {
            Self::Dense(kv) => kv.iter().all(|a| is(a, DIM, Dtype::Bfloat16)),
            Self::Packed([codes, table]) => {
                is(codes, DIM, Dtype::Uint8) && is(table, KV_METADATA as i32, Dtype::Float16)
            }
        }
    }

    /// The kernel's cell, its name, the names of the two arrays and how its source holds them.
    fn kernel(
        &self,
    ) -> (
        &'static LocalKey<KernelCell>,
        &'static str,
        [&'static str; 2],
        &'static str,
    ) {
        match self {
            Self::Dense(_) => (
                &KERNEL,
                "sceneworks_prompt_attention",
                ["k", "v"],
                "PromptKeys{k, v, k_strides, v_strides}, scale, window, q_shape[1], k_shape[1], \
                 q_shape[2], k_shape[2]",
            ),
            Self::Packed(_) => (
                &PACKED,
                "sceneworks_prompt_attention_q4",
                ["codes", "metadata"],
                "PackedPromptKeys{codes, metadata, codes_strides, metadata_strides}, scale, window, \
                 q_shape[1], codes_shape[1], q_shape[2], codes_shape[2]",
            ),
        }
    }
}

/// Whether [`attention`] runs here. The CPU has no such kernel, and a proof can ask for the attention
/// before it.
pub(crate) fn available() -> bool {
    crate::glimmer_attention::available()
}

/// Whether the kernel holds queries of this shape: one sequence with heads of 128 elements.
pub(crate) fn holds(queries: &[i32]) -> bool {
    matches!(queries, [1, _, _, DIM])
}

/// The attention of BF16 queries `[1, heads, rows, 128]` over the K/V of `tokens` positions. The last row
/// sees every position and each row before it one less, and a row sees at most `window` of them.
pub(crate) fn attention(q: &Array, stored: Stored<'_>, scale: f32, window: i32) -> Result<Array> {
    let [first, second] = stored.arrays();
    let ([1, heads, rows, DIM], [1, kv, tokens, _]) = (q.shape(), first.shape()) else {
        return Err("invalid prompt attention shapes".into());
    };
    let (heads, rows, kv, tokens) = (*heads, *rows, *kv, *tokens);
    if rows <= 0
        || rows > tokens
        || kv <= 0
        || heads <= 0
        || heads % kv != 0
        || window <= 0
        || q.dtype() != Dtype::Bfloat16
        || !stored.valid(kv, tokens)
    {
        return Err("invalid prompt attention operands".into());
    }
    let (scale, window) = (Array::from_f32(scale), Array::from_int(window));
    let inputs = [q, first, second, &scale, &window];
    let (cell, name, [a, b], held) = stored.kernel();
    cell.with(|cell| {
        let kernel = cell
            .get_or_init(|| {
                let source = format!(
                    "threadgroup bfloat16_t queries[QUERIES * DIM]; \
                     threadgroup bfloat16_t keys[KEYS * DIM]; \
                     prompt_attention(q, q_strides, {held}, out, queries, keys, \
                     int(threadgroup_position_in_grid.y), int(threadgroup_position_in_grid.z), \
                     int(simdgroup_index_in_threadgroup), ushort(thread_index_in_simdgroup));"
                );
                MetalKernel::with_options(
                    name,
                    &["q", a, b, "scale", "window"],
                    &["out"],
                    &source,
                    HEADER,
                    false,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("{name}: {e}")))?;
        let blocks = (rows - 1) / QUERIES + 1;
        #[cfg(feature = "model-inference-proof")]
        LAUNCHES.set(LAUNCHES.get() + 1);
        kernel
            .apply()
            .inputs(inputs)
            .output_shape(vec![1, heads, rows, DIM], Dtype::Bfloat16)
            .launch(name, &inputs, [128, heads, blocks], [128, 1, 1])?
            .run_device(Stream::task_local_or_default())?
            .pop()
            .ok_or_else(|| Error::Msg(format!("{name}: no output")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_has_the_same_constants() {
        for (name, value) in [("DIM", DIM), ("QUERIES", QUERIES)] {
            let line = format!("constant constexpr int {name} = {value};");
            assert!(HEADER.contains(&line), "{line}");
        }
    }

    /// The small reference checkpoint has heads of 16 elements and keeps the route without the kernel.
    #[test]
    fn heads_of_another_width_are_not_held() {
        assert!(holds(&[1, 32, 5, 128]));
        for shape in [&[1, 4, 5, 16][..], &[2, 32, 5, 128], &[32, 5, 128]] {
            assert!(!holds(shape), "{shape:?}");
        }
    }

    #[test]
    fn long_contexts_split_a_piece_into_bounded_launches() {
        for (keys, rows) in [
            (512, 16_384),
            (16_384, 512),
            (17_161, 480),
            (1 << 18, 32),
            (1 << 20, 32),
        ] {
            assert_eq!(launch_rows(keys), rows, "{keys}");
        }
    }

    /// Every operand is checked before the stream is, so this runs nothing.
    #[test]
    fn operands_of_another_layout_are_refused() -> Result<()> {
        let bf = |shape: &[i32]| Array::zeros::<half::bf16>(shape);
        let (q, k) = (bf(&[1, 32, 4, 128])?, bf(&[1, 2, 9, 128])?);
        let refused = |q: &Array, k: &Array, v: &Array, window| {
            attention(q, Stored::Dense([k, v]), 1., window).is_err()
        };
        for shape in [
            [2, 32, 4, 128],
            [1, 32, 10, 128],
            [1, 31, 4, 128],
            [1, 32, 4, 64],
        ] {
            assert!(refused(&bf(&shape)?, &k, &k, 9), "{shape:?}");
        }
        assert!(refused(&q, &k, &bf(&[1, 2, 8, 128])?, 9));
        assert!(refused(&q, &k, &k, 0));
        assert!(refused(&q, &k, &k.as_dtype(Dtype::Float32)?, 9));
        let codes = Array::zeros::<u8>(&[1, 2, 9, 128])?;
        let table = Array::zeros::<half::f16>(&[1, 2, 9, 16])?;
        for stored in [
            [&table, &codes],
            [&codes, &k],
            [&codes, &Array::zeros::<half::f16>(&[1, 2, 8, 16])?],
        ] {
            assert!(attention(&q, Stored::Packed(stored), 1., 9).is_err());
        }
        Ok(())
    }
}
