//! The attention of a Glimmer Q8 prompt piece with FP32 sums on every Mac (SW-7690).
//!
//! MLX's fused attention takes the neural accelerators of an M5, whose products keep less than FP32
//! precision, and MLX offers no choice for one call. The kernel in `prompt_attention.metal` keeps the
//! arithmetic that MLX's fused attention has on older Macs. The caller is
//! [`crate::attention::AttentionOp::attend_prompt`].

use std::cell::OnceCell;

use mlx_rs::{fast::MetalKernel, Array, Dtype, Stream};

use crate::{Error, KernelLaunch, Result};

const HEADER: &str = include_str!("prompt_attention.metal");
const NAME: &str = "sceneworks_prompt_attention";
/// As in the kernel's source.
const DIM: i32 = 128;
const QUERIES: i32 = 32;

/// The pairs of a row and a key that one launch may take, unless a block of rows has more. A block alone
/// passes it above 262,144 keys.
///
/// On an M5 Max (run 51774955232) 265 rows of 17,161 keys took 9.8 ms in one launch, and 512 rows of
/// 17,408 keys 16 ms in two. A block at 1,048,576 keys took 142 ms: its 32 thread groups leave cores
/// idle. Estimates for that block on slower chips, by their cores and clocks: 0.35 s on a base M4 and
/// 0.7 s on a base M1. Neither has the memory for such a request.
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

thread_local! {
    static KERNEL: OnceCell<std::result::Result<MetalKernel, String>> = const { OnceCell::new() };
}

/// Whether [`attention`] runs here. The CPU has no such kernel.
pub(crate) fn available() -> bool {
    crate::prism::stream_is_gpu(&Stream::task_local_or_default())
}

/// The attention of BF16 queries `[1, heads, rows, 128]` over the BF16 K/V of `tokens` positions, each
/// `[1, K/V heads, tokens, 128]`. The last row sees every position and each row before it one less, and
/// a row sees at most `window` of them.
pub(crate) fn attention(q: &Array, k: &Array, v: &Array, scale: f32, window: i32) -> Result<Array> {
    let ([1, heads, rows, DIM], [1, kv, tokens, DIM]) = (q.shape(), k.shape()) else {
        return Err("invalid prompt attention shapes".into());
    };
    let (heads, rows, kv, tokens) = (*heads, *rows, *kv, *tokens);
    if rows <= 0
        || rows > tokens
        || kv <= 0
        || heads <= 0
        || heads % kv != 0
        || window <= 0
        || v.shape() != k.shape()
        || [q, k, v].iter().any(|a| a.dtype() != Dtype::Bfloat16)
    {
        return Err("invalid prompt attention operands".into());
    }
    let (scale, window) = (Array::from_f32(scale), Array::from_int(window));
    let inputs = [q, k, v, &scale, &window];
    KERNEL.with(|cell| {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    NAME,
                    &["q", "k", "v", "scale", "window"],
                    &["out"],
                    "threadgroup bfloat16_t queries[QUERIES * DIM]; \
                     threadgroup bfloat16_t keys[KEYS * DIM]; \
                     prompt_attention(q, q_strides, k, k_strides, v, v_strides, scale, window, \
                     q_shape[1], k_shape[1], q_shape[2], k_shape[2], out, queries, keys, \
                     int(threadgroup_position_in_grid.y), int(threadgroup_position_in_grid.z), \
                     int(simdgroup_index_in_threadgroup), ushort(thread_index_in_simdgroup));",
                    HEADER,
                    false,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("{NAME}: {e}")))?;
        let blocks = (rows - 1) / QUERIES + 1;
        #[cfg(feature = "model-inference-proof")]
        LAUNCHES.set(LAUNCHES.get() + 1);
        kernel
            .apply()
            .inputs(inputs)
            .output_shape(vec![1, heads, rows, DIM], Dtype::Bfloat16)
            .launch(NAME, &inputs, [128, heads, blocks], [128, 1, 1])?
            .run_device(Stream::task_local_or_default())?
            .pop()
            .ok_or_else(|| Error::Msg(format!("{NAME}: no output")))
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
        let refused =
            |q: &Array, k: &Array, v: &Array, window| attention(q, k, v, 1., window).is_err();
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
        Ok(())
    }
}
