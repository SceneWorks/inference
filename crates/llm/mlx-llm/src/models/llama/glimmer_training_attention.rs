//! Differentiable, stateless Glimmer training attention. Both the boundary
//! pass and the layer replay use the independent teacher's grouped geometry.
use crate::{Error, Result};
use mlx_layers::strict_training::matmul_fp32;
use mlx_rs::ops::{concatenate_axis, indexing::TryIndexOp, multiply, r#where, softmax_axis};
use mlx_rs::{Array, Dtype};
use std::ops::Range;

const QUERY_TILE: usize = 128;

/// Upper bound for one recomputed layer, including every legal global
/// tile, raw/scaled/masked scores, saved probabilities, their adjoints and
/// layout copies. Charge twelve FP32 planes (including the boolean mask).
/// Keep the prior six full-square planes as a floor for existing admissions.
pub(crate) fn score_workspace_bytes(tokens: u64, heads: u64) -> Option<u64> {
    let tile = QUERY_TILE as u64;
    let full = tokens / tile;
    let tail = tokens % tile;
    let rows = tile
        .checked_mul(tile)?
        .checked_mul(full)?
        .checked_mul(full.checked_add(1)?)?
        / 2;
    let rows = rows.checked_add(tail.checked_mul(tokens)?)?;
    let tiled = rows.checked_mul(12)?;
    let original = tokens.checked_mul(tokens)?.checked_mul(6)?;
    tiled.max(original).checked_mul(heads)?.checked_mul(4)
}

fn tiles(tokens: usize) -> impl Iterator<Item = Range<usize>> {
    (0..tokens)
        .step_by(QUERY_TILE)
        .map(move |start| start..(start + QUERY_TILE).min(tokens))
}

fn key_span(q: &Range<usize>, window: Option<usize>) -> Range<usize> {
    window.map_or(0, |w| q.start.saturating_sub(w - 1))..q.end
}

fn blocked(q: usize, k: usize, window: Option<usize>) -> bool {
    k > q || window.is_some_and(|w| q.saturating_sub(k) >= w)
}

pub(super) fn attend(q: &Array, k: &Array, v: &Array, window: Option<i32>) -> Result<Array> {
    grouped(
        q,
        k,
        v,
        window,
        0,
        |a, b| Ok(matmul_fp32(a, b)?),
        |_| Ok(()),
    )
}

/// Common FP32 grouped tiles. Training always uses the stateless prefix
/// and strict differentiable product. A proof can supply a live KV suffix.
pub(super) fn grouped(
    q: &Array,
    k: &Array,
    v: &Array,
    window: Option<i32>,
    prefix: i32,
    product: impl Fn(&Array, &Array) -> Result<Array>,
    completed: impl Fn(&Array) -> Result<()>,
) -> Result<Array> {
    let [1, heads, tokens, dim] = *q.shape() else {
        return Err(Error::Config(
            "invalid Glimmer training query geometry".into(),
        ));
    };
    let [1, kv, key_tokens, key_dim] = *k.shape() else {
        return Err(Error::Config("invalid Glimmer training KV geometry".into()));
    };
    // Ordinary training stays BF16. Only the proof runs FP32 activations.
    let dtype = q.dtype();
    let admitted = dtype == Dtype::Bfloat16
        || (cfg!(all(test, feature = "model-inference-proof")) && dtype == Dtype::Float32);
    if heads <= 0
        || kv <= 0
        || heads % kv != 0
        || tokens <= 0
        || dim <= 0
        || prefix < 0
        || tokens.checked_add(prefix) != Some(key_tokens)
        || dim != key_dim
        || k.shape() != v.shape()
        || !admitted
        || [k, v].iter().any(|x| x.dtype() != dtype)
        || window.is_some_and(|w| w <= 0)
    {
        return Err(Error::Config(
            "invalid Glimmer training attention geometry".into(),
        ));
    }
    let window = window.map(|w| w as usize);
    let groups = heads / kv;
    let scale = Array::from_f32((dim as f64).powf(-0.5) as f32);
    let mut out = Vec::new();
    for span in tiles(tokens as usize) {
        crate::decode::cancel::check_prefill()?;
        let absolute = span.start + prefix as usize..span.end + prefix as usize;
        let keys = key_span(&absolute, window);
        let (rows, width) = (span.len() as i32, keys.len() as i32);
        // Slice BF16 inputs before widening. The autograd cast narrows each
        // tile's Q/K/V cotangent before overlapping slices accumulate.
        let query = q
            .try_index((.., .., span.start as i32..span.end as i32, ..))?
            .reshape(&[kv, groups, rows, dim])?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[kv, rows * groups, dim])?
            .as_dtype(Dtype::Float32)?;
        let key_value = |x: &Array| -> Result<Array> {
            Ok(
                x.try_index((.., .., keys.start as i32..keys.end as i32, ..))?
                    .squeeze_axes(&[0])?
                    .as_dtype(Dtype::Float32)?,
            )
        };
        let key = key_value(k)?;
        let value = key_value(v)?;
        let scores = multiply(&product(&query, &key.swap_axes(-1, -2)?)?, &scale)?;
        let mask: Vec<bool> = absolute
            .clone()
            .flat_map(|q| keys.clone().map(move |k| blocked(q, k, window)))
            .collect();
        let mask = Array::from_slice(&mask, &[1, rows, 1, width]);
        let scores = r#where(
            &mask,
            Array::from_f32(f32::NEG_INFINITY),
            &scores.reshape(&[kv, rows, groups, width])?,
        )?
        .reshape(&[kv, rows * groups, width])?;
        let probs = softmax_axis(&scores, -1, true)?;
        #[cfg(feature = "model-inference-proof")]
        {
            use core_llm::math_record::{note, PROBABILITIES, SCORES};
            note(SCORES, None, scores.dtype());
            note(PROBABILITIES, Some("mlx::softmax"), probs.dtype());
        }
        let result = product(&probs, &value)?
            .reshape(&[kv, rows, groups, dim])?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, heads, rows, dim])?
            .as_dtype(dtype)?;
        completed(&result)?;
        out.push(result);
    }
    // MLX traverses concat inputs in order and executes the reverse tape in
    // reverse order, matching the reference's reversed query tile accumulation.
    let refs: Vec<_> = out.iter().collect();
    Ok(concatenate_axis(&refs, 2)?)
}

#[test]
fn training_attention_geometry_preserves_causal_prefix() {
    for n in [1, 129, 2048, 2049, 4127] {
        let spans: Vec<_> = tiles(n).collect();
        assert_eq!(spans.iter().map(Range::len).sum::<usize>(), n);
        let triangular: u64 = spans.iter().map(|q| (q.len() * q.end) as u64).sum();
        assert_eq!(
            score_workspace_bytes(n as u64, 32),
            Some((12 * triangular).max(6 * n as u64 * n as u64) * 32 * 4)
        );
        for q in spans {
            assert!(q.len() <= QUERY_TILE);
            for window in [None, Some(2048)] {
                let k = key_span(&q, window);
                assert_eq!(k.end, q.end);
                for i in q.clone() {
                    assert!(!blocked(i, i, window));
                    assert!(!blocked(
                        i,
                        k.start.max(i.saturating_sub(window.unwrap_or(n) - 1)),
                        window
                    ));
                    if i + 1 < k.end {
                        assert!(blocked(i, i + 1, window));
                    }
                }
                if let Some(w) = window {
                    assert!(k.len() <= w - 1 + QUERY_TILE);
                }
            }
        }
    }
}

#[test]
fn live_cache_tiles_preserve_absolute_positions() {
    for (start, n) in [(2048usize, 313usize), (2361, 1)] {
        for window in [None, Some(2048usize)] {
            let retained = window.map_or(start, |w| start.min(w - 1));
            for span in tiles(n) {
                let first = span.start + retained;
                let last = span.end + retained;
                let keys = key_span(&(first..last), window);
                for q in [first, last - 1] {
                    let absolute_q = start + q - retained;
                    let visible = keys
                        .clone()
                        .filter(|&k| !blocked(q, k, window))
                        .map(|k| start + k - retained);
                    let earliest = window.map_or(0, |w| (absolute_q + 1).saturating_sub(w));
                    assert!(visible.eq(earliest..=absolute_q));
                }
            }
        }
    }
}

/// Called only from the registered ignored native training proof. These
/// synthetic witnesses discriminate TF32, saved-sigmoid, and cross-tile BF16
/// adjoints on the actual selected Metal device before opening learned weights.
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) fn verify_precision() -> Result<()> {
    use crate::primitives::nn::to_f32_host;
    use mlx_layers::strict_training::sigmoid_bf16;
    use mlx_rs::{error::Exception, transforms::fallible_vjp};
    let bf = |xs: &[f32], shape: &[i32]| Array::from_slice(xs, shape).as_dtype(Dtype::Bfloat16);
    let err = |e: mlx_layers::Error| Exception::custom(e.to_string());
    // All nonzero entries have fraction bits beyond TF32. The three
    // ordinary products would lose them on NAX; the strict VJP must not.
    let (a, b, d) = (1. + 1. / 4096., 1. + 1. / 8192., 1. + 1. / 2048.);
    let diagonal = |x: f32| Array::from_slice(&[x, 0., 0., x], &[2, 2]);
    let (out, grad) = fallible_vjp(
        |xs| Ok(vec![matmul_fp32(&xs[0], &xs[1]).map_err(err)?]),
        &[diagonal(a), diagonal(b)],
        &[diagonal(d)],
    )?;
    for (array, expected) in [(&out[0], a * b), (&grad[0], d * b), (&grad[1], a * d)] {
        assert_eq!(array.dtype(), Dtype::Float32);
        assert_eq!(to_f32_host(array)?, vec![expected, 0., 0., expected]);
    }
    // Repeat with a rectangular output to exercise the other orientation
    // of the vector batch in both forward and backward.
    let rectangular = |x: f32| Array::from_slice(&[x, 0., 0., x, 0., 0.], &[3, 2]);
    let (out, grad) = fallible_vjp(
        |xs| Ok(vec![matmul_fp32(&xs[0], &xs[1]).map_err(err)?]),
        &[rectangular(a), diagonal(b)],
        &[rectangular(d)],
    )?;
    assert_eq!(to_f32_host(&out[0])?, vec![a * b, 0., 0., a * b, 0., 0.]);
    assert_eq!(to_f32_host(&grad[0])?, vec![d * b, 0., 0., d * b, 0., 0.]);
    assert_eq!(to_f32_host(&grad[1])?, vec![a * d, 0., 0., a * d]);
    // Pinned Torch CUDA BF16 sigmoid backward saves the rounded output.
    let x = bf(&[4., 7., 0.625], &[3])?;
    let dy = bf(&[1., 1., 3. / 128.], &[3])?;
    let (out, grad) = fallible_vjp(
        |xs| Ok(vec![sigmoid_bf16(&xs[0]).map_err(err)?]),
        &[x],
        &[dy],
    )?;
    assert_eq!(to_f32_host(&out[0])?, vec![251. / 256., 1., 167. / 256.]);
    assert_eq!(
        to_f32_host(&grad[0])?,
        vec![157. / 8192., 0., 175. / 32768.]
    );
    // Uniform attention separates the exact F32 value product from both
    // early BF16 probability rounding and TF32 GEMM probability rounding.
    for (n, first, expected) in [(3, 5., 213. / 128.), (9, 1.0703125, 244. / 2048.)] {
        let q = bf(&vec![0.; n], &[1, 1, n as i32, 1])?;
        let mut values = vec![0.; n];
        values[0] = first;
        let v = bf(&values, &[1, 1, n as i32, 1])?;
        assert_eq!(to_f32_host(&attend(&q, &q, &v, None)?)?[n - 1], expected);
    }
    // Two independent KV heads with two query heads each, causal window 2.
    // Distinct values witness token-major grouping and absolute masks.
    let q = bf(&[0.; 16], &[1, 4, 4, 1])?;
    let k = bf(&[0.; 8], &[1, 2, 4, 1])?;
    let v = bf(&[0., 2., 4., 8., 0., 10., 20., 40.], &[1, 2, 4, 1])?;
    let dy = bf(
        &[
            0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1., 1.,
        ],
        &[1, 4, 4, 1],
    )?;
    let (out, grad) = fallible_vjp(
        |xs| {
            Ok(vec![attend(&xs[0], &xs[1], &xs[2], Some(2))
                .map_err(|e| Exception::custom(e.to_string()))?])
        },
        &[q, k, v],
        &[dy],
    )?;
    assert_eq!(
        to_f32_host(&out[0])?,
        vec![0., 1., 3., 6., 0., 1., 3., 6., 0., 5., 15., 30., 0., 5., 15., 30.]
    );
    assert_eq!(to_f32_host(&grad[0])?, vec![0.; 16]);
    assert_eq!(to_f32_host(&grad[1])?, vec![0.; 8]);
    assert_eq!(to_f32_host(&grad[2])?, vec![0., 1., 2., 1., 0., 1., 2., 1.]);
    // Last query of the second tile contributes 1/1024 to every key;
    // query two contributes 1/3. BF16 accumulation across the tiles is
    // 0.3359375, whereas one FP32 accumulation rounded at the end is lower.
    let z = bf(&[0.; 129], &[1, 1, 129, 1])?;
    let mut dy = vec![0.; 129];
    dy[2] = 1.;
    dy[128] = 129. / 1024.;
    let (_, grad) = fallible_vjp(
        |xs| {
            Ok(vec![attend(&xs[0], &xs[1], &xs[2], None)
                .map_err(|e| Exception::custom(e.to_string()))?])
        },
        &[z.clone(), z.clone(), z],
        &[bf(&dy, &[1, 1, 129, 1])?],
    )?;
    let got = to_f32_host(&grad[2])?;
    assert_eq!(grad[2].dtype(), Dtype::Bfloat16);
    assert_eq!(got[..3], [0.3359375; 3]);
    assert_eq!(got[3..], [1. / 1024.; 126]);
    Ok(())
}
