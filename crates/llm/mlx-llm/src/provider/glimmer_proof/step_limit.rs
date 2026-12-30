//! How far the attention of a decode step may be from FP64. The limit follows from the arithmetic of the
//! step kernel (`glimmer_attention.metal` in `mlx-layers`) and from the operands. No measured error is in it.
//!
//! As in [`super::packed::fp64_rows`], one FP32 rounding of `x` is an independent error, uniform in `u|x|`
//! with `u = 2^-24`, so its variance is `(ux)^2 / 3`. An exponential may be off by 4 units in the last
//! place, `8u`. With `w` for a key's weight relative to the row's largest score, `W` for their sum, `S` and
//! `M` for a partial sum of `w v` and of `w`, and `y` for the result:
//!
//! 1. A score is made in 32 lanes. A lane adds four products with `fma`, one rounding each, and `simd_sum`
//!    adds the lanes. Its order is not documented, so this takes the longest one, one lane after the other
//!    in their order. That is a model and not a strict bound: another order can have larger partial sums
//!    when terms cancel. The scale rounds once. The subtraction of the part's maximum so far rounds once, and the exponential
//!    follows. An error `e` of `w` moves the result by `e (v - y) / W`.
//! 2. The key belongs to one of 128 parts. A part adds `w v` and `w` with one rounding each a key.
//! 3. A new maximum in a part multiplies the part's sums by one exponential of a difference. That error is
//!    common to them, so it moves the result by `e (S - y M) / W`. The products round once.
//! 4. The join multiplies each part by one more such exponential, adds four parts in a lane with `fma` and
//!    the 32 lanes with `simd_sum`. The division rounds once.
//!
//! The limit is 6 standard deviations.
use super::packed::Fp64Row;
use super::*;

const PARTS: usize = 128;
const LANES: usize = 32;
const U: f64 = 1. / (1u32 << 24) as f64;
const THIRD: f64 = U * U / 3.;
const EXP: f64 = 64. * THIRD;

/// A query and the keys and values that it sees, first to last.
pub(super) struct Seen<'a> {
    pub(super) q: &'a [f32],
    pub(super) k: &'a [f32],
    pub(super) v: &'a [f32],
    pub(super) scale: f32,
}

/// The sums of one part, and what their roundings and rescalings add to the variances.
#[derive(Clone)]
struct Part {
    peak: f64,
    mass: f64,
    sum: [f64; 128],
}

impl Seen<'_> {
    /// The FP64 scores of the keys.
    pub(super) fn scores(&self) -> Vec<f64> {
        let scale = f64::from(self.scale);
        let dot = |k: &[f32]| -> f64 {
            let terms = self
                .q
                .iter()
                .zip(k)
                .map(|(a, b)| f64::from(*a) * f64::from(*b));
            terms.sum()
        };
        self.k.chunks_exact(128).map(|k| dot(k) * scale).collect()
    }

    /// The variance of a score.
    fn score_variance(&self, k: &[f32], score: f64) -> f64 {
        let scale = f64::from(self.scale);
        let (mut total, mut squares) = (0f64, 0f64);
        for (q, k) in self.q.chunks_exact(4).zip(k.chunks_exact(4)) {
            let mut lane = 0f64;
            for (a, b) in q.iter().zip(k) {
                lane += f64::from(*a) * f64::from(*b);
                squares += lane * lane;
            }
            total += lane;
            squares += total * total;
        }
        THIRD * (scale * scale * squares + score * score)
    }

    pub(super) fn row(&self, head: i32, row: i32) -> Fp64Row {
        let scores = self.scores();
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let empty = Part {
            peak: f64::NEG_INFINITY,
            mass: 0.,
            sum: [0.; 128],
        };
        let mut parts = vec![empty; PARTS];
        // The variances of the weights, times 1, `v` and `v^2`, then the squares of what was rounded.
        let (mut errors, mut masses) = (0f64, 0f64);
        let [mut linear, mut square, mut sums] = [[0f64; 128]; 3];
        let mut rescaled = Vec::new();
        for (i, (s, v)) in scores.iter().zip(self.v.chunks_exact(128)).enumerate() {
            let part = &mut parts[i % PARTS];
            if *s > part.peak {
                if part.mass > 0. {
                    let change = s - part.peak;
                    rescaled.push((EXP + THIRD * change * change, part.mass, part.sum));
                    masses += part.mass * part.mass;
                    for (squares, sum) in sums.iter_mut().zip(part.sum) {
                        *squares += sum * sum;
                    }
                }
                part.peak = *s;
            }
            let w = (s - top).exp();
            let below = s - part.peak;
            let k = &self.k[i * 128..(i + 1) * 128];
            let e = w * w * (self.score_variance(k, *s) + EXP + THIRD * below * below);
            errors += e;
            part.mass += w;
            masses += part.mass * part.mass;
            for j in 0..128 {
                let v = f64::from(v[j]);
                part.sum[j] += w * v;
                sums[j] += part.sum[j] * part.sum[j];
                linear[j] += e * v;
                square[j] += e * v * v;
            }
        }
        let (mut mass, mut sum) = (0f64, [0f64; 128]);
        for lane in 0..LANES {
            let (mut lane_mass, mut lane_sum) = (0f64, [0f64; 128]);
            for part in parts
                .iter()
                .skip(lane)
                .step_by(LANES)
                .filter(|p| p.mass > 0.)
            {
                let below = part.peak - top;
                rescaled.push((EXP + THIRD * below * below, part.mass, part.sum));
                lane_mass += part.mass;
                masses += lane_mass * lane_mass;
                for j in 0..128 {
                    lane_sum[j] += part.sum[j];
                    sums[j] += lane_sum[j] * lane_sum[j];
                }
            }
            mass += lane_mass;
            masses += mass * mass;
            for j in 0..128 {
                sum[j] += lane_sum[j];
                sums[j] += sum[j] * sum[j];
            }
        }
        let exact = sum.map(|s| s / mass);
        let limit = std::array::from_fn(|j| {
            let y = exact[j];
            let weights = square[j] - 2. * y * linear[j] + y * y * errors;
            let rescaled: f64 = rescaled
                .iter()
                .map(|(e, m, s)| e * (s[j] - y * m).powi(2))
                .sum();
            let total = weights + rescaled + THIRD * (sums[j] + y * y * masses);
            6. * (total / (mass * mass) + THIRD * y * y).sqrt()
        });
        Fp64Row {
            head,
            row,
            exact,
            limit,
        }
    }

    /// The result with one of two faults and otherwise in FP64: every weight rounded to BF16, or the sums
    /// of every part rounded to BF16.
    pub(super) fn faulty(&self) -> [[f32; 128]; 2] {
        use half::bf16;
        let round = |x: f64| f64::from(bf16::from_f64(x));
        let scores = self.scores();
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (mut mass, mut sum) = (0f64, [0f64; 128]);
        let mut parts = vec![(0f64, [0f64; 128]); PARTS];
        for (i, (s, v)) in scores.iter().zip(self.v.chunks_exact(128)).enumerate() {
            let w = (s - top).exp();
            let rounded = round(w);
            let part = &mut parts[i % PARTS];
            mass += rounded;
            part.0 += w;
            for j in 0..128 {
                let v = f64::from(v[j]);
                sum[j] += rounded * v;
                part.1[j] += w * v;
            }
        }
        let part_mass: f64 = parts.iter().map(|p| round(p.0)).sum();
        [
            sum.map(|s| bf16::from_f64(s / mass).to_f32()),
            std::array::from_fn(|j| {
                let sum: f64 = parts.iter().map(|p| round(p.1[j])).sum();
                bf16::from_f64(sum / part_mass).to_f32()
            }),
        ]
    }
}

/// The checked rows of an attention: three rows of every `step`th head. `found` gets each row's index, its
/// head and what it sees.
pub(super) fn checked(
    [q, k, v]: [&Array; 3],
    window: Option<i32>,
    step: usize,
    mut found: impl FnMut(i32, i32, Seen<'_>) -> crate::Result<()>,
) -> crate::Result<()> {
    use mlx_rs::ops::indexing::TryIndexOp as _;
    let (rows, keys) = (q.shape()[2], k.shape()[2]);
    if step == 0 || rows <= 0 || keys < rows {
        return Err(crate::Error::Msg(format!(
            "invalid decode sampling geometry: rows={rows}, keys={keys}, step={step}"
        )));
    }
    let checked: std::collections::BTreeSet<_> = [0, rows / 3, rows - 1].into();
    for group in 0..2 {
        let of = |a: &Array| to_f32_host(&a.try_index((0, group, .., ..))?);
        let (k, v) = (of(k)?, of(v)?);
        // The FP32 arrays behind them.
        mlx_rs::memory::clear_cache();
        for head in (16 * group..16 * (group + 1)).step_by(step) {
            for &row in &checked {
                let q = to_f32_host(&q.try_index((0, head, row, ..))?)?;
                let end = (keys - rows + row + 1) as usize;
                let first = window.map_or(0, |w| end.saturating_sub(w as usize));
                let seen = first * 128..end * 128;
                found(
                    head,
                    row,
                    Seen {
                        q: &q,
                        k: &k[seen.clone()],
                        v: &v[seen],
                        scale: super::packed::PROMPT_SCALE,
                    },
                )?;
            }
        }
    }
    Ok(())
}

/// The kernel's arithmetic on the host: FP32 throughout, and one rounding to BF16.
fn simulated(seen: &Seen<'_>) -> [f32; 128] {
    let mut parts = vec![(f32::NEG_INFINITY, 0f32, [0f32; 128]); PARTS];
    for (i, (k, v)) in seen
        .k
        .chunks_exact(128)
        .zip(seen.v.chunks_exact(128))
        .enumerate()
    {
        let mut dot = 0f32;
        for (q, k) in seen.q.chunks_exact(4).zip(k.chunks_exact(4)) {
            let first = q[0] * k[0];
            let lane = (1..4).fold(first, |sum, j| q[j].mul_add(k[j], sum));
            dot += lane;
        }
        let score = dot * seen.scale;
        let (peak, mass, sums) = &mut parts[i % PARTS];
        if score > *peak {
            let factor = (*peak - score).exp();
            *mass *= factor;
            sums.iter_mut().for_each(|s| *s *= factor);
            *peak = score;
        }
        let weight = (score - *peak).exp();
        *mass += weight;
        for (sum, v) in sums.iter_mut().zip(v) {
            *sum = weight.mul_add(*v, *sum);
        }
    }
    let peak = parts.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let (mut mass, mut sums) = (0f32, [0f32; 128]);
    for lane in 0..LANES {
        let (mut lane_mass, mut lane_sums) = (0f32, [0f32; 128]);
        for (own, m, s) in parts.iter().skip(lane).step_by(LANES) {
            let factor = (own - peak).exp();
            lane_mass = m.mul_add(factor, lane_mass);
            for (sum, s) in lane_sums.iter_mut().zip(s) {
                *sum = s.mul_add(factor, *sum);
            }
        }
        mass += lane_mass;
        for (sum, s) in sums.iter_mut().zip(lane_sums) {
            *sum += s;
        }
    }
    sums.map(|s| half::bf16::from_f32(s / mass).to_f32())
}

/// The limit accepts the kernel's arithmetic, simulated on the host, and refuses both faults, for flat and
/// for peaked weights.
#[test]
fn glimmer_steps_are_compared_with_fp64() -> crate::Result<()> {
    mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
        let normal = |shape: &[i32], seed, spread: f32| -> crate::Result<Array> {
            Ok(super::packed::seeded_normal(shape, seed)?
                .multiply(Array::from_f32(spread))?
                .as_dtype(Dtype::Bfloat16)?)
        };
        for (keys, window) in [
            (1, None),
            (16, None),
            (129, None),
            (1036, None),
            (2100, Some(2048)),
        ] {
            for spread in [1., 8.] {
                let q = normal(&[1, 32, 1, 128], 1, spread)?;
                let k = normal(&[1, 2, keys, 128], 2, 1.)?;
                let v = normal(&[1, 2, keys, 128], 3, 1.)?;
                let (mut own, mut faults) = (0f64, [0f64; 2]);
                let mut sampled = Vec::new();
                checked([&q, &k, &v], window, 8, |head, row, seen| {
                    let exact = seen.row(head, row);
                    own = own.max(exact.beyond(&simulated(&seen))?);
                    for (worst, faulty) in faults.iter_mut().zip(seen.faulty()) {
                        *worst = worst.max(exact.beyond(&faulty)?);
                    }
                    sampled.push((head, row));
                    Ok(())
                })?;
                assert!(!sampled.is_empty(), "no decode rows were sampled");
                println!(
                    "{keys} keys, queries times {spread} ({} sampled rows): {own:.3}, faults {faults:.1?}",
                    sampled.len()
                );
                assert!(own <= 1., "{keys} {spread}: {own}");
                // The weight of a lone key is one and its value is BF16 already.
                assert_eq!(faults.iter().all(|f| *f > 1.), keys > 1, "{keys} {spread}");
            }
        }
        Ok(())
    })
}

#[test]
fn glimmer_step_verifier_rejects_nonfinite_decode_outputs_and_operands() -> crate::Result<()> {
    mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
        let q = super::packed::seeded_normal(&[1, 32, 1, 128], 11)?.as_dtype(Dtype::Bfloat16)?;
        let k = super::packed::seeded_normal(&[1, 2, 16, 128], 12)?.as_dtype(Dtype::Bfloat16)?;
        let v = super::packed::seeded_normal(&[1, 2, 16, 128], 13)?.as_dtype(Dtype::Bfloat16)?;

        let mut verified = 0usize;
        checked([&q, &k, &v], None, 16, |head, row, seen| {
            let exact = seen.row(head, row);
            let mut out = simulated(&seen);
            assert!(exact.beyond(&out)? <= 1.);

            // One NaN, all-NaN row, +inf, and -inf fail with location.
            out[7] = f32::NAN;
            let err = exact.beyond(&out).unwrap_err().to_string();
            assert!(
                err.contains(&format!("head {head} row {row} col 7")),
                "{err}"
            );

            let err = exact.beyond(&[f32::NAN; 128]).unwrap_err().to_string();
            assert!(
                err.contains(&format!("head {head} row {row} col 0")),
                "{err}"
            );

            for bad in [f32::INFINITY, f32::NEG_INFINITY] {
                let mut inf_out = simulated(&seen);
                inf_out[12] = bad;
                let err = exact.beyond(&inf_out).unwrap_err().to_string();
                assert!(
                    err.contains(&format!("head {head} row {row} col 12")),
                    "{err}"
                );
            }

            // Nonfinite operand produces nonfinite FP64 reference/limit and fails with location.
            let mut bad_v = seen.v.to_vec();
            bad_v[5] = f32::NAN;
            let bad_seen = Seen {
                q: seen.q,
                k: seen.k,
                v: &bad_v,
                scale: seen.scale,
            };
            let bad_exact = bad_seen.row(head, row);
            let err = bad_exact.beyond(&simulated(&seen)).unwrap_err().to_string();
            assert!(
                err.contains(&format!("head {head} row {row} col 5")),
                "{err}"
            );

            verified += 1;
            Ok(())
        })?;
        assert_eq!(verified, 2);
        Ok(())
    })
}
