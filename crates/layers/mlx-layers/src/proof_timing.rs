//! Timing arms for the explicit Glimmer MLX Q8 speed probe. Compiled only for model proofs and
//! inactive until [`run`]: without an arm every call here does what the product does.
use crate::{exec_policy, QuantizedLinear, Result};
use mlx_rs::Array;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

/// What follows a packed product or an attention tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum After {
    /// Submit and wait, as the product does.
    Wait,
    /// Submit without waiting.
    Submit,
    /// Leave the result lazy until the caller evaluates the step.
    Nothing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arm {
    pub after: After,
    /// Reuse each packed matrix's FP32 scales and biases instead of widening them in every call.
    pub keep_tables: bool,
    /// Evaluate the inputs and the output of each phase, so its time is its own.
    pub split: bool,
}

pub const PRODUCT: Arm = Arm {
    after: After::Wait,
    keep_tables: false,
    split: false,
};

/// One phase's calls, input rows and wall time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Phase {
    pub calls: u64,
    pub rows: u64,
    pub ns: u64,
}

#[derive(Debug, Default)]
pub struct Report {
    /// Synchronous waits after packed products and attention tiles.
    pub waits: u64,
    /// Empty unless the arm splits. `between` is what the phase inputs still had to compute.
    pub phases: BTreeMap<&'static str, Phase>,
}

type Tables = HashMap<usize, (Array, Array)>;
thread_local! {
    static ACTIVE: RefCell<Option<(Arm, Report)>> = const { RefCell::new(None) };
    static TABLES: RefCell<Tables> = RefCell::new(HashMap::new());
}

/// Run `f` under `arm`. The arm ends with `f`, also when it panics.
pub fn run<R>(arm: Arm, f: impl FnOnce() -> R) -> (R, Report) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            ACTIVE.take();
        }
    }
    let clear = Clear;
    assert!(ACTIVE.replace(Some((arm, Report::default()))).is_none());
    let out = f();
    let report = ACTIVE.take().unwrap().1;
    drop(clear);
    (out, report)
}

/// Drop every table kept by a `keep_tables` arm.
pub fn clear_tables() {
    TABLES.with_borrow_mut(HashMap::clear);
}

fn arm() -> Arm {
    ACTIVE.with_borrow(|a| a.as_ref().map_or(PRODUCT, |(arm, _)| *arm))
}

fn elapsed(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap()
}

/// `q`'s FP32 scales and biases. A kept pair is keyed by `q`'s address, which is stable for a
/// loaded model's own projections; the probe refuses adapters, whose projections are temporary.
pub(crate) fn tables(
    q: &QuantizedLinear,
    widen: impl FnOnce() -> Result<(Array, Array)>,
) -> Result<(Array, Array)> {
    if !arm().keep_tables {
        return widen();
    }
    let key = std::ptr::from_ref(q) as usize;
    if let Some((scales, biases)) =
        TABLES.with_borrow(|t| t.get(&key).map(|(s, b)| (s.clone(), b.clone())))
    {
        return Ok((scales, biases));
    }
    let (scales, biases) = widen()?;
    exec_policy::materialize_all([&scales, &biases])?;
    TABLES.with_borrow_mut(|t| t.insert(key, (scales.clone(), biases.clone())));
    Ok((scales, biases))
}

/// The product's synchronous evaluation, or what the arm does instead.
pub(crate) fn finish(out: &Array) -> Result<()> {
    match arm().after {
        After::Wait => {
            ACTIVE.with_borrow_mut(|a| {
                if let Some((_, report)) = a {
                    report.waits += 1;
                }
            });
            exec_policy::materialize(out)
        }
        After::Submit => exec_policy::async_eval([out]),
        After::Nothing => Ok(()),
    }
}

/// Time `f` as `name` under a splitting arm. Phases never nest.
pub fn phase(
    name: &'static str,
    rows: i32,
    inputs: &[&Array],
    f: impl FnOnce() -> Result<Array>,
) -> Result<Array> {
    if !arm().split {
        return f();
    }
    let start = Instant::now();
    exec_policy::materialize_all(inputs.iter().copied())?;
    let between = elapsed(start);
    let start = Instant::now();
    let out = f()?;
    exec_policy::materialize(&out)?;
    let own = elapsed(start);
    ACTIVE.with_borrow_mut(|a| {
        let phases = &mut a.as_mut().unwrap().1.phases;
        for (name, ns) in [("between", between), (name, own)] {
            let p = phases.entry(name).or_default();
            p.calls += 1;
            p.rows += u64::try_from(rows).unwrap();
            p.ns += ns;
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use mlx_rs::{with_new_default_stream, Dtype, Stream};

    #[test]
    fn arms_change_only_waits_and_tables() -> Result<()> {
        with_new_default_stream(Stream::cpu(), || {
            let (n, k) = (8, 512);
            let words: Vec<u32> = (0..n * k / 4)
                .map(|i| (i as u32).wrapping_mul(0x0101_0307))
                .collect();
            let table = |scale: f32| -> Vec<bf16> {
                (0..n * k / crate::glimmer_q8::GROUP_SIZE)
                    .map(|i| bf16::from_f32(scale * (1. + i as f32 / 64.)))
                    .collect()
            };
            let shape = [n, k / crate::glimmer_q8::GROUP_SIZE];
            let q = QuantizedLinear::from_stored(
                Array::from_slice(&words, &[n, k / 4]),
                Array::from_slice(&table(0.01), &shape),
                Array::from_slice(&table(-1.), &shape),
                crate::glimmer_q8::GROUP_SIZE,
                8,
                None,
                Dtype::Bfloat16,
            )?;
            let x: Vec<bf16> = (0..2 * k)
                .map(|i| bf16::from_f32((i % 17) as f32 - 8.))
                .collect();
            let x = Array::from_slice(&x, &[1, 2, k]);
            let q = crate::Projection::Quantized(q);
            let product = || -> Result<Vec<f32>> {
                let y = crate::glimmer_q8::decoder_projection(&q, &x, true)?
                    .as_dtype(Dtype::Float32)?;
                y.eval()?;
                Ok(y.as_slice::<f32>().to_vec())
            };
            let expected = product()?;
            assert!(expected.iter().any(|&v| v != 0.));
            for after in [After::Wait, After::Submit, After::Nothing] {
                for keep_tables in [false, true] {
                    for split in [false, true] {
                        let (y, report) = run(
                            Arm {
                                after,
                                keep_tables,
                                split,
                            },
                            product,
                        );
                        assert_eq!(y?, expected);
                        clear_tables();
                        assert_eq!(report.waits, u64::from(after == After::Wait));
                        let phases: Vec<_> = report
                            .phases
                            .iter()
                            .map(|(n, p)| (*n, p.calls, p.rows))
                            .collect();
                        assert_eq!(
                            phases,
                            if split {
                                vec![("between", 1, 2), ("packed", 1, 2)]
                            } else {
                                vec![]
                            }
                        );
                    }
                }
            }
            assert!(ACTIVE.with_borrow(Option::is_none));
            Ok(())
        })
    }
}
