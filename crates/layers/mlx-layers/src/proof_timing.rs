//! Timing arms for one piece of a Glimmer MLX Q8 prompt (SW-7690). This branch only measures and is not
//! for merging. Without [`run`] every call here does what the product does.
use crate::{
    exec_policy::{self, Unfinished},
    QuantizedLinear, Result,
};
use mlx_rs::Array;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arm {
    /// How many packed products may be unfinished while the next one is built. `None` waits for each,
    /// as the product does.
    pub ahead: Option<usize>,
    /// Keep each packed matrix's FP32 scales and biases instead of widening them for every piece.
    pub keep_tables: bool,
    /// Evaluate the inputs and the output of each phase, so its time is its own.
    pub split: bool,
}

/// Wall and GPU nanoseconds of a phase's own work, and of what its inputs still had to compute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Phase {
    pub calls: u64,
    pub before: [u64; 2],
    pub own: [u64; 2],
}

pub type Phases = BTreeMap<&'static str, Phase>;
type Pair = [Array; 2];

struct Active {
    arm: Arm,
    /// Nanoseconds in which the GPU was busy so far.
    gpu: fn() -> u64,
    unfinished: Unfinished,
    phases: Phases,
}

thread_local! {
    static ACTIVE: RefCell<Option<Active>> = const { RefCell::new(None) };
    static TABLES: RefCell<HashMap<usize, Pair>> = RefCell::new(HashMap::new());
}

/// Run `f` under `arm`. The arm ends with `f`, also when it panics. The caller evaluates the result.
pub fn run<R>(arm: Arm, gpu: fn() -> u64, f: impl FnOnce() -> R) -> (R, Phases) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            ACTIVE.take();
        }
    }
    let _clear = Clear;
    let active = Active {
        arm,
        gpu,
        unfinished: Unfinished::new(arm.ahead.unwrap_or(0)),
        phases: Phases::new(),
    };
    assert!(ACTIVE.replace(Some(active)).is_none());
    let out = f();
    let phases = ACTIVE.take().unwrap().phases;
    (out, phases)
}

/// Drop every table that an arm kept.
pub fn clear_tables() {
    TABLES.with_borrow_mut(HashMap::clear);
}

fn arm() -> Arm {
    ACTIVE.with_borrow(|a| a.as_ref().map(|a| a.arm).unwrap_or_default())
}

/// `q`'s FP32 scales and biases. A kept pair is keyed by `q`'s address, which is stable for a loaded
/// model's own projections. The probe loads no adapter, whose projections are temporary.
pub(crate) fn tables(q: &QuantizedLinear, widen: impl FnOnce() -> Result<Pair>) -> Result<Pair> {
    if !arm().keep_tables {
        return phase("widen", &[&q.scales, &q.biases], widen);
    }
    let key = std::ptr::from_ref(q) as usize;
    if let Some(pair) = TABLES.with_borrow(|t| t.get(&key).cloned()) {
        return Ok(pair);
    }
    let pair = widen()?;
    exec_policy::materialize_all(&pair)?;
    TABLES.with_borrow_mut(|t| t.insert(key, pair.clone()));
    Ok(pair)
}

/// The wait after a packed product, or what the arm does instead.
pub(crate) fn finish(out: &Array) -> Result<()> {
    ACTIVE.with_borrow_mut(|a| match a {
        Some(a) if a.arm.ahead.is_some() => a.unfinished.submit([out], out),
        _ => exec_policy::materialize(out),
    })
}

/// The name of a product with `outputs` outputs.
pub(crate) fn product(packed: bool, outputs: i32, inputs: i32) -> &'static str {
    match (packed, outputs, inputs) {
        (true, 202_048, _) => "head",
        (true, 19_968, _) => "mlp gate, up",
        (true, 4096, _) => "q, gate",
        (true, 256, _) => "k, v",
        (false, 6656, 4096) => "o",
        (false, 6656, 19_968) => "down",
        _ => "other product",
    }
}

/// Time `f` as `name` under a splitting arm. Phases never nest.
pub fn phase<T: AsArrays>(
    name: &'static str,
    inputs: &[&Array],
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let Some(gpu) = ACTIVE.with_borrow(|a| a.as_ref().filter(|a| a.arm.split).map(|a| a.gpu))
    else {
        return f();
    };
    let clock = || -> (Instant, u64) {
        let busy = gpu();
        (Instant::now(), busy)
    };
    let since = |(start, busy): (Instant, u64)| -> [u64; 2] {
        let wall = u64::try_from(start.elapsed().as_nanos()).unwrap();
        [wall, gpu() - busy]
    };
    let from = clock();
    exec_policy::materialize_all(inputs.iter().copied())?;
    let before = since(from);
    let from = clock();
    let out = f()?;
    exec_policy::materialize_all(out.arrays())?;
    let own = since(from);
    ACTIVE.with_borrow_mut(|a| {
        let p = a.as_mut().unwrap().phases.entry(name).or_default();
        p.calls += 1;
        for (sum, new) in [(&mut p.before, before), (&mut p.own, own)] {
            sum[0] += new[0];
            sum[1] += new[1];
        }
    });
    Ok(out)
}

pub trait AsArrays {
    fn arrays(&self) -> &[Array];
}
impl AsArrays for Array {
    fn arrays(&self) -> &[Array] {
        std::slice::from_ref(self)
    }
}
impl AsArrays for Pair {
    fn arrays(&self) -> &[Array] {
        self
    }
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
            let shape = [n, k / crate::glimmer_q8::GROUP_SIZE];
            let table = |scale: f32| {
                let values: Vec<_> = (0..shape[0] * shape[1])
                    .map(|i| bf16::from_f32(scale * (1. + i as f32 / 64.)))
                    .collect();
                Array::from_slice(&values, &shape)
            };
            let q = QuantizedLinear::from_stored(
                Array::from_slice(&words, &[n, k / 4]),
                table(0.01),
                table(-1.),
                crate::glimmer_q8::GROUP_SIZE,
                8,
                None,
                Dtype::Bfloat16,
            )?;
            let q = crate::Projection::Quantized(q);
            let x: Vec<bf16> = (0..2 * k)
                .map(|i| bf16::from_f32((i % 17) as f32 - 8.))
                .collect();
            let x = Array::from_slice(&x, &[1, 2, k]);
            let product = || -> Result<Vec<f32>> {
                let y = crate::glimmer_q8::prefill_projection(&q, &x)?.as_dtype(Dtype::Float32)?;
                y.eval()?;
                Ok(y.as_slice::<f32>().to_vec())
            };
            let expected = product()?;
            assert!(expected.iter().any(|&v| v != 0.));
            for ahead in [None, Some(1), Some(1000)] {
                for keep_tables in [false, true] {
                    for split in [false, true] {
                        let arm = Arm {
                            ahead,
                            keep_tables,
                            split,
                        };
                        let (y, phases) = run(arm, || 0, product);
                        assert_eq!(y?, expected, "{arm:?}");
                        assert_eq!(TABLES.with_borrow(HashMap::len), usize::from(keep_tables));
                        clear_tables();
                        let calls: Vec<_> = phases.iter().map(|(n, p)| (*n, p.calls)).collect();
                        let expected = match (split, keep_tables) {
                            (false, _) => vec![],
                            (true, false) => vec![("other product", 1), ("widen", 1)],
                            (true, true) => vec![("other product", 1)],
                        };
                        assert_eq!(calls, expected, "{arm:?}");
                    }
                }
            }
            assert!(ACTIVE.with_borrow(Option::is_none));
            Ok(())
        })
    }
}
