//! The draft's operations between its matrix products: norms, SiLU, convolutions and attention.
//! Each is computed again from its own BF16 inputs in FP64 and rounded once.
use super::*;
use crate::primitives::attention::AttnMask;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Step {
    /// `x · w / sqrt(mean(x²) + eps)`.
    Norm(f32),
    /// `silu(gate)`, which the reference also rounds to BF16, times `up`.
    Silu,
    /// Stage 0 or 1 of the two-tap convolution of the rows.
    Convolve(usize),
    /// `softmax(q · kᵀ / sqrt(d) + mask) · v`.
    Attention,
}

impl Step {
    fn suffix(self) -> &'static str {
        match self {
            Self::Norm(_) => "norm",
            Self::Silu => "silu",
            Self::Convolve(_) => "conv",
            Self::Attention => "attention",
        }
    }
}

struct Seen {
    step: Step,
    inputs: Vec<Array>,
    y: Array,
    ran: i32,
    rows: usize,
}
thread_local! {static STEPS:RefCell<Option<Vec<Seen>>>=const{RefCell::new(None)};}

pub(crate) fn step(step: Step, inputs: &[&Array], y: &Array) {
    STEPS.with_borrow_mut(|seen| {
        let Some(seen) = seen else { return };
        assert!(inputs
            .iter()
            .chain([&y])
            .all(|a| a.dtype() == Dtype::Bfloat16));
        let mut inputs: Vec<_> = inputs.iter().map(|&a| a.clone()).collect();
        let (mut y, ran) = (
            y.clone(),
            y.shape()[if matches!(step, Step::Attention) {
                2
            } else {
                1
            }],
        );
        let mut rows = ran as usize;
        if matches!(step, Step::Norm(_)) {
            // Only the context has more rows than are compared.
            let at = compared(ran);
            rows = at.len();
            let at = Array::from_slice(&at, &[rows as i32]);
            for a in [&mut inputs[0], &mut y] {
                *a = a.take_axis(&at, 1).unwrap();
            }
        }
        seen.push(Seen {
            step,
            inputs,
            y,
            ran,
            rows,
        });
    });
}

pub(crate) fn convolved(stage: usize, inputs: [&Array; 3], y: &Array) {
    step(Step::Convolve(stage), &inputs, y);
}

pub(crate) fn attended([q, k, v]: [&Array; 3], mask: AttnMask<'_>, y: &Array) {
    match mask {
        AttnMask::None => step(Step::Attention, &[q, k, v], y),
        AttnMask::Additive(mask) => step(Step::Attention, &[q, k, v, mask], y),
        _ => panic!("expected a block draft mask"),
    }
}

pub(super) fn begin() {
    assert!(STEPS.replace(Some(Vec::new())).is_none());
}

pub(super) fn finish(case: &str) -> Vec<Value> {
    let (seen, names) = (STEPS.take().unwrap(), record::steps());
    assert_eq!(seen.len(), names.len());
    let mut out = Vec::new();
    for (name, seen) in names.iter().zip(seen) {
        assert!(name.ends_with(seen.step.suffix()), "{name} {:?}", seen.step);
        materialize_all(seen.inputs.iter().chain([&seen.y])).unwrap();
        let row = compare(case, name, &seen);
        crate::provider::glimmer_proof::record::speed::publish("step", &row);
        out.push(row);
    }
    out
}

/// A step against its exact value: as MLX computed it, computed plainly in FP32 on the CPU, and
/// the exact value rounded once.
fn compare(case: &str, name: &str, seen: &Seen) -> Value {
    let want = in_f64(seen.step, &seen.inputs);
    let y: Vec<f32> = host(&seen.y);
    let fp32: Vec<f64> = in_f32(seen.step, &seen.inputs)
        .into_iter()
        .map(f64::from)
        .collect();
    let lines = [
        ("mlx", line(&y, &want)),
        ("fp32", line(&once(&fp32), &want)),
        ("once", line(&once(&want), &want)),
    ];
    record::product(
        (case, name),
        [seen.ran as usize, seen.rows, y.len()],
        &lines,
    )
}

macro_rules! compute {
    ($name:ident, $t:ty) => {
        /// The step's values before their last rounding, in the order of its output.
        fn $name(step: Step, inputs: &[Array]) -> Vec<$t> {
            let read: Vec<Vec<$t>> = inputs.iter().map(host::<$t>).collect();
            match step {
                Step::Norm(eps) => {
                    let w = &read[1];
                    let row = |x: &[$t]| {
                        let squares: $t = x.iter().map(|v| v * v).sum();
                        let by = 1.0 / (squares / w.len() as $t + <$t>::from(eps)).sqrt();
                        let scaled = x.iter().zip(w).map(|(x, w)| x * by * w);
                        scaled.collect::<Vec<_>>()
                    };
                    read[0].chunks_exact(w.len()).flat_map(row).collect()
                }
                Step::Silu => {
                    let one = |(&gate, &up): (&$t, &$t)| {
                        let silu = f64::from(gate / (1.0 + (-gate).exp()));
                        <$t>::from(half::bf16::from_f64(silu).to_f32()) * up
                    };
                    read[0].iter().zip(&read[1]).map(one).collect()
                }
                Step::Convolve(stage) => {
                    let [x, taps, base] = [0, 1, 2].map(|i| &read[i]);
                    let (rows, width) = (inputs[0].shape()[1] as usize, base.len() / 4);
                    let groups = taps.len() / (4 * rows);
                    let size = width / groups;
                    let term = |t: usize, c: usize, tap: usize| {
                        let dynamic = taps[((t * 2 + stage) * 2 + tap) * groups + c / size];
                        (base[(stage * 2 + tap) * width + c] + dynamic) * x[(t - tap) * width + c]
                    };
                    (0..rows * width)
                        .map(|i| (i / width, i % width))
                        .map(|(t, c)| (0..=t.min(1)).map(|tap| term(t, c, tap)).sum())
                        .collect()
                }
                Step::Attention => {
                    let cpu = mlx_rs::Stream::cpu();
                    let (q, k) = (inputs[0].shape(), inputs[1].shape());
                    let (heads, kv, dim) = (q[1], k[1], q[3]);
                    let (keys, width) = (k[2] as usize, dim as usize);
                    let head = |i: usize, at: i32| {
                        let one = Array::from_slice(&[at], &[1]);
                        let one = inputs[i].take_axis_device(&one, 1, &cpu).unwrap();
                        one.reshape_device(&[-1, dim], &cpu).unwrap()
                    };
                    let mut out = Vec::new();
                    for h in 0..heads {
                        // The query heads of one key/value head are neighbours.
                        let shared = h * kv / heads;
                        let scores = cpu_product::<$t>(&head(0, h), &head(1, shared));
                        let v = &read[2][shared as usize * keys * width..][..keys * width];
                        for (t, scores) in scores.chunks_exact(keys).enumerate() {
                            let by = 1.0 / (dim as $t).sqrt();
                            let mut p: Vec<$t> = scores.iter().map(|s| s * by).collect();
                            if let Some(mask) = read.get(3) {
                                for (s, m) in p.iter_mut().zip(&mask[t * keys..]) {
                                    *s += m;
                                }
                            }
                            let top = p.iter().copied().fold(<$t>::NEG_INFINITY, <$t>::max);
                            for s in &mut p {
                                *s = (*s - top).exp();
                            }
                            let sum: $t = p.iter().sum();
                            let mut row: Vec<$t> = vec![0.0; width];
                            for (p, v) in p.iter().zip(v.chunks_exact(width)) {
                                for (y, v) in row.iter_mut().zip(v) {
                                    *y += p / sum * v;
                                }
                            }
                            out.extend(row);
                        }
                    }
                    out
                }
            }
        }
    };
}
compute!(in_f32, f32);
compute!(in_f64, f64);

/// Values small enough to check by hand, and a wrong value in each step's place.
#[test]
fn a_step_is_compared_with_its_exact_value() {
    let bf16 = |v: &[f32], shape: &[i32]| {
        let a = Array::from_slice(v, shape);
        a.as_dtype_device(Dtype::Bfloat16, mlx_rs::Stream::cpu())
            .unwrap()
    };
    let near = |got: &[f64], want: &[f64]| {
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12),
            "{got:?}"
        );
    };
    // The mean of 1 and 49 is 25.
    let norm = [bf16(&[1., 7.], &[1, 1, 2]), bf16(&[10., 5.], &[2])];
    near(&in_f64(Step::Norm(0.), &norm), &[2., 7.]);
    // silu(1) is 0.731..., and the nearest BF16 number is 0.73046875.
    let silu = [bf16(&[1., 0.], &[1, 1, 2]), bf16(&[3., 9.], &[1, 1, 2])];
    near(&in_f64(Step::Silu, &silu), &[2.19140625, 0.]);
    // Two rows of two channels in one group. Stage 1 reads the second half of both kernels.
    let conv = [
        bf16(&[1., 2., 3., 4.], &[1, 2, 2]),
        bf16(&[9., 9., 1., 2., 9., 9., 3., 4.], &[1, 2, 2, 2, 1]),
        bf16(&[9., 9., 9., 9., 0., 1., 0., 2.], &[2, 2, 2]),
    ];
    // Row 1 is (0 + 3, 1 + 3) · (3, 4) + (0 + 4, 2 + 4) · (1, 2).
    near(&in_f64(Step::Convolve(1), &conv), &[1., 4., 13., 28.]);
    // Two query heads share one key/value head of four channels, so scores are halved.
    let two = 2. * 3f64.ln() as f32;
    let q = bf16(&[0., 0., 0., 0., 1., 0., 0., 0.], &[1, 2, 1, 4]);
    let k = bf16(&[two, 0., 0., 0., 0., 0., 0., 0.], &[1, 1, 2, 4]);
    let v = bf16(&[8., 0., 0., 4., 0., 8., 0., 4.], &[1, 1, 2, 4]);
    let p = 1. / (1. + (-f64::from(half::bf16::from_f32(two).to_f32()) / 2.).exp());
    let open = [q.clone(), k.clone(), v.clone()];
    let want = [4., 4., 0., 4., 8. * p, 8. * (1. - p), 0., 4.];
    near(&in_f64(Step::Attention, &open), &want);
    // The mask hides the first key.
    let hidden = [q, k, v, bf16(&[-1e9, 0.], &[1, 1, 1, 2])];
    near(
        &in_f64(Step::Attention, &hidden),
        &[0., 8., 0., 4.].repeat(2),
    );

    // The mean square is 4, so every step is exact and the values are 10 and -5.
    let seen = |y: &[f32]| Seen {
        step: Step::Norm(0.),
        inputs: vec![bf16(&[2., -2.], &[1, 1, 2]), bf16(&[10., 5.], &[2])],
        y: bf16(y, &[1, 1, 2]),
        ran: 1,
        rows: 1,
    };
    let row = compare("short", "final_norm", &seen(&[10., -4.]));
    assert_eq!(
        row["lines"]["mlx"],
        json!({"other":1,"squares":1.0,"sum":1.0})
    );
    let row = compare("short", "final_norm", &seen(&[10., -5.]));
    assert_eq!(
        row["lines"]["mlx"],
        json!({"other":0,"squares":0.0,"sum":0.0})
    );
}

/// `run` does the steps of a draft of `layers` layers in the declared order. On the CPU its norms and
/// SiLU round once. MLX's CPU attention rounds its scores and the CPU convolution every term, and
/// both must show.
pub(crate) fn check_on_the_cpu(layers: usize, run: impl FnOnce()) {
    begin();
    run();
    let seen = STEPS.take().unwrap();
    let of_layer = |n: &String| n.strip_prefix("layer").map(|n| n.as_bytes()[0] - b'0');
    let mut names = record::steps();
    names.retain(|n| of_layer(n).is_none_or(|i| usize::from(i) < layers));
    assert_eq!(seen.len(), names.len());
    let error = |name: &str, seen: &Seen, line: &str| {
        let row = compare("short", name, seen);
        let squares = |line: &str| row["lines"][line]["squares"].as_f64().unwrap();
        (squares(line) / squares("once")).sqrt()
    };
    for (name, mut seen) in names.iter().zip(seen) {
        assert!(name.ends_with(seen.step.suffix()), "{name} {:?}", seen.step);
        let once = matches!(seen.step, Step::Norm(_) | Step::Silu);
        assert_eq!(error(name, &seen, "mlx") < 1.01, once, "{name}");
        assert!(error(name, &seen, "fp32") < 1.01, "{name}");
        if matches!(seen.step, Step::Attention) {
            // MLX's own attention in FP32, rounded once.
            let wide = |i: usize| seen.inputs[i].as_dtype(Dtype::Float32).unwrap();
            let (q, k, v) = (wide(0), wide(1), wide(2));
            let scale = (q.shape()[3] as f32).powf(-0.5);
            let y = crate::primitives::attention::sdpa(&q, &k, &v, scale, AttnMask::None);
            seen.y = y.unwrap().as_dtype(Dtype::Bfloat16).unwrap();
            assert!(error(name, &seen, "mlx") < 1.01, "{name}");
        }
    }
}
