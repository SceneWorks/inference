//! Manual only: the attention that a prompt's pieces and decode steps take in the BF16 and INT4 builds, on
//! seeded values at the model's shapes and without model files. Its sums are compared with FP64 ones, for
//! flat and for peaked weights, under the limits of [`fp64_rows`] and [`super::step_limit`]. Both must refuse
//! weights and partial sums that are rounded to BF16, and where MLX's fused attention has such sums, it.
use super::packed::{beyond_fp64, fp64_rows, seeded_normal, Fp64Row, LONGEST, PROMPT_SCALE};
use super::step_limit;
use super::*;
use crate::{
    models::llama::glimmer_row_choice, primitives::kv_cache::glimmer_attention_probe::Piece,
};
use g::{
    int4::Execution::{W4A16, W4A8},
    source::{Kv, Mode},
};
use mlx_rs::memory::{clear_cache, get_active_memory, get_peak_memory, reset_peak_memory};

const WINDOW: i32 = g::SLIDING_WINDOW as i32;
/// `(rows, keys, sliding window)` over BF16 K/V.
const BF16_PIECES: [(i32, i32, bool); 7] = [
    (1, 129, false),
    (384, 512, false),
    (265, WINDOW - 1 + 265, true),
    (512, WINDOW - 1 + 512, true),
    (265, 17_161, false),
    (512, 17_408, false),
    (512, 17_161 + 512, false),
];
/// `(rows, keys)` over packed Q4 K/V. The longest context has a launch for each block of 32 rows.
const Q4_PIECES: [(i32, i32); 8] = [
    (1, 129),
    (24, 152),
    (384, 512),
    (512, 2560),
    (265, 17_161),
    (512, 17_408),
    (512, 17_161 + 512),
    (64, LONGEST),
];

/// The result of an attention, the median, least and most milliseconds of its evaluations, and the most
/// memory that one of them added.
type Timed = (Array, [f64; 3], usize);

/// Three evaluations of the attention of a piece now, and of the one before it. Their order alternates, so
/// a GPU that slows as it warms does not favour one of them.
fn timed(mut run: impl FnMut() -> crate::Result<Array>) -> crate::Result<[Timed; 2]> {
    let mut run = |now: bool| {
        let mut run = || -> crate::Result<Array> {
            let out = run()?;
            // The route is chosen while the graph is built.
            out.eval()?;
            Ok(out)
        };
        if now {
            run()
        } else {
            mlx_layers::glimmer_attention::by_tiles(run)
        }
    };
    let mut found = [Vec::new(), Vec::new()];
    let mut extra = [0; 2];
    // The first evaluation of each builds its kernels.
    let mut outs = [run(true)?, run(false)?];
    mlx_rs::transforms::eval(&outs)?;
    for i in [0, 1, 1, 0, 0, 1] {
        crate::primitives::synchronize_stream(&mlx_rs::Stream::task_local_or_default())?;
        clear_cache();
        let before = get_active_memory();
        reset_peak_memory();
        let start = std::time::Instant::now();
        let out = run(i == 0)?;
        out.eval()?;
        found[i].push(start.elapsed().as_secs_f64() * 1e3);
        extra[i] = extra[i].max(get_peak_memory().saturating_sub(before));
        outs[i] = out;
    }
    for times in &mut found {
        times.sort_by(f64::total_cmp);
    }
    let ([now, before], [a, b]) = (outs, found);
    Ok([
        (now, [a[1], a[0], a[2]], extra[0]),
        (before, [b[1], b[0], b[2]], extra[1]),
    ])
}

/// Whether MLX's fused attention over `rows` rows has reduced products here. Up to eight rows, and all rows
/// on older Macs, take other kernels.
fn reduced(rows: i32) -> bool {
    rows > 8 && app_build::accelerator()
}

/// Both faults of [`step_limit::Seen::faulty`] must be beyond the limits of `exact`, which has the rows that
/// [`step_limit::checked`] gives. One or a few keys have no rounding to show.
fn refuse_faults(
    name: &str,
    operands: [&Array; 3],
    window: Option<i32>,
    heads: usize,
    exact: &[Fp64Row],
) -> crate::Result<()> {
    let (mut rows, mut worst) = (exact.iter(), [0f64; 2]);
    let mut sampled = 0usize;
    step_limit::checked(operands, window, heads, |head, row, seen| {
        let exact = rows.next().ok_or_else(|| {
            crate::Error::Msg(format!(
                "{name}: missing required FP64 reference row for head {head} row {row}"
            ))
        })?;
        if (exact.head, exact.row) != (head, row) {
            return Err(crate::Error::Msg(format!(
                "{name}: expected reference row ({head}, {row}), found ({}, {})",
                exact.head, exact.row
            )));
        }
        for (worst, faulty) in worst.iter_mut().zip(seen.faulty()) {
            *worst = worst.max(exact.beyond(&faulty)?);
        }
        sampled += 1;
        Ok(())
    })?;
    if sampled == 0 || rows.next().is_some() {
        return Err(crate::Error::Msg(format!(
            "{name}: sampled {sampled} rows, mismatch with {} expected rows",
            exact.len()
        )));
    }
    println!(
        "Glimmer attention {name} ({sampled} sampled rows): BF16 weights {:.1} of the limit, BF16 partial sums {:.1}",
        worst[0], worst[1]
    );
    let keys = operands[1].shape()[2];
    assert!(
        keys < 16 || worst.iter().all(|w| *w > 1.),
        "{name}: the limit accepts BF16 rounding: {worst:?}"
    );
    Ok(())
}

/// One of this many heads is compared with FP64.
fn heads(keys: i32) -> usize {
    match keys {
        LONGEST.. => 16,
        16_384.. => 4,
        _ => 1,
    }
}

/// Print and judge one case. `fused` is MLX's own attention over the same operands, and `refuse` says that
/// the limit must refuse it.
fn report(
    name: &str,
    [now, before]: [&Timed; 2],
    fused: &Array,
    exact: &[Fp64Row],
    refuse: bool,
) -> crate::Result<()> {
    let refused = beyond_fp64(exact, fused)?;
    let (kernel, replaced) = (beyond_fp64(exact, &now.0)?, beyond_fp64(exact, &before.0)?);
    let ms = |t: &[f64; 3]| format!("{:.2} ms ({:.2} to {:.2})", t[0], t[1], t[2]);
    println!(
        "Glimmer attention {name}: {}, before {}; beyond FP64 {:.3} of the limit ({}), before \
         {:.3}, MLX's fused attention {:.3}; {:.1} MB beside the operands, before {:.1}",
        ms(&now.1),
        ms(&before.1),
        kernel.worst,
        kernel.summary(),
        replaced.worst,
        refused.worst,
        now.2 as f64 / 1e6,
        before.2 as f64 / 1e6
    );
    assert!(
        kernel.worst <= 1.,
        "{name}: {:.3} at {:?}",
        kernel.worst,
        kernel.worst_location
    );
    assert!(
        !refuse || refused.worst > 1.,
        "{name}: the comparison accepts MLX's sums: {:.3}",
        refused.worst
    );
    Ok(())
}

fn verify() -> crate::Result<()> {
    use mlx_layers::prompt_attention::count_launches;
    let mut seed = 1000;
    let mut normal = |shape: &[i32], spread| normal(&mut seed, shape, spread);
    let int4 = |activation, kv| Mode::Int4 { activation, kv };
    let modes = [
        Mode::Bf16,
        int4(W4A8, Kv::Bf16),
        int4(W4A16, Kv::Bf16),
        int4(W4A8, Kv::Int4),
        int4(W4A16, Kv::Int4),
    ];
    for ((rows, keys, local), spread) in both(BF16_PIECES) {
        let window = local.then_some(WINDOW);
        let q = normal(&[1, 32, rows, 128], spread)?;
        let (k, v) = (
            normal(&[1, 2, keys, 128], 1.)?,
            normal(&[1, 2, keys, 128], 1.)?,
        );
        let run = |mode, piece| {
            let kv = [&q, &k, &v];
            glimmer_row_choice::attend(mode, kv, window, PROMPT_SCALE, [piece, false])
        };
        let [now, before] = timed(|| run(Mode::Bf16, true))?;
        let bits = to_f32_host(&now.0)?;
        // The packed global layers of the last two builds never come here.
        for mode in &modes[..if local { 5 } else { 3 }] {
            let (out, launches) = count_launches(None, || run(*mode, true));
            assert!(launches > 0, "{mode:?} left the prompt kernel");
            assert_eq!(to_f32_host(&out?)?, bits, "{mode:?}");
        }
        let exact = fp64_rows(&q, &k, &v, window, heads(keys))?;
        let name = format!("BF16 K/V, {rows} rows of {keys} keys, queries times {spread}");
        report(&name, [&now, &before], &before.0, &exact, reduced(rows))?;
        refuse_faults(&name, [&q, &k, &v], window, heads(keys), &exact)?;
    }
    // A padded batch and a group keep MLX's attention.
    let q = normal(&[2, 32, 9, 128], 1.)?;
    let (k, v) = (normal(&[2, 2, 40, 128], 1.)?, normal(&[2, 2, 40, 128], 1.)?);
    let run = |piece| {
        count_launches(None, || {
            let kv = [&q, &k, &v];
            glimmer_row_choice::attend(Mode::Bf16, kv, None, PROMPT_SCALE, [piece, false])
        })
    };
    let ((inside, launches), (outside, _)) = (run(true), run(false));
    assert_eq!(launches, 0, "a batch took the prompt kernel");
    assert_eq!(to_f32_host(&inside?)?, to_f32_host(&outside?)?);

    for ((rows, keys), spread) in both(Q4_PIECES) {
        let piece = piece(&mut normal, rows, keys, spread)?;
        let name = format!("packed K/V, {rows} rows of {keys} keys, queries times {spread}");
        verify_packed_piece(&name, piece, [rows, keys])?;
    }
    let piece = odd_piece(&mut normal)?;
    verify_packed_piece("packed K/V with odd groups", piece, ODD)?;
    cancelled(&mut normal)
}

/// Every case with flat and with peaked weights. The longest context has flat ones only.
fn both<T: Copy + Keys, const N: usize>(cases: [T; N]) -> impl Iterator<Item = (T, f32)> {
    cases.into_iter().flat_map(|case| {
        [1., 8.]
            .into_iter()
            .filter(move |spread| *spread == 1. || case.keys() < LONGEST)
            .map(move |spread| (case, spread))
    })
}

trait Keys {
    fn keys(&self) -> i32;
}

impl Keys for (i32, i32) {
    fn keys(&self) -> i32 {
        self.1
    }
}

impl Keys for (i32, i32, bool) {
    fn keys(&self) -> i32 {
        self.1
    }
}

/// A piece of a prompt over packed K/V, `[rows, keys]`, and the same piece over unpacked ones.
fn verify_packed_piece(name: &str, mut piece: Piece, [rows, keys]: [i32; 2]) -> crate::Result<()> {
    use mlx_layers::prompt_attention::count_launches;
    let [now, before] = timed(|| piece.run())?;
    // The result, the parts of it that several launches join, and the cache's own rows. The longest
    // cache can be copied, so there the number is only printed.
    assert!(
        keys == LONGEST || now.2 <= 4 * now.0.nbytes() + (4 << 20),
        "{} bytes for {rows} rows of {keys} keys",
        now.2
    );
    let bits = to_f32_host(&now.0)?;
    // One launch, unless that would hold the GPU for long, and one for each block of rows.
    let blocks = (rows as u64).div_ceil(32);
    let all = (keys < LONGEST).then_some((usize::MAX, 1));
    for (pairs, expected) in all.into_iter().chain([(1, blocks)]) {
        let (out, launches) = count_launches(Some(pairs), || piece.run());
        assert_eq!(launches, expected, "{name}");
        assert_eq!(to_f32_host(&out?)?, bits, "{name} in {launches} launches");
    }
    let [q, k, v] = piece.operands()?;
    drop(piece);
    clear_cache();
    // The kernel unpacks to the values that the cache gives, and then does the same sums.
    let run = |piece| {
        let kv = [&q, &k, &v];
        glimmer_row_choice::attend(Mode::Bf16, kv, None, PROMPT_SCALE, [piece, false])
    };
    assert_eq!(to_f32_host(&run(true)?)?, bits, "{name} over unpacked K/V");
    let exact = fp64_rows(&q, &k, &v, None, heads(keys))?;
    report(name, [&now, &before], &run(false)?, &exact, reduced(rows))?;
    refuse_faults(name, [&q, &k, &v], None, heads(keys), &exact)?;
    clear_cache();
    Ok(())
}

/// The `[rows, keys]` of [`odd_piece`].
const ODD: [i32; 2] = [24, 152];

/// Packed K/V in which one in four groups of 32 elements is normal, and the others are zero, constant or
/// tiny. The scale of an all-zero group is the smallest FP16 subnormal.
fn odd_piece(normal: Normal<'_>) -> crate::Result<Piece> {
    let mut noise = |shape: &[i32]| {
        let x = normal(shape, 1.)?;
        if shape[1] == 32 {
            return Ok(x);
        }
        let mut host = to_f32_host(&x)?;
        for (i, group) in host.chunks_exact_mut(32).enumerate() {
            // Four groups a token. Every group of a token is another kind, and so is that of the next token.
            for x in group {
                *x = match (i / 4 + i) % 4 {
                    0 => *x,
                    1 => 0.,
                    2 => 0.75,
                    _ => *x * 1e-6,
                };
            }
        }
        Ok(Array::from_slice(&host, shape).as_dtype(Dtype::Bfloat16)?)
    };
    Piece::new(&mut noise, ODD[0], ODD[1], PROMPT_SCALE)
}

/// BF16 values of `[batch, heads, rows, 128]`, at most 65,536 rows at a time: a draw needs several times
/// the memory of its result.
fn normal(seed: &mut u64, shape: &[i32], spread: f32) -> crate::Result<Array> {
    const PART: i32 = 1 << 16;
    let mut parts = Vec::new();
    for first in (0..shape[2]).step_by(PART as usize) {
        *seed += 1;
        let part = [shape[0], shape[1], PART.min(shape[2] - first), shape[3]];
        let part = seeded_normal(&part, *seed)?
            .multiply(Array::from_f32(spread))?
            .as_dtype(Dtype::Bfloat16)?;
        part.eval()?;
        clear_cache();
        parts.push(part);
    }
    if parts.len() == 1 {
        return Ok(parts.remove(0));
    }
    let whole = concatenate_axis(&parts.iter().collect::<Vec<_>>(), 2)?;
    whole.eval()?;
    drop(parts);
    clear_cache();
    Ok(whole)
}

type Normal<'a> = &'a mut dyn FnMut(&[i32], f32) -> crate::Result<Array>;

/// Packed K/V, and queries of the given spread. Only queries have 32 heads.
fn piece(normal: Normal<'_>, rows: i32, keys: i32, spread: f32) -> crate::Result<Piece> {
    let mut noise = |shape: &[i32]| normal(shape, if shape[1] == 32 { spread } else { 1. });
    Piece::new(&mut noise, rows, keys, PROMPT_SCALE)
}

/// A piece that is cancelled between two launches, over either K/V, leaves the first one submitted. After a
/// wait the next piece has the bits that it has alone.
fn cancelled(normal: Normal<'_>) -> crate::Result<()> {
    use mlx_layers::{
        attention::{AttentionOp, AttnMask},
        prompt_attention::count_launches,
    };
    let mut piece = piece(normal, 96, 4096, 1.)?;
    let ([q, k, v], [_, codes, table]) = (piece.operands()?, piece.packed()?);
    for packed in [false, true] {
        let run = |allowed: usize| {
            let checks = std::cell::Cell::new(0);
            let check = || {
                checks.set(checks.get() + 1);
                match checks.get() <= allowed {
                    true => Ok(()),
                    false => Err("cancelled".into()),
                }
            };
            count_launches(Some(1), || {
                if packed {
                    AttentionOp::attend_prompt_q4(&q, [&codes, &table], PROMPT_SCALE, check)
                } else {
                    AttentionOp::attend_prompt(&q, &k, &v, PROMPT_SCALE, AttnMask::Causal, check)
                }
            })
        };
        let (alone, launches) = run(3);
        assert_eq!(launches, 3);
        let alone = to_f32_host(&alone?)?;
        for allowed in 0..3 {
            let (out, launches) = run(allowed);
            assert!(out.unwrap_err().to_string().contains("cancelled"));
            assert_eq!(launches, allowed as u64);
            crate::primitives::synchronize_stream(&mlx_rs::Stream::task_local_or_default())?;
            let what = format!("packed K/V {packed}, after {allowed} launches");
            assert_eq!(to_f32_host(&run(3).0?)?, alone, "{what}");
        }
    }
    Ok(())
}

/// A decode step that is cancelled at any of its checks, between two launches and between two layers, over
/// either K/V, leaves the work before it submitted. After the wait that ends its request the next step has
/// the bits that it has alone.
fn cancelled_steps(normal: Normal<'_>) -> crate::Result<()> {
    use crate::decode::cancel::cancelled_after;
    use crate::models::llama::PrefillPiece;
    use crate::primitives::{ContiguousKvCache, KvCache};
    const CACHED: i32 = 40;
    type Run<'a> = &'a dyn Fn(&mut [ContiguousKvCache]) -> crate::Result<Array>;
    let ids = |shape: &[i32]| {
        let ids: Vec<i32> = (0..shape.iter().product()).map(|i| i % 31).collect();
        Array::from_slice(&ids, shape)
    };
    for kv in [Kv::Bf16, Kv::Int4] {
        let mode = match kv {
            Kv::Bf16 => Mode::Bf16,
            _ => Mode::Int4 {
                activation: W4A8,
                kv,
            },
        };
        let mut noise = |shape: &[i32]| {
            let weight = normal(&[1, 1, shape[0], shape[1]], 0.1)?;
            Ok(weight.reshape(shape)?)
        };
        let (model, empty) = glimmer_row_choice::seeded_model(mode, &mut noise)?;
        let started = |sequences: usize| -> crate::Result<Vec<ContiguousKvCache>> {
            let _piece = PrefillPiece::begin();
            (0..sequences)
                .map(|_| {
                    let mut cache = empty();
                    let prompt = ids(&[1, CACHED]);
                    model.decode_logits(&prompt, &mut cache, 0)?.eval()?;
                    Ok(cache)
                })
                .collect()
        };
        let lone: Run<'_> = &|c| model.decode_logits_all(&ids(&[1, 1]), &mut c[0], CACHED);
        let block: Run<'_> = &|c| model.decode_logits_all(&ids(&[1, 4]), &mut c[0], CACHED);
        let group: Run<'_> = &|c| {
            let mut c: Vec<_> = c.iter_mut().map(|c| c as &mut dyn KvCache).collect();
            model.decode_logits_per_seq_dyn(&ids(&[2, 1]), &mut c, &[CACHED; 2])
        };
        // The checks of one sequence's rows in the attention of all four layers: one before each launch, and
        // every row has its own. Each of the two global layers has one more over packed K/V, before it
        // stores the new ones.
        let attention = |rows: usize| 4 * rows + if kv == Kv::Int4 { 2 } else { 0 };
        // A lone step and a block check before each layer too. The layers of a group do not.
        for (name, sequences, run, expected) in [
            ("a lone step", 1, lone, 4 + attention(1)),
            ("a block", 1, block, 4 + attention(4)),
            ("a group", 2, group, 2 * attention(1)),
        ] {
            let what = format!("{name} over {kv:?} K/V");
            let step = |checks: Option<usize>| -> crate::Result<_> {
                let mut caches = started(sequences)?;
                let mut run =
                    || mlx_layers::glimmer_attention::with_launch_pairs(1, || run(&mut caches));
                Ok(match checks {
                    Some(checks) => cancelled_after(checks, run),
                    None => (run(), false),
                })
            };
            let alone = to_f32_host(&step(None)?.0?)?;
            for checks in 0.. {
                let (out, cancelled) = step(Some(checks))?;
                if !cancelled {
                    assert_eq!(to_f32_host(&out?)?, alone, "{what}");
                    println!("Glimmer attention: {what} was cancelled at each of {checks} checks");
                    assert!(
                        checks == expected || !mlx_layers::glimmer_attention::available(),
                        "{what}: {checks} checks instead of {expected}"
                    );
                    break;
                }
                let ended = super::super::glimmer::settled(out.map(drop));
                assert!(ended.is_err(), "{what}, {checks} checks");
                let next = to_f32_host(&step(None)?.0?)?;
                assert_eq!(next, alone, "{what}, {checks} checks");
            }
        }
        clear_cache();
    }
    Ok(())
}

/// `(rows, keys, sliding window)` of the decode steps. The rows see their last keys only. Over packed K/V,
/// which only global layers have, those without a window run too.
const STEPS: [(i32, i32, bool); 11] = [
    (1, 1, false),
    (1, 16, false),
    (4, 129, false),
    (13, 13, false),
    (13, 1036, false),
    (13, 4108, false),
    (13, 17_161 + 13, false),
    (13, 40, true),
    (13, WINDOW + 5, true),
    (13, WINDOW + 300, true),
    (5, LONGEST, false),
];

/// The rows of a block, of a group and of lone steps have the same bits in every build, and their sums are
/// those of FP64. The limit refuses MLX's one-row attention from 4,096 keys on, where every Mac takes the
/// one with BF16 partial sums.
fn verify_steps() -> crate::Result<()> {
    use mlx_rs::ops::indexing::TryIndexOp as _;
    let mut seed = 5000;
    let mut normal = |shape: &[i32], spread| normal(&mut seed, shape, spread);
    let int4 = Mode::Int4 {
        activation: W4A8,
        kv: Kv::Int4,
    };
    for ((rows, keys, local), spread) in both(STEPS) {
        let window = local.then_some(WINDOW);
        let step = |mode, kv: [&Array; 3], by_row| {
            glimmer_row_choice::attend(mode, kv, window, PROMPT_SCALE, [false, by_row])
        };
        let q = normal(&[1, 32, rows, 128], spread)?;
        let (k, v) = (
            normal(&[1, 2, keys, 128], 1.)?,
            normal(&[1, 2, keys, 128], 1.)?,
        );
        // Row `row` as a step of its own.
        let cut = |row: i32| -> crate::Result<[Array; 3]> {
            let end = keys - rows + row + 1;
            Ok([
                q.try_index((.., .., row..row + 1, ..))?,
                k.try_index((.., .., ..end, ..))?,
                v.try_index((.., .., ..end, ..))?,
            ])
        };
        let name = format!(
            "steps over {} BF16 K/V, {rows} rows of {keys} keys, queries times {spread}",
            if local { "local" } else { "global" }
        );
        let [now, before] = timed(|| step(Mode::Bf16, [&q, &k, &v], true))?;
        let block = to_f32_host(&now.0)?;
        assert_eq!(
            to_f32_host(&step(int4, [&q, &k, &v], true)?)?,
            block,
            "{name}: the INT4 build"
        );
        for row in 0..rows {
            let alone = cut(row)?;
            for mode in [Mode::Bf16, int4] {
                let alone = step(mode, alone.each_ref(), false)?;
                same_row(&name, &now.0, row, &alone)?;
            }
        }
        let last = cut(rows - 1)?;
        let alone = timed(|| step(Mode::Bf16, last.each_ref(), false))?;
        println!(
            "Glimmer attention {name}: the last row alone {:.2} ms, before {:.2}",
            alone[0].1[0], alone[1].1[0]
        );
        let exact = step_rows([&q, &k, &v], window, heads(keys))?;
        let partial = keys >= 4096 && !local;
        report(&name, [&now, &before], &before.0, &exact, partial)?;
        refuse_faults(&name, [&q, &k, &v], window, heads(keys), &exact)?;
        clear_cache();
    }
    for ((rows, keys, _), spread) in both(STEPS).filter(|((_, _, local), _)| !local) {
        let name =
            format!("steps over packed K/V, {rows} rows of {keys} keys, queries times {spread}");
        let piece = piece(&mut normal, rows, keys, spread)?;
        verify_packed_steps(&name, piece, [rows, keys])?;
    }
    let piece = odd_piece(&mut normal)?;
    verify_packed_steps("steps over packed K/V with odd groups", piece, ODD)?;
    // Two sequences of equal length in one group.
    let q = normal(&[2, 32, 3, 128], 1.)?;
    let (k, v) = (
        normal(&[2, 2, 300, 128], 1.)?,
        normal(&[2, 2, 300, 128], 1.)?,
    );
    let run = |kv: [&Array; 3]| {
        glimmer_row_choice::attend(Mode::Bf16, kv, None, PROMPT_SCALE, [false, true])
    };
    let both = run([&q, &k, &v])?;
    for i in 0..2 {
        let of = |a: &Array| a.try_index((i..i + 1, .., .., ..));
        let alone = run([&of(&q)?, &of(&k)?, &of(&v)?])?;
        let grouped = to_f32_host(&of(&both)?)?;
        assert_eq!(to_f32_host(&alone)?, grouped, "sequence {i}");
    }
    cancelled_steps(&mut normal)
}

/// The rows of a block over packed K/V, `[rows, keys]`, together and alone.
fn verify_packed_steps(name: &str, mut piece: Piece, [rows, keys]: [i32; 2]) -> crate::Result<()> {
    let [now, before] = timed(|| piece.step(0..rows))?;
    for row in 0..rows {
        same_row(name, &now.0, row, &piece.step(row..row + 1)?)?;
    }
    let [q, k, v] = piece.operands()?;
    drop(piece);
    clear_cache();
    let exact = step_rows([&q, &k, &v], None, heads(keys))?;
    // What it replaced has FP32 sums too.
    report(name, [&now, &before], &before.0, &exact, false)?;
    refuse_faults(name, [&q, &k, &v], None, heads(keys), &exact)?;
    clear_cache();
    Ok(())
}

/// Row `row` of `block` has the bits of `alone`.
fn same_row(name: &str, block: &Array, row: i32, alone: &Array) -> crate::Result<()> {
    use mlx_rs::ops::indexing::TryIndexOp as _;
    let expected = to_f32_host(&block.try_index((.., .., row..row + 1, ..))?)?;
    assert_eq!(to_f32_host(alone)?, expected, "{name}: row {row} alone");
    Ok(())
}

/// The FP64 results of some rows of a step, with the limits of the step kernel.
fn step_rows(
    operands: [&Array; 3],
    window: Option<i32>,
    heads: usize,
) -> crate::Result<Vec<Fp64Row>> {
    let mut rows = Vec::new();
    step_limit::checked(operands, window, heads, |head, row, seen| {
        rows.push(seen.row(head, row));
        Ok(())
    })?;
    Ok(rows)
}

/// On every kernel path. It needs no files and less than 8 GB.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_attention_kernels() {
    const FQN: &str = "provider::glimmer_proof::attention::glimmer_attention_kernels";
    if !app_build::on_every_kernel_path(FQN, || {
        verify().unwrap();
        verify_steps().unwrap();
    }) {
        return;
    }
    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer_proof::attention::glimmer_attention_kernels"
    );
}
