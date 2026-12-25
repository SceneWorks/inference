//! Manual only: the attention that a prompt's pieces take in the BF16 and INT4 builds, on seeded values at
//! the model's shapes and without model files. Its sums are compared with FP64 ones under the limit of
//! [`fp64_rows`], which MLX's fused attention over the same operands must fail on an M5.
use super::packed::{beyond_fp64, fp64_rows, seeded_normal, LONGEST, PROMPT_SCALE};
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
const BF16_PIECES: [(i32, i32, bool); 6] = [
    (1, 129, false),
    (384, 512, false),
    (265, WINDOW - 1 + 265, true),
    (512, WINDOW - 1 + 512, true),
    (265, 17_161, false),
    (512, 17_408, false),
];
/// `(rows, keys)` over packed Q4 K/V. The longest context has a launch for each block of 32 rows.
const Q4_PIECES: [(i32, i32); 7] = [
    (1, 129),
    (24, 152),
    (384, 512),
    (512, 2560),
    (265, 17_161),
    (512, 17_408),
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

/// Print and judge one case. `fused` is MLX's own attention over the same operands.
fn report(
    name: &str,
    [now, before]: [&Timed; 2],
    fused: &Array,
    exact: &[super::packed::Fp64Row],
) -> crate::Result<()> {
    let refused = beyond_fp64(exact, fused)?;
    let (kernel, replaced) = (beyond_fp64(exact, &now.0)?, beyond_fp64(exact, &before.0)?);
    let ms = |t: &[f64; 3]| format!("{:.2} ms ({:.2} to {:.2})", t[0], t[1], t[2]);
    println!(
        "Glimmer attention {name}: {}, before {}; beyond FP64 {kernel:.3} of the limit, before \
         {replaced:.3}, MLX's fused attention {refused:.3}; {:.1} MB beside the operands, before {:.1}",
        ms(&now.1),
        ms(&before.1),
        now.2 as f64 / 1e6,
        before.2 as f64 / 1e6
    );
    assert!(kernel <= 1., "{name}: {kernel}");
    // Up to eight rows, and all rows on older Macs, take kernels without the reduced products.
    if fused.shape()[2] > 8 && app_build::accelerator() {
        assert!(
            refused > 1.,
            "{name}: the comparison accepts reduced products: {refused}"
        );
    }
    Ok(())
}

fn verify() -> crate::Result<()> {
    use mlx_layers::prompt_attention::count_launches;
    let mut seed = 1000;
    let mut normal = |shape: &[i32]| -> crate::Result<Array> {
        seed += 1;
        let a = seeded_normal(shape, seed)?.as_dtype(Dtype::Bfloat16)?;
        a.eval()?;
        clear_cache();
        Ok(a)
    };
    let int4 = |activation, kv| Mode::Int4 { activation, kv };
    let modes = [
        Mode::Bf16,
        int4(W4A8, Kv::Bf16),
        int4(W4A16, Kv::Bf16),
        int4(W4A8, Kv::Int4),
        int4(W4A16, Kv::Int4),
    ];
    for (rows, keys, local) in BF16_PIECES {
        let window = local.then_some(WINDOW);
        let q = normal(&[1, 32, rows, 128])?;
        let (k, v) = (normal(&[1, 2, keys, 128])?, normal(&[1, 2, keys, 128])?);
        let run = |mode, piece| {
            glimmer_row_choice::attend(mode, [&q, &k, &v], window, PROMPT_SCALE, piece)
        };
        let [now, before] = timed(|| run(Mode::Bf16, true))?;
        let bits = to_f32_host(&now.0)?;
        // The packed global layers of the last two builds never come here.
        for mode in &modes[..if local { 5 } else { 3 }] {
            let (out, launches) = count_launches(None, || run(*mode, true));
            assert!(launches > 0, "{mode:?} left the prompt kernel");
            assert_eq!(to_f32_host(&out?)?, bits, "{mode:?}");
        }
        let exact = fp64_rows(&q, &k, &v, window, 1)?;
        let name = format!("BF16 K/V, {rows} rows of {keys} keys");
        report(&name, [&now, &before], &before.0, &exact)?;
    }
    // A padded batch and a group keep MLX's attention.
    let q = normal(&[2, 32, 9, 128])?;
    let (k, v) = (normal(&[2, 2, 40, 128])?, normal(&[2, 2, 40, 128])?);
    let run = |piece| {
        count_launches(None, || {
            glimmer_row_choice::attend(Mode::Bf16, [&q, &k, &v], None, PROMPT_SCALE, piece)
        })
    };
    let ((inside, launches), (outside, _)) = (run(true), run(false));
    assert_eq!(launches, 0, "a batch took the prompt kernel");
    assert_eq!(to_f32_host(&inside?)?, to_f32_host(&outside?)?);

    for (rows, keys) in Q4_PIECES {
        let mut piece = Piece::new(&mut normal, rows, keys, PROMPT_SCALE)?;
        let [now, before] = timed(|| piece.run())?;
        // The result, the parts of it that several launches join, and the cache's own rows. The longest
        // cache can be copied, so there the number is only printed.
        assert!(
            keys == LONGEST || now.2 <= 4 * now.0.nbytes() + (4 << 20),
            "{} bytes for {rows} rows of {keys} keys",
            now.2
        );
        let name = format!("packed K/V, {rows} rows of {keys} keys");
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
        let run =
            |piece| glimmer_row_choice::attend(Mode::Bf16, [&q, &k, &v], None, PROMPT_SCALE, piece);
        assert_eq!(to_f32_host(&run(true)?)?, bits, "{name} over unpacked K/V");
        let exact = fp64_rows(&q, &k, &v, None, if keys < LONGEST { 1 } else { 8 })?;
        report(&name, [&now, &before], &run(false)?, &exact)?;
        clear_cache();
    }
    cancelled(&mut normal)
}

/// A piece that is cancelled between two launches leaves the first one submitted. After a wait the next
/// piece has the bits that it has alone.
fn cancelled(normal: &mut dyn FnMut(&[i32]) -> crate::Result<Array>) -> crate::Result<()> {
    use mlx_layers::{
        attention::{AttentionOp, AttnMask},
        prompt_attention::count_launches,
    };
    let q = normal(&[1, 32, 96, 128])?;
    let (k, v) = (normal(&[1, 2, 4096, 128])?, normal(&[1, 2, 4096, 128])?);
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
            AttentionOp::attend_prompt(&q, &k, &v, PROMPT_SCALE, AttnMask::Causal, check)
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
        assert_eq!(to_f32_host(&run(3).0?)?, alone, "after {allowed} launches");
    }
    Ok(())
}

/// On every kernel path. It needs no files and less than 8 GB.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_attention_kernels() {
    const FQN: &str = "provider::glimmer_proof::attention::glimmer_attention_kernels";
    if !app_build::on_every_kernel_path(FQN, || verify().unwrap()) {
        return;
    }
    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer_proof::attention::glimmer_attention_kernels"
    );
}
