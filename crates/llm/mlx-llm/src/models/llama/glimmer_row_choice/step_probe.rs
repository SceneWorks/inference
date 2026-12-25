//! A whole BF16 or INT4 decode step at full size with seeded weights: the bits of blocks and groups are
//! asserted, the times are printed for a decision and have no limit here. INT4 is also compared with
//! the operations that its kernels replace.
use super::*;
use crate::primitives::kv_cache::glimmer_attention_probe as attention;
use mlx_rs::ops::indexing::TryIndexOp as _;
use std::time::Instant;

const WINDOW: i32 = glimmer::SLIDING_WINDOW as i32;
const HIDDEN: i32 = glimmer::HIDDEN_SIZE as i32;
const VOCAB: i32 = glimmer::VOCAB_SIZE as i32;
const HEAD_DIM: i32 = glimmer::HEAD_DIM as i32;
const INTER: i32 = 19_968;
const HEADS: i32 = 4096;
/// Every fourth layer is global. A step runs this pattern 13 times. The three local layers share
/// one layer's weights, 968 MB in BF16 and 243 MB in INT4, which no GPU cache holds.
const PATTERN: [Option<i32>; 4] = [Some(WINDOW), Some(WINDOW), Some(WINDOW), None];
const REPEATS: usize = glimmer::NUM_LAYERS / PATTERN.len();
const CACHED: [i32; 2] = [600, 17_161];
const ROWS: i32 = 4;
/// The anchor and the most drafts a block may hold.
const MOST: i32 = core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH as i32 + 1;
const SAMPLES: usize = 15;
/// The keys around every boundary of the packed global attention: its parts, key tiles, storage blocks,
/// a local window and MLX's own 4,096.
const ATTENTION_ROWS: [i32; 16] = [
    0, 1, 2, 115, 127, 128, 129, 243, 255, 256, 600, 2035, 2047, 2048, 4095, 4096,
];
const ATTENTION_KEYS: [i32; 10] = [1, 2, 127, 129, 257, 600, 2049, 4097, 8193, 17_162];
/// The rows of a drafted block, of today's prompt pieces and of the longer ones before them.
const PIECES: [i32; 3] = [16, 512, 2048];
const NORM_BLOCKS: usize = 64;

struct Noise(u64);

impl Noise {
    fn next(&mut self, shape: &[i32], dtype: Dtype) -> Result<Array> {
        self.0 += 1;
        let key = mlx_rs::random::key(self.0)?;
        let x = mlx_rs::random::normal::<f32>(shape, None, None, Some(&key))?.as_dtype(dtype)?;
        x.eval()?;
        Ok(x)
    }
}

/// A BF16 `[n, k]` matrix drawn in parts: the FP32 noise of a whole head and its random bits need
/// four times the head's memory.
fn matrix(noise: &mut Noise, [n, k]: [i32; 2]) -> Result<Array> {
    const PART: i32 = 16_384;
    let parts = (0..n)
        .step_by(PART as usize)
        .map(|start| {
            let part = noise.next(&[PART.min(n - start), k], Dtype::Bfloat16);
            mlx_rs::memory::clear_cache();
            part
        })
        .collect::<Result<Vec<_>>>()?;
    let whole = concatenate_axis(&parts.iter().collect::<Vec<_>>(), 0)?;
    whole.eval()?;
    drop(parts);
    mlx_rs::memory::clear_cache();
    Ok(whole)
}

/// One matrix as its build stores it. Clones share the arrays.
#[derive(Clone)]
enum Weight {
    Dense(Array),
    Int4(mlx_layers::glimmer_int4::Packed),
}

impl Weight {
    fn shape(&self) -> [i32; 2] {
        match self {
            Self::Dense(w) => [w.shape()[0], w.shape()[1]],
            Self::Int4(p) => p.shape(),
        }
    }

    fn native(p: &mlx_layers::glimmer_int4::Packed) -> mlx_layers::NativeProjection {
        mlx_layers::NativeProjection::GlimmerInt4(Box::new(p.clone()))
    }
}

fn projection(noise: &mut Noise, weight: &Weight, adapted: bool) -> Result<Projection> {
    if !adapted {
        return Ok(match weight.clone() {
            Weight::Dense(weight) => Projection::Dense { weight, bias: None },
            Weight::Int4(p) => Projection::Native(Weight::native(&p)),
        });
    }
    let [n, k] = weight.shape();
    let mut base = match weight.clone() {
        Weight::Dense(w) => mlx_layers::AdaptableLinear::dense(w, None),
        Weight::Int4(p) => mlx_layers::AdaptableLinear::from_native(Weight::native(&p)),
    };
    base.push_peft_lora_fp32(
        noise.next(&[k, 16], Dtype::Float32)?,
        noise.next(&[16, n], Dtype::Float32)?,
        1.,
    );
    Ok(Projection::Adapted(Box::new(base)))
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    Now,
    /// Unpack INT4 operands with MLX's operations and wait for every tile, as before SW-7683's
    /// kernels. The attention of a decode step stays the present one.
    Operations,
    /// Global attention over unpacked key tiles, as before the kernel that reads packed K/V in place.
    Tiles,
}

/// The local and the global layer of one route, and its head.
struct Step {
    route: Route,
    local: LlamaLayer,
    global: LlamaLayer,
    head: Projection,
    mode: Option<glimmer::source::Mode>,
    /// The build whose K/V format both routes store.
    kv: glimmer::source::Mode,
    rope: Rope,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    /// Rows of one sequence.
    Block,
    /// One row for each sequence.
    Group,
    /// A piece of a prompt, which takes the batched products and the attention of a piece.
    Piece,
}

impl Step {
    fn new(
        noise: &mut Noise,
        mode: Option<glimmer::source::Mode>,
        kv: glimmer::source::Mode,
        weights: &[Vec<Weight>; 2],
        head: &Weight,
        adapted: bool,
    ) -> Result<Self> {
        let mut build = |weights: &[Weight], window| -> Result<LlamaLayer> {
            let projections = weights
                .iter()
                .map(|w| projection(noise, w, adapted))
                .collect::<Result<Vec<_>>>()?;
            let dims = [
                glimmer::NUM_HEADS as i32,
                glimmer::KV_HEADS as i32,
                HEAD_DIM,
                HIDDEN,
            ];
            let projections = projections.try_into().expect("eight projections");
            layer(mode, projections, dims, window)
        };
        let (local, global) = (build(&weights[0], Some(WINDOW))?, build(&weights[1], None)?);
        Ok(Self {
            route: Route::Now,
            local,
            global,
            head: projection(noise, head, false)?,
            mode,
            kv,
            rope: Rope::glimmer(HEAD_DIM, glimmer::ROPE_THETA as f32)?,
        })
    }

    fn cache(&self, noise: &mut Noise, cached: i32) -> Result<ContiguousKvCache> {
        let mut cache = empty_cache(Some(self.kv), PATTERN.to_vec());
        for (i, window) in PATTERN.iter().enumerate() {
            let shape = [1, glimmer::KV_HEADS as i32, cached, HEAD_DIM];
            // A prompt arrives in one piece, and a local layer keeps the last window of it.
            let mut piece = || noise.next(&shape, Dtype::Bfloat16);
            append(&mut cache, i, window.is_none(), [&piece()?, &piece()?])?;
        }
        Ok(cache)
    }

    /// Four layers over `x`, `[1, rows, hidden]` for a block and `[rows, 1, hidden]` for a group.
    fn layers(&self, x: &Array, shape: Shape, caches: &mut [ContiguousKvCache]) -> Result<Array> {
        self.on_route(|| self.layers_here(x, shape, caches))
    }

    fn on_route<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        match self.route {
            Route::Now => f(),
            // Those operations waited for every tile, so evaluate inside this route too.
            Route::Operations => mlx_layers::glimmer_int4::by_operations(f),
            Route::Tiles => mlx_layers::glimmer_attention::by_tiles(f),
        }
    }

    fn layers_here(
        &self,
        x: &Array,
        shape: Shape,
        caches: &mut [ContiguousKvCache],
    ) -> Result<Array> {
        let offsets: Vec<i32> = caches.iter().map(|c| c.offset()).collect();
        let (cos, sin) = match shape {
            Shape::Block | Shape::Piece => {
                self.rope
                    .cos_sin(x.shape()[1], offsets[0], Dtype::Float32)?
            }
            Shape::Group => {
                let (cos, sin) = self.rope.cos_sin_at(&offsets, Dtype::Float32)?;
                let shape = [offsets.len() as i32, 1, HEAD_DIM];
                (cos.reshape(&shape)?, sin.reshape(&shape)?)
            }
        };
        let ropes = RopeTables::uniform(cos, sin);
        let narrowing = match shape {
            Shape::Piece => MaskNarrowing::Causal,
            _ => row_narrowing(self.mode, offsets[0], x.shape()),
        };
        let _piece = (shape == Shape::Piece).then(PrefillPiece::begin);
        let by_row = narrowing == MaskNarrowing::CausalByRow;
        let mut ahead = LayersAhead::new(self.mode, x, by_row);
        let mut x = x.clone();
        for (i, window) in PATTERN.iter().enumerate() {
            let layer = if window.is_some() {
                &self.local
            } else {
                &self.global
            };
            x = match shape {
                Shape::Block | Shape::Piece => layer.forward(
                    &x,
                    &ropes,
                    AttnMask::Causal,
                    narrowing,
                    Some(&mut caches[0]),
                    i,
                    &mut SharedKv::default(),
                )?,
                Shape::Group => {
                    let mut caches: Vec<_> =
                        caches.iter_mut().map(|c| c as &mut dyn KvCache).collect();
                    layer.forward_per_seq(&x, &ropes, &mut caches, i)?
                }
            };
            ahead.submit(&x)?;
        }
        Ok(x)
    }

    fn logits(&self, x: &Array) -> Result<Array> {
        self.on_route(|| {
            if fixed_order(self.mode) {
                Ok(mlx_layers::block_gemv::projection(&self.head, x)?)
            } else {
                self.head.forward(x)
            }
        })
    }
}

fn same_bits(a: &Array, b: &Array) -> Result<bool> {
    let word = |a: &Array| a.reshape(&[-1])?.view::<u16>();
    Ok(word(a)?.array_eq(&word(b)?, None)?.item::<bool>())
}

/// The norms of `mode` give every row of a block the bits it has alone: the block norm with its
/// scale, then the query and key heads. A layer shows a change of the last FP32 bit only where it
/// crosses a BF16 rounding, so many rows of different sizes ask the norm itself.
fn check_norms(noise: &mut Noise, mode: glimmer::source::Mode, label: &str) -> Result<()> {
    let weight = noise.next(&[HIDDEN], Dtype::Float32)?;
    for (rows, weight) in [
        (vec![MOST, HIDDEN], Some(&weight)),
        (vec![MOST, glimmer::NUM_HEADS as i32, HEAD_DIM], None),
        (vec![MOST, glimmer::KV_HEADS as i32, HEAD_DIM], None),
    ] {
        let norm = |x: &Array| {
            let x = x.expand_dims(0)?;
            glimmer_text_rms(&x, weight, 1e-5, Some(mode), false)?
                .squeeze_axes(&[0])
                .map_err(crate::Error::from)
        };
        let mut size = vec![1; rows.len()];
        size[0] = MOST;
        for _ in 0..NORM_BLOCKS {
            let size = noise
                .next(&size, Dtype::Float32)?
                .multiply(Array::from_f32(3.))?;
            let x = noise
                .next(&rows, Dtype::Float32)?
                .multiply(size.exp()?)?
                .as_dtype(Dtype::Bfloat16)?;
            x.eval()?;
            let block = norm(&x)?;
            for row in 0..MOST {
                let range = row..row + 1;
                assert!(
                    same_bits(
                        &block.try_index(range.clone())?,
                        &norm(&x.try_index(range)?)?
                    )?,
                    "{label}: the norm of row {row} of {rows:?} left its lone bits"
                );
            }
        }
    }
    println!("glimmer_step {label}: norms of blocks of {MOST} rows exact");
    Ok(())
}

/// The rows of a block, and one row of each of four sequences, repeat lone steps through four
/// layers and the head. The largest block starts where its first row fills a local window.
fn check(step: &Step, noise: &mut Noise, label: &str) -> Result<()> {
    for (rows, cached) in [(ROWS, CACHED[0]), (ROWS, CACHED[1]), (MOST, WINDOW - 1)] {
        let x = noise.next(&[rows, 1, HIDDEN], Dtype::Bfloat16)?;
        let row = |i: i32| x.try_index((i..i + 1, .., ..));
        let start = noise.0;
        let lone = |cache: &mut [ContiguousKvCache], i| -> Result<[Array; 2]> {
            let h = step.layers(&row(i)?, Shape::Block, cache)?;
            let y = step.logits(&h)?;
            mlx_rs::transforms::eval([&h, &y])?;
            Ok([h, y])
        };
        let shapes: &[Shape] = match rows {
            ROWS => &[Shape::Block, Shape::Group],
            _ => &[Shape::Block],
        };
        for &shape in shapes {
            // The same keys for the lone steps and for the rows together.
            let caches = |noise: &mut Noise| -> Result<Vec<ContiguousKvCache>> {
                noise.0 = start;
                (0..if shape == Shape::Block { 1 } else { rows })
                    .map(|i| step.cache(noise, cached + i))
                    .collect()
            };
            let mut alone = caches(noise)?;
            let expected = (0..rows)
                .map(|i| match shape {
                    Shape::Block | Shape::Piece => lone(&mut alone, i),
                    Shape::Group => lone(&mut alone[i as usize..i as usize + 1], i),
                })
                .collect::<Result<Vec<_>>>()?;
            let input = match shape {
                Shape::Block | Shape::Piece => x.transpose_axes(&[1, 0, 2])?,
                Shape::Group => x.clone(),
            };
            let h = step.layers(&input, shape, &mut caches(noise)?)?;
            for (at, (name, together)) in [("layers", h.clone()), ("head", step.logits(&h)?)]
                .into_iter()
                .enumerate()
            {
                let together = together.reshape(&[rows, 1, -1])?;
                for (i, expected) in expected.iter().enumerate() {
                    let i = i as i32;
                    assert!(
                        same_bits(&together.try_index((i..i + 1, .., ..))?, &expected[at])?,
                        "{label}: {name}, row {i} of a {shape:?} after {cached} keys"
                    );
                }
            }
            assert!(h.abs()?.max(None)?.item::<half::bf16>().is_finite());
            assert!(h.abs()?.max(None)?.item::<half::bf16>() > half::bf16::ZERO);
            println!("glimmer_step {label}: {shape:?} of {rows} rows after {cached} keys exact");
        }
    }
    Ok(())
}

/// The kernels give the four layers and the head the bits of MLX's operations, for lone rows and for
/// pieces of a prompt.
fn check_operations(old: &Step, step: &Step, noise: &mut Noise, label: &str) -> Result<()> {
    for rows in [1].into_iter().chain(PIECES) {
        for cached in [CACHED[0], CACHED[1]] {
            let x = noise.next(&[1, rows, HIDDEN], Dtype::Bfloat16)?;
            let shape = if rows == 1 {
                Shape::Block
            } else {
                Shape::Piece
            };
            let start = noise.0;
            let mut run = |step: &Step| -> Result<[Array; 2]> {
                noise.0 = start;
                let h = step.layers(&x, shape, &mut [step.cache(noise, cached)?])?;
                h.eval()?;
                let y = step.logits(&h.try_index((.., rows - 1..rows, ..))?)?;
                y.eval()?;
                Ok([h, y])
            };
            let (expected, now) = (run(old)?, run(step)?);
            for (name, (a, b)) in ["layers", "head"].iter().zip(expected.iter().zip(&now)) {
                assert!(
                    same_bits(a, b)?,
                    "{label}: {name} of {rows} rows after {cached} keys left the old bits"
                );
            }
            println!("glimmer_step {label}: {shape:?} of {rows} rows after {cached} keys keeps the old bits");
        }
        mlx_rs::memory::clear_cache();
    }
    Ok(())
}

/// The seconds this thread has run. It builds each step and encodes its launches, and waits for the
/// device without running.
fn thread_seconds() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the clock writes one `timespec`.
    let status = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    assert_eq!(status, 0);
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

/// Median milliseconds of the four layers and of the head for each route, the routes taking turns, and
/// the part of a step that this thread runs rather than waits. Every sample appends to the route's own
/// cache, as decoding does.
fn time(
    steps: &[(&str, &Step)],
    noise: &mut Noise,
    label: &str,
    cached: i32,
    rows: i32,
    shape: Shape,
    samples: usize,
) -> Result<()> {
    let x = match shape {
        Shape::Block | Shape::Piece => noise.next(&[1, rows, HIDDEN], Dtype::Bfloat16)?,
        Shape::Group => noise.next(&[rows, 1, HIDDEN], Dtype::Bfloat16)?,
    };
    let sequences = if shape == Shape::Group { rows } else { 1 };
    let mut caches = steps
        .iter()
        .map(|(_, step)| {
            (0..sequences)
                .map(|_| step.cache(noise, cached))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut seconds = vec![[Vec::new(), Vec::new(), Vec::new(), Vec::new()]; steps.len()];
    for sample in 0..=samples {
        for (((_, step), caches), seconds) in steps.iter().zip(&mut caches).zip(&mut seconds) {
            let (started, cpu) = (Instant::now(), thread_seconds());
            let h = step.layers(&x, shape, caches)?;
            h.eval()?;
            let layers = [started.elapsed().as_secs_f64(), thread_seconds() - cpu];
            let (started, cpu) = (Instant::now(), thread_seconds());
            // Only the last row of a prompt piece reaches the head.
            let last = match shape {
                Shape::Piece => h.try_index((.., rows - 1..rows, ..))?,
                _ => h,
            };
            step.logits(&last)?.eval()?;
            let head = [started.elapsed().as_secs_f64(), thread_seconds() - cpu];
            // The first turn compiles the kernels.
            if sample > 0 {
                for (all, one) in seconds
                    .iter_mut()
                    .zip([layers[0], head[0], layers[1], head[1]])
                {
                    all.push(one);
                }
            }
        }
    }
    let mut first = None;
    for ((route, _), seconds) in steps.iter().zip(&mut seconds) {
        let [layers, head, cpu, head_cpu] = seconds.each_mut().map(|s| {
            s.sort_by(f64::total_cmp);
            s[samples / 2] * 1e3
        });
        let whole = layers * REPEATS as f64 + head;
        let cpu = cpu * REPEATS as f64 + head_cpu;
        println!(
            "glimmer_step time {label} cached={cached} rows={rows} {shape:?} route={route} \
             four_layers_ms={layers:.3} head_ms={head:.3} step_ms={whole:.1} cpu_ms={cpu:.1} ms_per_row={:.1} \
             vs_first={:.3}",
            whole / f64::from(rows),
            whole / *first.get_or_insert(whole)
        );
    }
    Ok(())
}

/// Median milliseconds of all 52 layers of a BF16 step or verified block in one graph, which the four
/// layers of [`time`] do not have: submitted a few layers at a time as the model does it, submitted whole,
/// and whole with MLX's attention. The model submits one row whole, so its first two routes are the same.
/// The routes take turns over one cache, which each leaves as it found it.
fn time_submission(step: &Step, noise: &mut Noise, cached: i32, rows: i32) -> Result<()> {
    const ROUTES: [&str; 3] = ["few layers", "whole", "whole, MLX's attention"];
    let layers = || PATTERN.iter().cycle().take(glimmer::NUM_LAYERS).copied();
    let x = noise.next(&[1, rows, HIDDEN], Dtype::Bfloat16)?;
    let mut cache = empty_cache(step.mode, layers().collect());
    for (i, window) in layers().enumerate() {
        let shape = [1, glimmer::KV_HEADS as i32, cached, HEAD_DIM];
        let mut keys = || noise.next(&shape, Dtype::Bfloat16);
        append(&mut cache, i, window.is_none(), [&keys()?, &keys()?])?;
        mlx_rs::memory::clear_cache();
    }
    let (cos, sin) = step.rope.cos_sin(rows, cached, Dtype::Float32)?;
    let ropes = RopeTables::uniform(cos, sin);
    let narrowing = row_narrowing(step.mode, cached, x.shape());
    let mut run = |route: usize| -> Result<Array> {
        cache.begin_speculation()?;
        let by_row = narrowing == MaskNarrowing::CausalByRow;
        let mut ahead = LayersAhead::new(step.mode, &x, by_row);
        if route > 0 {
            ahead = LayersAhead(None);
        }
        let mut h = x.clone();
        for (i, window) in layers().enumerate() {
            let layer = match window {
                Some(_) => &step.local,
                None => &step.global,
            };
            h = layer.forward(
                &h,
                &ropes,
                AttnMask::Causal,
                narrowing,
                Some(&mut cache),
                i,
                &mut SharedKv::default(),
            )?;
            ahead.submit(&h)?;
        }
        h.eval()?;
        cache.truncate(cached)?;
        Ok(h)
    };
    let mut seconds = [const { Vec::new() }; ROUTES.len()];
    let mut peaks = [0; ROUTES.len()];
    let mut first = None;
    for sample in 0..=SAMPLES {
        for turn in 0..ROUTES.len() {
            // Every route comes first, second and last equally often.
            let route = (turn + sample) % ROUTES.len();
            let before = mlx_rs::memory::get_active_memory();
            mlx_rs::memory::reset_peak_memory();
            let started = Instant::now();
            let h = match route {
                2 => mlx_layers::glimmer_attention::by_tiles(|| run(route))?,
                _ => run(route)?,
            };
            if sample > 0 {
                seconds[route].push(started.elapsed().as_secs_f64() * 1e3);
            }
            peaks[route] = mlx_rs::memory::get_peak_memory().saturating_sub(before);
            if route < 2 {
                let expected = first.get_or_insert_with(|| h.clone());
                assert!(same_bits(&h, expected)?, "{} left the bits", ROUTES[route]);
            }
        }
    }
    let [few, whole, fused] = seconds.each_mut().map(|s| {
        s.sort_by(f64::total_cmp);
        s[SAMPLES / 2]
    });
    for ((route, s), peak) in ROUTES.iter().zip(&seconds).zip(peaks) {
        println!(
            "glimmer_step submission cached={cached} rows={rows} route={route}: {:.2} ms ({:.2} to {:.2}), \
             {:.0} MB beside the operands",
            s[SAMPLES / 2],
            s[0],
            s[SAMPLES - 1],
            peak as f64 / 1e6
        );
    }
    println!(
        "glimmer_step submission cached={cached} rows={rows}: few layers take {:+.2} percent, \
         {:+.2} ms against MLX's attention",
        (few / whole - 1.) * 100.,
        few - fused
    );
    Ok(())
}

/// The projections of a layer.
const SHAPES: [[i32; 2]; 8] = [
    [HEADS, HIDDEN],
    [256, HIDDEN],
    [256, HIDDEN],
    [HEADS, HIDDEN],
    [HIDDEN, HEADS],
    [INTER, HIDDEN],
    [INTER, HIDDEN],
    [HIDDEN, INTER],
];

/// Check the bits and time the route of `mode` against the products a layer without a build takes.
fn compare(
    name: &str,
    mode: glimmer::source::Mode,
    mut matrix: impl FnMut(&mut Noise, [i32; 2]) -> Result<Weight>,
) -> Result<()> {
    mlx_rs::memory::reset_peak_memory();
    let mut noise = Noise(0);
    let mut weights =
        || -> Result<Vec<Weight>> { SHAPES.iter().map(|s| matrix(&mut noise, *s)).collect() };
    let weights = [weights()?, weights()?];
    let head = matrix(&mut noise, [VOCAB, HIDDEN])?;
    mlx_rs::memory::clear_cache();
    for adapted in [false, true] {
        let label = format!("{name}{}", if adapted { " with LoRA" } else { "" });
        let start = noise.0;
        let now = Step::new(&mut noise, Some(mode), mode, &weights, &head, adapted)?;
        check(&now, &mut noise, &label)?;
        let int4 = matches!(mode, glimmer::source::Mode::Int4 { .. });
        // INT4 against its own arithmetic in MLX's operations, BF16 against MLX's batched products.
        noise.0 = start;
        let other = if int4 { Some(mode) } else { None };
        let mut before = Step::new(&mut noise, other, mode, &weights, &head, adapted)?;
        if int4 {
            before.route = Route::Operations;
            check_operations(&before, &now, &mut noise, &label)?;
            before.route = Route::Tiles;
        }
        if mode == glimmer::source::Mode::Bf16 && !adapted {
            // An ordinary step, and blocks. The default six drafts make seven rows.
            for cached in CACHED {
                for rows in [1, 3, ROWS, 7, MOST] {
                    time_submission(&now, &mut noise, cached, rows)?;
                }
            }
        }
        let steps = [("before", &before), ("now", &now)];
        for cached in CACHED {
            for (rows, shape) in [
                (1, Shape::Block),
                (ROWS, Shape::Block),
                (MOST, Shape::Block),
                (ROWS, Shape::Group),
            ] {
                time(&steps, &mut noise, &label, cached, rows, shape, SAMPLES)?;
            }
        }
        mlx_rs::memory::clear_cache();
    }
    println!(
        "glimmer_step memory: {name} peak {} bytes",
        mlx_rs::memory::get_peak_memory()
    );
    crate::model_inference_device::record_model_inference_device();
    Ok(())
}

/// Manual only. It needs about 6 GB and no files. A step here leaves out the embedding, the final
/// norm and sampling, which are the same on both routes.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_bf16_step_against_the_batched_route() -> Result<()> {
    crate::glimmer_app_build::require();
    compare("bf16", glimmer::source::Mode::Bf16, |noise, shape| {
        Ok(Weight::Dense(matrix(noise, shape)?))
    })?;
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED models::llama::glimmer_row_choice::step_probe::glimmer_bf16_step_against_the_batched_route"
    );
    Ok(())
}

/// The products of the INT4 draft at full size: a row alone and in a block has the same bits, the sums
/// keep the rule of [`Packed::check_sums`](mlx_layers::glimmer_int4::Packed::check_sums), and the times
/// of one proposal's matrices are printed beside those of the unpacked tiles.
fn check_draft(noise: &mut Noise) -> Result<()> {
    use glimmer::int4::Execution::W4A16;
    const BLOCK: i32 = 16;
    const LAYERS: usize = 5;
    const SAMPLES: usize = 7;
    let mut build = |shape| int4(W4A16, shape, |shape, dtype| noise.next(shape, dtype));
    // q, k, v, o, gate, up and down of a layer, then the matrix of a step's context rows.
    let layer = [
        [HEADS, HIDDEN],
        [1024, HIDDEN],
        [1024, HIDDEN],
        [HIDDEN, HEADS],
    ]
    .into_iter()
    .chain([[INTER, HIDDEN], [INTER, HIDDEN], [HIDDEN, INTER]]);
    let mut matrices = layer
        .chain([[HIDDEN, 5 * HIDDEN]])
        .map(&mut build)
        .collect::<Result<Vec<_>>>()?;
    let few = [HIDDEN, HEADS, INTER, 5 * HIDDEN]
        .map(|k| build([64, k]))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let mut rows = |k: i32| noise.next(&[1, BLOCK, k], Dtype::Bfloat16);
    for p in &few {
        p.check_sums(&rows(p.shape()[1])?.squeeze()?)?;
    }
    let x = matrices
        .iter()
        .map(|p| rows(p.shape()[1]))
        .collect::<Result<Vec<_>>>()?;
    // The seven products of every layer. Each waits for nothing, as in a proposal.
    let times = |matrices: &[mlx_layers::glimmer_int4::Packed]| -> Result<f64> {
        let mut samples = Vec::new();
        for _ in 0..SAMPLES {
            let started = Instant::now();
            let mut out = Vec::new();
            for _ in 0..LAYERS {
                for (p, x) in matrices[..7].iter().zip(&x) {
                    out.push(p.forward(x)?);
                }
            }
            mlx_rs::transforms::eval(&out)?;
            samples.push(started.elapsed().as_secs_f64() * 1e3);
        }
        samples.sort_by(f64::total_cmp);
        Ok(samples[SAMPLES / 2])
    };
    let tiles = times(&matrices)?;
    for p in &mut matrices {
        p.read_in_place(BLOCK as usize);
    }
    let now = times(&matrices)?;
    for (p, x) in matrices.iter().zip(&x) {
        let block = p.forward(x)?;
        for row in 0..BLOCK {
            let one = |a: &Array| a.try_index((.., row..row + 1, ..));
            assert!(
                same_bits(&one(&block)?, &p.forward(&one(x)?)?)?,
                "row {row} of a {:?} draft matrix left its bits",
                p.shape()
            );
        }
    }
    println!("glimmer_step draft: rows of every matrix exact; five layers of {BLOCK} rows {now:.2} ms, over unpacked tiles {tiles:.2} ms");
    mlx_rs::memory::clear_cache();
    Ok(())
}

/// Manual only. Both products with packed global K/V, and W4A16 with BF16 K/V. Together they cover both
/// products, for the layers and the head, and both K/V formats of the four INT4 builds. The norms of
/// every build come first, then the unpacking of every format, then the attention over packed K/V: its
/// bits in every form that a row takes, and its error against FP64. The draft's products follow, see
/// [`check_draft`]. Products and unpacking are compared bit for bit with MLX's operations. Times of
/// packed K/V are beside those of the attention over unpacked tiles. It needs about 8 GB and no files.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_int4_step_against_the_batched_route() -> Result<()> {
    crate::glimmer_app_build::require();
    use glimmer::{
        int4::Execution,
        source::{Kv, Mode},
    };
    let mut noise = Noise(1 << 32);
    check_norms(&mut noise, Mode::Bf16, "bf16 build")?;
    // MLX Q8 and the four INT4 builds share one norm.
    check_norms(&mut noise, Mode::MlxQ8, "q8 and int4 builds")?;
    mlx_layers::simd_width::check_simd_width()?;
    mlx_layers::glimmer_int4::check_unpacking()?;
    println!("glimmer_step int4: unpacking of the language, vision and K/V formats exact");
    let mut rows = |shape: &[i32]| noise.next(shape, Dtype::Bfloat16);
    attention::check_rows(&mut rows, &ATTENTION_ROWS)?;
    attention::check_accuracy(&mut rows, &ATTENTION_KEYS)?;
    check_draft(&mut noise)?;
    for (name, activation, kv) in [
        ("int4 w4a8-q4kv", Execution::W4A8, Kv::Int4),
        ("int4 w4a16-q4kv", Execution::W4A16, Kv::Int4),
        ("int4 w4a16-bf16kv", Execution::W4A16, Kv::Bf16),
    ] {
        let mode = Mode::Int4 { activation, kv };
        compare(name, mode, |noise, shape| {
            let packed = int4(activation, shape, |shape, dtype| noise.next(shape, dtype))?;
            Ok(Weight::Int4(packed))
        })?;
    }
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED models::llama::glimmer_row_choice::step_probe::glimmer_int4_step_against_the_batched_route"
    );
    Ok(())
}
