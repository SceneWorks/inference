//! Manual only, for the INT4 step proof: seeded queries, keys and values at the model's shapes and no
//! model files. A row of the global attention over packed K/V has its lone bits, and the kernel is no
//! further from the FP64 result than the operations it replaced.
use super::super::KvCache as _;
use super::*;
use mlx_layers::glimmer_attention as kernel;

type Noise<'a> = &'a mut dyn FnMut(&[i32]) -> Result<Array>;

const HEADS: i32 = NUM_HEADS as i32;
const DIM: i32 = HEAD_DIM as i32;
/// The anchor and the most drafts a block may hold.
const MOST: i32 = core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH as i32 + 1;
const SCALE: f32 = 0.088_388_35;

/// K and V of `tokens` positions of `batch` sequences.
fn pair(noise: Noise<'_>, batch: i32, tokens: i32) -> Result<[Array; 2]> {
    let shape = [batch, KV_HEADS as i32, tokens, DIM];
    Ok([noise(&shape)?, noise(&shape)?])
}

fn words(x: &Array) -> Result<Vec<u16>> {
    assert_eq!(x.dtype(), Dtype::Bfloat16);
    let x = x.reshape(&[-1])?.view::<u16>()?;
    x.eval()?;
    Ok(x.as_slice::<u16>().to_vec())
}

/// Rows `range` of `q` and of the K/V that they add, through the cache as the model runs them.
fn attend(
    cache: &mut ContiguousKvCache,
    q: &Array,
    [k, v]: &[Array; 2],
    range: std::ops::Range<i32>,
) -> Result<Array> {
    let cut = |x: &Array| x.try_index((.., .., range.clone(), ..));
    let (q, k, v) = (cut(q)?, cut(k)?, cut(v)?);
    let by_row = range.len() > 1;
    let causal = PackedAttentionMask::Causal;
    Ok(cache
        .glimmer_attention(0, &q, &k, &v, causal, None, by_row, SCALE, false)?
        .expect("a global layer"))
}

/// A lone row, a block, a block in two launches, a retry after all or some drafts were rejected, a stored
/// prefix, a cache that grew in pieces and
/// a batch of equal lengths give a row the same bits, on both sides of every part, tile, storage block
/// and window.
pub(crate) fn check_rows(noise: Noise<'_>, counts: &[i32]) -> Result<()> {
    let empty = || ContiguousKvCache::glimmer_int4_windows(vec![None]);
    for &cached in counts {
        let stored = pair(noise, 2, cached.max(1))?;
        let q = noise(&[2, HEADS, MOST, DIM])?;
        let rows = pair(noise, 2, MOST)?;
        let wrong = pair(noise, 1, MOST)?;
        let of = |x: &Array, i: i32| x.try_index((i..i + 1, .., .., ..));
        let sequence = |x: &[Array; 2], i| -> Result<_> { Ok([of(&x[0], i)?, of(&x[1], i)?]) };
        let filled = |i: i32, piece: i32| -> Result<ContiguousKvCache> {
            let mut cache = empty();
            let [k, v] = sequence(&stored, i)?;
            for a in (0..cached).step_by(piece as usize) {
                let b = cached.min(a + piece);
                let cut = |x: &Array| x.try_index((.., .., a..b, ..));
                cache.append_glimmer_global(0, &cut(&k)?, &cut(&v)?)?;
                mlx_rs::transforms::eval(cache.layers[0].iter().map(|slot| &slot.keys))?;
            }
            Ok(cache)
        };
        let mut lone = Vec::new();
        for i in 0..2 {
            let (mut cache, q, rows) = (filled(i, i32::MAX)?, of(&q, i)?, sequence(&rows, i)?);
            let steps = (0..MOST)
                .map(|row| words(&attend(&mut cache, &q, &rows, row..row + 1)?))
                .collect::<Result<Vec<_>>>()?;
            lone.push(steps);
        }
        let same = |out: &Array, first: i32, what: &str| -> Result<()> {
            for i in 0..out.shape()[0] {
                for row in 0..out.shape()[2] {
                    let y = words(&out.try_index((i..i + 1, .., row..row + 1, ..))?)?;
                    let expected = &lone[i as usize][(first + row) as usize];
                    assert!(
                        y == *expected,
                        "{what}: row {row} after {cached} keys left its bits"
                    );
                }
            }
            Ok(())
        };
        let (q0, rows0) = (of(&q, 0)?, sequence(&rows, 0)?);
        for n in [2, 4, MOST] {
            same(
                &attend(&mut filled(0, i32::MAX)?, &q0, &rows0, 0..n)?,
                0,
                "block",
            )?;
        }
        // The CPU has no kernel.
        if kernel::available() {
            // Ordinary blocks split only after more than 300,000 keys. The second launch waits here.
            let packed = filled(0, i32::MAX)?.append_glimmer_global(0, &rows0[0], &rows0[1])?;
            let parts = (vec![0..6, 6..MOST], 1);
            let out = packed.attend_parts(&q0, cached, SCALE, q0.dtype(), parts)?;
            same(&out, 0, "block in two launches")?;
        }
        let mut cache = filled(0, 512)?;
        cache.begin_speculation()?;
        attend(&mut cache, &q0, &wrong, 0..MOST)?.eval()?;
        cache.truncate(cached)?;
        same(&attend(&mut cache, &q0, &rows0, 0..1)?, 0, "retry")?;
        // The block that keeps five of its rows, then a row and a block in the place of the others.
        const KEPT: i32 = 5;
        let mut cache = filled(0, 512)?;
        cache.begin_speculation()?;
        let drafted = |right: &Array, wrong: &Array| {
            let right = right.try_index((.., .., ..KEPT, ..))?;
            concatenate_axis(&[right, wrong.try_index((.., .., KEPT.., ..))?], 2)
        };
        let block = [
            drafted(&rows0[0], &wrong[0])?,
            drafted(&rows0[1], &wrong[1])?,
        ];
        let out = attend(&mut cache, &q0, &block, 0..MOST)?;
        same(&out.try_index((.., .., ..KEPT, ..))?, 0, "kept rows")?;
        cache.truncate(cached + KEPT)?;
        let next = KEPT + 1;
        same(
            &attend(&mut cache, &q0, &rows0, KEPT..next)?,
            KEPT,
            "row after a partial retry",
        )?;
        same(
            &attend(&mut cache, &q0, &rows0, next..MOST)?,
            next,
            "block after a partial retry",
        )?;
        if cached > 0 {
            let mut warm = filled(0, 512)?.prefix(cached)?;
            same(&attend(&mut warm, &q0, &rows0, 0..1)?, 0, "stored prefix")?;
            same(
                &attend(&mut warm, &q0, &rows0, 1..5)?,
                1,
                "block after a stored prefix",
            )?;
        }
        let mut both = empty();
        if cached > 0 {
            both.append_glimmer_global(0, &stored[0], &stored[1])?;
        }
        same(&attend(&mut both, &q, &rows, 0..1)?, 0, "batch")?;
        same(&attend(&mut both, &q, &rows, 1..4)?, 1, "blocks of a batch")?;
        mlx_rs::memory::clear_cache();
    }
    println!("glimmer_step attention: rows after {counts:?} keys exact in every form");
    Ok(())
}

/// The error of some results beside their FP64 values.
#[derive(Clone, Copy, Default)]
struct Errors {
    squares: f64,
    largest: f64,
    misrounded: usize,
}

impl Errors {
    fn add(&mut self, y: f32, exact: f64) {
        let error = (f64::from(y) - exact).abs();
        assert!(error.is_finite());
        self.squares += error * error;
        self.largest = self.largest.max(error);
        self.misrounded +=
            usize::from(half::bf16::from_f32(y) != half::bf16::from_f32(exact as f32));
    }

    fn join(&mut self, other: Self) {
        self.squares += other.squares;
        self.largest = self.largest.max(other.largest);
        self.misrounded += other.misrounded;
    }
}

/// Key counts whose errors [`check_accuracy`] only prints.
const PRINTED: [i32; 2] = [16, 64];

/// THE RULE, fixed before the first Metal run. Both routes give their FP32 quotients for the same
/// queries over the same stored K/V, and each is compared with the attention in FP64 over the unpacked
/// BF16 values. The kernel passes if
///   * at every key count of at least 127 the root of its mean squared error is no larger than that of
///     the operations, for flat and for sharp probabilities. One or two keys give both routes nearly no
///     sums, so those counts only enter the next line;
///   * its largest error over all counts is no larger than that of the operations, for each kind;
///   * its BF16 result is its FP32 quotient rounded once.
///
/// The number of BF16 results that differ from the rounded FP64 value is printed for both. So are the
/// errors at the key counts of [`PRINTED`], which enter no line of the rule.
pub(crate) fn check_accuracy(noise: Noise<'_>, counts: &[i32]) -> Result<()> {
    const ROWS: i32 = 4;
    // The printed counts come last, so the others keep their values.
    for (kind, spread, counts, ruled) in [
        ("flat", 1f32, counts, true),
        ("sharp", 8., counts, true),
        ("flat", 1., &PRINTED, false),
        ("sharp", 8., &PRINTED, false),
    ] {
        let mut all = [Errors::default(); 2];
        for &keys in counts {
            let rows = ROWS.min(keys);
            let [k, v] = pair(noise, 1, keys)?;
            let q = noise(&[1, HEADS, rows, DIM])?
                .multiply(Array::from_f32(spread).as_dtype(Dtype::Bfloat16)?)?;
            let mut cache = ContiguousKvCache::glimmer_int4_windows(vec![None]);
            let packed = cache.append_glimmer_global(0, &k, &v)?;
            let offset = keys - rows;
            let tiles = |dtype| kernel::by_tiles(|| packed.attend_by_row(&q, offset, SCALE, dtype));
            // The CPU has no kernel. There this only runs the check itself.
            let now = |dtype| match kernel::available() {
                true => packed.attend_in_place(&q, offset, SCALE, dtype),
                false => tiles(dtype),
            };
            let quotients = [now(Dtype::Float32)?, tiles(Dtype::Float32)?];
            let rounded = quotients[0].as_dtype(Dtype::Bfloat16)?;
            assert!(
                words(&now(Dtype::Bfloat16)?)? == words(&rounded)?,
                "{keys} keys round twice"
            );
            let host = |x: &Array| -> Result<Vec<f32>> {
                let x = x.reshape(&[-1])?.as_dtype(Dtype::Float32)?;
                x.eval()?;
                Ok(x.as_slice::<f32>().to_vec())
            };
            let quotients = [host(&quotients[0])?, host(&quotients[1])?];
            let mut stored = [Vec::new(), Vec::new()];
            for first in (0..keys as usize).step_by(KV_TILE) {
                let (k, v) = packed.decode_tile(first..(first + KV_TILE).min(keys as usize))?;
                stored[0].push(k);
                stored[1].push(v);
            }
            let [k, v] = stored.map(|tiles| -> Result<Vec<f32>> {
                host(&concatenate_axis(&tiles.iter().collect::<Vec<_>>(), 2)?)
            });
            let (k, v, q) = (k?, v?, host(&q)?);
            let errors = compare([&q, &k, &v], &quotients, rows as usize, keys as usize);
            let count = (rows * HEADS * DIM) as f64;
            let [now, before] = errors.map(|e| (e.squares / count).sqrt());
            println!(
                "glimmer_step attention error {kind} keys={keys}: rms {now:.3e} before {before:.3e}, \
                 largest {:.3e} before {:.3e}, misrounded {} before {} of {count}",
                errors[0].largest, errors[1].largest, errors[0].misrounded, errors[1].misrounded
            );
            assert!(
                !ruled || keys < 127 || now <= before,
                "{kind}: a larger error after {keys} keys"
            );
            all[0].join(errors[0]);
            all[1].join(errors[1]);
        }
        if !ruled {
            continue;
        }
        assert!(
            all[0].largest <= all[1].largest,
            "{kind}: a larger largest error"
        );
        println!(
            "glimmer_step attention error {kind}: largest {:.3e} before {:.3e}, misrounded {} before {}",
            all[0].largest, all[1].largest, all[0].misrounded, all[1].misrounded
        );
    }
    Ok(())
}

/// The errors of both routes' quotients, `[heads, rows, dim]`.
fn compare(
    [q, k, v]: [&[f32]; 3],
    quotients: &[Vec<f32>; 2],
    rows: usize,
    keys: usize,
) -> [Errors; 2] {
    let mut errors = [Errors::default(); 2];
    for head in 0..NUM_HEADS {
        let start = head / (NUM_HEADS / KV_HEADS) * keys * HEAD_DIM;
        for row in 0..rows {
            let at = (head * rows + row) * HEAD_DIM;
            let query = &q[at..at + HEAD_DIM];
            let seen = keys - rows + row + 1;
            let part = |x: &'_ [f32]| x[start..start + seen * HEAD_DIM].to_vec();
            let (k, v) = (part(k), part(v));
            let scores: Vec<f64> = k
                .chunks_exact(HEAD_DIM)
                .map(|k| {
                    let dot = k
                        .iter()
                        .zip(query)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b));
                    dot.sum::<f64>() * f64::from(SCALE)
                })
                .collect();
            let peak = scores.iter().copied().fold(f64::MIN, f64::max);
            let mut mass = 0.;
            let mut sums = [0f64; HEAD_DIM];
            for (score, v) in scores.iter().zip(v.chunks_exact(HEAD_DIM)) {
                let weight = (score - peak).exp();
                mass += weight;
                for (sum, v) in sums.iter_mut().zip(v) {
                    *sum += weight * f64::from(*v);
                }
            }
            for (errors, quotients) in errors.iter_mut().zip(quotients) {
                for (y, sum) in quotients[at..at + HEAD_DIM].iter().zip(&sums) {
                    errors.add(*y, sum / mass);
                }
            }
        }
    }
    errors
}

/// A piece of a prompt whose earlier keys are in the cache, as [`ContiguousKvCache::glimmer_attention`]
/// gets it from the model.
pub(crate) struct Piece {
    cache: ContiguousKvCache,
    q: Array,
    kv: [Array; 2],
    cached: i32,
    scale: f32,
}

impl Piece {
    pub(crate) fn new(noise: Noise<'_>, rows: i32, keys: i32, scale: f32) -> Result<Self> {
        let cached = keys - rows;
        let mut cache = ContiguousKvCache::glimmer_int4_windows(vec![None]);
        for first in (0..cached).step_by(1 << 16) {
            let [k, v] = pair(noise, 1, (cached - first).min(1 << 16))?;
            cache.append_glimmer_global(0, &k, &v)?;
            mlx_rs::transforms::eval(cache.layers[0].iter().flat_map(|s| [&s.keys, &s.values]))?;
            mlx_rs::memory::clear_cache();
        }
        Ok(Self {
            cache,
            q: noise(&[1, HEADS, rows, DIM])?,
            kv: pair(noise, 1, rows)?,
            cached,
            scale,
        })
    }

    pub(crate) fn run(&mut self) -> Result<Array> {
        let _piece = crate::models::llama::PrefillPiece::begin();
        self.pass(0..self.q.shape()[2], false)
    }

    /// Rows `range` as a decode step runs them. The rows before them are in the cache.
    pub(crate) fn step(&mut self, range: std::ops::Range<i32>) -> Result<Array> {
        let by_row = range.len() > 1;
        self.pass(range, by_row)
    }

    fn pass(&mut self, range: std::ops::Range<i32>, by_row: bool) -> Result<Array> {
        self.cache.truncate(self.cached + range.start)?;
        let causal = PackedAttentionMask::Causal;
        let cut = |x: &Array| x.try_index((.., .., range.clone(), ..));
        let (q, k, v) = (cut(&self.q)?, cut(&self.kv[0])?, cut(&self.kv[1])?);
        Ok(self
            .cache
            .glimmer_attention(0, &q, &k, &v, causal, None, by_row, self.scale, false)?
            .expect("a global layer"))
    }

    /// The queries, and the codes and the scales and offsets of the K/V that the cache holds.
    pub(crate) fn packed(&mut self) -> Result<[Array; 3]> {
        self.cache.truncate(self.cached)?;
        let [k, v] = &self.kv;
        let packed = self.cache.append_glimmer_global(0, k, v)?;
        Ok([self.q.clone(), packed.codes, packed.metadata])
    }

    /// The queries, and the K and V that the cache holds, unpacked to BF16.
    pub(crate) fn operands(&mut self) -> Result<[Array; 3]> {
        self.cache.truncate(self.cached)?;
        let packed = self
            .cache
            .append_glimmer_global(0, &self.kv[0], &self.kv[1])?;
        let keys = self.cached as usize + self.q.shape()[2] as usize;
        let mut stored = [Vec::new(), Vec::new()];
        for first in (0..keys).step_by(KV_TILE) {
            let (k, v) = packed.decode_tile(first..(first + KV_TILE).min(keys))?;
            mlx_rs::transforms::eval([&k, &v])?;
            stored[0].push(k);
            stored[1].push(v);
        }
        let [k, v] = stored.map(|tiles| concatenate_axis(&tiles.iter().collect::<Vec<_>>(), 2));
        Ok([self.q.clone(), k?, v?])
    }
}
