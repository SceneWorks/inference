use super::*;

const PIECE: u64 = PAGE;

/// MLX's buffer cache: an array takes the smallest freed buffer that is large enough and not more
/// than twice the size or two pages larger. Otherwise it takes new memory.
#[derive(Default)]
struct Cache {
    freed: BTreeMap<u64, usize>,
    /// What the steps hold beside the K/V: the arrays in use and the freed ones.
    held: u64,
    peak: u64,
}

impl Cache {
    fn alloc(&mut self, bytes: u64) -> u64 {
        let size = bytes.next_multiple_of(PIECE);
        let most = (2 * size).min(size + 2 * PIECE);
        if let Some((&found, _)) = self.freed.range(size..most).next() {
            let n = self.freed.get_mut(&found).unwrap();
            *n -= 1;
            if *n == 0 {
                self.freed.remove(&found);
            }
            return found;
        }
        self.held += size;
        self.peak = self.peak.max(self.held);
        size
    }

    fn free(&mut self, arrays: Vec<u64>) {
        for size in arrays {
            *self.freed.entry(size).or_default() += 1;
        }
    }

    fn clear(&mut self) {
        for (size, n) in std::mem::take(&mut self.freed) {
            self.held -= size * n as u64;
        }
    }

    /// Eleven layers, three of them global, whose arrays are all alive at once. `block` is the
    /// number of keys that widened K/V are rounded up to. A step that fills a block of the K/V
    /// also frees the global K/V that it outgrew.
    fn step(&mut self, rows: u64, keys: u64, block: u64) {
        let mut live = Vec::new();
        for layer in 0..11 {
            let keys = if layer < 3 {
                keys
            } else {
                keys.min(2047 + rows)
            };
            let wide = keys.next_multiple_of(block);
            // K and V, each padded in BF16 and then widened.
            for bytes in [512, 512, 1024, 1024] {
                live.push(self.alloc(bytes * wide));
            }
            // Scores, scaled scores and probabilities. Rows whose scores pass 8 MiB together are
            // computed in groups, one after the other.
            let group = ((8 << 20) / (128 * keys)).clamp(1, 128);
            for _ in 0..rows.min(group) * 3 {
                live.push(self.alloc(128 * keys));
            }
            for width in [6656, 19968, 19968, 19968, 6656, 4096, 256, 256, 4096, 6656] {
                live.push(self.alloc(2 * rows * width));
            }
        }
        if (keys - rows).div_ceil(KEYS) != keys.div_ceil(KEYS) {
            let outgrown: Vec<_> = (0..26)
                .map(|_| self.alloc(512 * ((keys - rows).next_multiple_of(KEYS))))
                .collect();
            live.extend(outgrown);
        }
        self.free(live);
    }
}

/// Run steps whose row counts repeat `rows` over `new` tokens after a prompt. Return the peak, the
/// limit and the number of releases.
fn run(prompt: usize, new: u32, rows: &[u64], block: u64, check: bool) -> (u64, u64, usize) {
    let width = *rows.iter().max().unwrap() as u32 - 1;
    let prices = crate::provider::glimmer::test_step_prices(prompt, new, width);
    let _held = StepMemory::begin(prices);
    let mut cache = Cache::default();
    let end = prompt as u64 + u64::from(new);
    let mut keys = prompt as u64;
    for &rows in rows.iter().cycle() {
        keys += rows;
        if keys > end {
            break;
        }
        let ((), asked) = recorded(|| before_step(rows, &[keys]).unwrap());
        if check && !asked.is_empty() {
            assert_eq!(asked, ["wait", "clear"]);
            cache.clear();
        }
        cache.step(rows, keys, block);
    }
    (cache.peak, prices.limit, StepMemory::releases())
}

const PLAIN: &[u64] = &[1];
const DEPTH: &[u64] = &[4];
const CHANGING: &[u64] = &[1, 13, 2, 7, 4, 9, 3, 11, 5, 8, 6, 12, 10];

/// Growing K/V at a fixed depth and changing depths both outgrow the price without the check, and
/// neither does with it.
#[test]
fn cached_sizes_stay_inside_the_price() {
    for (prompt, new, rows) in [
        (17_161, 8_192, PLAIN),
        (17_161, 8_192, DEPTH),
        (17_161, 2_048, CHANGING),
        (126_976, 4_096, PLAIN),
        (126_976, 4_096, DEPTH),
        (126_976, 4_096, CHANGING),
        (20, 8_192, PLAIN),
        (20, 4_096, CHANGING),
    ] {
        let (peak, limit, releases) = run(prompt, new, rows, KEYS, true);
        println!("{prompt} + {new} {rows:?}: peak {peak}, limit {limit}, {releases} releases");
        assert!(peak <= limit, "{prompt} {rows:?}: {peak} > {limit}");
        let steps = u64::from(new) * rows.len() as u64 / rows.iter().sum::<u64>();
        assert!(releases as u64 <= steps, "{prompt} {rows:?}");
        let (unchecked, _, _) = run(prompt, new, rows, KEYS, false);
        assert!(
            unchecked > limit,
            "{prompt} {rows:?}: {unchecked} <= {limit}"
        );
    }
}

/// Widening to whole key blocks removes most of the growth between two periodic releases.
#[test]
fn whole_key_blocks_leave_fewer_sizes_behind() {
    let (blocks, ..) = run(19_201, 254, PLAIN, KEYS, false);
    let (pages, ..) = run(19_201, 254, PLAIN, 1, false);
    println!("{blocks} with blocks, {pages} without");
    assert!(blocks < pages / 2);
}

/// A step releases before it brings a new size, never because it repeats one.
#[test]
fn a_release_needs_a_new_size() {
    let prices = crate::provider::glimmer::test_step_prices(126_976, 4_096, 12);
    let _held = StepMemory::begin(prices);
    let step = |rows, keys: &[u64]| recorded(|| before_step(rows, keys).unwrap()).1.len();
    for _ in 0..100 {
        assert_eq!(step(4, &[127_000]), 0);
    }
    forget();
    // A group: the K/V of a sequence that leaves is no longer priced.
    assert_eq!(step(1, &[2_000, 2_010]), 0);
    assert_eq!(step(1, &[2_001, 2_011]), 0);
    assert_eq!(step(1, &[2_002]), 2);
    assert_eq!(step(1, &[2_003]), 0);
}

/// The draft's context grows too.
#[test]
fn a_growing_draft_context_is_counted() {
    let mut prices = crate::provider::glimmer::test_step_prices(20, 2_048, 1);
    prices.draft_key = 8 << 10;
    prices.draft_row = 1 << 20;
    prices.limit = 64 << 20;
    let _held = StepMemory::begin(prices);
    let releases = (20..2_000)
        .filter(|&rows| {
            let (out, asked) = recorded(|| before_draft_keys(rows, 2_048));
            out.unwrap();
            !asked.is_empty()
        })
        .count();
    assert!(releases > 0);
    assert_eq!(recorded(|| before_draft_rows(65)).1, ["wait", "clear"]);
    assert!(recorded(|| before_draft_rows(65)).1.is_empty());
}

/// The model asks before every step: a lone one, a verified block and a group's, but not inside a
/// piece of a prompt.
#[test]
fn every_step_of_the_model_asks_first() {
    use crate::models::llama::{glimmer_row_choice::lazy_model, PrefillPiece};
    use crate::primitives::KvCache;
    mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
        let model = crate::provider::tests::synthetic_causal_model(8, 1, 2, 1, 4);
        let model = lazy_model(model).unwrap();
        let mut prices = crate::provider::glimmer::test_step_prices(20, 64, 3);
        // Nothing fits beside another size.
        prices.limit = 1;
        let _held = StepMemory::begin(prices);
        let ids = |shape: &[i32]| mlx_rs::Array::ones::<i32>(shape).unwrap();
        let mut caches = [model.new_cache(), model.new_cache()];
        {
            let _piece = PrefillPiece::begin();
            for cache in &mut caches {
                let (out, asked) = recorded(|| model.decode_logits(&ids(&[1, 5]), cache, 0));
                out.unwrap();
                assert!(asked.is_empty());
            }
        }
        let once = ["wait", "clear"];
        let cache = &mut caches[0];
        let mut alone = |rows: i32| {
            let at = cache.offset();
            let (out, asked) = recorded(|| model.decode_logits_all(&ids(&[1, rows]), cache, at));
            out.unwrap();
            asked
        };
        assert!(alone(1).is_empty());
        assert!(alone(1).is_empty());
        assert_eq!(alone(3), once);
        assert_eq!(alone(1), once);
        let at: Vec<_> = caches.iter().map(|c| c.offset()).collect();
        let mut group: Vec<_> = caches.iter_mut().map(|c| c as &mut dyn KvCache).collect();
        let (out, asked) =
            recorded(|| model.decode_logits_per_seq_dyn(&ids(&[2, 1]), &mut group, &at));
        out.unwrap();
        assert_eq!(asked, once);
    });
}
