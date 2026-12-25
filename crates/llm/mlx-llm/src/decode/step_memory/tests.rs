use super::*;
use core_llm::glimmer::{
    int4::Execution::{W4A16, W4A8},
    source::{Kv, Mode},
};

/// Metal allocates whole pages.
const PIECE: u64 = 16 << 10;

/// MLX's buffer cache: an array takes the smallest freed buffer that is large enough and not more
/// than twice the size or two pages larger. Otherwise it takes new memory.
#[derive(Default)]
struct Cache {
    freed: BTreeMap<u64, usize>,
    /// What the steps hold beside the global K/V: the arrays in use and the freed ones.
    held: u64,
    peak: u64,
    /// The local K/V of 39 layers.
    windows: Vec<u64>,
    /// The K/V of the draft's context.
    draft: Vec<u64>,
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
    /// also frees the global K/V that it outgrew. `window` is the same for the local K/V.
    fn step(&mut self, rows: u64, keys: u64, [block, window]: [u64; 2]) {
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
        }
        self.others(rows, keys, window, &mut live);
        self.free(live);
    }

    /// The sums between the two launches of `layers` attentions over BF16 K/V, each in launches
    /// of a power of two rows.
    fn sums(&mut self, layers: usize, rows: u64, keys: u64, live: &mut Vec<u64>) {
        use mlx_layers::glimmer_attention::{step_launches, ROW_BYTES};
        for _ in 0..layers {
            for part in step_launches(keys as usize, rows as usize) {
                live.push(self.alloc((part.len() * ROW_BYTES) as u64));
            }
        }
    }

    /// The attention kernel holds neither widened K/V nor scores. A block submits a few layers ahead.
    fn bf16_step(&mut self, rows: u64, keys: u64, window: u64) {
        let ahead = crate::models::llama::bf16_layers_ahead(rows as i32);
        // The layers that may be unfinished, the one being built and a finished one.
        let layers = ahead.map_or(11, |n| (n + 2).min(11));
        let mut live = Vec::new();
        self.sums(layers, rows, keys, &mut live);
        self.others(rows, keys, window, &mut live);
        self.free(live);
    }

    /// An INT4 step submits a few layers ahead.
    fn int4_step(&mut self, mode: Mode, rows: u64, keys: u64, window: u64) {
        let Mode::Int4 { activation, .. } = mode else {
            unreachable!("not an INT4 build")
        };
        let ahead = crate::models::llama::int4_layers_ahead(Some(mode), rows as i32).unwrap();
        let mut products = Vec::new();
        for [columns, outputs] in [[6656, 4096], [6656, 256], [6656, 256], [6656, 4096]]
            .into_iter()
            .chain([[4096, 6656], [6656, 19968], [6656, 19968], [19968, 6656]])
            .cycle()
            .take(8 * (ahead + 1))
            .chain([[6656, core_llm::glimmer::VOCAB_SIZE as u64]])
            .filter(|_| activation == W4A8)
            .map(|[k, n]| [k * rows, n * rows])
        {
            // The input in FP32 with its size and its ratios, the codes as integers and in BF16, then
            // FP32 sums and the output.
            for bytes in [4, 4, 4, 1, 2].map(|b| b * columns) {
                products.push(self.alloc(bytes));
            }
            products.extend([4, 2].map(|b| self.alloc(b * outputs)));
        }
        // The layers that may be unfinished, the one being built and a finished one.
        self.sums(ahead + 2, rows, keys, &mut products);
        self.others(rows, keys, window, &mut products);
        self.free(products);
    }

    /// The tiles of matrices with `columns` columns, unpacked to FP32. The oldest is finished before
    /// one more than the limit is alive, and all of them before the next matrix.
    fn weight_tiles(&mut self, columns: usize, products: &[usize]) {
        let stride = (4 << 20) / columns;
        for &n in products {
            let mut live = std::collections::VecDeque::new();
            for first in (0..n).step_by(stride) {
                if live.len() > mlx_layers::glimmer_int4::TILES_AHEAD {
                    self.free(live.pop_front().into_iter().collect());
                }
                live.push_back(self.alloc((4 * stride.min(n - first) * columns) as u64));
            }
            self.free(live.into());
        }
    }

    /// The largest scratch of the weight tiles of one INT4 prefill piece.
    fn prefill_tiles() -> u64 {
        let mut cache = Self::default();
        for (columns, products) in [
            (6656, vec![4096, 256, 256, 4096]),
            (4096, vec![6656]),
            (6656, vec![19968, 19968]),
            (19968, vec![6656]),
            (6656, vec![core_llm::glimmer::VOCAB_SIZE]),
        ] {
            cache.weight_tiles(columns, &products);
        }
        cache.peak
    }

    /// The draft appends `fed` rows to its context of then `context` rows and proposes `depth`
    /// drafts from its whole block. The old context is alive until the new one is computed.
    fn propose(&mut self, fed: u64, context: u64, depth: u64, room: [u64; 2], int4: bool) {
        // An INT4 draft reads the matrices of a block and of few context rows in place.
        if int4 && fed > DRAFT_BLOCK {
            for (columns, products) in [(33280, vec![6656]), (6656, vec![1024])] {
                self.weight_tiles(columns, &products);
            }
        }
        let mut live = vec![self.alloc(2 * 33280 * fed)];
        for bytes in [2, 4, 2] {
            live.push(self.alloc(bytes * 6656 * fed));
        }
        for _ in 0..5 {
            for bytes in [2, 4, 4, 2, 2] {
                live.push(self.alloc(bytes * 1024 * fed));
            }
        }
        let new: Vec<_> = (0..10).map(|_| self.alloc(2048 * room[0])).collect();
        live.append(&mut self.draft);
        self.draft = new;
        live.extend(
            (0..10)
                .map(|_| self.alloc(2048 * room[1]))
                .collect::<Vec<_>>(),
        );
        for _ in 0..5 {
            // Queries, keys, values, both convolutions, attention, MLP, sums and norms.
            for (bytes, width) in [(12, 4096), (12, 1024), (2, 1024), (12, 1664)]
                .into_iter()
                .chain([(4, 4096), (6, 19968), (24, 6656), (2, 6656)])
            {
                live.push(self.alloc(bytes * width * DRAFT_BLOCK));
            }
        }
        // The W4A8 head also holds its FP32 sums, before and after the token's scale.
        let head = [2, 4, 4, 4, 4, 4, 4];
        for &bytes in &head[..if int4 { 7 } else { 5 }] {
            live.push(self.alloc(bytes * depth * core_llm::glimmer::VOCAB_SIZE as u64));
        }
        self.free(live);
        assert!(context <= room[0] && context + DRAFT_BLOCK <= room[1]);
    }

    fn others(&mut self, rows: u64, keys: u64, window: u64, live: &mut Vec<u64>) {
        for _ in 0..11 {
            for width in [6656, 19968, 19968, 19968, 6656, 4096, 256, 256, 4096, 6656] {
                live.push(self.alloc(2 * rows * width));
            }
        }
        // The head's product, then FP32 logits through the output multiplier and the soft cap.
        for bytes in [2, 4, 4, 4] {
            live.push(self.alloc(bytes * rows * core_llm::glimmer::VOCAB_SIZE as u64));
        }
        self.windows(keys, window);
        if (keys - rows).div_ceil(KEYS) != keys.div_ceil(KEYS) {
            let outgrown: Vec<_> = (0..26)
                .map(|_| self.alloc(512 * ((keys - rows).next_multiple_of(KEYS))))
                .collect();
            live.extend(outgrown);
        }
    }

    /// Every local layer writes its K/V into new buffers. The old ones are free once their layer
    /// has run, eleven layers later.
    fn windows(&mut self, keys: u64, block: u64) {
        let size = 512 * keys.min(WINDOW).next_multiple_of(block).min(WINDOW);
        let old = std::mem::take(&mut self.windows);
        for i in 0..2 * 39_usize {
            if let Some(&done) = i.checked_sub(2 * 9).and_then(|i| old.get(i)) {
                self.free(vec![done]);
            }
            let new = self.alloc(size);
            self.windows.push(new);
        }
        self.free(old.into_iter().skip(2 * 39 - 2 * 9).collect());
    }
}

/// The rows of a proposed block, whatever its depth, and the context rows it sees.
const DRAFT_BLOCK: u64 = 16;
const DRAFT_CONTEXT: u64 = WINDOW - 1;

/// The room of the draft's context K/V and of the K/V a block joins to them, by blocks of `block`.
fn draft_room(rows: u64, block: u64) -> [u64; 2] {
    [0, DRAFT_BLOCK].map(|t| (rows + t).next_multiple_of(block).min(DRAFT_CONTEXT + t))
}

/// The official draft of a target.
fn draft_plan(int4: bool) -> core_llm::glimmer::draft::DraftPlan {
    use core_llm::adapter::glimmer::Variant;
    use core_llm::glimmer::draft::{DraftPlan, DraftTier};
    let (target, tier, raw) = if int4 {
        let raw = include_str!("../../../../../contracts/core-llm/src/glimmer/draft/int4.json");
        (Variant::Int4, DraftTier::Int4, raw)
    } else {
        let raw = include_str!("../../../../../contracts/core-llm/src/glimmer/draft/bf16.json");
        (Variant::Bf16, DraftTier::Bf16, raw)
    };
    let raw = serde_json::from_str(raw).unwrap();
    DraftPlan::new(target, core_llm::DecodeBackend::Mlx, tier, &raw).unwrap()
}

/// What the price holds for the local K/V in use.
fn windows_in_use(end: u64) -> u64 {
    39 * 1024 * end.next_multiple_of(KEYS).min(WINDOW)
}

/// Run steps whose row counts repeat `rows` over `new` tokens after a prompt. Return the peak, the
/// limit and the number of releases.
fn run(
    prompt: usize,
    new: u32,
    rows: &[u64],
    blocks: [u64; 2],
    [periodic, check]: [bool; 2],
) -> (u64, u64, usize) {
    let width = *rows.iter().max().unwrap() as u32 - 1;
    let prices = crate::provider::glimmer::test_step_prices(prompt, new, width, None);
    let _held = StepMemory::begin(prices);
    let mut cache = Cache::default();
    let end = prompt as u64 + u64::from(new);
    let mut keys = prompt as u64;
    cache.windows(keys, blocks[1]);
    let mut release = crate::decode::BufferRelease::new();
    release.count(1);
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
        cache.step(rows, keys, blocks);
        if release.count(rows as usize) && periodic {
            cache.clear();
        }
    }
    let limit = prices.limit + windows_in_use(end);
    (cache.peak, limit, StepMemory::releases())
}

const PLAIN: &[u64] = &[1];
const DEPTH: &[u64] = &[4];
const CHANGING: &[u64] = &[1, 13, 2, 7, 4, 9, 3, 11, 5, 8, 6, 12, 10];

const WHOLE: [u64; 2] = [KEYS, KEYS];

/// Every case stays inside the price with the check, even without the release that every loop makes
/// after 256 tokens. The last column says whether the case needs the check beside that release.
#[test]
fn cached_sizes_stay_inside_the_price() {
    for (prompt, new, rows, needed) in [
        (17_161, 8_192, PLAIN, false),
        (17_161, 8_192, DEPTH, false),
        (17_161, 2_048, CHANGING, false),
        (126_976, 4_096, PLAIN, false),
        (126_976, 4_096, DEPTH, false),
        (126_976, 4_096, CHANGING, true),
        (20, 8_192, PLAIN, false),
        (20, 2_048, PLAIN, false),
        (20, 4_096, CHANGING, true),
    ] {
        let peak = |periodic, check| run(prompt, new, rows, WHOLE, [periodic, check]);
        let (checked, limit, releases) = peak(false, true);
        let [(both, ..), (periodic, ..), (neither, ..)] =
            [peak(true, true), peak(true, false), peak(false, false)];
        println!("{prompt} + {new} {rows:?}: limit {limit}, check {checked} ({releases} releases), both {both}, periodic {periodic}, neither {neither}");
        assert!(checked <= limit && both <= limit, "{prompt} {rows:?}");
        let steps = u64::from(new) * rows.len() as u64 / rows.iter().sum::<u64>();
        assert!(releases as u64 <= steps, "{prompt} {rows:?}");
        assert_eq!(periodic > limit, needed, "{prompt} {rows:?}");
    }
}

/// The BF16 and INT4 builds have only the periodic release. The rest of their price covers what a
/// growing local window leaves behind between two of them. INT4 has the same terms and fewer live
/// layers. This leaves out the driver's own share of the price.
#[test]
fn growing_local_windows_fit_the_bf16_price() {
    for (rows, block, fits) in [(1, KEYS, true), (4, KEYS, true), (1, 1, false)] {
        let mode = core_llm::glimmer::source::Mode::Bf16;
        let width = rows as u32 - 1;
        let price = crate::provider::glimmer::test_step_price(mode, 20, 2_048, width, None);
        let mut cache = Cache::default();
        cache.windows(20, block);
        let mut release = crate::decode::BufferRelease::new();
        release.count(1);
        for keys in (20..=2_068).step_by(rows).skip(1) {
            cache.bf16_step(rows as u64, keys, block);
            if release.count(rows) {
                cache.clear();
            }
        }
        println!("{rows} rows, blocks of {block}: {} of {price}", cache.peak);
        assert_eq!(cache.peak <= price, fits, "{rows} {block}");
    }
}

/// Drafted steps of a 20-token prompt. `kept` says how many tokens each verified block keeps.
/// Returns the peak, the price and, on MLX Q8, the releases that its check asked for.
fn drafted(
    mode: Mode,
    new: u32,
    rows: &[u64],
    kept: impl Fn(u64) -> u64,
    block: u64,
) -> (u64, u64, usize) {
    let int4 = matches!(mode, Mode::Int4 { .. });
    let plan = draft_plan(int4);
    let width = *rows.iter().max().unwrap() as u32 - 1;
    let end = 20 + u64::from(new);
    let prices = crate::provider::glimmer::test_step_prices(20, new, width, Some(&plan));
    let held = (mode == Mode::MlxQ8).then(|| StepMemory::begin(prices));
    let price = match held {
        Some(_) => prices.limit + windows_in_use(end),
        None => crate::provider::glimmer::test_step_price(mode, 20, new, width, Some(&plan)),
    };
    let mut cache = Cache::default();
    cache.windows(20, KEYS);
    let mut release = crate::decode::BufferRelease::new();
    release.count(1);
    let (mut keys, mut fed) = (20, 20);
    for &rows in rows.iter().cycle() {
        if keys + rows > end {
            break;
        }
        let context = keys.min(DRAFT_CONTEXT);
        let room = draft_room(context, block);
        let ((), asked) = recorded(|| {
            before_draft_keys(room[0], room[1]).unwrap();
            before_draft_rows(DRAFT_BLOCK).unwrap();
        });
        if !asked.is_empty() {
            cache.clear();
        }
        cache.propose(fed, context, rows - 1, room, int4);
        let ((), asked) = recorded(|| before_step(rows, &[keys + rows]).unwrap());
        if !asked.is_empty() {
            cache.clear();
        }
        match mode {
            Mode::MlxQ8 => cache.step(rows, keys + rows, WHOLE),
            Mode::Bf16 => cache.bf16_step(rows, keys + rows, KEYS),
            Mode::Int4 { .. } => cache.int4_step(mode, rows, keys + rows, KEYS),
            _ => unreachable!("not an MLX build"),
        }
        fed = kept(rows);
        keys += fed;
        if keys > WINDOW {
            // A full window is cut back to its kept rows.
            cache.windows(keys, KEYS);
        }
        if release.count(fed as usize) {
            cache.clear();
        }
    }
    (cache.peak, price, StepMemory::releases())
}

/// The draft's context grows with every step too. BF16 and INT4 have only the periodic release.
/// Without room for whole blocks, the K/V of the draft pass their price.
#[test]
fn drafted_steps_stay_inside_the_price() {
    let int4 = [
        (W4A8, Kv::Int4),
        (W4A8, Kv::Bf16),
        (W4A16, Kv::Int4),
        (W4A16, Kv::Bf16),
    ]
    .map(|(activation, kv)| Mode::Int4 { activation, kv });
    let modes = [Mode::Bf16, Mode::MlxQ8].into_iter().chain(int4);
    for mode in modes {
        for new in [2_048, 4_096] {
            for (name, rows) in [
                ("1", &[2][..]),
                ("3", &[4]),
                ("12", &[13]),
                ("changing", CHANGING),
            ] {
                for (keeps, all) in [("all", true), ("one", false)] {
                    let kept = |rows| if all { rows } else { 1 };
                    let (peak, price, releases) = drafted(mode, new, rows, kept, KEYS);
                    println!(
                        "{mode:?} 20 + {new}, depth {name}, keeps {keeps}: {} of {} MB, {releases} releases",
                        peak / 1_000_000, price / 1_000_000
                    );
                    assert!(peak <= price, "{mode:?} {new} {name} {keeps}");
                }
            }
            if mode != Mode::MlxQ8 {
                let (peak, price, _) = drafted(mode, new, CHANGING, |rows| rows, 1);
                println!("{} MB without blocks", peak / 1_000_000);
                assert!(peak > price, "{mode:?} {new}");
            }
        }
    }
}

/// A request for a few tokens has the lowest price, and its first step already holds the sums of its
/// attention.
#[test]
fn short_requests_hold_their_attention_sums_inside_the_price() {
    let int4 = |activation, kv| Mode::Int4 { activation, kv };
    let mut least = (u64::MAX, String::new());
    for mode in [
        Mode::Bf16,
        int4(W4A8, Kv::Int4),
        int4(W4A8, Kv::Bf16),
        int4(W4A16, Kv::Int4),
        int4(W4A16, Kv::Bf16),
    ] {
        for (prompt, new) in [
            (1, 1),
            (1, 16),
            (20, 1),
            (20, 256),
            (17_161, 1),
            (17_161, 256),
        ] {
            for rows in [1, 2, 4, 13] {
                let width = rows as u32 - 1;
                let price =
                    crate::provider::glimmer::test_step_price(mode, prompt, new, width, None);
                let mut cache = Cache::default();
                cache.windows(prompt as u64, KEYS);
                for step in 1..=u64::from(new) {
                    let keys = prompt as u64 + step + u64::from(width);
                    match mode {
                        Mode::Bf16 => cache.bf16_step(rows, keys, KEYS),
                        _ => cache.int4_step(mode, rows, keys, KEYS),
                    }
                }
                let what = format!("{mode:?} {prompt} + {new}, {rows} rows");
                assert!(cache.peak <= price, "{what}: {} > {price}", cache.peak);
                least = least.min((price - cache.peak, what));
            }
        }
    }
    println!("{} MB free for {}", least.0 / 1_000_000, least.1);
}

/// The tiles that a prefill submits ahead, with those that MLX keeps for another size, fit their price.
#[test]
fn prefill_weight_tiles_fit_the_int4_price() {
    let peak = Cache::prefill_tiles();
    println!(
        "{} of {} MB",
        peak >> 20,
        crate::models::llama::INT4_SCRATCH >> 20
    );
    assert!(peak <= crate::models::llama::INT4_SCRATCH);
}

/// Widening to whole key blocks removes most of the growth between two periodic releases.
#[test]
fn whole_key_blocks_leave_fewer_sizes_behind() {
    let (blocks, ..) = run(19_201, 254, PLAIN, WHOLE, [false; 2]);
    let (pages, ..) = run(19_201, 254, PLAIN, [1, KEYS], [false; 2]);
    println!("{blocks} with blocks, {pages} without");
    assert!(blocks < pages / 2);
}

/// A step releases before it brings a new size, never because it repeats one.
#[test]
fn a_release_needs_a_new_size() {
    let prices = crate::provider::glimmer::test_step_prices(126_976, 4_096, 12, None);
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

/// A step counts the new copy of every local K/V and three FP32 copies of its logits.
#[test]
fn local_windows_and_logits_are_counted() {
    let mut prices = crate::provider::glimmer::test_step_prices(20, 4_096, 3, None);
    prices.limit = u64::MAX;
    let _held = StepMemory::begin(prices);
    let mut rest = Vec::new();
    for (rows, keys, window) in [(1, 300, 512), (4, 300, 512), (1, 3_000, WINDOW)] {
        before_step(rows, &[keys]).unwrap();
        LEDGER.with_borrow(|l| {
            let held = &l.as_ref().unwrap().held;
            let class = Class::Window {
                lane: 0,
                keys: window,
            };
            assert_eq!(held[&class], 39 * 1024 * window);
            let keys = keys.next_multiple_of(SCORE_KEYS);
            let class = Class::Rows {
                lane: 0,
                rows,
                keys,
            };
            let [.., scratch] = (prices.step)(rows, keys).unwrap();
            rest.push((held[&class] - scratch) / rows);
        });
    }
    let logits = 12 * core_llm::glimmer::VOCAB_SIZE as u64;
    assert_eq!(rest, [prices.row + logits; 3]);
}

/// The draft's context grows too.
#[test]
fn a_growing_draft_context_is_counted() {
    let mut prices = crate::provider::glimmer::test_step_prices(20, 2_048, 1, None);
    prices.draft_key = 8 << 10;
    prices.draft_row = 1 << 20;
    prices.limit = 64 << 20;
    let _held = StepMemory::begin(prices);
    let releases = (20..2_000)
        .filter(|&rows| {
            let [context, joined] = draft_room(rows, KEYS);
            let (out, asked) = recorded(|| before_draft_keys(context, joined));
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
        let model = lazy_model(model, Mode::MlxQ8).unwrap();
        let mut prices = crate::provider::glimmer::test_step_prices(20, 64, 3, None);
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
