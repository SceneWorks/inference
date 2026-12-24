//! Keep what MLX caches between the decode steps of an MLX Q8 Glimmer request inside its price.
//!
//! MLX serves an array from a freed buffer only if that buffer is at least as large. Steps whose
//! arrays differ in size (another row count, more keys, another group) therefore leave buffers
//! behind that no later step can take. The price holds the arrays of one step, so before a step
//! brings new sizes this counts them, and releases the cache once their sum would pass the price.
//!
//! It counts sizes instead of reading MLX's totals. Those include the buffers that the next step
//! will reuse, and every other model in the process: one that loads would force a release, and one
//! that unloads would hide a needed one.
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Arrays that a later step can reuse only if it has the same class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Class {
    /// The widened K/V of `lane` at a capacity of `keys`.
    Keys { lane: usize, keys: u64 },
    /// The K/V that `lane` frees when its cache grows to a capacity of `keys`.
    Outgrown { lane: usize, keys: u64 },
    /// The local K/V of `lane`, which every step writes into new buffers of `keys` keys.
    Window { lane: usize, keys: u64 },
    /// The other arrays of a target step, with its logits.
    Rows { lane: usize, rows: u64, keys: u64 },
    /// The draft's context K/V with room for `rows` rows, the old arrays and the new ones.
    DraftContext { rows: u64 },
    /// The same K/V joined to those of a block, with room for `rows` rows.
    DraftJoined { rows: u64 },
    /// The other arrays of a block that the draft proposes.
    DraftRows { rows: u64 },
}

/// The bytes of each class for one request, or for the smallest one of a group.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prices {
    /// What the classes that are held together may take, per sequence.
    pub(crate) limit: u64,
    /// Of a step's row beyond [`Prices::step`], of its logits, and of a row that the draft proposes.
    pub(crate) row: u64,
    pub(crate) logits: u64,
    pub(crate) draft_row: u64,
    /// Of a row in one copy of the draft's K/V.
    pub(crate) draft_key: u64,
    /// The target's `[keys, outgrown, window, rest]` for `(rows, keys)`.
    pub(crate) step: fn(u64, u64) -> Option<[u64; 4]>,
}

#[derive(Debug)]
struct Ledger {
    prices: Prices,
    lanes: Option<usize>,
    held: BTreeMap<Class, u64>,
    releases: usize,
}

/// The keys at which the arrays of a step change size.
pub(crate) const KEYS: u64 = crate::primitives::kv_cache::KV_BLOCK_TOKENS as u64;
/// A row's scores of 32 heads take 128 bytes per key, so they grow by a page of 16 KiB.
const SCORE_KEYS: u64 = 128;
const WINDOW: u64 = core_llm::glimmer::SLIDING_WINDOW as u64;

impl Ledger {
    fn new(prices: Prices) -> Self {
        Self {
            prices,
            lanes: None,
            held: BTreeMap::new(),
            releases: 0,
        }
    }

    /// Whether the cache must be released before the arrays of `next` are allocated.
    fn admit(&mut self, lanes: Option<usize>, next: &[(Class, u64)]) -> bool {
        let limit = self
            .prices
            .limit
            .saturating_mul(self.lanes.or(lanes).unwrap_or(1) as u64);
        let new: Vec<_> = next
            .iter()
            .filter(|(c, _)| !self.held.contains_key(c))
            .collect();
        let total = self
            .held
            .values()
            .chain(new.iter().map(|(_, bytes)| bytes))
            .fold(0_u64, |sum, &bytes| sum.saturating_add(bytes));
        // A sequence that left the group takes its share of the price with it.
        let regrouped = matches!((self.lanes, lanes), (Some(a), Some(b)) if a != b);
        let outgrows = !new.is_empty() && total > limit;
        let release = !self.held.is_empty() && (regrouped || outgrows);
        if release {
            self.held.clear();
            self.releases += 1;
        }
        self.lanes = lanes.or(self.lanes);
        self.held.extend(next.iter().copied());
        release
    }

    fn target(&mut self, rows: u64, keys: &[u64]) -> crate::Result<bool> {
        let mut next = Vec::with_capacity(4 * keys.len());
        for (lane, &keys) in keys.iter().enumerate() {
            let [capacity, scores] = [KEYS, SCORE_KEYS].map(|n| keys.div_ceil(n) * n);
            let priced = |keys| {
                (self.prices.step)(rows, keys)
                    .ok_or_else(|| crate::Error::Msg("Glimmer step price overflow".into()))
            };
            let [widened, outgrown, window, _] = priced(capacity)?;
            let [_, _, _, rest] = priced(scores)?;
            let row = self.prices.row.saturating_add(self.prices.logits);
            let rest = rest.saturating_add(rows.saturating_mul(row));
            next.push((
                Class::Keys {
                    lane,
                    keys: capacity,
                },
                widened,
            ));
            if (keys - rows).div_ceil(KEYS) != keys.div_ceil(KEYS) {
                let class = Class::Outgrown {
                    lane,
                    keys: capacity,
                };
                next.push((class, outgrown));
            }
            next.push((
                Class::Window {
                    lane,
                    keys: capacity.min(WINDOW),
                },
                window,
            ));
            next.push((
                Class::Rows {
                    lane,
                    rows,
                    keys: scores,
                },
                rest,
            ));
        }
        Ok(self.admit(Some(keys.len()), &next))
    }

    fn draft_keys(&mut self, context: u64, joined: u64) -> bool {
        let copies = |n: u64, rows: u64| (n * rows).saturating_mul(self.prices.draft_key);
        let next = [
            (Class::DraftContext { rows: context }, copies(2, context)),
            (Class::DraftJoined { rows: joined }, copies(1, joined)),
        ];
        self.admit(None, &next)
    }

    fn draft_rows(&mut self, rows: u64) -> bool {
        let bytes = rows.saturating_mul(self.prices.draft_row);
        self.admit(None, &[(Class::DraftRows { rows }, bytes)])
    }
}

thread_local! {
    static LEDGER: RefCell<Option<Ledger>> = const { RefCell::new(None) };
    #[cfg(test)]
    static RELEASED: RefCell<Option<Vec<&'static str>>> = const { RefCell::new(None) };
    #[cfg(all(test, feature = "model-inference-proof"))]
    static TOTAL: std::cell::Cell<(usize, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// While it lives, the steps of this thread stay inside `prices`.
pub(crate) struct StepMemory {
    before: Option<Ledger>,
}

impl StepMemory {
    pub(crate) fn begin(prices: Prices) -> Self {
        Self {
            before: LEDGER.replace(Some(Ledger::new(prices))),
        }
    }

    /// How often this request released the cache between steps so far.
    #[cfg(test)]
    pub(crate) fn releases() -> usize {
        LEDGER.with_borrow(|l| l.as_ref().map_or(0, |l| l.releases))
    }
}

#[cfg(all(test, feature = "model-inference-proof"))]
impl StepMemory {
    pub(crate) fn limit() -> u64 {
        LEDGER.with_borrow(|l| l.as_ref().map_or(0, |l| l.prices.limit))
    }
}

/// Every release of this thread and the nanoseconds they took, over all requests.
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) fn released() -> (usize, u64) {
    TOTAL.get()
}

impl Drop for StepMemory {
    fn drop(&mut self) {
        LEDGER.set(self.before.take());
    }
}

fn before(admit: impl FnOnce(&mut Ledger) -> crate::Result<bool>) -> crate::Result<()> {
    let release = LEDGER.with_borrow_mut(|l| l.as_mut().map_or(Ok(false), admit))?;
    if release {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let start = std::time::Instant::now();
        release_cache()?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        TOTAL.with(|t| {
            let (n, ns) = t.get();
            t.set((n + 1, ns + start.elapsed().as_nanos() as u64));
        });
    }
    Ok(())
}

/// Call before a target step of `rows` rows; `keys` has each sequence's keys with those rows.
pub(crate) fn before_step(rows: u64, keys: &[u64]) -> crate::Result<()> {
    before(|l| l.target(rows, keys))
}

/// Call before the draft's context takes new arrays with room for `context` rows, and a block joins
/// them to its own in arrays with room for `joined` rows.
pub(crate) fn before_draft_keys(context: u64, joined: u64) -> crate::Result<()> {
    before(|l| Ok(l.draft_keys(context, joined)))
}

/// Call before the draft computes a block of `rows` rows.
pub(crate) fn before_draft_rows(rows: u64) -> crate::Result<()> {
    before(|l| Ok(l.draft_rows(rows)))
}

/// The end of a prefill has released the cache itself.
pub(crate) fn forget() {
    LEDGER.with_borrow_mut(|l| {
        if let Some(l) = l {
            l.held.clear();
            l.lanes = None;
        }
    });
}

/// Wait for the device, then release. The submitted step still owns buffers that are not in the
/// cache yet, and an evaluation can return before Metal's completion handler has freed them.
fn release_cache() -> crate::Result<()> {
    use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
    #[cfg(test)]
    if RELEASED.with_borrow_mut(|r| r.as_mut().map(|r| r.extend(["wait", "clear"])).is_some()) {
        return Ok(());
    }
    mlx_layers::exec_policy::MlxExecPolicy::new().synchronize()?;
    mlx_rs::memory::clear_cache();
    Ok(())
}

/// Run `f` and return the releases it asked for, without touching MLX.
#[cfg(test)]
pub(crate) fn recorded<T>(f: impl FnOnce() -> T) -> (T, Vec<&'static str>) {
    RELEASED.set(Some(Vec::new()));
    let out = f();
    (out, RELEASED.take().unwrap())
}

#[cfg(test)]
pub(crate) mod tests;
