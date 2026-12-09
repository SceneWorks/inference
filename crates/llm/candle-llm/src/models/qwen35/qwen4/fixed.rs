//! A Qwen4 decode step over state at fixed addresses (SW-F394), so a CUDA graph can replay it.
//!
//! A prompt's forward replaces the rows its successor reads ([`Trail`], [`IndexState`]) and works
//! out on the host which tokens each query may read. The step here does neither: what it keeps lives
//! in buffers of a fixed size, written in place, and everything that depends on the step's position
//! is in [`Fixed::index`] and [`Fixed::bounds`], which [`Decoder::stage`] writes on the host before
//! the step together with the step's rows of the n-gram table and of the token embedding. Those two
//! tables are in system memory on a GPU.
//!
//! The buffers have room for the whole request, and a step works over the part of them that its
//! position calls for ([`Size::up_to`]).

use super::*;
use crate::decode::graph::capturing;
use crate::primitives::storage_address;

/// Longest step.
const MAX: usize = MAX_DEVICE_STEP_TOKENS;

/// What the positions a step works over are rounded up to, at least. In a published model scoring the
/// groups of 1,000 positions costs a step 0.03 ms, and a CUDA graph per length of step is recorded
/// anew each time the number changes, in about the time of ten steps.
const SPAN: usize = 1024;

/// The buffers of one sequence.
#[derive(Debug)]
pub(in super::super) struct Fixed {
    size: Size,
    /// [`Size::index`].
    index: Tensor,
    /// `[3, MAX]`, per query of the step: how many groups are complete at its position, the first
    /// token after them, and the token after its own.
    bounds: Tensor,
    /// The embeddings of the step's tokens `[1, MAX, hidden]`.
    embeds: Tensor,
    /// One per lookup layer: the step's table rows `[1, MAX, embed_dim]`.
    table_rows: Vec<Tensor>,
    /// One per lookup layer: the convolution's newest input rows, position `p` in row
    /// `p % Size::tail_rows`. Rows of positions before the first token are zero.
    tails: Vec<Tensor>,
    /// One per attention layer: [`IndexState::recent`] the same way, in `Size::recent_rows` rows.
    recent: Vec<Tensor>,
    /// One per attention layer: [`IndexState::keys`], the rows after the last complete group
    /// undefined.
    keys: Vec<Tensor>,
    /// `0, 1, 2, …`, as many as there are groups, or tokens in one.
    numbers: Tensor,
    /// `[Size::groups]`: see [`Ordinals`].
    descending: Tensor,
    /// The position and tokens the buffers up to [`Self::table_rows`] were written for.
    staged: Option<(usize, Vec<u32>)>,
    /// They were written since the last step, so the step need not look at its tokens.
    fresh: bool,
    /// Set while the newest state is here and not in the sequence's trails.
    held: Option<Held>,
}

/// Which positions the ring buffers have rows of.
#[derive(Clone, Copy, Debug)]
struct Held {
    /// The first position the trails had a row of.
    tails_from: usize,
    recent_from: usize,
    /// The position after the last one ever written.
    written: usize,
}

/// What the queries of a step may read, for every attention layer.
pub(in super::super) struct Visible {
    /// `[n, groups]`: `1` for the groups that are complete at the query.
    pub(super) complete: Tensor,
    own: Own,
}

/// What the buffers are sized by.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct Size {
    /// Positions the sequence can hold.
    tokens: usize,
    /// Positions a rollback may return.
    keep: usize,
    reach: usize,
    group: usize,
    budget: usize,
    /// Widths of a token's embedding, a table row, a convolution input row, a group key and a
    /// [`Fixed::recent`] row.
    hidden: usize,
    embed: usize,
    tail: usize,
    key: usize,
    recent: usize,
    lookups: usize,
    attentions: usize,
    dtype: DType,
}

impl Size {
    pub(in super::super) fn new(
        qwen4: &Qwen4Moe,
        cfg: &Qwen35Config,
        dtype: DType,
        attentions: usize,
        tokens: usize,
        keep: usize,
    ) -> Self {
        let (ngram, index) = (&qwen4.ngram, qwen4.sparse_attention);
        let hidden = cfg.hidden_size.max(0) as usize;
        Self {
            tokens,
            keep,
            reach: (ngram.conv_kernel - 1) * ngram.ngram_size,
            group: index.group_size,
            budget: index.budget_groups(),
            hidden,
            embed: ngram.embed_dim,
            tail: qwen4.residual_streams.count * hidden,
            key: index.head_dim,
            recent: index.head_dim + 2 * cfg.rotary_dim().max(0) as usize,
            lookups: ngram.layers.len(),
            attentions,
            dtype,
        }
    }

    #[cfg(test)]
    pub(super) fn tokens(&self) -> usize {
        self.tokens
    }

    /// The same buffers as far as a step at position `at` reads them: up to its own tokens, rounded up
    /// to [`SPAN`] or to a sixteenth of the next power of two. The rounding is small beside the
    /// position, and the number changes eight times at most while a long context doubles. It
    /// depends on nothing but `at`, so a sequence that goes back finds what it had there.
    pub(in super::super) fn up_to(&self, at: usize) -> Self {
        let end = at + MAX;
        let step = SPAN.max(end.next_power_of_two() / 16);
        Self {
            tokens: end.next_multiple_of(step).min(self.tokens),
            ..*self
        }
    }

    /// Enough that a step never overwrites a row that it, or a step after a rollback, still reads,
    /// nor reads a written row for a position before the first token.
    fn tail_rows(&self) -> usize {
        self.reach + self.keep + MAX
    }

    fn recent_rows(&self) -> usize {
        self.group + self.keep + MAX
    }

    /// Groups a step of `n` tokens can complete.
    fn completes(&self, n: usize) -> usize {
        (n - 1) / self.group + 1
    }

    /// Groups that can be complete within `tokens`. The device sort takes whole rows of [`SORT_WIDTH`].
    fn groups(&self) -> usize {
        let groups = (self.tokens / self.group).max(1);
        match groups > SORT_WIDTH {
            true => groups.next_multiple_of(SORT_WIDTH),
            false => groups,
        }
    }

    /// A step may write the key of a group it does not complete.
    fn key_rows(&self) -> usize {
        self.groups() + self.completes(MAX)
    }

    /// Whether a query may have more complete groups within `tokens` than it reads.
    fn selects(&self) -> bool {
        self.tokens / self.group > self.budget
    }

    /// Where the parts of [`Fixed::index`] start: the rows of [`Fixed::tails`] the step's tokens go
    /// to, the rows of the convolution's window from `reach` before the first token on, the rows of
    /// [`Fixed::recent`] the tokens go to, the rows of the tokens of every group the step may
    /// complete, and the first such group; then its length.
    fn index(&self) -> [usize; 6] {
        let window = MAX;
        let recent = window + self.reach + MAX;
        let members = recent + MAX;
        let first = members + self.completes(MAX) * self.group;
        [0, window, recent, members, first, first + 1]
    }

    /// Bytes of [`Fixed`]'s tensors.
    pub(in super::super) fn bytes(&self) -> u64 {
        let rows = MAX * self.hidden
            + self.lookups * (MAX * self.embed + self.tail_rows() * self.tail)
            + self.attentions * (self.recent_rows() * self.recent + self.key_rows() * self.key);
        let numbers = self.index()[5] + 3 * MAX + self.numbers() + self.groups();
        (rows * self.dtype.size_in_bytes() + numbers * 4) as u64
    }

    fn numbers(&self) -> usize {
        self.group.max(self.groups())
    }
}

impl Fixed {
    pub(in super::super) fn new(size: Size, device: &Device) -> Result<Self> {
        let rows = |layers: usize, rows: usize, width: usize| -> Result<Vec<Tensor>> {
            (0..layers)
                .map(|_| Ok(Tensor::zeros((1, rows, width), size.dtype, device)?))
                .collect()
        };
        Ok(Self {
            index: Tensor::zeros(size.index()[5], DType::U32, device)?,
            bounds: Tensor::zeros((3, MAX), DType::F32, device)?,
            embeds: Tensor::zeros((1, MAX, size.hidden), size.dtype, device)?,
            table_rows: rows(size.lookups, MAX, size.embed)?,
            tails: rows(size.lookups, size.tail_rows(), size.tail)?,
            recent: rows(size.attentions, size.recent_rows(), size.recent)?,
            keys: rows(size.attentions, size.key_rows(), size.key)?,
            numbers: Tensor::arange(0f32, size.numbers() as f32, device)?,
            descending: countdown(size.groups(), device)?,
            size,
            staged: None,
            fresh: false,
            held: None,
        })
    }

    /// Every buffer a step reads or writes.
    fn buffers(&self) -> impl Iterator<Item = &Tensor> {
        let Self {
            index,
            bounds,
            embeds,
            numbers,
            descending,
            ..
        } = self;
        [index, bounds, embeds, numbers, descending]
            .into_iter()
            .chain(&self.table_rows)
            .chain(&self.tails)
            .chain(&self.recent)
            .chain(&self.keys)
    }

    pub(in super::super) fn bytes(&self) -> usize {
        self.buffers().map(tensor_bytes).sum()
    }

    fn addresses(&self) -> Result<Vec<usize>> {
        self.buffers().map(storage_address).collect()
    }

    pub(in super::super) fn held(&self) -> bool {
        self.held.is_some()
    }

    /// The sequence went back to an earlier position.
    pub(in super::super) fn rewound(&mut self) {
        self.fresh = false;
    }

    pub(in super::super) fn reset(&mut self) {
        self.staged = None;
        self.fresh = false;
        self.held = None;
    }

    /// Whether the rows the state after `n` tokens is made of are still here.
    pub(in super::super) fn can_rollback_to(&self, n: usize) -> bool {
        let (tails_from, recent_from) = self.first_rows();
        tails_from <= n.saturating_sub(self.size.reach)
            && recent_from <= n / self.size.group * self.size.group
    }

    /// The first position that still has a row in [`Self::tails`] and in [`Self::recent`].
    fn first_rows(&self) -> (usize, usize) {
        let Some(held) = self.held else {
            return (usize::MAX, usize::MAX);
        };
        let kept = |from: usize, rows: usize| from.max(held.written.saturating_sub(rows));
        (
            kept(held.tails_from, self.size.tail_rows()),
            kept(held.recent_from, self.size.recent_rows()),
        )
    }

    /// Take over the state of `tails` and `indexes`, which end at position `end`.
    fn hold(&mut self, tails: &[Trail], indexes: &[IndexState], end: usize) -> Result<()> {
        let fill = |ring: &Tensor, trail: &Trail| -> Result<()> {
            let (_, rows, width) = ring.dims3()?;
            let from = trail.start.max(end.saturating_sub(rows));
            let zero = Tensor::zeros((1, 1, width), ring.dtype(), ring.device())?;
            let source = match &trail.rows {
                Some(kept) => Tensor::cat(
                    &[&zero, &kept.narrow(1, from - trail.start, end - from)?],
                    1,
                )?,
                None => zero,
            };
            let mut order = vec![0u32; rows];
            for position in from..end {
                order[position % rows] = (position - from + 1) as u32;
            }
            let order = Tensor::from_vec(order, rows, ring.device())?;
            Ok(ring.slice_set(&source.index_select(&order, 1)?, 1, 0)?)
        };
        for (ring, trail) in self.tails.iter().zip(tails) {
            fill(ring, trail)?;
        }
        for ((ring, keys), index) in self.recent.iter().zip(&self.keys).zip(indexes) {
            fill(ring, &index.recent)?;
            if let Some(complete) = &index.keys {
                keys.slice_set(&complete.contiguous()?, 1, 0)?;
            }
        }
        let from = |trails: &mut dyn Iterator<Item = &Trail>| trails.map(|t| t.start).max();
        self.held = Some(Held {
            tails_from: from(&mut tails.iter()).unwrap_or(0),
            recent_from: from(&mut indexes.iter().map(|i| &i.recent)).unwrap_or(0),
            written: end,
        });
        Ok(())
    }

    /// Copies of the rows `from..to` of a ring.
    fn trail(ring: &Tensor, from: usize, to: usize) -> Result<Trail> {
        let slots = ring.dim(1)?;
        let rows = match from == to {
            true => None,
            false => {
                let order = (from..to).map(|p| (p % slots) as u32).collect::<Vec<_>>();
                let order = Tensor::from_vec(order, to - from, ring.device())?;
                Some(ring.index_select(&order, 1)?)
            }
        };
        Ok(Trail {
            rows,
            start: from,
            end: to,
            spans: Vec::new(),
        })
    }

    /// The state after the first `n` tokens as trails that reach back `tail_rows` and
    /// `recent_rows` tokens, as far as their rows are here.
    pub(in super::super) fn trails(
        &self,
        n: usize,
        tail_rows: usize,
        recent_from: usize,
    ) -> Result<(Vec<Trail>, Vec<IndexState>)> {
        if !self.can_rollback_to(n) {
            return Err(Error::Msg(format!("Qwen4: no state was kept at {n}")));
        }
        let (tails_first, recent_first) = self.first_rows();
        let tails = self
            .tails
            .iter()
            .map(|ring| Self::trail(ring, n.saturating_sub(tail_rows).max(tails_first), n));
        let indexes = self.recent.iter().zip(&self.keys).map(|(ring, keys)| {
            let groups = n / self.size.group;
            Ok(IndexState {
                keys: match groups {
                    0 => None,
                    _ => Some(keys.narrow(1, 0, groups)?.force_contiguous()?),
                },
                recent: Self::trail(ring, recent_from.max(recent_first), n)?,
            })
        });
        Ok((
            tails.collect::<Result<_>>()?,
            indexes.collect::<Result<_>>()?,
        ))
    }

    /// [`trails`](Self::trails) that a rollback can go back on as far as these buffers can.
    pub(in super::super) fn all_trails(&self, n: usize) -> Result<(Vec<Trail>, Vec<IndexState>)> {
        let size = self.size;
        let oldest = n.saturating_sub(size.keep) / size.group * size.group;
        self.trails(n, size.reach + size.keep, oldest)
    }

    /// Empty buffers of the same size.
    pub(in super::super) fn like(&self) -> Result<Self> {
        Self::new(self.size, self.index.device())
    }

    /// Write what the step of `ids` at position `at` reads of the host, `embeds` being their
    /// embeddings and `rows` their table rows.
    fn write(&mut self, at: usize, ids: &[u32], embeds: &Tensor, rows: &[Tensor]) -> Result<()> {
        let (size, device) = (self.size, self.index.device());
        let (tail_rows, recent_rows) = (size.tail_rows(), size.recent_rows());
        let first = at / size.group;
        let slots = |from: usize, n: usize, rows: usize| (from..from + n).map(move |p| p % rows);
        let index = slots(at, MAX, tail_rows)
            // Positions before the first token, shifted by the ring's length to stay positive.
            .chain(slots(
                at + tail_rows - size.reach,
                size.reach + MAX,
                tail_rows,
            ))
            .chain(slots(at, MAX, recent_rows))
            .chain(slots(
                first * size.group,
                size.completes(MAX) * size.group,
                recent_rows,
            ))
            .chain([first])
            .map(|i| i as u32)
            .collect::<Vec<_>>();
        let complete = |row: usize| (at + row + 1) / size.group;
        let bounds = (0..MAX)
            .map(complete)
            .chain((0..MAX).map(|row| complete(row) * size.group))
            .chain((0..MAX).map(|row| at + row + 1))
            .map(|bound| bound as f32)
            .collect::<Vec<_>>();
        self.staged = None;
        self.index
            .slice_set(&Tensor::from_vec(index, self.index.dim(0)?, device)?, 0, 0)?;
        self.bounds
            .slice_set(&Tensor::from_vec(bounds, (3, MAX), device)?, 0, 0)?;
        self.embeds.slice_set(embeds, 1, 0)?;
        for (buffer, rows) in self.table_rows.iter().zip(rows) {
            buffer.slice_set(rows, 1, 0)?;
        }
        self.staged = Some((at, ids.to_vec()));
        Ok(())
    }

    /// Put the rows `new` `[1, n, width]` into `ring` where the index says, starting at `slots`.
    fn push(&self, ring: &Tensor, new: &Tensor, slots: usize) -> Result<()> {
        let new = new.contiguous()?;
        for row in 0..new.dim(1)? {
            candle_quant_kernels::write_rows_at(
                ring,
                &new.narrow(1, row, 1)?,
                &self.index.narrow(0, slots + row, 1)?,
                1,
            )?;
        }
        Ok(())
    }

    /// The embeddings of the step's `n` tokens.
    pub(in super::super) fn embeds(&self, n: usize) -> Result<Tensor> {
        Ok(self.embeds.narrow(1, 0, n)?)
    }

    /// Run `lookup`, the `layer`th of its kind, over the step's streams.
    pub(in super::super) fn lookup(
        &self,
        lookup: &Lookup,
        layer: usize,
        streams: &Tensor,
    ) -> Result<Tensor> {
        let _timed = part("n-gram lookup layer", streams.device());
        let (n, [tails, window, ..]) = (streams.dim(1)?, self.size.index());
        let rows = self.table_rows[layer].narrow(1, 0, n)?;
        let (gated, input) = lookup.gated(streams, &rows)?;
        self.push(&self.tails[layer], &input, tails)?;
        let window = self.index.narrow(0, window, self.size.reach + n)?;
        let window = self.tails[layer].index_select(&window, 1)?;
        lookup.convolve(&gated, &window.to_dtype(DType::F32)?)
    }

    /// What the staged step works over.
    fn span(&self) -> Size {
        self.size
            .up_to(self.staged.as_ref().map_or(0, |(at, _)| *at))
    }

    /// What the step's queries may read. `None` when no query can have more groups than it reads.
    pub(in super::super) fn visible(&self, n: usize) -> Result<Option<Visible>> {
        let span = self.span();
        if !span.selects() {
            return Ok(None);
        }
        let bound = |i: usize| {
            self.bounds
                .narrow(0, i, 1)?
                .narrow(1, 0, n)?
                .reshape((n, 1))
        };
        let groups = self.numbers.narrow(0, 0, span.groups())?.unsqueeze(0)?;
        Ok(Some(Visible {
            complete: groups.broadcast_lt(&bound(0)?)?.to_dtype(DType::F32)?,
            own: Own::new(
                &self.numbers.narrow(0, 0, span.group)?,
                &bound(1)?,
                &bound(2)?,
            )?,
        }))
    }

    /// Add the step's tokens `x` to `index`, the `layer`th of its kind, and return what its queries
    /// read of what is [`visible`](Self::visible).
    pub(in super::super) fn select(
        &self,
        index: &GroupIndex,
        layer: usize,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        visible: Option<&Visible>,
    ) -> Result<Option<Reads>> {
        let timed = part("attention group index", x.device());
        let (n, size) = (x.dim(1)?, self.span());
        let [_, _, recent, members, first, _] = size.index();
        let qk = index.qk.forward(x)?;
        let raw = qk.narrow(D::Minus1, index.heads * index.head_dim, index.head_dim)?;
        let rows = Tensor::cat(&[&raw, cos, sin], D::Minus1)?;
        self.push(&self.recent[layer], &rows, recent)?;
        // The keys of all groups that a step of this length can complete. The ones this step does
        // not complete are written again by the step that does, and not read before.
        let groups = size.completes(n);
        let members = self.index.narrow(0, members, groups * size.group)?;
        let rows = self.recent[layer].index_select(&members, 1)?.reshape((
            1,
            groups,
            size.group,
            size.recent,
        ))?;
        let keys = &self.keys[layer];
        let first = self.index.narrow(0, first, 1)?;
        candle_quant_kernels::write_rows_at(keys, &index.key(&rows)?.contiguous()?, &first, 1)?;
        drop(timed);

        let Some(Visible { complete, own }) = visible else {
            return Ok(None);
        };
        let _timed = part("attention group selection", x.device());
        let queries = index.queries(&qk, cos, sin)?;
        let groups = size.groups();
        let keys = keys.narrow(1, 0, groups)?.squeeze(0)?;
        let scores = group_scores(&queries, &keys.to_dtype(DType::F32)?)?;
        // `-1` marks a group the query may not select.
        let scores = ((scores * complete)? + (complete - 1.0)?)?;
        let order = last(&self.descending, groups)?;
        Reads::new(&scores, size.budget, &order, own, size.dtype).map(Some)
    }
}

impl State {
    /// Give the state its buffers for steps at fixed addresses.
    pub(in super::super) fn with_fixed(mut self, size: Size, device: &Device) -> Result<Self> {
        self.fixed = Some(Box::new(Fixed::new(size, device)?));
        Ok(self)
    }

    /// Write `value` into the key of every group that is not complete after `n` tokens.
    #[cfg(test)]
    pub(super) fn fill_keys_from(&self, n: usize, value: f32) -> Result<()> {
        for keys in self.fixed.iter().flat_map(|fixed| &fixed.keys) {
            let from = n / self.group;
            keys.narrow(1, from, keys.dim(1)? - from)?
                .const_set(value.into())?;
        }
        Ok(())
    }

    /// Rebuild those buffers for a rollback of up to `keep` positions.
    pub(in super::super) fn retain(&mut self, keep: usize) -> Result<()> {
        if let Some(fixed) = &self.fixed {
            let size = Size { keep, ..fixed.size };
            let replacement = Fixed::new(size, fixed.index.device())?;
            self.settle()?;
            self.fixed = Some(Box::new(replacement));
        }
        Ok(())
    }

    /// Whether the newest state is in the buffers of [`Fixed`].
    pub(in super::super) fn held(&self) -> Option<&Fixed> {
        self.fixed.as_deref().filter(|fixed| fixed.held())
    }

    /// What a step recorded at the state's position depends on beside the step itself: the addresses
    /// it reads and writes, and how many positions it chooses from, zero where it reads all before it.
    pub(in super::super) fn recorded(&self) -> Result<Vec<usize>> {
        let Some(fixed) = self.fixed.as_deref() else {
            return Ok(Vec::new());
        };
        let mut recorded = fixed.addresses()?;
        let span = fixed.size.up_to(self.len);
        recorded.push(if span.selects() { span.tokens } else { 0 });
        Ok(recorded)
    }

    /// Put the newest state back where a prompt's forward reads it.
    pub(in super::super) fn settle(&mut self) -> Result<()> {
        if let Some(fixed) = self.held() {
            (self.tails, self.indexes) = fixed.all_trails(self.len)?;
        }
        if let Some(fixed) = &mut self.fixed {
            fixed.reset();
        }
        Ok(())
    }

    /// The buffers for a step of `n` tokens, if [`Decoder::stage`] has written them for one at the
    /// state's position.
    pub(in super::super) fn staged(&self, n: usize) -> Option<&Fixed> {
        self.fixed.as_deref().filter(|fixed| {
            fixed.fresh
                && fixed.held()
                && matches!(&fixed.staged, Some((at, ids)) if *at == self.len && ids.len() == n)
        })
    }

    /// The host's side of the staged step, once its device work is done or recorded.
    pub(in super::super) fn advance(&mut self, n: usize) -> Result<()> {
        let staged = self.staged(n).and_then(|fixed| fixed.staged.clone());
        let (Some((at, ids)), Some(fixed)) = (staged, &mut self.fixed) else {
            return Err(self.not_staged(n));
        };
        fixed.fresh = false;
        if let Some(held) = &mut fixed.held {
            held.written = held.written.max(at + n);
        }
        let keep = fixed.size.keep;
        self.push(&ids, keep);
        Ok(())
    }

    pub(in super::super) fn not_staged(&self, n: usize) -> Error {
        Error::Msg(format!(
            "Qwen4: a step of {n} tokens at {} was not staged",
            self.len
        ))
    }
}

impl Decoder {
    /// Prepare the fixed buffers of `state` for a step of the tokens `ids`: read their table rows and
    /// what `embed` makes of them, and write everything that depends on the position. Nothing is
    /// uploaded when the buffers hold it already.
    pub(in super::super) fn stage(
        &self,
        state: &mut State,
        ids: &[u32],
        embed: impl Fn(&[u32]) -> Result<Tensor>,
        dtype: DType,
        device: &Device,
    ) -> Result<()> {
        let at = state.len;
        let current = |fixed: &Fixed| matches!(&fixed.staged, Some((p, i)) if *p == at && i == ids);
        let rows = match &state.fixed {
            None => return Err(unsupported("a step at fixed addresses on this cache")),
            Some(fixed) if fixed.held() && current(fixed) => None,
            Some(_) if capturing() => return Err(state.not_staged(ids.len())),
            Some(_) => Some((
                embed(ids)?,
                self.table_rows(&[&*state], &[ids], dtype, device)?,
            )),
        };
        let State {
            fixed: Some(fixed),
            tails,
            indexes,
            ..
        } = state
        else {
            return Ok(());
        };
        if !fixed.held() {
            fixed.hold(tails, indexes, at)?;
            // Their only copy is in the buffers now.
            tails.fill_with(Trail::default);
            indexes.fill_with(IndexState::default);
        }
        if let Some((embeds, rows)) = rows {
            fixed.write(at, ids, &embeds, &rows)?;
        }
        fixed.fresh = true;
        Ok(())
    }

    /// Stage a TP=2 step onto both `state0` (rank 0) and `state1` (rank 1) with a single disk read
    /// of the n-gram table rows (`SW-7362`).
    ///
    /// Rank-0 tensors are pushed to rank 1 through `tp.broadcast_from_rank0` (executed on rank 0's
    /// stream / synchronized before drop) so rank 0 never issues `cuMemFreeAsync` while rank 1 is
    /// still reading them when cudarc event tracking is disabled.
    pub(in super::super) fn stage_pair(
        &self,
        state0: &mut State,
        state1: &mut State,
        ids: &[u32],
        embed: impl Fn(&[u32]) -> Result<Tensor>,
        dtype: DType,
        tp: &crate::tp::TpGroup,
    ) -> Result<()> {
        let devices = tp.devices();
        let at = state0.len;
        let current = |fixed: &Fixed| matches!(&fixed.staged, Some((p, i)) if *p == at && i == ids);
        let needs_write = match (&state0.fixed, &state1.fixed) {
            (None, _) | (_, None) => {
                return Err(unsupported("a step at fixed addresses on this cache"))
            }
            (Some(f0), Some(f1)) if f0.held() && f1.held() && current(f0) && current(f1) => false,
            _ if capturing() => return Err(state0.not_staged(ids.len())),
            _ => true,
        };
        let inputs = if needs_write {
            let embeds0 = embed(ids)?;
            let embeds1 = tp.broadcast_from_rank0(&embeds0)?;
            let rows0 = self.table_rows(&[&*state0], &[ids], dtype, &devices[0])?;
            let rows1 = rows0
                .iter()
                .map(|t| tp.broadcast_from_rank0(t))
                .collect::<Result<Vec<_>>>()?;
            Some(((embeds0, rows0), (embeds1, rows1)))
        } else {
            None
        };
        let apply = |state: &mut State, data: Option<&(Tensor, Vec<Tensor>)>| -> Result<()> {
            let State {
                fixed: Some(fixed),
                tails,
                indexes,
                ..
            } = state
            else {
                return Ok(());
            };
            if !fixed.held() {
                fixed.hold(tails, indexes, at)?;
                tails.fill_with(Trail::default);
                indexes.fill_with(IndexState::default);
            }
            if let Some((embeds, rows)) = data {
                fixed.write(at, ids, embeds, rows)?;
            }
            fixed.fresh = true;
            Ok(())
        };
        apply(state0, inputs.as_ref().map(|(r0, _)| r0))?;
        apply(state1, inputs.as_ref().map(|(_, r1)| r1))?;
        Ok(())
    }
}
