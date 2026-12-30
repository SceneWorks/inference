//! Per-sequence state. A clone is a cheap MLX handle snapshot; the existing
//! contiguous cache donates blocks only when it owns the last reference.

use crate::primitives::kv_cache::ContiguousKvCache;
use core_llm::nemochonk::NUM_LAYERS;
use mlx_rs::Array;

#[derive(Clone)]
pub(super) struct Recurrent {
    pub q: Array,
    pub k: Array,
    pub v: Array,
    pub state: Array,
}

#[derive(Clone)]
pub(crate) struct Cache {
    pub(super) position: usize,
    pub(super) delta: Vec<Option<Recurrent>>,
    pub(super) sparse: ContiguousKvCache,
}

impl Default for Cache {
    fn default() -> Self {
        Self {
            position: 0,
            delta: vec![None; NUM_LAYERS],
            sparse: ContiguousKvCache::new(NUM_LAYERS),
        }
    }
}

impl Cache {
    pub(crate) fn len(&self) -> usize {
        self.position
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.position == 0
    }

    #[cfg(test)]
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Physical cache tensors including padding. Snapshot clones share storage
    /// until the next write, so admission reserves space for both live forks.
    pub(crate) fn bytes(&self) -> u64 {
        let recurrent = self
            .delta
            .iter()
            .flatten()
            .flat_map(|layer| [&layer.q, &layer.k, &layer.v, &layer.state])
            .map(|array| array.nbytes() as u64)
            .sum::<u64>();
        recurrent + self.sparse.bytes()
    }

    pub(super) fn materialize(&self, hidden: &Array) -> crate::Result<()> {
        let mut live = vec![hidden];
        for layer in self.delta.iter().flatten() {
            live.extend([&layer.q, &layer.k, &layer.v, &layer.state]);
        }
        self.sparse.push_raw_arrays(&mut live);
        mlx_layers::exec_policy::materialize_all(live).map_err(crate::Error::backend)
    }
}

#[test]
fn clearing_a_sequence_does_not_reset_its_snapshot() {
    let mut branch = Cache {
        position: 17,
        ..Cache::default()
    };
    let prefix = branch.clone();
    branch.reset();
    assert!(branch.is_empty());
    assert_eq!(branch.bytes(), 0);
    assert_eq!(prefix.len(), 17);
}
