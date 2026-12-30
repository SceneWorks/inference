//! A GDP state cannot be sliced. Share a complete, materialized boundary
//! only, including the original next-token scores for an exact prompt hit.
//! Storage is per Runtime: no other weights or adapter can address it.

use super::Cache;
use core_llm::{
    nemochonk::{chat::Prompt, ImageInput},
    CancelFlag, PrefixReuse, PrefixStore, Result,
};
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    mem::{size_of, size_of_val},
};

#[derive(PartialEq, Eq, Debug)]
struct Media {
    end: usize,
    digest: [u8; 32],
}

pub(crate) struct Key {
    ids: Vec<i32>,
    media: Vec<Media>,
    epoch: u64,
}

impl Key {
    fn new(
        prompt: &Prompt,
        inputs: &[ImageInput<'_>],
        cancel: &CancelFlag,
        epoch: u64,
    ) -> Result<Self> {
        let mut media = Vec::with_capacity(inputs.len());
        for (span, input) in prompt.images.iter().zip(inputs) {
            let mut hash = Sha256::new();
            for field in [span.source_index, input.span.start, input.span.end] {
                hash.update((field as u64).to_le_bytes());
            }
            hash.update(input.image.width.to_le_bytes());
            hash.update(input.image.height.to_le_bytes());
            for chunk in input.image.pixels.chunks(1 << 20) {
                cancel.check()?;
                hash.update(chunk);
            }
            media.push(Media {
                end: input.span.end,
                digest: hash.finalize().into(),
            });
        }
        // IDs are already range checked by the request. The extra capacity
        // holds a lookup-only query marker, never a prompt or sampler ID.
        let mut ids = Vec::with_capacity(prompt.ids.len() + 1);
        ids.extend(prompt.ids.iter().map(|&id| id as i32));
        cancel.check()?;
        Ok(Self { ids, media, epoch })
    }

    fn compatible(&self, saved: &Checkpoint) -> Option<usize> {
        let n = saved.cache.len();
        let count = self.media.partition_point(|m| m.end <= n);
        (self.media[..count] == saved.media).then_some(n)
    }

    fn charge(&self, cache: &Cache, logits: &[f32]) -> u64 {
        let ancillary = self.ids.capacity() * size_of::<i32>()
            + self.media.capacity() * size_of::<Media>()
            + size_of_val(logits)
            + size_of::<Checkpoint>();
        cache.bytes().saturating_add(ancillary as u64)
    }
}

struct Checkpoint {
    cache: Cache,
    logits: Box<[f32]>,
    media: Vec<Media>,
}

struct State {
    epoch: u64,
    store: PrefixStore<Checkpoint>,
}

pub(crate) struct Prefixes(RefCell<State>);

impl Prefixes {
    pub(crate) fn new(budget: u64) -> Self {
        Self(RefCell::new(State {
            epoch: 0,
            store: PrefixStore::new(budget),
        }))
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.0.borrow().store.resident_bytes()
    }

    pub(crate) fn clear(&self) {
        let mut state = self.0.borrow_mut();
        // A reset during a progress callback must also prevent an in-flight
        // old request from republishing its state after the reset.
        state.epoch = state.epoch.wrapping_add(1);
        state.store.clear();
    }

    pub(crate) fn key(
        &self,
        prompt: &Prompt,
        images: &[ImageInput<'_>],
        cancel: &CancelFlag,
    ) -> Result<Option<Key>> {
        let state = self.0.borrow();
        if state.store.budget_bytes() == 0 {
            return Ok(None);
        }
        let epoch = state.epoch;
        drop(state);
        Ok(Some(Key::new(prompt, images, cancel, epoch)?))
    }

    pub(crate) fn restore(&self, key: &mut Key) -> Option<(Cache, Option<Vec<f32>>)> {
        let mut state = self.0.borrow_mut();
        if state.epoch != key.epoch {
            return None;
        }
        // PrefixStore keeps one query row aside by design. This family
        // retains that row's logits, so a transient out-of-vocab sentinel
        // makes the whole rendered prompt eligible. It is never stored.
        key.ids.push(-1);
        let matched = state.store.lookup(&key.ids, |entry| key.compatible(entry));
        key.ids.pop();
        let hit = matched?;
        Some((
            hit.state.cache.clone(),
            (hit.reused == key.ids.len()).then(|| hit.state.logits.to_vec()),
        ))
    }

    pub(crate) fn publish(&self, key: Key, cache: &Cache, logits: &[f32], allowance: u64) {
        let mut state = self.0.borrow_mut();
        if key.epoch != state.epoch || cache.len() != key.ids.len() || cache.is_empty() {
            return;
        }
        let bytes = key.charge(cache, logits);
        if bytes > allowance.min(state.store.budget_bytes()) {
            return;
        }
        let checkpoint = Checkpoint {
            cache: cache.clone(),
            logits: logits.into(),
            media: key.media,
        };
        state
            .store
            .insert(key.ids, PrefixReuse::WholeEntry, bytes, checkpoint);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(ids: &[i32], image: u8) -> Key {
        Key {
            ids: ids.to_vec(),
            media: vec![Media {
                end: 2,
                digest: [image; 32],
            }],
            epoch: 0,
        }
    }

    #[test]
    fn identity_binds_rgb_and_shape_even_when_patch_markers_match() {
        use core_llm::{
            nemochonk::{chat::ImageSpan, vision::geometry},
            ImageRef,
        };
        let prefixes = Prefixes::new(4096);
        let cancel = CancelFlag::new();
        let markers = geometry(2, 1).unwrap().token_ids();
        let prompt = Prompt {
            ids: markers.clone(),
            images: vec![ImageSpan {
                start: 0,
                end: markers.len(),
                source_index: 0,
            }],
        };
        let original = ImageRef::new(2, 1, vec![42; 6]).unwrap();
        let other_color = ImageRef::new(2, 1, vec![21; 6]).unwrap();
        let other_shape = ImageRef::new(1, 2, vec![42; 6]).unwrap();
        let identity = |image: &ImageRef| {
            let grid = geometry(image.width as usize, image.height as usize).unwrap();
            assert_eq!(grid.token_ids(), markers);
            let input = ImageInput {
                span: 0..markers.len(),
                image,
                geometry: grid,
            };
            prefixes
                .key(&prompt, &[input], &cancel)
                .map(|key| key.unwrap().media)
        };
        let a = identity(&original).unwrap();
        assert_eq!(a, identity(&original).unwrap());
        assert_ne!(a, identity(&other_color).unwrap());
        assert_ne!(a, identity(&other_shape).unwrap());
        cancel.cancel();
        assert!(matches!(
            identity(&original),
            Err(core_llm::Error::Canceled)
        ));
    }

    #[test]
    fn exact_scores_extend_only_a_whole_token_and_pixel_match() {
        let prefixes = Prefixes::new(4096);
        let prompt = key(&[1, 2, 3], 4);
        let state = Cache {
            position: 3,
            ..Cache::default()
        };
        prefixes.publish(prompt, &state, &[2.5], 4096);
        let mut exact = key(&[1, 2, 3], 4);
        let (mut fork, scores) = prefixes.restore(&mut exact).unwrap();
        assert_eq!(scores.unwrap(), [2.5]);
        fork.reset();
        assert_eq!(prefixes.restore(&mut exact).unwrap().0.len(), 3);
        let mut longer = key(&[1, 2, 3, 4], 4);
        let (fork, scores) = prefixes.restore(&mut longer).unwrap();
        assert_eq!(fork.len(), 3);
        assert!(scores.is_none());
        for mut miss in [key(&[1, 2], 4), key(&[1, 2, 0, 4], 4), key(&[1, 2, 3], 6)] {
            assert!(prefixes.restore(&mut miss).is_none());
        }
    }

    #[test]
    fn budget_and_reset_cover_logits_metadata_and_pending_publications() {
        let cache = Cache {
            position: 3,
            ..Cache::default()
        };
        let prompt = || key(&[1, 2, 3], 4);
        let scores = [0.5; 32];
        let charge = prompt().charge(&cache, &scores);
        let disabled = Prefixes::new(0);
        disabled.publish(prompt(), &cache, &scores, u64::MAX);
        assert_eq!(disabled.bytes(), 0);
        let prefixes = Prefixes::new(charge);
        prefixes.publish(prompt(), &cache, &scores, charge - 1);
        assert_eq!(prefixes.bytes(), 0);
        prefixes.publish(prompt(), &cache, &scores, charge);
        assert_eq!(prefixes.bytes(), charge);
        prefixes.clear();
        prefixes.publish(prompt(), &cache, &scores, charge);
        assert_eq!(prefixes.bytes(), 0);
    }
}
