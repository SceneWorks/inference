//! A request checkpoint is the immutable trunk at an exact prompt boundary.
//! GDP is recurrent: a common token substring cannot be used to trim this state.
//! Cache only rendered input, never sampled continuation or in-flight image rows.
use std::sync::{Arc, Mutex, MutexGuard};

use core_llm::{
    nemochonk::{chat::Prompt, ImageInput, VOCAB_SIZE},
    CancelFlag, Error, PrefixReuse, PrefixStore, Result,
};
use sha2::{Digest, Sha256};

use super::State;

#[derive(Clone)]
pub(super) struct Checkpoint {
    pub(super) state: State,
    pub(super) logits: Vec<f32>,
    media: [u8; 32],
}

struct Store {
    prefixes: PrefixStore<Checkpoint>,
    // A reset must also invalidate publishers that already borrowed a session.
    generation: Arc<()>,
}

pub(super) struct Prefixes(Mutex<Store>);

impl Prefixes {
    pub(super) fn new(budget: u64) -> Self {
        Self(Mutex::new(Store {
            prefixes: PrefixStore::new(budget),
            generation: Arc::new(()),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, Store> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(super) fn reset(&self) {
        let mut store = self.lock();
        store.generation = Arc::new(());
        store.prefixes.clear();
    }

    pub(super) fn bytes(&self) -> u64 {
        self.lock().prefixes.resident_bytes()
    }

    pub(super) fn begin(&self, allowance: u64) -> Reservation {
        let store = self.lock();
        Reservation {
            generation: store.generation.clone(),
            allowance: allowance.min(store.prefixes.budget_bytes()),
        }
    }
}

pub(super) struct Reservation {
    generation: Arc<()>,
    allowance: u64,
}

pub(super) struct Identity {
    ids: Vec<i32>,
    media: [u8; 32],
}

impl Identity {
    pub(super) fn bind(
        prompt: &Prompt,
        images: &[ImageInput<'_>],
        cancel: &CancelFlag,
    ) -> Result<Self> {
        if prompt.ids.is_empty() || prompt.ids.iter().any(|&id| id as usize >= VOCAB_SIZE) {
            return Err(Error::InvalidRequest(
                "invalid Nano prompt token ids".into(),
            ));
        }
        if prompt.images.len() != images.len() {
            return Err(Error::InvalidRequest("unbound image in Nano prefix".into()));
        }
        let ids = prompt.ids.iter().map(|&id| id as i32).collect();
        let mut hash = Sha256::new();
        hash.update(b"nemochonk-image-span-v1");
        for (span, input) in prompt.images.iter().zip(images) {
            let pixels = &input.image.pixels;
            for number in [
                span.start,
                span.end,
                span.source_index,
                input.image.width as usize,
                input.image.height as usize,
                pixels.len(),
            ] {
                hash.update((number as u64).to_le_bytes());
            }
            for bytes in pixels.chunks(1 << 20) {
                cancel.check()?;
                hash.update(bytes);
            }
        }
        Ok(Self {
            ids,
            media: hash.finalize().into(),
        })
    }

    pub(super) fn restore(&self, prefixes: &Prefixes, session: &Reservation) -> Option<Checkpoint> {
        let mut store = prefixes.lock();
        if !Arc::ptr_eq(&session.generation, &store.generation) || store.prefixes.is_empty() {
            return None;
        }
        // The common selector reserves one query. We have already projected
        // that query for exact hits: append a lookup-only, out-of-vocabulary
        // sentinel. Never feed it to the model or persist it with the tokens.
        let mut query = Vec::with_capacity(self.ids.len() + 1);
        query.extend_from_slice(&self.ids);
        query.push(-1);
        store
            .prefixes
            .lookup(&query, |entry| {
                (entry.media == self.media).then_some(entry.state.len())
            })
            .map(|hit| hit.state.clone())
    }

    pub(super) fn publish(
        self,
        prefixes: &Prefixes,
        session: &Reservation,
        state: &State,
        logits: &[f32],
    ) {
        // Count device history and the host-side evidence required to restore
        // exact final logits and distinguish input pixels, including its key.
        let bytes = state.resident_bytes()
            + std::mem::size_of_val(logits) as u64
            + std::mem::size_of_val(self.ids.as_slice()) as u64
            + self.media.len() as u64;
        if session.allowance < bytes || state.len() != self.ids.len() || logits.len() != VOCAB_SIZE
        {
            return;
        }
        let mut store = prefixes.lock();
        if Arc::ptr_eq(&store.generation, &session.generation) {
            let held = Checkpoint {
                state: state.clone(),
                logits: logits.to_vec(),
                media: self.media,
            };
            store
                .prefixes
                .insert(self.ids, PrefixReuse::WholeEntry, bytes, held);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_llm::nemochonk::{chat::ImageSpan, vision};

    fn keyed(ids: &[i32]) -> Identity {
        Identity {
            ids: ids.to_vec(),
            media: [73; 32],
        }
    }

    #[test]
    fn recurrent_checkpoint_needs_the_whole_key_and_a_live_generation() {
        // No tensors or model evaluation. Check the lookup boundary and the
        // publication guard with synthetic host metadata only.
        let prefixes = Prefixes::new(2 * 1024 * 1024);
        let session = prefixes.begin(u64::MAX);
        let state = State {
            position: 3,
            ..Default::default()
        };
        let boundary = [7, 9, 11];
        let logits = vec![2.0; VOCAB_SIZE];
        keyed(&boundary).publish(&prefixes, &prefixes.begin(0), &state, &logits);
        assert_eq!(prefixes.bytes(), 0);
        keyed(&boundary).publish(&prefixes, &session, &state, &logits);
        assert!(prefixes.bytes() > 0);
        let restored = keyed(&boundary).restore(&prefixes, &session).unwrap();
        assert_eq!(restored.logits, logits);
        assert_eq!(restored.state.len(), 3);
        assert!(keyed(&[7, 9, 11, 12])
            .restore(&prefixes, &session)
            .is_some());
        assert!(keyed(&[7, 9]).restore(&prefixes, &session).is_none());
        assert!(keyed(&[7, 9, 12]).restore(&prefixes, &session).is_none());
        let mut changed = keyed(&boundary);
        changed.media[0] ^= 1;
        assert!(changed.restore(&prefixes, &session).is_none());
        prefixes.reset();
        keyed(&boundary).publish(&prefixes, &session, &state, &logits);
        assert_eq!(prefixes.bytes(), 0);
    }

    #[test]
    fn equal_image_markers_cannot_alias_changed_pixels_or_source_order() {
        let identify = |rgb, source_index| {
            let image = core_llm::ImageRef::new(1, 1, vec![rgb; 3]).unwrap();
            let geometry = vision::validate_image(&image.pixels, 1, 1).unwrap();
            let ids = geometry.token_ids();
            let len = ids.len();
            let prompt = Prompt {
                ids,
                images: vec![ImageSpan {
                    start: 0,
                    end: len,
                    source_index,
                }],
            };
            let input = ImageInput {
                span: 0..len,
                image: &image,
                geometry,
            };
            Identity::bind(&prompt, &[input], &CancelFlag::new()).unwrap()
        };
        let red = identify(5, 0);
        let other = identify(6, 0);
        assert_eq!(red.ids, other.ids);
        assert_ne!(red.media, other.media);
        assert_ne!(red.media, identify(5, 1).media);
    }
}
