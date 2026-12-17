use std::path::Path;

use gen_core::window_checkpoint::{WindowCheckpoint, WindowCheckpointStore};
use gen_core::Result;

use super::H3WindowLatents;

const MAGIC: &[u8; 8] = b"H3WJOIN\x01";
pub(super) use gen_core::window_checkpoint::HEADER_LIMIT;

#[derive(Clone, Copy, Debug)]
pub(super) enum Slot {
    Early(usize, usize),
    Prediction(usize, usize),
    Blended(usize, usize),
    Scene,
    Context(usize),
}

impl Slot {
    fn parse(name: &str) -> Option<Self> {
        if name == "scene.bin" {
            return Some(Self::Scene);
        }
        let stem = name.strip_suffix(".bin")?;
        if let Some(index) = stem.strip_prefix("context-") {
            let slot = Self::Context(index.parse().ok()?);
            return (slot.name() == name).then_some(slot);
        }
        let mut fields = stem.split('-');
        let stage = fields.next()?;
        let window = fields.next()?.parse().ok()?;
        let step = fields.next()?.parse().ok()?;
        let slot = match stage {
            "early" => Self::Early(window, step),
            "prediction" => Self::Prediction(window, step),
            "blended" => Self::Blended(window, step),
            _ => return None,
        };
        (fields.next().is_none() && slot.name() == name).then_some(slot)
    }

    fn name(self) -> String {
        match self {
            Self::Early(window, step) => format!("early-{window}-{step}.bin"),
            Self::Prediction(window, step) => format!("prediction-{window}-{step}.bin"),
            Self::Blended(window, step) => format!("blended-{window}-{step}.bin"),
            Self::Scene => "scene.bin".into(),
            Self::Context(window) => format!("context-{window}.bin"),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Checkpoint {
    pub slot: Slot,
    pub key: [u8; 32],
    pub checksum: [u8; 32],
    pub counts: [usize; 2],
}

impl Checkpoint {
    pub fn binding(&self) -> [u8; 32] {
        super::digest(&[&self.key, &self.checksum])
    }
}

pub(super) struct StoreLayout<'a> {
    pub counts: &'a [[usize; 2]],
    pub handoff: usize,
    pub evaluations: usize,
    pub scene_values: Option<usize>,
    pub context_counts: &'a [[usize; 2]],
}

impl StoreLayout<'_> {
    fn counts(&self, slot: Slot) -> Option<[usize; 2]> {
        match slot {
            Slot::Early(window, step) if step <= self.handoff => self.counts.get(window).copied(),
            Slot::Prediction(window, step) if (self.handoff..self.evaluations).contains(&step) => {
                self.counts.get(window).copied()
            }
            Slot::Blended(window, step)
                if (self.handoff + 1..=self.evaluations).contains(&step) =>
            {
                self.counts.get(window).copied()
            }
            Slot::Scene => self.scene_values.map(|values| [values, 0]),
            Slot::Context(window) => self.context_counts.get(window).copied(),
            _ => None,
        }
    }
}

pub(super) struct Store(WindowCheckpointStore);

impl Store {
    pub fn open(
        job: &Path,
        layout: &StoreLayout<'_>,
        limit: Option<u64>,
        strict_resume: bool,
    ) -> Result<Self> {
        WindowCheckpointStore::open(
            job,
            "h3-checkpoints-v1",
            *MAGIC,
            |name| Slot::parse(name).map(|slot| layout.counts(slot)),
            limit,
            strict_resume,
        )
        .map(Self)
    }

    pub fn workspace(&self) -> &Path {
        self.0.workspace()
    }

    pub fn lookup(
        &self,
        slot: Slot,
        key: [u8; 32],
        counts: [usize; 2],
    ) -> Result<Option<Checkpoint>> {
        self.0.lookup(&slot.name(), key, counts).map(|cached| {
            cached.map(|value| Checkpoint {
                slot,
                key: value.key,
                checksum: value.checksum,
                counts: value.counts,
            })
        })
    }

    pub fn load(&self, checkpoint: Checkpoint) -> Result<H3WindowLatents> {
        let [video, audio] = self.0.load_verified(
            &checkpoint.slot.name(),
            checkpoint.key,
            checkpoint.counts,
            checkpoint.checksum,
        )?;
        Ok(H3WindowLatents { video, audio })
    }

    pub fn write(
        &mut self,
        slot: Slot,
        key: [u8; 32],
        counts: [usize; 2],
        latents: &H3WindowLatents,
    ) -> Result<Checkpoint> {
        let WindowCheckpoint { checksum, .. } =
            self.0
                .write(&slot.name(), key, counts, [&latents.video, &latents.audio])?;
        Ok(Checkpoint {
            slot,
            key,
            checksum,
            counts,
        })
    }
}
