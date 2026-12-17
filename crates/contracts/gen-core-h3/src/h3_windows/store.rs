use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};

use gen_core::Result;
use sha2::{Digest, Sha256};

use super::{invalid, H3WindowLatents};

const MAGIC: &[u8; 8] = b"H3WJOIN\x01";
pub(super) const HEADER_LIMIT: usize = 8 + 32 + 8 + 8 + 32;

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

pub(super) struct Store {
    root: PathBuf,
    _lock: File,
    used_bytes: u64,
    limit: Option<u64>,
}

impl Store {
    pub fn open(
        job: &Path,
        layout: &StoreLayout<'_>,
        limit: Option<u64>,
        strict_resume: bool,
    ) -> Result<Self> {
        if job.as_os_str().is_empty() {
            return Err(invalid("checkpoint directory is missing"));
        }
        fs::create_dir_all(job)?;
        let job = fs::canonicalize(job)?;
        let root = job.join("h3-checkpoints-v1");
        match fs::create_dir(&root) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
        if !fs::symlink_metadata(&root)?.file_type().is_dir() || fs::canonicalize(&root)? != root {
            return Err(invalid("checkpoint directory is not an owned directory"));
        }
        let lock_path = root.join("writer.lock");
        check_file(&lock_path)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)?;
        lock.try_lock()
            .map_err(|error| invalid(&format!("checkpoint workspace lock: {error}")))?;
        // A crashed writer can leave one unpublished temporary slot. The OS has released
        // its writer lock, so this attempt now owns recovery and can discard that slot.
        let pending = root.join("pending.bin");
        if check_file(&pending)? {
            fs::remove_file(pending)?;
        }
        let mut used_bytes = 0u64;
        for entry in fs::read_dir(&root)? {
            let entry = entry?;
            let name = entry.file_name();
            let slot = name.to_str().and_then(Slot::parse);
            let file_type = entry.file_type()?;
            if !file_type.is_file() {
                if slot.is_some() {
                    return Err(invalid("checkpoint store contains a non-regular slot"));
                }
                continue;
            }
            let bytes = entry.metadata()?.len();
            if let Some(slot) = slot {
                let expected = layout.counts(slot).map(file_bytes).transpose()?;
                if !strict_resume && expected != Some(bytes) {
                    fs::remove_file(entry.path())?;
                    continue;
                }
            }
            used_bytes = used_bytes
                .checked_add(bytes)
                .ok_or_else(|| invalid("retained checkpoint bytes overflow"))?;
        }
        if limit.is_some_and(|limit| used_bytes > limit) {
            return Err(invalid(
                "retained checkpoints already exceed the job's storage reserve",
            ));
        }
        Ok(Self {
            root,
            _lock: lock,
            used_bytes,
            limit,
        })
    }

    pub fn workspace(&self) -> &Path {
        self.root
            .parent()
            .expect("checkpoint directory has a job workspace")
    }

    /// A missing, corrupt or stale slot is recomputed. Never let a different recipe's
    /// bytes become an input. I/O errors other than malformed/truncated content propagate.
    pub fn lookup(
        &self,
        slot: Slot,
        key: [u8; 32],
        counts: [usize; 2],
    ) -> Result<Option<Checkpoint>> {
        let path = self.root.join(slot.name());
        if !check_file(&path)? {
            return Ok(None);
        }
        Ok(self
            .read(slot, key, counts)?
            .map(|(checkpoint, _)| checkpoint))
    }

    pub fn load(&self, checkpoint: Checkpoint) -> Result<H3WindowLatents> {
        let Some((current, latents)) =
            self.read(checkpoint.slot, checkpoint.key, checkpoint.counts)?
        else {
            return Err(invalid("verified checkpoint changed while rendering"));
        };
        if current.checksum != checkpoint.checksum {
            return Err(invalid(
                "verified checkpoint payload changed while rendering",
            ));
        }
        Ok(latents)
    }

    fn read(
        &self,
        slot: Slot,
        key: [u8; 32],
        counts: [usize; 2],
    ) -> Result<Option<(Checkpoint, H3WindowLatents)>> {
        let path = self.root.join(slot.name());
        if !check_file(&path)? {
            return Ok(None);
        }
        let mut file = File::open(path)?;
        let expected_len = (counts[0] as u128 + counts[1] as u128) * 4 + HEADER_LIMIT as u128;
        if u128::from(file.metadata()?.len()) != expected_len {
            return Ok(None);
        }
        let header = header(key, counts);
        let mut actual_header = [0; HEADER_LIMIT - 32];
        if !read_exact(&mut file, &mut actual_header)? || header != actual_header {
            return Ok(None);
        }
        let mut hash = Sha256::new();
        hash.update(header);
        let Some(video) = read_values(&mut file, &mut hash, counts[0])? else {
            return Ok(None);
        };
        let Some(audio) = read_values(&mut file, &mut hash, counts[1])? else {
            return Ok(None);
        };
        let mut checksum = [0; 32];
        if !read_exact(&mut file, &mut checksum)? {
            return Ok(None);
        }
        let expected: [u8; 32] = hash.finalize().into();
        if expected != checksum || file.read(&mut [0; 1])? != 0 {
            return Ok(None);
        }
        Ok(Some((
            Checkpoint {
                slot,
                key,
                checksum,
                counts,
            },
            H3WindowLatents { video, audio },
        )))
    }

    pub fn write(
        &mut self,
        slot: Slot,
        key: [u8; 32],
        counts: [usize; 2],
        latents: &H3WindowLatents,
    ) -> Result<Checkpoint> {
        if [latents.video.len(), latents.audio.len()] != counts {
            return Err(invalid(
                "packed checkpoint dimensions do not match the native window",
            ));
        }
        let dest = self.root.join(slot.name());
        let replaced = if check_file(&dest)? {
            fs::metadata(&dest)?.len()
        } else {
            0
        };
        let staged = self
            .used_bytes
            .checked_add(file_bytes(counts)?)
            .ok_or_else(|| invalid("staged checkpoint bytes overflow"))?;
        if self.limit.is_some_and(|limit| staged > limit) {
            return Err(invalid(
                "atomic checkpoint write would exceed the job's storage reserve",
            ));
        }
        let pending = self.root.join("pending.bin");
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&pending)?;
        let result = (|| -> Result<[u8; 32]> {
            let mut hash = Sha256::new();
            let header = header(key, counts);
            file.write_all(&header)?;
            hash.update(header);
            let mut bytes = [0; 8192];
            for values in [&latents.video, &latents.audio] {
                for chunk in values.chunks(bytes.len() / 4) {
                    for (&value, field) in chunk.iter().zip(bytes.chunks_exact_mut(4)) {
                        if !value.is_finite() {
                            return Err(invalid("checkpoint contains nonfinite latent values"));
                        }
                        field.copy_from_slice(&value.to_le_bytes());
                    }
                    let data = &bytes[..chunk.len() * 4];
                    file.write_all(data)?;
                    hash.update(data);
                }
            }
            let checksum: [u8; 32] = hash.finalize().into();
            file.write_all(&checksum)?;
            file.sync_all()?;
            Ok(checksum)
        })();
        drop(file);
        let checksum = match result {
            Ok(checksum) => checksum,
            Err(error) => {
                fs::remove_file(&pending)?;
                return Err(error);
            }
        };
        fs::rename(&pending, dest)?;
        self.used_bytes = staged - replaced;
        #[cfg(unix)]
        File::open(&self.root)?.sync_all()?;
        Ok(Checkpoint {
            slot,
            key,
            checksum,
            counts,
        })
    }
}

fn file_bytes(counts: [usize; 2]) -> Result<u64> {
    u64::try_from((counts[0] as u128 + counts[1] as u128) * 4 + HEADER_LIMIT as u128)
        .map_err(|_| invalid("checkpoint file size overflows"))
}

fn check_file(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() => Ok(true),
        Ok(_) => Err(invalid("checkpoint store contains a non-regular file")),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn header(key: [u8; 32], counts: [usize; 2]) -> [u8; HEADER_LIMIT - 32] {
    let mut header = [0; HEADER_LIMIT - 32];
    header[..8].copy_from_slice(MAGIC);
    header[8..40].copy_from_slice(&key);
    header[40..48].copy_from_slice(&(counts[0] as u64).to_le_bytes());
    header[48..56].copy_from_slice(&(counts[1] as u64).to_le_bytes());
    header
}

fn read_exact(file: &mut File, bytes: &mut [u8]) -> Result<bool> {
    match file.read_exact(bytes) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn read_values(file: &mut File, hash: &mut Sha256, count: usize) -> Result<Option<Vec<f32>>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| invalid("cannot allocate a checkpoint window"))?;
    let mut bytes = [0; 8192];
    while values.len() < count {
        let count = (count - values.len()).min(bytes.len() / 4);
        let slice = &mut bytes[..count * 4];
        if !read_exact(file, slice)? {
            return Ok(None);
        }
        hash.update(&*slice);
        for chunk in slice.chunks_exact(4) {
            let value = f32::from_le_bytes(chunk.try_into().expect("four checked bytes"));
            if !value.is_finite() {
                return Ok(None);
            }
            values.push(value);
        }
    }
    Ok(Some(values))
}
