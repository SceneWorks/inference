//! Shared bounded, locked and checksummed video-window checkpoint storage.

use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::{Error, Result};

pub const HEADER_LIMIT: usize = 8 + 32 + 8 + 8 + 32;

#[derive(Clone, Debug)]
pub struct WindowCheckpoint {
    slot: String,
    pub key: [u8; 32],
    pub checksum: [u8; 32],
    pub counts: [usize; 2],
}

impl WindowCheckpoint {
    pub fn binding(&self) -> [u8; 32] {
        binding(self.key, self.checksum)
    }
}

pub fn binding(key: [u8; 32], checksum: [u8; 32]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for part in [key, checksum] {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    hash.finalize().into()
}

fn component(name: &str) -> Result<&Path> {
    let path = Path::new(name);
    let mut parts = path.components();
    if matches!(parts.next(), Some(Component::Normal(part)) if part == path.as_os_str())
        && parts.next().is_none()
    {
        return Ok(path);
    }
    Err(invalid("checkpoint path is not a single normal component"))
}

fn slot_component(name: &str) -> Result<&Path> {
    if name == "pending.bin" || !name.ends_with(".bin") {
        return Err(invalid("invalid checkpoint slot name"));
    }
    component(name)
}

fn invalid(reason: &str) -> Error {
    Error::Msg(format!("video windows: {reason}"))
}

pub struct WindowCheckpointStore {
    root: PathBuf,
    _lock: File,
    used_bytes: u64,
    limit: Option<u64>,
    magic: [u8; 8],
}

impl WindowCheckpointStore {
    pub fn open(
        job: &Path,
        namespace: &str,
        magic: [u8; 8],
        expected_counts: impl Fn(&str) -> Option<Option<[usize; 2]>>,
        limit: Option<u64>,
        strict_resume: bool,
    ) -> Result<Self> {
        if job.as_os_str().is_empty() {
            return Err(invalid("checkpoint directory is missing"));
        }
        fs::create_dir_all(job)?;
        let job = fs::canonicalize(job)?;
        let root = job.join(component(namespace)?);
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
            let slot = name.to_str().and_then(&expected_counts);
            let file_type = entry.file_type()?;
            if !file_type.is_file() {
                if slot.is_some() {
                    return Err(invalid("checkpoint store contains a non-regular slot"));
                }
                continue;
            }
            let bytes = entry.metadata()?.len();
            if let Some(counts) = slot {
                let expected = counts.map(file_bytes).transpose()?;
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
            magic,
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
        slot: &str,
        key: [u8; 32],
        counts: [usize; 2],
    ) -> Result<Option<WindowCheckpoint>> {
        Ok(self
            .read(slot, key, counts)?
            .map(|(checkpoint, _)| checkpoint))
    }

    pub fn load(&self, checkpoint: &WindowCheckpoint) -> Result<[Vec<f32>; 2]> {
        self.load_verified(
            &checkpoint.slot,
            checkpoint.key,
            checkpoint.counts,
            checkpoint.checksum,
        )
    }

    pub fn load_verified(
        &self,
        slot: &str,
        key: [u8; 32],
        counts: [usize; 2],
        checksum: [u8; 32],
    ) -> Result<[Vec<f32>; 2]> {
        let Some((current, latents)) = self.read(slot, key, counts)? else {
            return Err(invalid("verified checkpoint changed while rendering"));
        };
        if current.checksum != checksum {
            return Err(invalid(
                "verified checkpoint payload changed while rendering",
            ));
        }
        Ok(latents)
    }

    fn read(
        &self,
        slot: &str,
        key: [u8; 32],
        counts: [usize; 2],
    ) -> Result<Option<(WindowCheckpoint, [Vec<f32>; 2])>> {
        let path = self.root.join(slot_component(slot)?);
        if !check_file(&path)? {
            return Ok(None);
        }
        let mut file = File::open(path)?;
        let expected_len = (counts[0] as u128 + counts[1] as u128) * 4 + HEADER_LIMIT as u128;
        if u128::from(file.metadata()?.len()) != expected_len {
            return Ok(None);
        }
        let header = header(self.magic, key, counts);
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
            WindowCheckpoint {
                slot: slot.to_owned(),
                key,
                checksum,
                counts,
            },
            [video, audio],
        )))
    }

    pub fn write(
        &mut self,
        slot: &str,
        key: [u8; 32],
        counts: [usize; 2],
        latents: [&[f32]; 2],
    ) -> Result<WindowCheckpoint> {
        if latents.map(<[f32]>::len) != counts {
            return Err(invalid(
                "packed checkpoint dimensions do not match the native window",
            ));
        }
        let dest = self.root.join(slot_component(slot)?);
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
            let header = header(self.magic, key, counts);
            file.write_all(&header)?;
            hash.update(header);
            let mut bytes = [0; 8192];
            for values in latents {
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
        Ok(WindowCheckpoint {
            slot: slot.to_owned(),
            key,
            checksum,
            counts,
        })
    }
}

pub fn file_bytes(counts: [usize; 2]) -> Result<u64> {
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

fn header(magic: [u8; 8], key: [u8; 32], counts: [usize; 2]) -> [u8; HEADER_LIMIT - 32] {
    let mut header = [0; HEADER_LIMIT - 32];
    header[..8].copy_from_slice(&magic);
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
