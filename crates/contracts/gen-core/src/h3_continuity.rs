//! Immutable, tensor-free MiniMax-H3 continuation state (SW-7530).
//!
//! Video payloads have axes `[time, spatial row, feature]`; audio payloads have axes
//! `[channel, time, feature]`. The binary format uses little-endian FP32 and a SHA-256
//! checksum over its version, metadata and samples. Project access and atomic file publication
//! belong to the caller's asset service.

use std::fmt;
use std::io::{Read, Write};
use std::ops::Range;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Error, H3Checkpoint, Result};

const MAGIC_V1: &[u8; 8] = b"H3CARRY\x01";
const MAGIC_V2: &[u8; 8] = b"H3CARRY\x02";
const MAX_METADATA: usize = 16 * 1024;
const MAX_VALUES: usize = 128 * 1024 * 1024;
pub const H3_CONTINUITY_FPS: u32 = 24;
pub const H3_CONTINUITY_AUDIO_HZ: u32 = 40;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct H3Continuity {
    pub input: Option<H3CarryInput>,
    pub end: Option<H3EndAnchor>,
    pub capture: Option<H3CarryCapture>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct H3CarryInput {
    pub state: H3CarryState,
    pub overlap_frames: usize,
    pub regenerate_frames: usize,
    pub audio_hold_frames: usize,
}

/// Hold a captured head at the current window's end. Audio hold starts at the same frame
/// as video and may cover fewer frames or be disabled.
#[derive(Clone, Debug, PartialEq)]
pub struct H3EndAnchor {
    pub state: H3CarryState,
    pub frames: usize,
    pub audio_hold_frames: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct H3CarryCapture {
    pub tail_frames: usize,
    pub head_frames: Option<usize>,
    pub sink: H3CarrySink,
}

/// A synchronous per-request callback, invoked once after a successfully rendered clip.
#[derive(Clone)]
pub struct H3CarrySink(Arc<dyn Fn(H3CarryState) + Send + Sync>);

impl H3CarrySink {
    pub fn new(sink: impl Fn(H3CarryState) + Send + Sync + 'static) -> Self {
        Self(Arc::new(sink))
    }

    pub fn emit(&self, state: H3CarryState) {
        (self.0)(state);
    }
}

impl fmt::Debug for H3CarrySink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("H3CarrySink")
    }
}

impl PartialEq for H3CarrySink {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The packed layout of a single untrimmed H3 render. Audio dimensions are both zero for
/// a render with no native audio latents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct H3CarryGeometry {
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub video_rows_per_latent: usize,
    pub video_features: usize,
    pub audio_channels: usize,
    pub audio_features: usize,
}

impl H3CarryGeometry {
    pub fn validate(self) -> Result<()> {
        if self.width == 0
            || self.height == 0
            || !h3_clip_grid(self.frames)
            || self.video_rows_per_latent == 0
            || self.video_features == 0
            || (self.audio_channels == 0) != (self.audio_features == 0)
        {
            return Err(invalid("invalid packed H3 geometry"));
        }
        Ok(())
    }

    pub fn has_audio(self) -> bool {
        self.audio_channels != 0
    }

    /// Exact packed capture counts without fabricating weight or sampling provenance.
    pub fn capture_payload_counts(
        self,
        start_frame: u64,
        tail_frames: usize,
        head_frames: Option<usize>,
        store_scene_tail: bool,
    ) -> Result<[usize; 6]> {
        self.validate()?;
        let geometry = self;
        let tail = video_latents_for_span(tail_frames, geometry.frames)?;
        let head = match head_frames {
            Some(frames) => video_latents_for_span(frames, geometry.frames)?,
            None => 0,
        };
        let origin = product(&[geometry.video_rows_per_latent, geometry.video_features])?;
        let audio_row = product(&[geometry.audio_channels, geometry.audio_features])?;
        let counts = [
            origin,
            product(&[tail, origin])?,
            product(&[
                audio_tail_range(start_frame, geometry.frames, tail_frames)?.len(),
                audio_row,
            ])?,
            product(&[head, origin])?,
            product(&[
                audio_head_range(geometry.frames, head_frames.unwrap_or(0))?.len(),
                audio_row,
            ])?,
            if store_scene_tail { origin } else { 0 },
        ];
        if counts.iter().sum::<usize>() > MAX_VALUES {
            return Err(invalid("capture exceeds the H3 state size limit"));
        }
        start_frame
            .checked_add(geometry.frames as u64)
            .ok_or_else(|| invalid("window crosses the end of the frame timeline"))?;
        Ok(counts)
    }

    /// Largest packed payload across the three phases of the 40 Hz / 24 fps clock.
    pub fn max_capture_payload_counts(
        self,
        tail_frames: usize,
        head_frames: Option<usize>,
        store_scene_tail: bool,
    ) -> Result<[usize; 6]> {
        let mut peak =
            self.capture_payload_counts(0, tail_frames, head_frames, store_scene_tail)?;
        for phase in 1..3 {
            let candidate =
                self.capture_payload_counts(phase, tail_frames, head_frames, store_scene_tail)?;
            peak[2] = peak[2].max(candidate[2]);
        }
        Ok(peak)
    }

    /// Upper bound for one serialized capture, including version, metadata and digest.
    pub fn max_capture_state_bytes(
        self,
        tail_frames: usize,
        head_frames: Option<usize>,
        store_scene_tail: bool,
    ) -> Result<u64> {
        let values = self.max_capture_payload_counts(tail_frames, head_frames, store_scene_tail)?;
        let payload_bytes =
            values.into_iter().sum::<usize>() as u64 * std::mem::size_of::<f32>() as u64;
        Ok(payload_bytes + (MAGIC_V1.len() + 4 + MAX_METADATA + 32) as u64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct H3CarrySampling {
    pub seed: u64,
    pub steps: usize,
    pub guidance: f32,
    pub shift: f32,
}

/// Optional scene lineage persisted with its clean trailing latent. A missing source denotes
/// a scene first captured in this render. A continued scene carries the first source digest
/// across descendants, independently of the latest motion parent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct H3SceneLineage {
    pub source: Option<[u8; 32]>,
    /// False when a selected legacy continuation kept only the original scene head.
    #[serde(
        default = "has_scene_tail",
        skip_serializing_if = "keep_default_scene_tail"
    )]
    pub has_tail: bool,
}

fn has_scene_tail() -> bool {
    true
}

fn keep_default_scene_tail(value: &bool) -> bool {
    *value
}

/// Provenance of the window that produced these rows. The format version fixes the native
/// video codec layout, frame rate and audio clock. The weight digest includes the codec weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct H3CarryMetadata {
    pub geometry: H3CarryGeometry,
    pub checkpoint: H3Checkpoint,
    pub weights: [u8; 32],
    pub start_frame: u64,
    pub tail_frames: usize,
    pub head_frames: Option<usize>,
    pub parent: Option<[u8; 32]>,
    pub end_anchor: Option<[u8; 32]>,
    pub invocation: [u8; 32],
    pub sampling: H3CarrySampling,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<H3SceneLineage>,
}

impl H3CarryMetadata {
    /// Packed value counts in file order: origin, video tail, audio tail, video head, audio head,
    /// optional scene tail. A legacy capture uses zero values for the optional scene tail.
    pub fn value_counts(&self) -> Result<[usize; 6]> {
        if self.sampling.steps == 0
            || !self.sampling.guidance.is_finite()
            || !self.sampling.shift.is_finite()
            || self.sampling.shift <= 0.0
        {
            return Err(invalid("invalid effective H3 sampling settings"));
        }
        self.geometry.capture_payload_counts(
            self.start_frame,
            self.tail_frames,
            self.head_frames,
            self.scene.as_ref().is_some_and(|scene| scene.has_tail),
        )
    }
}

fn product(values: &[usize]) -> Result<usize> {
    values
        .iter()
        .try_fold(1usize, |acc, value| acc.checked_mul(*value))
        .filter(|n| *n <= MAX_VALUES)
        .ok_or_else(|| invalid("capture exceeds the H3 state size limit"))
}

pub fn h3_clip_grid(frames: usize) -> bool {
    frames >= 5 && (frames - 5).is_multiple_of(17)
}

/// A tail/head span occupies full 17-frame VAE strides plus the five-frame overlap,
/// or a single latent for a one-frame head anchor.
pub fn video_latents_for_span(frames: usize, window_frames: usize) -> Result<usize> {
    if frames > window_frames || (frames != 1 && !h3_clip_grid(frames)) {
        return Err(invalid(
            "H3 span must be one frame or 17n + 5 and fit inside the window",
        ));
    }
    Ok(if frames == 1 {
        1
    } else {
        (frames - 5) / 17 * 5 + 2
    })
}

pub fn audio_latents_for_frames(frames: usize) -> Result<usize> {
    usize::try_from(clock_boundary(frames as u64, H3_CONTINUITY_AUDIO_HZ)?)
        .map_err(|_| invalid("audio latent count exceeds platform limits"))
}

/// Map a frame in an untrimmed model window to its packed local audio clock.
pub fn window_audio_boundary(start: u64, frames: usize, offset: usize) -> Result<usize> {
    if offset > frames {
        return Err(invalid("audio boundary lies outside its window"));
    }
    if offset == frames {
        return audio_latents_for_frames(frames);
    }
    let position = start
        .checked_add(offset as u64)
        .ok_or_else(|| invalid("audio boundary overflows"))?;
    let base = clock_boundary(start, H3_CONTINUITY_AUDIO_HZ)?;
    let end = clock_boundary(position, H3_CONTINUITY_AUDIO_HZ)?;
    usize::try_from(end - base).map_err(|_| invalid("audio boundary exceeds platform limits"))
}

/// Use the same packed boundary for adjacent holds. The endpoint is the native checkpoint's
/// fixed local row count, which can differ from the absolute clock by one latent.
pub fn window_audio_span(start: u64, frames: usize, offsets: Range<usize>) -> Result<Range<usize>> {
    if offsets.start > offsets.end || offsets.end > frames {
        return Err(invalid("audio hold lies outside its window"));
    }
    Ok(window_audio_boundary(start, frames, offsets.start)?
        ..window_audio_boundary(start, frames, offsets.end)?)
}

/// Include the edge row needed to copy an exact-length hold from the end of a prior window
/// when its local row count is one shorter than its absolute-clock length.
pub fn audio_tail_range(start: u64, frames: usize, tail_frames: usize) -> Result<Range<usize>> {
    let offset = frames
        .checked_sub(tail_frames)
        .ok_or_else(|| invalid("audio tail exceeds window"))?;
    let native = window_audio_span(start, frames, offset..frames)?;
    if offset == 0 {
        return Ok(native);
    }
    let absolute_start = start
        .checked_add(offset as u64)
        .ok_or_else(|| invalid("audio tail overflows"))?;
    let absolute_end = start
        .checked_add(frames as u64)
        .ok_or_else(|| invalid("audio tail overflows"))?;
    let count = clock_boundary(absolute_end, H3_CONTINUITY_AUDIO_HZ)?
        - clock_boundary(absolute_start, H3_CONTINUITY_AUDIO_HZ)?;
    let count =
        usize::try_from(count).map_err(|_| invalid("audio tail exceeds platform limits"))?;
    let guard_start = native
        .end
        .checked_sub(count)
        .ok_or_else(|| invalid("audio tail exceeds native window duration"))?;
    Ok(native.start.min(guard_start)..native.end)
}

/// Include the extra row that a head translated to another absolute clock phase may need.
pub fn audio_head_range(frames: usize, head_frames: usize) -> Result<Range<usize>> {
    if head_frames > frames {
        return Err(invalid("audio head exceeds window"));
    }
    let total = audio_latents_for_frames(frames)?;
    let count = (head_frames as u128 * u128::from(H3_CONTINUITY_AUDIO_HZ))
        .div_ceil(u128::from(H3_CONTINUITY_FPS));
    let count = usize::try_from(count).map_err(|_| invalid("audio head exceeds local limits"))?;
    // An integral span can include one extra native endpoint row when it lands in a different
    // clock phase. The head retains that row whenever its own window has one available.
    let guard = usize::from(head_frames != 0 && head_frames.is_multiple_of(3));
    Ok(0..count.saturating_add(guard).min(total))
}

/// Absolute sample or latent boundary with integer, round-half-up alignment. Differences on
/// this clock telescope across clip joins even when one frame spans a fractional sample count.
pub fn clock_boundary(frame: u64, hz: u32) -> Result<u64> {
    let fps = u128::from(H3_CONTINUITY_FPS);
    u64::try_from((u128::from(frame) * u128::from(hz) + fps / 2) / fps)
        .map_err(|_| invalid("timeline boundary overflows"))
}

fn invalid(reason: &str) -> Error {
    Error::Msg(format!("minimax-h3 continuity: {reason}"))
}

#[derive(Clone)]
pub struct H3CarryState(Arc<State>);

struct State {
    metadata: H3CarryMetadata,
    origin: Arc<Vec<f32>>,
    video_tail: Vec<f32>,
    audio_tail: Vec<f32>,
    video_head: Vec<f32>,
    audio_head: Vec<f32>,
    scene_tail: Option<Arc<Vec<f32>>>,
    digest: [u8; 32],
}

impl fmt::Debug for H3CarryState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("H3CarryState")
            .field("metadata", self.metadata())
            .field("digest", &self.digest())
            .finish()
    }
}

impl PartialEq for H3CarryState {
    fn eq(&self, other: &Self) -> bool {
        self.digest() == other.digest()
    }
}

/// Provider-produced packed buffers. A continued scene reuses the immutable origin.
pub struct H3CarryBuffers {
    pub origin: Arc<Vec<f32>>,
    pub video_tail: Vec<f32>,
    pub audio_tail: Option<Vec<f32>>,
    pub video_head: Option<Vec<f32>>,
    pub audio_head: Option<Vec<f32>>,
    pub scene_tail: Option<Arc<Vec<f32>>>,
}

impl H3CarryState {
    pub fn new(metadata: H3CarryMetadata, buffers: H3CarryBuffers) -> Result<Self> {
        let declared_scene_tail = metadata.scene.as_ref().is_some_and(|scene| scene.has_tail);
        if declared_scene_tail != buffers.scene_tail.is_some() {
            return Err(invalid("scene tail presence does not match its metadata"));
        }
        let counts = metadata.value_counts()?;
        let mut state = State {
            metadata,
            origin: buffers.origin,
            video_tail: buffers.video_tail,
            audio_tail: buffers.audio_tail.unwrap_or_default(),
            video_head: buffers.video_head.unwrap_or_default(),
            audio_head: buffers.audio_head.unwrap_or_default(),
            scene_tail: buffers.scene_tail,
            digest: [0; 32],
        };
        if state.rows().map(<[f32]>::len) != counts {
            return Err(invalid("packed H3 state lengths do not match metadata"));
        }
        let mut hash = Sha256::new();
        write_payload(&state, &mut std::io::sink(), &mut hash, true)?;
        state.digest = hash.finalize().into();
        Ok(Self(Arc::new(state)))
    }

    pub fn metadata(&self) -> &H3CarryMetadata {
        &self.0.metadata
    }

    pub fn digest(&self) -> [u8; 32] {
        self.0.digest
    }

    /// True when both handles share the same immutable host allocation.
    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn scene_origin(&self) -> &[f32] {
        &self.0.origin
    }

    pub fn shared_scene_origin(&self) -> Arc<Vec<f32>> {
        self.0.origin.clone()
    }

    /// The selected scene's clean final plane. Original captures predating protection do
    /// not have a separate copy. Selection resolves their actual trailing plane explicitly.
    pub fn shared_scene_tail(&self) -> Option<Arc<Vec<f32>>> {
        self.0.scene_tail.clone()
    }

    pub fn scene_tail(&self) -> Option<&[f32]> {
        self.0.scene_tail.as_deref().map(Vec::as_slice)
    }

    pub fn last_video_plane(&self) -> &[f32] {
        let tail = self.video_tail();
        &tail[tail.len() - self.scene_origin().len()..]
    }

    pub fn video_tail(&self) -> &[f32] {
        &self.0.video_tail
    }

    pub fn audio_tail(&self) -> Option<&[f32]> {
        (!self.0.audio_tail.is_empty()).then_some(&self.0.audio_tail)
    }

    pub fn video_head(&self) -> Option<&[f32]> {
        (!self.0.video_head.is_empty()).then_some(&self.0.video_head)
    }

    pub fn audio_head(&self) -> Option<&[f32]> {
        (!self.0.audio_head.is_empty()).then_some(&self.0.audio_head)
    }

    pub fn video_tail_latents(&self) -> usize {
        let geometry = self.metadata().geometry;
        self.0.video_tail.len() / geometry.video_rows_per_latent / geometry.video_features
    }

    pub fn audio_tail_latents(&self) -> usize {
        let geometry = self.metadata().geometry;
        self.audio_tail().map_or(0, |rows| {
            rows.len() / geometry.audio_channels / geometry.audio_features
        })
    }

    pub fn audio_head_latents(&self) -> usize {
        let geometry = self.metadata().geometry;
        self.audio_head().map_or(0, |rows| {
            rows.len() / geometry.audio_channels / geometry.audio_features
        })
    }

    pub fn write_to(&self, mut writer: impl Write) -> Result<()> {
        write_payload(&self.0, &mut writer, &mut std::io::sink(), false)?;
        writer.write_all(&self.0.digest)?;
        Ok(())
    }

    /// Read exactly one state. Bound every allocation by validated metadata before reading
    /// tensor bytes, and refuse malformed, nonfinite, truncated or extended states.
    pub fn read_from(mut reader: impl Read) -> Result<Self> {
        let mut magic = [0; 8];
        reader.read_exact(&mut magic)?;
        if &magic != MAGIC_V1 && &magic != MAGIC_V2 {
            return Err(invalid("unknown H3 state version"));
        }
        let mut size = [0; 4];
        reader.read_exact(&mut size)?;
        let len = u32::from_le_bytes(size) as usize;
        if len > MAX_METADATA {
            return Err(invalid("oversize H3 state metadata"));
        }
        let mut header = vec![0; len];
        reader.read_exact(&mut header)?;
        let mut hash = Sha256::new();
        hash.update(magic);
        hash.update(size);
        hash.update(&header);
        let metadata: H3CarryMetadata =
            serde_json::from_slice(&header).map_err(|e| invalid(&e.to_string()))?;
        if &magic != state_version(&metadata) {
            return Err(invalid("H3 state version does not match its metadata"));
        }
        if metadata_header(&metadata)? != header {
            return Err(invalid("noncanonical H3 state metadata"));
        }
        let [origin, video_tail, audio_tail, video_head, audio_head, scene_tail] =
            metadata.value_counts()?;
        let mut read_values = |count| read_rows(&mut reader, &mut hash, count);
        let state = State {
            metadata,
            origin: Arc::new(read_values(origin)?),
            video_tail: read_values(video_tail)?,
            audio_tail: read_values(audio_tail)?,
            video_head: read_values(video_head)?,
            audio_head: read_values(audio_head)?,
            scene_tail: (scene_tail != 0)
                .then(|| read_values(scene_tail).map(Arc::new))
                .transpose()?,
            digest: hash.finalize().into(),
        };
        let mut checksum = [0; 32];
        reader.read_exact(&mut checksum)?;
        if state.digest != checksum || reader.read(&mut [0])? != 0 {
            return Err(invalid("H3 state checksum or length mismatch"));
        }
        Ok(Self(Arc::new(state)))
    }
}

impl State {
    fn rows(&self) -> [&[f32]; 6] {
        [
            &self.origin,
            &self.video_tail,
            &self.audio_tail,
            &self.video_head,
            &self.audio_head,
            self.scene_tail.as_deref().map_or(&[], Vec::as_slice),
        ]
    }
}

fn state_version(metadata: &H3CarryMetadata) -> &'static [u8; 8] {
    if metadata.scene.is_some() {
        MAGIC_V2
    } else {
        MAGIC_V1
    }
}

fn metadata_header(metadata: &H3CarryMetadata) -> Result<Vec<u8>> {
    serde_json::to_vec(metadata).map_err(|e| invalid(&e.to_string()))
}

fn write_payload(
    state: &State,
    writer: &mut impl Write,
    checksum: &mut impl Write,
    validate: bool,
) -> Result<()> {
    let metadata = metadata_header(&state.metadata)?;
    let size = (metadata.len() as u32).to_le_bytes();
    let mut write = |bytes: &[u8]| -> Result<()> {
        writer.write_all(bytes)?;
        checksum.write_all(bytes)?;
        Ok(())
    };
    write(state_version(&state.metadata))?;
    write(&size)?;
    write(&metadata)?;
    let mut bytes = [0; 8192];
    for rows in state.rows() {
        for chunk in rows.chunks(bytes.len() / 4) {
            for (value, dst) in chunk.iter().zip(bytes.chunks_exact_mut(4)) {
                if validate && !value.is_finite() {
                    return Err(invalid("nonfinite H3 state value"));
                }
                dst.copy_from_slice(&value.to_le_bytes());
            }
            write(&bytes[..chunk.len() * 4])?;
        }
    }
    Ok(())
}

fn read_rows(reader: &mut impl Read, hash: &mut Sha256, count: usize) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| invalid("cannot allocate H3 state rows"))?;
    let mut bytes = [0; 8192];
    while values.len() < count {
        let rows = (count - values.len()).min(bytes.len() / 4);
        let chunk = &mut bytes[..rows * 4];
        reader.read_exact(chunk)?;
        hash.update(&*chunk);
        for raw in chunk.chunks_exact(4) {
            let value = f32::from_le_bytes(raw.try_into().expect("one f32"));
            if !value.is_finite() {
                return Err(invalid("nonfinite H3 state value"));
            }
            values.push(value);
        }
    }
    Ok(values)
}
