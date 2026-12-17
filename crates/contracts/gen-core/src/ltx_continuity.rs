//! LTX-2.3 request and persistent latent state. The two video scales and the audio
//! trajectories belong to their respective sampling stages.

use std::fmt;
use std::io::{Read, Write};
use std::ops::Range;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Error, Result};

const MAGIC: &[u8; 8] = b"LTXC23\x00\x01";
const MAX_HEADER: usize = 16 * 1024;
const MAX_VALUES: usize = 128 * 1024 * 1024;
pub const LTX_CARRY_TEMPORAL_SCALE: usize = 8;
pub const LTX_CARRY_SPATIAL_SCALE: usize = 32;
pub const LTX_CARRY_AUDIO_HZ: u32 = 25;
pub const LTX_CARRY_MAX_FRAMES: u32 = 1025;
pub const LTX_CARRY_VIDEO_CHANNELS: u16 = 128;
pub const LTX_CARRY_STEPS: [u32; 2] = [8, 3];

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LtxContinuity {
    pub input: Option<LtxCarryInput>,
    pub end: Option<LtxCarryEnd>,
    pub capture: Option<LtxCarryCapture>,
    pub scene: LtxScene,
}

impl LtxContinuity {
    pub fn is_empty(&self) -> bool {
        self.input.is_none()
            && self.end.is_none()
            && self.capture.is_none()
            && self.scene == LtxScene::default()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LtxCarryInput {
    pub state: LtxCarryState,
    pub overlap_frames: usize,
    pub regenerate_frames: usize,
    pub audio_hold_frames: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LtxCarryEnd {
    pub state: LtxCarryState,
    pub frames: usize,
    pub audio_hold_frames: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LtxCarryCapture {
    pub tail_frames: usize,
    pub head_frames: Option<usize>,
    pub sink: LtxCarrySink,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LtxScene {
    pub source: LtxSceneSource,
    pub strength: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum LtxSceneSource {
    #[default]
    Inherit,
    Reset,
    Replace(LtxCarryState),
}

#[derive(Clone)]
pub struct LtxCarrySink(Arc<dyn Fn(LtxCarryState) + Send + Sync>);

impl LtxCarrySink {
    pub fn new(sink: impl Fn(LtxCarryState) + Send + Sync + 'static) -> Self {
        Self(Arc::new(sink))
    }

    pub fn emit(&self, state: LtxCarryState) {
        (self.0)(state);
    }
}

impl fmt::Debug for LtxCarrySink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LtxCarrySink")
    }
}

impl PartialEq for LtxCarrySink {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LtxCarryStage {
    Stage1,
    Stage2,
}

impl LtxCarryStage {
    pub const ALL: [Self; 2] = [Self::Stage1, Self::Stage2];

    const fn index(self) -> usize {
        match self {
            Self::Stage1 => 0,
            Self::Stage2 => 1,
        }
    }
}

/// LTX-2.3's two latent grids share the same causal time lattice. The requested
/// pixel dimensions describe stage 2. Stage 1 has half the height and width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LtxCarryGeometry {
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub fps: u32,
}

impl LtxCarryGeometry {
    pub fn validate(self) -> Result<()> {
        const GRID: u32 = (LTX_CARRY_SPATIAL_SCALE * 2) as u32;
        if self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(GRID)
            || !self.height.is_multiple_of(GRID)
            || self.frames > LTX_CARRY_MAX_FRAMES as usize
            || self.fps == 0
            || self.fps > 100_000
        {
            return Err(invalid("invalid LTX-2.3 geometry"));
        }
        video_rows(self.frames)?;
        Ok(())
    }

    /// One native spatial plane, in `[128, H, W]` order.
    pub const fn video_plane_shape(self, stage: LtxCarryStage) -> [usize; 3] {
        let scale = match stage {
            LtxCarryStage::Stage1 => LTX_CARRY_SPATIAL_SCALE * 2,
            LtxCarryStage::Stage2 => LTX_CARRY_SPATIAL_SCALE,
        };
        [
            LTX_CARRY_VIDEO_CHANNELS as usize,
            self.height as usize / scale,
            self.width as usize / scale,
        ]
    }

    pub fn video_plane_values(self, stage: LtxCarryStage) -> Result<usize> {
        product(self.video_plane_shape(stage))
    }

    /// One native audio row, in `[8, 16]` order.
    pub const AUDIO_ROW_SHAPE: [usize; 2] = [8, 16];

    pub const AUDIO_ROW_VALUES: usize = Self::AUDIO_ROW_SHAPE[0] * Self::AUDIO_ROW_SHAPE[1];
}

/// Positive pixel spans beginning on a causal video boundary consist of one
/// bootstrap frame followed by complete eight-frame groups.
pub fn video_rows(frames: usize) -> Result<usize> {
    if frames % LTX_CARRY_TEMPORAL_SCALE != 1 {
        return Err(invalid("video spans must be 8n + 1 frames"));
    }
    Ok(1 + frames / LTX_CARRY_TEMPORAL_SCALE)
}

/// Round absolute frame boundaries on an integer clock (ties to even).
pub fn audio_boundary(frame: u64, fps: u32) -> Result<u64> {
    frame_boundary(frame, fps, LTX_CARRY_AUDIO_HZ, true)
}

/// Round absolute PCM sample boundaries independently of the audio latent grid.
pub fn pcm_boundary(frame: u64, fps: u32, sample_rate: u32) -> Result<u64> {
    frame_boundary(frame, fps, sample_rate, false)
}

fn frame_boundary(frame: u64, fps: u32, rate: u32, ties_even: bool) -> Result<u64> {
    if fps == 0 || rate == 0 {
        return Err(invalid("clock rates must be positive"));
    }
    let numerator = u128::from(frame) * u128::from(rate);
    let denominator = u128::from(fps);
    let whole = numerator / denominator;
    let remainder = numerator % denominator;
    let round_up = remainder * 2 > denominator
        || (remainder * 2 == denominator && (!ties_even || whole % 2 == 1));
    u64::try_from(whole + u128::from(round_up)).map_err(|_| invalid("timeline clock overflow"))
}

pub fn checked_frame(start: u64, frames: usize) -> Result<u64> {
    start
        .checked_add(u64::try_from(frames).map_err(|_| invalid("window exceeds the timeline"))?)
        .ok_or_else(|| invalid("window exceeds the timeline"))
}

pub fn audio_rows(start: u64, frames: usize, fps: u32) -> Result<Range<u64>> {
    Ok(audio_boundary(start, fps)?..audio_boundary(checked_frame(start, frames)?, fps)?)
}

/// Stored tensor row spans within one native clip. Video ranges are common to
/// both stages. Audio counts are local to the absolute PCM/video timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LtxCarryRows {
    pub video_tail: Range<usize>,
    pub video_head: Range<usize>,
    pub audio_tail: Range<usize>,
    pub audio_head: Range<usize>,
}

impl LtxCarryRows {
    pub fn for_capture(
        geometry: LtxCarryGeometry,
        start: u64,
        tail_frames: usize,
        head_frames: Option<usize>,
        audio_enabled: bool,
    ) -> Result<Self> {
        geometry.validate()?;
        if !start.is_multiple_of(LTX_CARRY_TEMPORAL_SCALE as u64) {
            return Err(invalid("carry start must be a multiple of 8 video frames"));
        }
        if tail_frames > geometry.frames || head_frames.is_some_and(|head| head > geometry.frames) {
            return Err(invalid("capture exceeds the window"));
        }
        let video = video_rows(geometry.frames)?;
        let video_tail = video - video_rows(tail_frames)?..video;
        let video_head = 0..head_frames.map(video_rows).transpose()?.unwrap_or_default();
        let end = checked_frame(start, geometry.frames)?;
        let mut audio_tail = 0..0;
        let mut audio_head = 0..0;
        if audio_enabled {
            let base = audio_boundary(start, geometry.fps)?;
            let total = audio_boundary(end, geometry.fps)? - base;
            let tail = audio_boundary(end - tail_frames as u64, geometry.fps)? - base;
            audio_tail = to_usize(tail)?..to_usize(total)?;
            if let Some(head) = head_frames {
                // A relocated head can begin at another phase of the 25 Hz clock.
                // Keep one guard row beyond the ceiling when it exists, including even ties.
                let portable_head = (head as u64 * u64::from(LTX_CARRY_AUDIO_HZ))
                    .div_ceil(u64::from(geometry.fps))
                    + 1;
                audio_head = 0..to_usize(total.min(portable_head))?;
            }
        }
        Ok(Self {
            video_tail,
            video_head,
            audio_tail,
            audio_head,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LtxCarryMetadata {
    pub geometry: LtxCarryGeometry,
    /// Seal of the loaded transformer, text, adapters, codecs and spatial upsampler.
    pub weights: [u8; 32],
    pub start_frame: u64,
    pub tail_frames: usize,
    pub head_frames: Option<usize>,
    pub audio_enabled: bool,
    pub parent: Option<[u8; 32]>,
    pub end_anchor: Option<[u8; 32]>,
    /// None means the scene was captured in this state. Descendants keep the first source.
    pub scene_source: Option<[u8; 32]>,
    pub sampling: LtxCarrySampling,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LtxCarrySampling {
    pub seed: u64,
    pub stage1_steps: u32,
    pub stage2_steps: u32,
    pub invocation: [u8; 32],
    pub scene_strength: f32,
    pub solver: String,
    pub overlap: Option<LtxCarryOverlapSettings>,
    pub end: Option<LtxCarryEndSettings>,
    pub scene_anchor_row: Option<usize>,
    pub scene_reset: bool,
    /// Exact state selected for this invocation, independently of the inherited origin.
    pub scene_reference: Option<[u8; 32]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LtxCarryOverlapSettings {
    pub frames: usize,
    pub regenerate_frames: usize,
    pub audio_hold_frames: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LtxCarryEndSettings {
    pub frames: usize,
    pub audio_hold_frames: usize,
}

impl LtxCarryMetadata {
    pub fn rows(&self) -> Result<LtxCarryRows> {
        LtxCarryRows::for_capture(
            self.geometry,
            self.start_frame,
            self.tail_frames,
            self.head_frames,
            self.audio_enabled,
        )
    }

    pub fn value_counts(&self) -> Result<[[usize; 5]; 2]> {
        let sampling = &self.sampling;
        if [sampling.stage1_steps, sampling.stage2_steps] != LTX_CARRY_STEPS
            || !sampling.scene_strength.is_finite()
            || !(0.0..=1.0).contains(&sampling.scene_strength)
            || sampling.solver.is_empty()
            || sampling
                .scene_anchor_row
                .is_some_and(|row| row > self.geometry.frames / LTX_CARRY_TEMPORAL_SCALE)
            || (sampling.scene_strength > 0.0) != sampling.scene_anchor_row.is_some()
            || (sampling.scene_reset && sampling.scene_reference.is_some())
        {
            return Err(invalid("invalid effective sampling settings"));
        }
        let rows = self.rows()?;
        let layout = |stage| -> Result<[usize; 5]> {
            let plane = self.geometry.video_plane_values(stage)?;
            let audio = LtxCarryGeometry::AUDIO_ROW_VALUES;
            Ok([
                product([rows.video_tail.len(), plane])?,
                product([rows.video_head.len(), plane])?,
                product([rows.audio_tail.len(), audio])?,
                product([rows.audio_head.len(), audio])?,
                plane,
            ])
        };
        let counts = [
            layout(LtxCarryStage::Stage1)?,
            layout(LtxCarryStage::Stage2)?,
        ];
        if counts
            .iter()
            .flatten()
            .try_fold(0usize, |total, count| total.checked_add(*count))
            .is_none_or(|count| count > MAX_VALUES)
        {
            return Err(invalid("capture exceeds the LTX-2.3 state size limit"));
        }
        Ok(counts)
    }

    /// Maximum serialized size for this capture, including its bounded header.
    pub fn max_state_bytes(&self) -> Result<u64> {
        let values = self.value_counts()?.into_iter().flatten().sum::<usize>();
        Ok((MAGIC.len() + 4 + MAX_HEADER + 32) as u64 + values as u64 * 4)
    }
}

/// FP32 payloads in time-major order, one pair per native stage. The scene
/// plane has its own lifetime so descendants can share it independently.
#[derive(Default)]
pub struct LtxCarryStageBuffers {
    pub video_tail: Vec<f32>,
    pub video_head: Vec<f32>,
    pub audio_tail: Vec<f32>,
    pub audio_head: Vec<f32>,
    pub scene: Arc<Vec<f32>>,
}

impl LtxCarryStageBuffers {
    fn slices(&self) -> [&[f32]; 5] {
        [
            &self.video_tail,
            &self.video_head,
            &self.audio_tail,
            &self.audio_head,
            &self.scene,
        ]
    }
}

#[derive(Clone)]
pub struct LtxCarryState(Arc<State>);

struct State {
    metadata: LtxCarryMetadata,
    stages: [LtxCarryStageBuffers; 2],
    digest: [u8; 32],
}

impl fmt::Debug for LtxCarryState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LtxCarryState")
            .field("metadata", self.metadata())
            .field("digest", &self.digest())
            .finish()
    }
}

impl PartialEq for LtxCarryState {
    fn eq(&self, other: &Self) -> bool {
        self.digest() == other.digest()
    }
}

impl LtxCarryState {
    pub fn new(metadata: LtxCarryMetadata, stages: [LtxCarryStageBuffers; 2]) -> Result<Self> {
        let counts = metadata.value_counts()?;
        for (buffers, expected) in stages.iter().zip(counts) {
            if buffers.slices().map(<[f32]>::len) != expected {
                return Err(invalid(
                    "carry payload does not match native stage geometry",
                ));
            }
        }
        let mut state = State {
            metadata,
            stages,
            digest: [0; 32],
        };
        let mut hasher = Sha256::new();
        state.write_body(
            |bytes| {
                hasher.update(bytes);
                Ok(())
            },
            true,
        )?;
        state.digest = hasher.finalize().into();
        Ok(Self(Arc::new(state)))
    }

    pub fn metadata(&self) -> &LtxCarryMetadata {
        &self.0.metadata
    }

    pub fn digest(&self) -> [u8; 32] {
        self.0.digest
    }

    /// Check actual allocation sharing. Two independent reloads can have the
    /// same content digest while owning separate host buffers.
    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn stage(&self, stage: LtxCarryStage) -> &LtxCarryStageBuffers {
        &self.0.stages[stage.index()]
    }

    pub fn scene(&self, stage: LtxCarryStage) -> &[f32] {
        &self.stage(stage).scene
    }

    pub fn video_tail(&self, stage: LtxCarryStage) -> &[f32] {
        &self.stage(stage).video_tail
    }

    pub fn video_head(&self, stage: LtxCarryStage) -> &[f32] {
        &self.stage(stage).video_head
    }

    pub fn audio_tail(&self, stage: LtxCarryStage) -> &[f32] {
        &self.stage(stage).audio_tail
    }

    pub fn audio_head(&self, stage: LtxCarryStage) -> &[f32] {
        &self.stage(stage).audio_head
    }

    pub fn write_to(&self, mut writer: impl Write) -> Result<()> {
        self.0
            .write_body(|bytes| Ok(writer.write_all(bytes)?), false)?;
        writer.write_all(&self.digest())?;
        Ok(())
    }

    /// Read one versioned state. Check metadata and the aggregate allocation
    /// bound before reserving tensor payloads.
    pub fn read_from(mut reader: impl Read) -> Result<Self> {
        let mut magic = [0; MAGIC.len()];
        reader.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(invalid("unknown LTX-2.3 carry state format"));
        }
        let mut size = [0; 4];
        reader.read_exact(&mut size)?;
        let count = u32::from_le_bytes(size) as usize;
        if count > MAX_HEADER {
            return Err(invalid("oversize carry state metadata"));
        }
        let mut header = vec![0; count];
        reader.read_exact(&mut header)?;
        let metadata: LtxCarryMetadata =
            serde_json::from_slice(&header).map_err(|err| invalid(&err.to_string()))?;
        if encode_header(&metadata)? != header {
            return Err(invalid("noncanonical carry metadata"));
        }
        let [stage1, stage2] = metadata.value_counts()?;
        let mut hasher = Sha256::new();
        hasher.update(magic);
        hasher.update(size);
        hasher.update(header);
        let mut read_stage = |[video_tail, video_head, audio_tail, audio_head, scene]: [usize;
                                  5]| {
            let mut read = |len| read_values(&mut reader, &mut hasher, len);
            Ok::<_, Error>(LtxCarryStageBuffers {
                video_tail: read(video_tail)?,
                video_head: read(video_head)?,
                audio_tail: read(audio_tail)?,
                audio_head: read(audio_head)?,
                scene: Arc::new(read(scene)?),
            })
        };
        let stages = [read_stage(stage1)?, read_stage(stage2)?];
        let digest: [u8; 32] = hasher.finalize().into();
        let mut checksum = [0; 32];
        reader.read_exact(&mut checksum)?;
        if digest != checksum || reader.read(&mut [0])? != 0 {
            return Err(invalid("carry state checksum or length mismatch"));
        }
        Ok(Self(Arc::new(State {
            metadata,
            stages,
            digest,
        })))
    }
}

impl State {
    fn write_body(&self, mut write: impl FnMut(&[u8]) -> Result<()>, validate: bool) -> Result<()> {
        let header = encode_header(&self.metadata)?;
        write(MAGIC)?;
        write(&(header.len() as u32).to_le_bytes())?;
        write(&header)?;
        let mut bytes = [0; 8192];
        for values in self.stages.iter().flat_map(LtxCarryStageBuffers::slices) {
            for chunk in values.chunks(bytes.len() / 4) {
                for (value, dest) in chunk.iter().zip(bytes.chunks_exact_mut(4)) {
                    if validate && !value.is_finite() {
                        return Err(invalid("nonfinite latent in carry state"));
                    }
                    dest.copy_from_slice(&value.to_le_bytes());
                }
                write(&bytes[..chunk.len() * 4])?;
            }
        }
        Ok(())
    }
}

fn read_values(reader: &mut impl Read, hasher: &mut Sha256, count: usize) -> Result<Vec<f32>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| invalid("cannot allocate LTX-2.3 latent payload"))?;
    let mut bytes = [0; 8192];
    while result.len() < count {
        let len = (count - result.len()).min(bytes.len() / 4) * 4;
        let chunk = &mut bytes[..len];
        reader.read_exact(chunk)?;
        hasher.update(&*chunk);
        for raw in chunk.chunks_exact(4) {
            let value = f32::from_le_bytes(raw.try_into().expect("four bytes per latent value"));
            if !value.is_finite() {
                return Err(invalid("nonfinite latent in carry state"));
            }
            result.push(value);
        }
    }
    Ok(result)
}

fn encode_header(metadata: &LtxCarryMetadata) -> Result<Vec<u8>> {
    let header = serde_json::to_vec(metadata).map_err(|err| invalid(&err.to_string()))?;
    if header.len() > MAX_HEADER {
        return Err(invalid("oversize carry state metadata"));
    }
    Ok(header)
}

fn to_usize(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| invalid("audio window exceeds platform limits"))
}

fn product<const N: usize>(values: [usize; N]) -> Result<usize> {
    values
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| invalid("latent geometry overflows platform limits"))
}

fn invalid(reason: &str) -> Error {
    Error::Msg(format!("ltx_2_3 continuity: {reason}"))
}
