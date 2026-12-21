//! The **`minimax_h3` generator on candle/CUDA** (sc-17156): prompt → real video frames plus a real
//! synchronized stereo soundtrack, `t2va` and `fl2va`.
//!
//! The Windows/Linux sibling of `mlx_gen_minimax_h3::model`. The checkpoint is guidance-distilled —
//! no negative prompt, no guidance scale, one transformer forward per step.
//!
//! # Phases, and when components stay warm
//!
//! The three heavy components are **66.71 GB** of Qwen3-VL-32B text encoder, **66.28 GB** of DiT
//! (40.43 GB once the AdaLN projections are evicted) and **10.42 GB** of video VAE at bf16. A
//! staged render builds each phase's component, uses it, drops it and synchronizes the device
//! before the next. [`load`](MiniMaxH3::load) holds **paths**, not tensors: it validates that every
//! partition the render needs is present and defers the reads.
//!
//! A request whose admitted selection stages or streams (`GenerationMemory::stage_residency` /
//! `stream_transformer_blocks`) always runs those staged phases. A **resident** request (no request
//! memory, or one that neither stages nor streams) instead keeps every component it loads warm in
//! the provider between requests — the vision tower and the layer-50 conditioner, the selected
//! partition's DiT after its AdaLN precompute-and-evict (keyed on the task and the schedule its
//! modulation was projected for), the video VAE, the reference-soundtrack encoder and the audio
//! VAE decoder — when they fit together on the device. "Fit" is the header-derived
//! `memory_strategy::video_warm_estimate` (every warm component plus the largest phase working
//! set) plus a 2 GiB reserve, against the device's free memory plus what is already held warm and
//! against the admitted context's budget (`crate::warm`). A resident request whose warm set does
//! not fit (bf16 on a 96 GB card) releases any warm components and runs staged, exactly as
//! before — so admission still prices every request at the staged peak.
//!
//! # The offload policy is FORCED, and that is what makes the VRAM gate honest
//!
//! [`OffloadPolicy`] is advisory in `gen-core` — "a provider that has not wired it falls back to
//! `Resident`". This provider inverts that: [`OFFLOAD_POLICY`] is `Sequential` **whatever the caller
//! asks for**, and [`MiniMaxH3::offload_policy`] reports what the render will actually do rather
//! than what was requested.
//!
//! That is not a convenience. `candle.vramGbByTier` in SceneWorks' manifest is a *measured*
//! sequential-phase peak, and the worker admits a card by comparing its free VRAM against it. If a
//! caller could ask for `Resident` and get it, the same manifest number would admit a render whose
//! true peak is the **sum** of the three components rather than their max — 143 GB against a
//! published ~40 GB. The number is only truthful because the load is pinned to match it, so the pin
//! is enforced here and **two** guards in this module's `tests` watch it, because the policy field
//! and the staging it stands for are separate facts:
//!
//! * `the_offload_policy_is_forced_sequential_even_when_resident_is_requested` pins the reported
//!   policy — a `load` that started echoing `spec.offload_policy` reds.
//! * `every_heavy_component_is_released_before_the_next_one_is_mapped` pins the **staging itself**.
//!   `self.offload` is read by no render path, so the first guard alone stays green if every
//!   `drop` / `release_device_memory` below is deleted. The second one reads this file's own
//!   production source and reds on the deletion of any single one of them. See its doc comment for
//!   what a source scan can and cannot see.
//!
//! # Geometry: `frames` is a lattice point, `duration` is a request
//!
//! Two request fields reach the same quantity and are deliberately treated differently:
//!
//! * **`frames`** names a point on the model's own `17n + 5` lattice. An off-lattice value is
//!   **rejected** ([`crate::pipeline::resolve_geometry`]) — SceneWorks normalizes dimensions
//!   upstream, so a gate that silently refits is a gate that can never be observed to fire, and at
//!   video scale a refit is three quarters of a second of picture the caller never asked for.
//! * **`duration`** is a continuous seconds value with no lattice of its own, so it is aligned
//!   **upward** to the next legal frame count ([`crate::pipeline::align_frames_for_duration`]).
//!
//! When both are present `frames` wins, because it is the exact one.
//!
//! # `ref2va` is here (sc-17157), and it moves the checkpoint
//!
//! A request carrying image / video / audio **references** is a third task, [`MiniMaxH3Task::Ref2va`],
//! and it denoises from a **different 66 GB partition** — [`REFERENCE_DIT_PARTITION`]. The two
//! partitions ship the same `config.json` and the same 638 tensor names and differ only in their
//! values, so [`MiniMaxH3Task`] is the single thing standing between a reference request and a
//! plausible render off the wrong checkpoint. See that type.
//!
//! `generate_composed` has **four** conditioning phases rather than three. The DiT is mapped **after
//! the conditioner and before the decode VAEs** — it is not the last component of the render, the
//! decode video VAE and the audio VAE follow it — and only ONE of the two 66 GB partitions is ever
//! mapped, because [`MiniMaxH3Task::partition`] picks exactly one.
//!
//! # `transformer_ref` is required **per task**, not per snapshot
//!
//! The reference partition is checked when a request resolves to [`MiniMaxH3Task::Ref2va`], at the
//! engine boundary and before any weight is read — not unconditionally in [`load`]. The reason is
//! **which artifacts an off-Mac install can actually obtain**, and it is stated below as three
//! checkable facts about the catalog rather than as a claim about what any engine permits.
//!
//! The MLX lane's `load` opens `transformer/config.json` **and** `transformer_ref/config.json` on
//! every load regardless of task. That is safe *there* because SceneWorks' `builtin.models.jsonc`
//! ships `{q4,q8,bf16}/transformer_ref/*` as per-tier `coRequisite` rows — part of the minimum
//! loadable set, not an optional Ref2VA extra. Off-Mac it would not be safe, because:
//!
//! 1. **every one of those `transformer_ref` rows is `platforms: ["macos"]`**;
//! 2. the off-Mac artifact set sc-19558 defines (a raw upstream snapshot: `text_encoder`,
//!    `transformer`, `vae`, `audio_vae`, plus the `FL2VA/audio_vae` config triple) **carries no
//!    `transformer_ref` rows at all**; and
//! 3. SceneWorks' `crates/sceneworks-worker/src/video_jobs/minimax_h3.rs` is
//!    `#[cfg(target_os = "macos")]` end to end, so there is no off-Mac dispatch arm today.
//!
//! So an off-Mac install has no catalog route to the partition, and a base-only snapshot is the
//! ordinary off-Mac shape rather than a damaged one (an interrupted download and a declined
//! co-requisite reach it too). Probing at `load` would fail **every** off-Mac load, taking `t2va`
//! and `fl2va` offline over a directory the catalog never offered.
//!
//! **This is exactly why the per-request refusal has to be loud.** `ref2va` is fully ported on this
//! lane — sc-17157 landed it, and [`descriptor`] advertises all three reference
//! [`ConditioningKind`]s, so [`Generator::validate`] genuinely admits such a request. The reference
//! arm is therefore reachable through this crate's own API on a snapshot that cannot serve it, and
//! the alternative to refusing is a `ref2va` request silently rendering off `transformer/` —
//! plausible video, wrong checkpoint. The other two tasks keep working.
//!
//! > **Two retracted premises, recorded so neither is reintroduced.**
//! >
//! > 1. This decision was once justified as "`SceneWorks/minimax-h3-mlx` publishes no
//! >    `q4/transformer_ref` (sc-19517)". False today: the sc-19573 manifest block ships
//! >    `q4/transformer_ref/*` with an exact hosted byte count (18.78 GB) at revision `137ce668`,
//! >    and the manifest flags the older reasoning as having come "from a premise the engine has
//! >    never honoured".
//! > 2. A first attempt at replacing it said the off-Mac rows are absent because "this provider
//! >    default-denies `ref2va` at its conditioning allowlist until sc-17157 lands the port". Also
//! >    false, and contradicted a few hundred lines below: sc-17157 **landed** (`32204c935`,
//! >    2026-08-15), and this provider advertises and admits `ref2va`. The manifest comment that
//! >    claim was paraphrased from predates the port and is itself stale, which is why the reasoning
//! >    above rests only on where the rows are and what dispatch exists — both directly checkable —
//! >    and asserts no mechanism. **Why the rows are still absent is a catalog question**, so
//! >    confirm it with the catalog owner before adding them; do not infer it here.
//! >
//! > Both behaviours were and remain correct; only the stated causes were wrong. See [`crate::tier`]
//! > for the full reconciliation.
//!
//! # The turbo LoRA seam IS here (sc-18728), and the declaration still gates nothing
//!
//! [`crate::adapters`] is the candle twin of `mlx_gen_minimax_h3::adapters`, installed through the
//! single [`MiniMaxH3::load_task_dit`] seam. `supports_lora` is now `true` — but it is worth keeping
//! the original finding on the record, because it is what shapes the code around it:
//!
//! **`supports_lora`, `supports_lokr` and `supported_quants` are declarations gen-core reads on no
//! path.** No validator and no registry code inspects them. They are advertisements to a
//! weights-free consumer, not gates. So flipping `supports_lora` to `true` grants nothing and
//! flipping it to `false` would forbid nothing; the behaviour is entirely in
//! [`crate::adapters::apply_minimax_h3_adapters`], which is strict about unmatched targets and
//! about a file that folded nothing. `supports_lokr: true` is likewise backed by the reachable
//! structured Kronecker installer in the same seam rather than by the declaration alone.
//!
//! The quant tiers and every unread `LoadSpec` slot are still refused by [`load`]: the explicit
//! `spec.quantize` check plus `reject_unread_slots` for the seven slots this provider does not
//! read. Without them a spec carrying any of those loaded clean and rendered with the caller's knob
//! silently discarded. See [`load`] for the full note.

use std::path::{Path, PathBuf};

use candle_gen::candle_core::{DType, Device};
use candle_gen::gen_core::{
    self, reject_unknown_components, GenerationOutput, GenerationRequest, Generator, LoadSpec,
    MemoryProviderContract, Modality, ModelDescriptor, OffloadPolicy, Precision, Progress, Quant,
    SizeFloor, StepSupport, WeightsSource,
};
use candle_gen::gen_core::{AdapterSpec, ConditioningKind, Image};
use candle_gen::{CandleError, Result};

use crate::audio_config::{AUDIO_OUTPUT_CHANNELS, AUDIO_SAMPLE_RATE};
use crate::denoise::{JointSchedule, AUDIO_SIGMA_SHIFT, MINIMAX_H3_FPS, VIDEO_SIGMA_SHIFT};
use crate::dit::model::{JointDit, MiniMaxH3Dit, PreparedJointDit};
use crate::dit::positions::KeyframeAnchor;
use crate::pipeline::{
    decoded_frames_to_images, fl2va_layout, initial_latents, prepend_condition_rows,
    render_latents_with_continuity, resolve_geometry, t2va_layout, RequestGeometry,
    CANVAS_SHORT_EDGE, MAX_CANVAS_EDGE, SPATIAL_STRIDE,
};
use crate::reference::{Ref2VaReference, Ref2VaReferences, VideoReference};
use crate::text_encoder::{
    lm_prefixes, load_vision_tower, MiniMaxH3TeConfig, MiniMaxH3TextEncoder, MiniMaxH3Tokenizer,
    LM_PREFIX, TE_STORE_DTYPE,
};
use crate::vae::MiniMaxH3VideoVae;
use crate::MODEL_ID;

/// One render phase's start/finish log pair at `info` (sc-26691): the campaign's only window into
/// where a multi-minute render is spending its time. Dropped without [`Self::done`] (an early `?`
/// return) it logs nothing further — the error carries the story from there.
pub(crate) struct PhaseLog {
    phase: &'static str,
    started: std::time::Instant,
}

impl PhaseLog {
    pub(crate) fn start(phase: &'static str) -> Self {
        tracing::info!(phase, "minimax-h3: phase start");
        Self {
            phase,
            started: std::time::Instant::now(),
        }
    }

    pub(crate) fn done(self) {
        tracing::info!(
            phase = self.phase,
            elapsed_ms = self.started.elapsed().as_millis() as u64,
            "minimax-h3: phase done"
        );
    }
}

/// The packed DiT sequence's row breakdown — once per render, before the first denoise step.
///
/// `text` is the whole text stream; `text_vision` the rows of it the vision tower supplied (tagged
/// video, see `encode_prompt_grounded`). `condition_video` is the leading video rows that are
/// conditioning rather than denoised — `fl2va` keyframe anchors or `ref2va` reference latents —
/// and `reference_audio` the leading `ref2va` reference-audio rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedBreakdown {
    pub seq_len: usize,
    pub text: usize,
    pub text_vision: usize,
    pub condition_video: usize,
    pub video: usize,
    pub reference_audio: usize,
    pub audio: usize,
}

impl PackedBreakdown {
    /// Derive the breakdown from a built layout and the text stream's modality tags.
    pub fn of(layout: &crate::denoise::PackedLayout, text_tags: &[u32]) -> Self {
        let condition_video = layout.num_condition_video_rows();
        let reference_audio = layout.num_condition_audio_rows();
        Self {
            seq_len: layout.seq_len(),
            text: layout.num_text_tokens(),
            text_vision: text_tags
                .iter()
                .filter(|&&t| t != crate::denoise::TEXT_TAG)
                .count(),
            condition_video,
            video: layout.video_indices().len().saturating_sub(condition_video),
            reference_audio,
            audio: layout.audio_indices().len().saturating_sub(reference_audio),
        }
    }

    fn log(&self, task: MiniMaxH3Task) {
        tracing::info!(
            task = task.partition(),
            seq_len = self.seq_len,
            text = self.text,
            text_vision = self.text_vision,
            condition_video = self.condition_video,
            video = self.video,
            reference_audio = self.reference_audio,
            audio = self.audio,
            "minimax-h3: packed DiT sequence"
        );
    }
}

/// Model evaluations a request runs when it names no step count.
///
/// The reference declares no default; 50 is what the sc-17242 spike rendered at and what the model
/// card's own examples use. **Evaluations**, not `num_inference_steps` — that count includes the
/// terminal `σ = 0` the model is never evaluated at, so the schedule is built with `steps + 1`.
pub const DEFAULT_STEPS: u32 = 50;

/// Upper bound on requested steps. A provider-local guard: every step is a full 33 B forward and the
/// AdaLN cache grows with the distinct-timestep count, so an unbounded value is a resource hazard
/// rather than a slow render.
pub const MAX_STEPS: u32 = 200;

/// Resolve the request seed once before the task branches into `t2va` / `fl2va` or `ref2va`.
///
/// An omitted seed uses gen-core's shared time-derived policy rather than a provider-local
/// constant. The resolved value is then handed to either partition's initial latent draw, so all
/// request paths preserve explicit-seed reproducibility.
pub(crate) fn resolve_seed(req: &GenerationRequest) -> u64 {
    req.seed.unwrap_or_else(candle_gen::gen_core::default_seed)
}

/// **The residency this provider runs at, regardless of what a caller asked for.**
///
/// See the module docs: the manifest's measured `vramGbByTier` is a sequential-phase peak, so the
/// number is only truthful if the load cannot be talked out of the staging it was measured under.
/// A resident request keeps components warm only after checking the device's free memory itself,
/// so that price stays the admission price.
pub const OFFLOAD_POLICY: OffloadPolicy = OffloadPolicy::Sequential;

/// The DiT partition a `t2va` / `fl2va` render denoises from.
pub const BASE_DIT_PARTITION: &str = "transformer";

/// The DiT partition a `ref2va` render denoises from.
pub const REFERENCE_DIT_PARTITION: &str = "transformer_ref";

/// The component directories **every** task reads that are **tier-agnostic**, so they always resolve
/// against the snapshot root.
///
/// `text_encoder` and [`BASE_DIT_PARTITION`] used to be here too. They are not any more (sc-20267):
/// both are tiered and both may be staged *outside* the root as component overrides, so requiring
/// them against the root would fail every split-tier install. They are required against the dirs
/// [`crate::tier::MiniMaxH3TierPaths`] resolved instead — see [`MiniMaxH3::load`]. The check itself is
/// unchanged; only the directory it runs on is.
///
/// [`REFERENCE_DIT_PARTITION`] is deliberately **not** here — see [`task_component_dirs`].
const TIER_AGNOSTIC_COMPONENT_DIRS: [&str; 2] = ["vae", "audio_vae"];

/// The `LoadSpec::components` keys this provider **recognizes** as staging overrides (sc-20267).
///
/// The two tiered components, and only those: the manifest ships per-tier `transformer` and
/// `text_encoder` subtrees, and staging them is how a caller selects a tier. Everything else is still
/// refused by `reject_unknown_components` — a caller who stages a `vae` believing it will be read gets
/// a typed error rather than a silently ignored directory.
///
/// **Recognized is not required.** [`descriptor`]'s `required_components` stays empty: an unstaged
/// component resolves to the flat `root/<name>` layout, which is the ordinary upstream-snapshot shape.
///
/// [`REFERENCE_DIT_PARTITION`] is deliberately absent — it is never staged directly, it is derived as
/// the resolved DiT's sibling. Accepting it as a key would let a caller stage a reference partition
/// from a *different* tier than the base one.
const KNOWN_COMPONENTS: &[&str] = &[
    crate::tier::DIT_COMPONENT,
    crate::tier::TEXT_ENCODER_COMPONENT,
    crate::veda::COMPONENT,
];

/// The component directories a given task reads, on top of [`TIER_AGNOSTIC_COMPONENT_DIRS`] and the
/// two tiered components.
///
/// # Why the reference partition is task-gated rather than load-gated
///
/// `ref2va` is a first-class task, so a snapshot missing `transformer_ref/` must fail **before any
/// weight is read**, naming the path, rather than twenty minutes into a render when the reference
/// arm finally reaches for it. The obvious implementation — put it in
/// [`TIER_AGNOSTIC_COMPONENT_DIRS`] — is wrong, and its blast radius is larger than it looks: the
/// `transformer_ref` rows SceneWorks' manifest ships are **all `platforms: ["macos"]`**, and the
/// off-Mac artifact set carries none, so an off-Mac install has no catalog route to the partition and
/// a base-only snapshot is the *ordinary* off-Mac shape rather than a broken one. Requiring the
/// reference partition at `load` would fail provider construction outright and take `t2va` and
/// `fl2va` offline with it, on every platform this lane serves, for a snapshot that serves both
/// perfectly well.
///
/// (Two retracted premises are recorded in the module docs — the sc-19517 "not published" claim, and
/// a later "default-denies `ref2va` until sc-17157" claim that is equally false since sc-17157
/// landed. The conclusion rests on the manifest rows and the absent off-Mac dispatch arm, both
/// checkable, and asserts no engine mechanism. See also [`crate::tier`].)
///
/// So the check runs where the task is known: [`Generator::validate`], which
/// [`MiniMaxH3::generate_impl`] calls first, and which runs before the geometry is resolved and long
/// before the text encoder is mapped. Fail-loud is preserved for the request that actually needs the
/// partition; the requests that do not are unaffected.
fn task_component_dirs(task: MiniMaxH3Task) -> &'static [&'static str] {
    match task {
        MiniMaxH3Task::T2va | MiniMaxH3Task::Fl2va => &[],
        MiniMaxH3Task::Ref2va => &[REFERENCE_DIT_PARTITION],
    }
}

/// The caller's staged override for `component`, if it is a directory.
///
/// A single *file* is not a component directory, so it falls back to `None` and lets the resolver
/// produce the actionable "missing `<component>/config.json`" error against the root —
/// `mlx_gen_minimax_h3::model`'s `resolve_dit_dir` makes the identical choice for the identical
/// reason.
pub(crate) fn staged_component_dir<'a>(spec: &'a LoadSpec, component: &str) -> Option<&'a Path> {
    match spec.components.get(component) {
        Some(WeightsSource::Dir(p)) => Some(p.as_path()),
        _ => None,
    }
}

/// Map `spec.quantize` onto the tier this load will **assert**.
///
/// # `None` must NOT become [`crate::tier::Tier::Bf16`]
///
/// `spec.quantize` is an `Option<Quant>` whose `None` means *"the caller asserted nothing"*, and that
/// is a genuine third state. MLX honours it: `mlx_gen_minimax_h3::model::reconcile_tier` admits a
/// packed tier under `(Some(_), None)` and only refuses a *dense* component under an explicit
/// request. [`crate::tier::Tier::Bf16`] is not that state — it is a positive assertion of denseness,
/// and `require_dit` refuses a packed tier under it. So `None` maps to `None` here and the reconcile
/// is skipped entirely; the loaders auto-detect the tier from `{base}.scales` regardless, so nothing
/// downstream needs to be told. Defaulting `None` to `Bf16` would turn "I did not ask" into "I demand
/// dense" and reject every packed install that loads fine on MLX today — the trap PR 2 of sc-20267
/// left a warning about on the [`crate::tier::Tier`] enum.
///
/// # `Nvfp4` is refused rather than mapped
///
/// [`Quant::Nvfp4`] reports `bits() == 4`, so mapping it to [`crate::tier::Tier::Q4`] would let an
/// NVFP4 request reconcile *cleanly* against a `q4` marker and render the int4-affine tier while the
/// caller believed they had selected NVFP4. That is the silent-numerics-swap epic 11037's SC#5
/// forbids, so it is a typed refusal at the registry boundary instead. This model publishes no NVFP4
/// tier — `mlx_gen_minimax_h3::convert` packs MLX affine `q4`/`q8` only — so there is nothing to
/// route it to.
pub(crate) fn requested_tier(
    spec: &LoadSpec,
) -> candle_gen::gen_core::Result<Option<crate::tier::Tier>> {
    match spec.quantize {
        None => Ok(None),
        Some(Quant::Q4) => Ok(Some(crate::tier::Tier::Q4)),
        Some(Quant::Q8) => Ok(Some(crate::tier::Tier::Q8)),
        Some(q @ Quant::Nvfp4) => Err(candle_gen::gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: spec.quantize={q:?} is not a published MiniMax-H3 tier. This family ships \
             MLX affine `q4` and `q8` only (packed offline by the MLX lane's `convert`); NVFP4 is a \
             distinct tier with different numerics (E2M1 elements over FP8 block scales), and \
             because it also reports 4 bits it would otherwise reconcile silently against a `q4` \
             marker and render int4-affine under an NVFP4 request. Request `Q4` or `Q8`."
        ))),
        Some(q @ Quant::Fp8Rowwise) => Err(candle_gen::gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: spec.quantize={q:?} is not a published MiniMax-H3 tier. This family ships \
             MLX affine `q4` and `q8` only; FP8 rowwise is a distinct W8A8 format, never an alias \
             of `q8`. Request `Q4` or `Q8`."
        ))),
    }
}

/// A component directory is present **and carries at least one `.safetensors` shard**.
///
/// `is_dir()` alone was the gate here, and it admitted an empty or shard-less `transformer_ref/` —
/// which is exactly the mid-render failure the load-time check exists to eliminate. A snapshot whose
/// download was interrupted leaves precisely that shape behind.
fn require_component(root: &Path, component: &str) -> Result<()> {
    require_component_shards(&root.join(component), component)
}

/// [`require_component`] against an **already-resolved** directory.
///
/// The tiered components are staged outside the snapshot root, so the check cannot be expressed as
/// `root.join(component)` for them. Identical check, identical messages — only the path arithmetic
/// moves to the caller.
pub(crate) fn require_component_shards(dir: &Path, component: &str) -> Result<()> {
    if !dir.is_dir() {
        return Err(CandleError::Msg(format!(
            "{MODEL_ID}: the snapshot has no `{component}/` component at {}",
            dir.display()
        )));
    }
    let shards = std::fs::read_dir(dir)
        .map_err(|e| CandleError::Msg(format!("{MODEL_ID}: read {}: {e}", dir.display())))?
        .filter_map(std::result::Result::ok)
        .filter(|e| {
            e.path()
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("safetensors"))
        })
        .count();
    if shards == 0 {
        return Err(CandleError::Msg(format!(
            "{MODEL_ID}: the `{component}/` component at {} carries no `.safetensors` shard — an \
             empty component directory loads clean and fails in the middle of the render",
            dir.display()
        )));
    }
    Ok(())
}

/// Which MiniMax-H3 **task** a request is, and therefore which DiT partition it loads.
///
/// # The two checkpoints are structurally indistinguishable
///
/// `transformer/` and `transformer_ref/` ship **the same `config.json`** (byte-identical) and **the
/// same 638 tensor names**. Nothing structural separates them — not a shape check, not a
/// key-mapping proof, not a config diff. Only the *values* differ. That is the same hazard class
/// [`crate::layout`] documents for the gated-FFN half-swap: a port that loads the wrong one gets a
/// model that runs, produces plausible video, and is wrong.
///
/// So the partition is selected by this typed enum rather than by a bare string at the call site,
/// and `tests/ref2va_checkpoint.rs` pins the selection — structurally without weights, and against
/// the real bytes of a tensor that differs between the two under `#[ignore]`.
///
/// # How a request resolves to a task (SW-6060)
///
/// `t2va` and `fl2va` share `transformer/`; only `ref2va` moves. The decision is the shared
/// [`gen_core_h3::h3_task::resolve_task`], which the MLX engine and every pricer call too:
/// keyframes, guide clips, native references and RefMods compose (upstream packs them in one
/// sequence), an explicit `extensions.h3.checkpoint` is honoured or refused, and an unset one is
/// derived from the conditioning — native references select `transformer_ref/`, anchors without
/// them select `transformer/`, RefMods alone select `transformer_ref/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiniMaxH3Task {
    /// Text only. `transformer/`.
    T2va,
    /// First / last frame keyframes. `transformer/`.
    Fl2va,
    /// Multi-modal references. **`transformer_ref/`.**
    Ref2va,
}

impl MiniMaxH3Task {
    /// The snapshot subdirectory this task's DiT is read from.
    pub fn partition(self) -> &'static str {
        match self {
            Self::T2va | Self::Fl2va => BASE_DIT_PARTITION,
            Self::Ref2va => REFERENCE_DIT_PARTITION,
        }
    }

    /// Whether this task **may** read the vision tower as part of its presentation — an upper
    /// bound; the request's [`gen_core_h3::h3_task::H3Presentation`] decides (RefMods and guide
    /// clips never reach the tower).
    ///
    /// `t2va` does not; `fl2va` runs the tower over its keyframes and `ref2va` over its image and
    /// video references. An audio reference contributes **no** vision block, so a `ref2va` request
    /// whose only visual references are absent cannot occur — [`crate::reference`] refuses an
    /// audio-only list precisely so this stays true.
    pub fn needs_vision_tower(self) -> bool {
        matches!(self, Self::Fl2va | Self::Ref2va)
    }

    /// The task the shared resolver chose ([`gen_core_h3::h3_task::resolve_task`]).
    pub fn from_resolution(resolution: &gen_core_h3::h3_task::H3TaskResolution) -> Self {
        match resolution.task {
            gen_core_h3::h3_task::H3Task::T2va => Self::T2va,
            gen_core_h3::h3_task::H3Task::Fl2va => Self::Fl2va,
            gen_core_h3::h3_task::H3Task::Ref2va => Self::Ref2va,
        }
    }

    /// Resolve a whole request (see [`Self::from_resolution`]).
    pub fn resolve_request(
        req: &GenerationRequest,
    ) -> Result<(Self, gen_core_h3::h3_task::H3TaskResolution)> {
        let resolution = gen_core_h3::h3_task::request_task(req)?;
        Ok((Self::from_resolution(&resolution), resolution))
    }
}

/// Primary typed route declaration for Candle MiniMax-H3 video+audio (`SW-6979`, `REG-1`).
pub(crate) fn route_video() -> gen_core::RouteRecord {
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = gen_core::RouteBindings::generator(descriptor, load)
        .with_memory_runtime_facts(crate::memory_strategy::runtime_facts);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(crate::memory_strategy::MEMORY_REGISTRATION)
            .with_memory_execution_registration(crate::memory_strategy::memory_execution());
    }

    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "minimax_h3",
        backend: "candle",
        modality: Modality::Video,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("qwen3_vl_32b", None)],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![
                    ConditioningKind::Keyframe,
                    ConditioningKind::Reference,
                    ConditioningKind::ReferenceVideo,
                    ConditioningKind::ReferenceAudio,
                    // SW-6056: stored RefMod latents, latent-only reference rows.
                    ConditioningKind::RefModLatent,
                    // SW-6060: guide clips anchored in the generated timeline (clip continuation).
                    ConditioningKind::GuideClip,
                ],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: false,
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: Vec::new(),
                schedulers: Vec::new(),
                guidance_methods: vec![],
                supports_guidance: false,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            // SW-7522: Normalized Attention Guidance over the generated video rows, the one H3
            // layout path ([`gen_core_h3::h3_image_nag::video_negative_rows`]).
            denoiser: gen_core::ModelBinding::family_driver(
                gen_core::FamilyDriverSpec::new(crate::drivers::h3_driver_support(
                    "candle_minimax_h3_video",
                ))
                .with_nag(gen_core_h3::h3_image_nag::minimax_h3_video_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("minimax_h3_video_vae"),
                output_latent_space: None,
                pixel_stride: Some(SPATIAL_STRIDE),
                token_width: None,
                supports_diffusion_decoder: false,
                tiling_law: Some(&candle_gen::codecs::H3_VIDEO_TILING_LAW),
                normalization: Some(candle_gen::codecs::H3_LEARNED_NORMALIZATION),
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "minimax-h3-candle",
                crate::weight_plan::DIT_COMPONENT_ID,
                gen_core::adapter_routing::families::minimax_h3_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3_vl_32b"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["minimax_h3_joint_dit"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["minimax_h3_video_vae", "minimax_h3_audio_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::minimax_h3_video_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            supported_family_extensions: vec![
                gen_core::FamilyExtensionKind::H3Veda,
                gen_core::FamilyExtensionKind::H3Reference,
                gen_core::FamilyExtensionKind::H3RefMods,
                gen_core::FamilyExtensionKind::H3Continuity,
            ],
            memory_contract: Some(crate::memory_strategy::video_memory_contract_spec()),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: SPATIAL_STRIDE,
            max_size: MAX_CANVAS_EDGE,
            size_floor: SizeFloor::RangeCheckedOnGrid {
                multiple: SPATIAL_STRIDE,
            },
            supported_steps: StepSupport::Range {
                min: 1,
                max: MAX_STEPS,
            },
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(DEFAULT_STEPS),
            guidance: None,
            sampler: None,
            schedule: None,
            shift: None,
            strength: None,
            dimensions: Some((1280, 704)),
            ..Default::default()
        },
        bindings,
    }
}

/// The identity, modality and capability surface, computed from `route_video`.
pub fn descriptor() -> ModelDescriptor {
    route_video().compute_descriptor()
}

/// One warm component and the device bytes the request that kept it priced it at.
struct Held<T> {
    item: T,
    bytes: u64,
}

/// The components a resident request keeps on the device between requests (see the module docs).
///
/// Every slot is filled only by a resident request whose warm estimate fits, and emptied before
/// any staged or streamed request maps anything.
#[derive(Default)]
struct VideoWarm {
    /// The f32 Qwen3-VL vision tower (fl2va / ref2va).
    vision: Option<Held<candle_llm::models::Qwen3VLVisionModel>>,
    /// The layer-50 conditioner.
    conditioner: Option<Held<MiniMaxH3TextEncoder>>,
    /// The video VAE: both halves once a request encoded keyframes or references, else the decode
    /// half.
    video_vae: Option<Held<MiniMaxH3VideoVae>>,
    /// The reference-soundtrack encoder (ref2va).
    audio_encoder: Option<Held<crate::audio_vae_encoder::MiniMaxH3AudioVaeEncoder>>,
    /// The DiT after the AdaLN precompute-and-evict, keyed on the task whose partition it is and,
    /// through [`PreparedJointDit::serves`], on the schedule its modulation was projected for.
    dit: Option<Held<(MiniMaxH3Task, PreparedJointDit)>>,
    /// The audio VAE's decode half.
    audio_vae: Option<Held<crate::audio_vae::MiniMaxH3AudioVae>>,
    /// The per-component warm weights of the current resident request, recorded beside each slot
    /// it fills.
    priced: Option<crate::memory_strategy::VideoWarmWeights>,
    /// Present only when every retained component has an authenticated carry identity.
    continuity_weights: Option<(&'static str, [u8; 32])>,
}

impl VideoWarm {
    fn is_empty(&self) -> bool {
        self.vision.is_none()
            && self.conditioner.is_none()
            && self.video_vae.is_none()
            && self.audio_encoder.is_none()
            && self.dit.is_none()
            && self.audio_vae.is_none()
    }

    /// `item`, held at the bytes the current request priced it at. A VAE is recorded at its
    /// decode half and the soundtrack encoder at nothing, so the record never exceeds what is
    /// resident.
    fn hold<T>(
        &self,
        item: T,
        bytes: impl Fn(&crate::memory_strategy::VideoWarmWeights) -> u64,
    ) -> Option<Held<T>> {
        Some(Held {
            item,
            bytes: self.priced.as_ref().map_or(0, bytes),
        })
    }

    /// The bytes held now, as each slot recorded them when it was filled.
    fn held_bytes(&self) -> u64 {
        [
            self.vision.as_ref().map(|h| h.bytes),
            self.conditioner.as_ref().map(|h| h.bytes),
            self.video_vae.as_ref().map(|h| h.bytes),
            self.audio_encoder.as_ref().map(|h| h.bytes),
            self.dit.as_ref().map(|h| h.bytes),
            self.audio_vae.as_ref().map(|h| h.bytes),
        ]
        .into_iter()
        .flatten()
        .fold(0u64, u64::saturating_add)
    }
}

/// The loaded `minimax_h3` provider.
///
/// A staged or streamed request holds nothing heavy between renders or between the phases of one
/// render: every phase maps its component, uses it, drops it and synchronizes. A **resident**
/// request whose warm estimate fits keeps the components it loads in its `warm` field for the next
/// request instead (see the module docs).
pub struct MiniMaxH3 {
    descriptor: ModelDescriptor,
    root: PathBuf,
    /// The per-tier component directories this load reads (sc-20267) — resolved once from the
    /// caller's staged component overrides, so every later render reads the same tier.
    ///
    /// Held **beside** `root` rather than replacing it: the VAEs, tokenizer and `FL2VA/` are
    /// tier-agnostic and still resolve against the root, which is exactly what
    /// [`crate::tier::MiniMaxH3TierPaths::shared_root`] records.
    tiers: crate::tier::MiniMaxH3TierPaths,
    /// The tier the caller **asserted**, or `None` when `spec.quantize` was absent.
    ///
    /// `None` is a third state, not a synonym for [`crate::tier::Tier::Bf16`]: it means the caller
    /// asserted nothing, so the reconcile is skipped and the loaders auto-detect from `.scales`.
    /// Mapping it onto `Bf16` would turn "I did not ask" into "I demand dense" and reject every
    /// packed install that loads fine on MLX today — see [`requested_tier`].
    tier: Option<crate::tier::Tier>,
    device: Device,
    dtype: DType,
    offload: OffloadPolicy,
    load_shape: candle_gen::gen_core::LoadShape,
    /// Source information for deriving the identity of opted-in continuity state.
    continuity_source: LoadSpec,
    contract: MemoryProviderContract,
    /// The staged adapter specs, held as **paths and strengths** rather than tensors — the same
    /// discipline the rest of this struct keeps. They are read once per render, in
    /// [`MiniMaxH3::load_task_dit`], onto the job-local DiT.
    adapters: Vec<AdapterSpec>,
    veda_report: crate::veda::ReportSink,
    veda_component: Option<PathBuf>,
    /// The components a resident request left on the device for the next one.
    warm: std::sync::Mutex<VideoWarm>,
    /// Test-only provider-render fixture (`crate::render_fixture`): the conditioner, DiT source
    /// and decoders are replaced; everything else runs.
    #[cfg(test)]
    fixture: bool,
}

#[cfg(feature = "cuda")]
fn terminal_device_sample(device: &Device) -> serde_json::Value {
    let pool = match device.location() {
        candle_gen::candle_core::DeviceLocation::Cuda { gpu_id } => {
            candle_gen::cuda_mempool::MemPool::device_current(gpu_id as i32)
        }
        _ => None,
    };
    serde_json::json!({
        "method": "cuda_current_pool_cumulative_highwater_no_reset",
        "poolAvailable": pool.is_some(),
        "usedSampleBytes": pool.and_then(|p| p.used()),
        "usedHighBytesCumulative": pool.and_then(|p| p.used_high()),
        "reservedSampleBytes": pool.and_then(|p| p.reserved()),
        "reservedHighBytesCumulative": pool.and_then(|p| p.reserved_high()),
    })
}

#[cfg(not(feature = "cuda"))]
fn terminal_device_sample(_device: &Device) -> serde_json::Value {
    serde_json::json!({"method": "unavailable_without_cuda", "poolAvailable": false})
}

/// One conditioner pass over an already-loaded encoder: the prompt (and an edit's grounded vision
/// rows) through the layer-50 tap. Shared by the staged [`with_conditioner`] and a resident
/// generator's warm encoder.
///
/// With `grounded`, the pass is the vision-grounded one MiniMax-H3-Image `edit` (SW-7092) runs:
/// the tower's merged embeds spliced over the `<|image_pad|>` runs and its deepstack features
/// injected (`forward_with_images`). The tower itself was run, and released, before this.
pub(crate) fn conditioner_forward(
    te: &MiniMaxH3TextEncoder,
    ids: &candle_gen::candle_core::Tensor,
    mask: &candle_gen::candle_core::Tensor,
    grounded: Option<&crate::text_encoder::GroundedVision>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<candle_gen::candle_core::Tensor> {
    candle_gen::gen_core::with_prompt_encoding(on_progress, || {
        let context = match grounded {
            None => __model_proof_output!(te.forward(ids, mask)),
            Some(g) => __model_proof_output!(te.forward_with_images(
                ids,
                mask,
                &g.embeds,
                &g.deepstack,
                &g.grids
            )),
        }?;
        // The prompt encoding's progress events bound the encoder's work, not its launch.
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(context.device().clone()),
        )?;
        Ok(context)
    })
}

/// Load the layer-50 conditioner onto `device` — or, inside a streamed request (rung 4), onto the
/// host with its one-layer device window prepared. The one conditioner load site.
///
/// The prefix trim is what keeps this to the 50 layers the tap runs: `lm_prefixes` names
/// `embed_tokens` and layers `0..50`, so the header-only mmap never materializes layers 50-63,
/// the final norm or `lm_head`.
pub(crate) fn load_conditioner(te_dir: &Path, device: &Device) -> Result<MiniMaxH3TextEncoder> {
    let cfg = MiniMaxH3TeConfig::from_component_dir(te_dir)?;
    let shards = candle_gen::loader::sorted_safetensors(te_dir, "minimax-h3 te")?;
    let prefixes = lm_prefixes(LM_PREFIX, &cfg);
    let refs: Vec<&str> = prefixes.iter().map(String::as_str).collect();
    let policy = crate::residency::current();
    let load_device = if policy.is_some() {
        &Device::Cpu
    } else {
        device
    };
    let mut w = candle_gen::Weights::from_files_filtered_host_packed(
        &shards,
        load_device,
        TE_STORE_DTYPE,
        &refs,
    )?;
    if let Some(policy) = crate::residency::current() {
        w.stage_projection_windows(&policy.device);
    }
    let mut te = MiniMaxH3TextEncoder::from_weights(&w, LM_PREFIX, &cfg, TE_STORE_DTYPE)?;
    drop(w);
    if let Some(policy) = policy {
        if policy.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        te.prepare_streamed(&cfg, device)?;
    }
    Ok(te)
}

/// Keep one prepared conditioner alive for a phase containing multiple independent prompts.
/// The streamed route still keeps its stack on the host and copies only the current layer.
/// Release the stack before returning, including when a prompt fails or is cancelled.
pub(crate) fn with_conditioner<T>(
    te_dir: &Path,
    device: &Device,
    encode: impl FnOnce(&MiniMaxH3TextEncoder) -> Result<T>,
) -> Result<T> {
    let te = load_conditioner(te_dir, device)?;
    let result = encode(&te);
    // Candle is eager: no output retains the encoder's weights or a lazy forward graph.
    drop(te);
    crate::dit::release_device_memory(device)?;
    result
}

/// Whether the resolved source supports byte-preserving host-to-device block migration.
/// This is a header-only operation, shared by strategy declaration and the load boundary.
pub(crate) fn streaming_supported(spec: &LoadSpec) -> Result<bool> {
    let root = match &spec.weights {
        WeightsSource::Dir(path) => path.as_path(),
        WeightsSource::File(path) => path.parent().unwrap_or(path),
    };
    let paths = crate::tier::MiniMaxH3TierPaths::resolve(
        root,
        staged_component_dir(spec, crate::tier::DIT_COMPONENT),
        staged_component_dir(spec, crate::tier::TEXT_ENCODER_COMPONENT),
    );
    if !crate::residency::component_supported(&paths.dit_dir)?
        || !crate::residency::component_supported(&paths.text_encoder_dir)?
    {
        return Ok(false);
    }
    let reference = paths.reference_dit_dir;
    if reference.is_dir() && !crate::residency::component_supported(&reference)? {
        return Ok(false);
    }
    Ok(true)
}

impl MiniMaxH3 {
    /// Validate the snapshot and record the paths a render will read.
    ///
    /// # The tier is resolved here, once (sc-20267)
    ///
    /// The DiT and text encoder come from the caller's staged component overrides when present, so
    /// they are **not** necessarily under `root`. The tier-agnostic components — the two VAEs, the
    /// tokenizer, `FL2VA/` — always are. Resolving once and holding
    /// [`crate::tier::MiniMaxH3TierPaths`] is what keeps a later render from re-deriving a different
    /// answer, which is how the DiT and the vision tower beside it could end up on different tiers.
    pub fn load(spec: &LoadSpec) -> Result<Self> {
        // **The two tiered components are now RECOGNIZED staging keys** (sc-20267). The allowlist was
        // `&[]`, which refused every component override — including the two the manifest's per-tier
        // subtrees exist to be staged as, so a tier could not have been handed to this provider at all.
        // They are recognized, not *required*: `descriptor().required_components` stays empty, because
        // an unstaged component falls back to the flat `root/<name>` layout rather than failing.
        reject_unknown_components(spec, KNOWN_COMPONENTS, MODEL_ID)?;
        let root = match &spec.weights {
            WeightsSource::Dir(p) => p.clone(),
            WeightsSource::File(p) => p
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| p.clone()),
        };
        // The one mapping, shared with the registry entry point. `requested_tier` reports its refusal
        // as the contract-load-bearing `gen_core::Error::Unsupported`, which `CandleError` has no
        // variant for — so on this path (which returns `CandleError`) the type is flattened to `Msg`.
        // That is not a weaker check, only a weaker error *type*: [`load`] runs the same mapping first
        // and is where a registry caller gets the typed refusal.
        let tier = requested_tier(spec).map_err(|e| CandleError::Msg(e.to_string()))?;
        let tiers = crate::tier::MiniMaxH3TierPaths::resolve(
            &root,
            staged_component_dir(spec, crate::tier::DIT_COMPONENT),
            staged_component_dir(spec, crate::tier::TEXT_ENCODER_COMPONENT),
        );
        // The tier-agnostic components, against the root — unchanged.
        for component in TIER_AGNOSTIC_COMPONENT_DIRS {
            require_component(&root, component)?;
        }
        // The two tiered components, against the dirs that were actually resolved. `require_dit`
        // additionally reconciles the on-disk `quantization` marker against an asserted tier and
        // validates the declared group size; the shard probe is this crate's own, and catches the
        // interrupted-download shape a `config.json`-only check would pass.
        require_component_shards(&tiers.dit_dir, BASE_DIT_PARTITION)?;
        require_component_shards(&tiers.text_encoder_dir, crate::tier::TEXT_ENCODER_COMPONENT)?;
        match tier {
            Some(t) => tiers.require_dit(t)?,
            // Nothing was asserted, so there is no tier to reconcile against — but the group size
            // is still validated, because a component packed at a group this engine does not read
            // derives a legal-looking, wrong bit width rather than failing cleanly (sc-15154).
            None => tiers.require_dit_unasserted()?,
        }
        tiers.require_text_encoder()?;
        if spec.load_shape == candle_gen::gen_core::LoadShape::DeferredMaterialization
            && !streaming_supported(spec)?
        {
            return Err(CandleError::Msg("minimax-h3: this native quantized source does not support runtime-format block migration; use its resident route".into()));
        }
        let device = candle_gen::default_device()?;
        Ok(Self {
            descriptor: descriptor(),
            root,
            tiers,
            tier,
            device,
            // The DiT ships mixed f32/bf16 top-level tensors; bf16 is the block store, matching the
            // published checkpoint rather than widening it.
            dtype: DType::BF16,
            // **Not `spec.offload_policy`.** See [`OFFLOAD_POLICY`] and the module docs.
            offload: OFFLOAD_POLICY,
            load_shape: spec.load_shape,
            continuity_source: spec.clone(),
            contract: crate::memory_strategy::contract_for(spec)?,
            adapters: spec.adapters.clone(),
            veda_report: Default::default(),
            veda_component: match spec.components.get(crate::veda::COMPONENT) {
                Some(WeightsSource::File(path)) => Some(path.clone()),
                _ => None,
            },
            warm: Default::default(),
            #[cfg(test)]
            fixture: false,
        })
    }

    /// The residency this provider will actually run at.
    ///
    /// Reported rather than echoed: a caller reading this back gets the enforced policy, so
    /// "requested Resident, got Sequential" is observable instead of silent.
    pub fn offload_policy(&self) -> OffloadPolicy {
        self.offload
    }

    /// The snapshot root a render reads from.
    ///
    /// The **tier-agnostic** components resolve against this: the two VAEs, the tokenizer and
    /// `FL2VA/`. The DiT and text encoder do not — see [`Self::tier_paths`].
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The per-tier component directories this load resolved (sc-20267).
    ///
    /// `pub` because the property "the DiT and the vision tower beside it came from the *same* staged
    /// tier" is not assertable from outside the crate otherwise, and a source scan that the call sites
    /// *look* right is not evidence — `tests/tier_resolution.rs` reads these back off a loaded
    /// provider.
    pub fn tier_paths(&self) -> &crate::tier::MiniMaxH3TierPaths {
        &self.tiers
    }

    /// The tier the caller asserted through `spec.quantize`, or `None` when they asserted nothing.
    ///
    /// `None` is **not** [`crate::tier::Tier::Bf16`] — see `requested_tier`.
    pub fn requested_tier(&self) -> Option<crate::tier::Tier> {
        self.tier
    }

    /// **The single place a request becomes a checkpoint choice.**
    ///
    /// Returns the task *and* the reference list together because they are one decision: the list's
    /// presence is what makes the task `ref2va`, and re-deriving either half separately is how the
    /// two would drift. [`Generator::validate`] and `Self::generate_impl` (private, hence not
    /// linked) both consume exactly this value, and `tests/ref2va_checkpoint.rs` asserts that
    /// `MiniMaxH3Task::resolve_request` is called from nowhere else in the crate — so a weights-free test
    /// that drives this function is testing the render path's own decision rather than a parallel
    /// restatement of it.
    pub fn resolve_task(
        &self,
        req: &GenerationRequest,
    ) -> Result<(MiniMaxH3Task, Option<Ref2VaReferences>)> {
        let (task, references, _) = self.resolve_task_with_resolution(req)?;
        Ok((task, references))
    }

    /// [`Self::resolve_task`] plus the shared resolver's full answer (SW-6060): the checkpoint,
    /// the prompt presentation and whether the render is composed.
    pub fn resolve_task_with_resolution(
        &self,
        req: &GenerationRequest,
    ) -> Result<(
        MiniMaxH3Task,
        Option<Ref2VaReferences>,
        gen_core_h3::h3_task::H3TaskResolution,
    )> {
        let references = request_references(req)?;
        let (task, resolution) = MiniMaxH3Task::resolve_request(req)?;
        for component in task_component_dirs(task) {
            debug_assert_eq!(
                *component, REFERENCE_DIT_PARTITION,
                "the only task-gated component is the reference partition; a new one needs its own \
                 resolution rule rather than the sibling rule below"
            );
            // The reference partition is the resolved DiT dir's **SIBLING**, not `root/transformer_ref`
            // (sc-20267): a split tier install stages `transformer` outside the snapshot and has no
            // `root/transformer_ref` at all, so resolving against the root would report a missing
            // directory while the correct one sat next to the staged DiT.
            let dir = &self.tiers.reference_dit_dir;
            require_component_shards(dir, component).map_err(|e| {
                CandleError::Msg(format!(
                    "{e} — this is the {task:?} task's own checkpoint, and it is not part of the \
                     off-Mac artifact set: every `{REFERENCE_DIT_PARTITION}` row in the model \
                     catalog is macOS-only, so this snapshot has no route to it. The other tasks are \
                     unaffected."
                ))
            })?;
            // ...and it must be the SAME tier as the base partition. `crate::convert` packs
            // `transformer/` and `transformer_ref/` alike, so a mismatch here is a broken install
            // rather than a legal mixed one.
            match self.tier {
                Some(t) => self.tiers.require_reference_dit(t)?,
                None => self.tiers.require_reference_dit_unasserted()?,
            }
        }
        Ok((task, references, resolution))
    }

    /// The device every phase materializes on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The adapter specs this provider was loaded with.
    pub fn adapters(&self) -> &[AdapterSpec] {
        &self.adapters
    }

    /// The **resolved directory** for one DiT partition (sc-20267).
    ///
    /// `transformer` is the staged tier dir (else `root/transformer`); `transformer_ref` is that
    /// dir's SIBLING, never `root/transformer_ref` — see [`crate::tier`] on why the sibling rule
    /// serves both the flat and the split-tier layout. Any other name is a programming error rather
    /// than a bad install: [`MiniMaxH3Task::partition`] is the only producer of this argument and it
    /// returns one of the two constants.
    fn partition_dir(&self, partition: &str) -> Result<&Path> {
        if partition == BASE_DIT_PARTITION {
            Ok(&self.tiers.dit_dir)
        } else if partition == REFERENCE_DIT_PARTITION {
            Ok(&self.tiers.reference_dit_dir)
        } else {
            Err(CandleError::Msg(format!(
                "{MODEL_ID}: `{partition}` is not a DiT partition of this model — the two are \
                 `{BASE_DIT_PARTITION}` and `{REFERENCE_DIT_PARTITION}`"
            )))
        }
    }

    fn continuity_weights_seal(
        &self,
        task: MiniMaxH3Task,
    ) -> gen_core::Result<gen_core_h3::h3_continuity::H3CarryWeightSeal> {
        // A staged reference DiT can be outside the LoadSpec inventory, beside its base DiT.
        let mut effective = vec![("selected_dit", self.partition_dir(task.partition())?)];
        if matches!(self.continuity_source.weights, WeightsSource::File(_)) {
            // This provider resolves the codec, tokenizer and unstaged components beside the file.
            effective.push(("snapshot", self.root.as_path()));
        }
        gen_core_h3::h3_continuity::seal_weights_with_sources(&self.continuity_source, &effective)
    }

    /// Read only the selected partition's JSON header, before any conditioner/VAE weights.
    /// The resolved tier/sibling directory is the same one the eventual DiT loader uses.
    pub(crate) fn task_dit_config(
        &self,
        task: MiniMaxH3Task,
    ) -> Result<crate::dit::MiniMaxH3DitConfig> {
        let path = self.partition_dir(task.partition())?.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                CandleError::Msg(format!("{MODEL_ID}: no task config for selected partition `{}` at {}; reimport with its config or select a partition that provides one", task.partition(), path.display()))
            } else {
                CandleError::Msg(format!("{MODEL_ID}: cannot read task config for selected partition `{}` at {}: {e}; verify the source and permissions", task.partition(), path.display()))
            }
        })?;
        crate::dit::MiniMaxH3DitConfig::from_diffusers_json(&text)
    }

    /// **The single render seam that maps a DiT partition and folds the staged adapters onto it**
    /// (sc-18728).
    ///
    /// One function rather than an install at each call site, so a future `ref2va` denoise path
    /// (sc-17157) cannot acquire a DiT that skipped the adapters — the MLX sibling landed the same
    /// single seam for exactly that reason. The DiT is **job-local**: residuals are pushed onto this
    /// render's own copy, never onto a shared resident base, so two concurrent renders at different
    /// strengths cannot see each other's fold.
    ///
    /// The install is strict — an unmatched target, or a file that folded nothing, is an error
    /// rather than a partial render — and it runs **before** `JointDit` precomputes the AdaLN
    /// tables. That ordering is required rather than incidental: `adaln_proj` is deliberately
    /// unreachable to adapters ([`crate::dit::block::DitBlock::adaptable_mut`]), so the precompute
    /// must observe the same projection whether or not a LoRA is staged.
    /// **`pub` on purpose.** The property "a staged adapter reaches the DiT this render denoises
    /// with" cannot be asserted from outside the crate unless this seam is callable, and a source
    /// scan asserting the call site *looks* right is not evidence that it folds anything —
    /// `tests/turbo_lora.rs::the_render_seam_folds_the_staged_adapter_onto_the_dit` calls this and
    /// reads the residual back off the returned model.
    ///
    /// The partition is mapped to its **resolved tier directory** through `Self::partition_dir`,
    /// so a staged tier's DiT is denoised from rather than the root's.
    pub fn load_task_dit(&self, partition: &str) -> Result<MiniMaxH3Dit> {
        #[cfg(test)]
        if self.fixture {
            // The fixture DiT goes through the same adapter fold (SW-6060), so a provider proof
            // covers LoRA/Turbo beside RefMods on the composed path.
            let mut dit = crate::render_fixture::dit(&self.device)?;
            if !self.adapters.is_empty() {
                crate::adapters::apply_minimax_h3_adapters(&mut dit, &self.adapters)?;
            }
            return Ok(dit);
        }
        let policy = crate::residency::current();
        let load_device = if policy.is_some() {
            &Device::Cpu
        } else {
            &self.device
        };
        let mut dit =
            MiniMaxH3Dit::load_from_dir(self.partition_dir(partition)?, load_device, self.dtype)?;
        if !self.adapters.is_empty() {
            crate::adapters::apply_minimax_h3_adapters(&mut dit, &self.adapters)?;
        }
        if let Some(policy) = policy {
            if policy.cancel.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            dit.prepare_streamed(&self.device, policy.window)?;
        }
        Ok(dit)
    }

    /// Resolve the request's geometry: `frames` wins over `duration`, and the canvas falls back to
    /// the checkpoint's own 16:9 default when the caller names none.
    fn request_geometry(&self, req: &GenerationRequest) -> Result<RequestGeometry> {
        // The shared resolver allocation admission (`gen_core_h3::veda::workspace`) prices with.
        let frames =
            candle_gen::gen_core::h3_memory::resolve_request_frames(req.frames, req.duration)?
                as usize;
        let (width, height) = if req.width == 0 || req.height == 0 {
            (
                CANVAS_SHORT_EDGE * 16 / 9 / SPATIAL_STRIDE * SPATIAL_STRIDE,
                CANVAS_SHORT_EDGE,
            )
        } else {
            (req.width, req.height)
        };
        resolve_geometry(width, height, frames)
    }

    /// **Phase 1 (t2va): encode the prompt and release the 66.7 GB conditioner.**
    ///
    /// The prefix trim is what keeps this to the 50 layers the tap runs: `lm_prefixes` names
    /// `embed_tokens` and layers `0..50`, so the header-only mmap never materializes layers 50-63,
    /// the final norm or `lm_head`.
    ///
    /// A NAG request's negative prompt runs through the same conditioner right after it
    /// ([`NegativePrompt`]); its context is the second value.
    fn encode_prompt(
        &self,
        prompt: &str,
        negative: Option<NegativePrompt<'_>>,
        warm: &mut VideoWarm,
        keep: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(
        candle_gen::candle_core::Tensor,
        Option<candle_gen::candle_core::Tensor>,
    )> {
        #[cfg(test)]
        if self.fixture {
            return Ok((
                crate::render_fixture::context(&self.device)?,
                negative
                    .map(|_| crate::render_fixture::negative_context(&self.device))
                    .transpose()?,
            ));
        }
        let phase = PhaseLog::start("text_encoder");
        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;
        let (ids, mask) = tok.encode_prompt(prompt, &self.device)?;
        let negative = negative
            .map(|n| n.tokenize(&tok, &self.device))
            .transpose()?;
        let context = self.with_warm_conditioner(warm, keep, |te| {
            let context = conditioner_forward(te, &ids, &mask, None, on_progress)?;
            Ok((context, encode_negative(te, negative, on_progress)?))
        })?;
        phase.done();
        Ok(context)
    }

    /// Run `encode` through the conditioner: when `keep`, the warm one (loaded on first use and
    /// kept afterwards), else one mapped and released for this call by [`with_conditioner`].
    fn with_warm_conditioner<T>(
        &self,
        warm: &mut VideoWarm,
        keep: bool,
        encode: impl FnOnce(&MiniMaxH3TextEncoder) -> Result<T>,
    ) -> Result<T> {
        if !keep {
            return with_conditioner(&self.tiers.text_encoder_dir, &self.device, encode);
        }
        let te = match warm.conditioner.take() {
            Some(held) => held.item,
            None => load_conditioner(&self.tiers.text_encoder_dir, &self.device)?,
        };
        let result = encode(&te);
        warm.conditioner = warm.hold(te, |w| w.conditioner);
        result
    }

    /// Run the vision tower over `run`'s sources: when `keep`, the warm tower (loaded on first use
    /// and kept afterwards), else one mapped, dropped and released for this call.
    fn with_vision_tower<T>(
        &self,
        warm: &mut VideoWarm,
        keep: bool,
        run: impl FnOnce(&candle_llm::models::Qwen3VLVisionModel) -> Result<T>,
    ) -> Result<T> {
        let vision = match warm.vision.take() {
            Some(held) => held.item,
            None => load_vision_tower(&self.tiers.text_encoder_dir, &self.device)?,
        };
        let result = run(&vision);
        if keep {
            warm.vision = warm.hold(vision, |w| w.vision);
        } else {
            drop(vision);
        }
        crate::dit::release_device_memory(&self.device)?;
        result
    }

    /// **Phase 1 (fl2va): the vision-grounded presentation.**
    ///
    /// Runs the Qwen3-VL vision tower over the fitted keyframes, splices their embeddings into the
    /// `"<Picture i>: "` presentation, and returns the context together with its **per-row modality
    /// tags** — a vision block's rows are tagged *video* and address a different block of the AdaLN
    /// modulation table than the text rows around them.
    ///
    /// This is one of the two paths a keyframe takes. The other is the VAE encode in
    /// [`crate::conditioning`]; the reference runs **both**, and neither substitutes for the other —
    /// the tower supplies semantic context to the prompt stream, the VAE supplies the pixel-space
    /// anchor the video rows are conditioned on.
    #[allow(clippy::type_complexity)]
    fn encode_prompt_grounded(
        &self,
        prompt: &str,
        negative: Option<NegativePrompt<'_>>,
        keyframes: &[&Image],
        warm: &mut VideoWarm,
        keep: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(
        candle_gen::candle_core::Tensor,
        Vec<u32>,
        Option<candle_gen::candle_core::Tensor>,
    )> {
        #[cfg(test)]
        if self.fixture {
            let (context, tags) = crate::render_fixture::grounded_context(&self.device)?;
            let negative = negative
                .map(|_| crate::render_fixture::negative_context(&self.device))
                .transpose()?;
            return Ok((context, tags, negative));
        }
        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;

        let phase = PhaseLog::start("vision_tower");
        let grounded = self.with_vision_tower(warm, keep, |vision| {
            crate::text_encoder::run_vision(vision, keyframes, &self.device)
        })?;
        phase.done();

        let phase = PhaseLog::start("text_encoder");
        let (ids, mask, tags) = tok.encode_fl2va(prompt, &grounded.counts, &self.device)?;
        let negative = negative
            .map(|n| n.tokenize(&tok, &self.device))
            .transpose()?;
        let (context, negative) = self.with_warm_conditioner(warm, keep, |te| {
            let context = conditioner_forward(te, &ids, &mask, Some(&grounded), on_progress);
            // Before the staged scope's device release, as the inline pass dropped it.
            drop(grounded);
            Ok((context?, encode_negative(te, negative, on_progress)?))
        })?;
        phase.done();

        // The tags describe the presentation row for row; a mismatch would mis-tag every row after
        // the divergence and is silent, because both lengths build a runnable sequence.
        if context.dims()[1] != tags.len() {
            return Err(CandleError::Msg(format!(
                "{MODEL_ID}: the grounded context has {} rows but {} modality tags",
                context.dims()[1],
                tags.len()
            )));
        }
        Ok((context, tags, negative))
    }

    /// [`Self::render`], clearing the warm set after a render that failed once it reached the
    /// device: an out-of-memory load among the failures leaves no half-built warm set behind for
    /// the next request to inherit. A request refused before the warm decision (validation,
    /// geometry, steps) leaves the set alone. An ordinary cancelled render keeps what it loaded.
    /// A cancelled continuity render has not verified its sources and must release the warm set.
    fn generate_impl(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(
        GenerationOutput,
        Option<gen_core_h3::h3_continuity::H3CarryPublication>,
    )> {
        let reached_device = std::cell::Cell::new(false);
        let uses_continuity = uses_continuity(req);
        let mut continuity = None;
        let result = self
            .render(req, &reached_device, &mut continuity, false, on_progress)
            .and_then(|rendered| {
                let windows::VideoRender::Complete(output) = rendered else {
                    return Err(CandleError::Msg(format!(
                        "{MODEL_ID}: video render did not finish"
                    )));
                };
                let output = *output;
                let Some(continuity) = continuity else {
                    return Ok((output, None));
                };
                if req.cancel.is_cancelled() {
                    return Err(CandleError::Canceled);
                }
                continuity.weights.verify_unchanged()?;
                Ok((output, continuity.into_publication()?))
            });
        if reached_device.get()
            && matches!(&result, Err(error) if uses_continuity || !matches!(error, CandleError::Canceled))
        {
            *candle_gen::lock_recover(&self.warm) = VideoWarm::default();
            if let Err(release) = crate::dit::release_device_memory(&self.device) {
                tracing::warn!(%release, "minimax-h3: releasing the warm set after a failed render");
            }
        }
        if result.is_ok() {
            let report = self.veda_report.borrow();
            candle_gen::execution::policy(
                "h3_veda_completed",
                serde_json::json!({
                    "kernel": report.kernel, "predictor": report.predictor, "plan": report.plan,
                    "exact_plan": report.exact_plan, "execution_grid": report.execution_grid,
                    "plan_grid": report.plan_grid, "sparse_calls": report.sparse_calls,
                    "dense_calls": report.dense_calls, "dense_fallback": report.fallback_reason.is_some()
                }),
            );
        }
        result
    }

    /// Decide whether this request keeps its components warm, releasing any warm components first
    /// when it does not (see the module docs). Logs the decision and, for a resident request, what
    /// it reuses.
    fn decide_warm(
        &self,
        req: &GenerationRequest,
        task: MiniMaxH3Task,
        evaluations: usize,
        continuity: Option<&crate::continuity::RenderContinuity>,
        warm: &mut VideoWarm,
    ) -> Result<bool> {
        let identity = continuity.map(|carry| (task.partition(), carry.plan.weights()));
        if let Some(identity) = identity {
            if !warm.is_empty() && warm.continuity_weights != Some(identity) {
                let stale = warm
                    .continuity_weights
                    .is_some_and(|(partition, _)| partition == task.partition());
                *warm = VideoWarm::default();
                crate::dit::release_device_memory(&self.device)?;
                if stale {
                    return Err(CandleError::Msg(format!(
                        "{MODEL_ID}: cached continuity weights or codec changed; retry with freshly loaded weights"
                    )));
                }
            }
        }
        let continuity_device_bytes = continuity.map_or(0, |carry| carry.device_bytes);
        let keep = crate::warm::keeps_components_warm(req)
            && crate::residency::current().is_none()
            && self.warm_set_fits_now(req, task, evaluations, continuity_device_bytes, warm);
        if !keep {
            self.evict_staged_warm(warm)?;
        }
        warm.continuity_weights = if keep { identity } else { None };
        if keep {
            // Components this request does not use are not part of its warm estimate, so they are
            // released rather than held unpriced: the vision tower without keyframes or references,
            // the soundtrack encoder outside ref2va.
            // RefMods are stored latents: they hold neither the vision tower nor the VAE encoder.
            let encodes = gen_core_h3::h3_refmod::encodes_media(&req.conditioning);
            let unused_vision = (!encodes).then(|| warm.vision.take()).flatten();
            let unused_encoder = (task != MiniMaxH3Task::Ref2va)
                .then(|| warm.audio_encoder.take())
                .flatten();
            if unused_vision.is_some() || unused_encoder.is_some() {
                drop((unused_vision, unused_encoder));
                crate::dit::release_device_memory(&self.device)?;
            }
            tracing::info!(
                vision_warm = warm.vision.is_some(),
                conditioner_warm = warm.conditioner.is_some(),
                dit_warm = warm.dit.is_some(),
                video_vae_warm = warm.video_vae.is_some(),
                audio_encoder_warm = warm.audio_encoder.is_some(),
                audio_vae_warm = warm.audio_vae.is_some(),
                "minimax-h3: resident request; reusing warm components"
            );
        }
        Ok(keep)
    }

    fn evict_staged_warm(&self, warm: &mut VideoWarm) -> Result<()> {
        if !warm.is_empty() {
            *warm = VideoWarm::default();
            crate::dit::release_device_memory(&self.device)?;
            tracing::info!("minimax-h3: released the warm components for a staged request");
        }
        Ok(())
    }

    /// Whether this request's warm set fits the device now, logging the figures the decision used.
    /// `false` when the source's headers cannot price it.
    fn warm_set_fits_now(
        &self,
        req: &GenerationRequest,
        task: MiniMaxH3Task,
        evaluations: usize,
        continuity_device_bytes: u64,
        warm: &mut VideoWarm,
    ) -> bool {
        let estimate = self.task_dit_config(task).and_then(|cfg| {
            crate::memory_strategy::video_warm_estimate(
                &self.contract,
                &self.tiers.text_encoder_dir,
                cfg.hidden_size as u64,
                req,
                evaluations,
                continuity_device_bytes,
            )
            .map_err(|e| CandleError::Msg(e.to_string()))
        });
        let estimate = match estimate {
            Ok(estimate) => estimate,
            Err(error) => {
                tracing::info!(%error, "minimax-h3: no warm estimate; staging this request");
                return false;
            }
        };
        let decision =
            crate::warm::WarmDecision::decide(estimate.warm_peak, warm.held_bytes(), &self.device);
        warm.priced = decision.keep_warm.then_some(estimate.weights);
        tracing::info!(
            task = ?task,
            staged_peak_gb = crate::image_memory_strategy::admission::decimal_gb(estimate.staged_peak),
            "minimax-h3: staged peak of this request"
        );
        decision.log(
            "minimax_h3_warm_decision",
            "minimax-h3",
            "text encoder, vision tower, DiT, video VAE and audio VAE",
        );
        decision.keep_warm
    }

    /// The warm DiT if it serves `task` and `schedule`, else `None` — after dropping a warm DiT of
    /// the other partition or schedule and synchronizing, so the reload has its memory back.
    fn take_warm_dit(
        &self,
        warm: &mut VideoWarm,
        task: MiniMaxH3Task,
        schedule: &crate::dit::adaln::TimestepSchedule,
    ) -> Result<Option<PreparedJointDit>> {
        match warm.dit.take().map(|held| held.item) {
            Some((warm_task, prepared)) if warm_task == task && prepared.serves(schedule) => {
                Ok(Some(prepared))
            }
            Some(stale) => {
                drop(stale);
                crate::dit::release_device_memory(&self.device)?;
                Ok(None)
            }
            None => Ok(None),
        }
    }

    /// The warm video VAE if it carries the encode half, else `None` — after dropping a warm
    /// decode-only VAE and synchronizing, so the full load has its memory back.
    fn take_warm_encoding_vae(&self, warm: &mut VideoWarm) -> Result<Option<MiniMaxH3VideoVae>> {
        match warm.video_vae.take().map(|held| held.item) {
            Some(vae) if vae.can_encode() => Ok(Some(vae)),
            Some(decode_only) => {
                drop(decode_only);
                crate::dit::release_device_memory(&self.device)?;
                Ok(None)
            }
            None => Ok(None),
        }
    }

    fn render(
        &self,
        req: &GenerationRequest,
        reached_device: &std::cell::Cell<bool>,
        continuity: &mut Option<crate::continuity::RenderContinuity>,
        prepare_window: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<windows::VideoRender> {
        let _stream_request =
            crate::residency::RequestGuard::enter(req, self.load_shape, &self.device)?;
        *self.veda_report.borrow_mut() = candle_gen::gen_core::VedaExecutionReport {
            requested: req
                .extensions
                .h3
                .as_ref()
                .and_then(|h3| h3.veda.as_ref())
                .is_some_and(|v| v.enabled),
            ..Default::default()
        };
        *continuity = self.validate_video_request_mode(req, prepare_window)?;
        // SW-7522: the request's active NAG, `None` when it is off (phi or alpha 0).
        let resolved_nag = self.descriptor.capabilities.resolve_nag(req)?;
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let geometry = self.request_geometry(req)?;
        let evaluations = req.steps.unwrap_or(DEFAULT_STEPS);
        if evaluations > MAX_STEPS {
            return Err(CandleError::Msg(format!(
                "{MODEL_ID}: {evaluations} steps exceeds the provider bound of {MAX_STEPS}"
            )));
        }
        // `num_inference_steps` counts the terminal σ = 0, at which the model is never evaluated.
        //
        // **The video shift is a per-request knob.** The base checkpoint's published 12.0 is the
        // default, but the distilled turbo variants are trained against their own shift and are
        // simply wrong on 12.0. Only the **video** shift is overridable, because only the video
        // shift moves across the published set: every documented variant keeps audio at 3.0.
        let video_shift = req.scheduler_shift.unwrap_or(VIDEO_SIGMA_SHIFT);
        let schedule =
            JointSchedule::with_shifts(evaluations as usize + 1, video_shift, AUDIO_SIGMA_SHIFT)?;
        let seed = resolve_seed(req);
        if let Some(carry) = continuity.as_mut() {
            carry.weights.verify_unchanged()?;
            // The checkpoint is guidance-distilled and uses a single unguided forward.
            carry
                .plan
                .record_sampling(seed, schedule.num_evals(), 1.0, video_shift);
        }

        // --- 1. conditioning -----------------------------------------------------------------
        let keyframes = req.keyframes();
        // **The checkpoint decision.** Resolved once, here, and carried to BOTH
        // `MiniMaxH3Dit::load` call sites — the base arm below and the `ref2va` arm in
        // `generate_composed` — each of which takes its partition from `task.partition()` and from
        // nothing else. The two partitions are byte-different and structurally identical, so this
        // is the only thing standing between a `ref2va` request and a plausible render off the
        // wrong 66 GB. See [`MiniMaxH3Task`] and `tests/ref2va_checkpoint.rs`.
        let (task, references, resolution) = self.resolve_task_with_resolution(req)?;
        let patch = self.task_dit_config(task)?.patch_size;
        candle_gen::execution::policy(
            "h3_task",
            serde_json::json!({
                "task": format!("{task:?}"), "patch": patch, "guidance": "distilled_no_cfg"
            }),
        );
        // A resident request whose warm set fits keeps (and reuses) its components; any other
        // request releases them first, so its staged phases have the device to themselves.
        let mut warm = candle_gen::lock_recover(&self.warm);
        reached_device.set(true);
        let keep = self.decide_warm(
            req,
            task,
            schedule.num_evals(),
            continuity.as_ref(),
            &mut warm,
        )?;
        if resolution.is_composed() || (prepare_window && !keyframes.is_empty()) {
            return self.generate_composed(
                req,
                &resolution,
                references.as_ref(),
                task,
                &geometry,
                &schedule,
                seed,
                continuity.as_mut(),
                (&mut warm, keep),
                prepare_window,
                on_progress,
            );
        }
        let slots = keyframe_slots(&keyframes, geometry.joint.num_frames)?;
        let anchors = slots.anchors();
        // Fitted ONCE, here, and shared by both keyframe paths. The vision tower and the VAE encode
        // must see the same pixels — resizing separately per path would let a resampling difference
        // put the two conditioning signals fractionally out of register, which is exactly the class
        // of divergence nothing downstream can detect.
        let fitted = if anchors.is_empty() {
            Vec::new()
        } else {
            // Packed order (first, then last) — positional with `anchors`, whatever order the
            // request listed them in.
            let images: Vec<&Image> = slots.order().iter().map(|&i| keyframes[i].image).collect();
            crate::keyframe::fit_keyframes(&images, geometry.width, geometry.height)?
        };

        let negative = NegativePrompt::of(resolved_nag, &req.cancel);
        let (context, text_tags, negative) = if anchors.is_empty() {
            let (context, negative) =
                self.encode_prompt(&req.prompt, negative, &mut warm, keep, on_progress)?;
            let tags = vec![crate::denoise::TEXT_TAG; context.dims()[1]];
            (context, tags, negative)
        } else {
            let refs: Vec<&Image> = fitted.iter().collect();
            self.encode_prompt_grounded(&req.prompt, negative, &refs, &mut warm, keep, on_progress)?
        };
        let negative = negative_text(&context, &text_tags, negative)?;
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }

        // --- 1b. keyframe conditioning latents (fl2va) ----------------------------------------
        // The VAE encode, the second of the keyframe's two paths. Done before the DiT is mapped so
        // the ~10 GB VAE and the ~66 GB DiT are never both resident.
        // SW-6059: the RefMod denoising-step curve re-mixes every condition latent per step —
        // fl2va keyframes included, as upstream's wrapper does — so their blurred rows are built
        // alongside, from the same encoded latents, while the VAE is still held.
        let step_curve = gen_core_h3::h3_refmod::request_step_curve(req);
        let (condition_rows, blurred_rows) = if anchors.is_empty() {
            (None, None)
        } else {
            let phase = PhaseLog::start("keyframe_vae_encode");
            let pixels = fitted
                .iter()
                .map(|f| crate::keyframe::keyframe_to_vae_pixels(f, &self.device))
                .collect::<Result<Vec<_>>>()?;
            let vae = match self.take_warm_encoding_vae(&mut warm)? {
                Some(vae) => vae,
                None => MiniMaxH3VideoVae::load(&self.root, &self.device, self.dtype)?,
            };
            let rows = crate::conditioning::build_condition_rows_with_blur(
                &vae,
                &pixels,
                &anchors,
                patch,
                &crate::conditioning::KeyframeNoise::Seeded,
                &self.device,
                step_curve.is_some(),
            );
            if keep {
                warm.video_vae = warm.hold(vae, |w| w.video_vae_decode);
            } else {
                drop(vae);
            }
            crate::dit::release_device_memory(&self.device)?;
            phase.done();
            match rows? {
                Some((r, b)) => (Some(r), b),
                None => (None, None),
            }
        };
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }

        let make_layout = || {
            if anchors.is_empty() {
                t2va_layout(&geometry, context.dims()[1], patch, &self.device)
            } else {
                fl2va_layout(&geometry, &text_tags, &anchors, patch, &self.device)
            }
        };
        if prepare_window {
            let layout = make_layout()?;
            return Ok(windows::VideoRender::conditioning(
                task,
                resolution.checkpoint,
                layout,
                context,
                condition_rows,
                None,
                blurred_rows,
            ));
        }

        // --- 2. denoise -----------------------------------------------------------------------
        // The warm DiT when it serves this task and schedule; else, through the adapter seam, at
        // the partition THIS task selected — so `ref2va` (sc-17157) gets the staged LoRA folded
        // onto `transformer_ref` exactly as `t2va` / `fl2va` get it on `transformer`. A bare
        // `MiniMaxH3Dit::load` here would render a reference job with the adapter silently dropped.
        let adaln = crate::denoise::adaln_schedule(&schedule)?;
        let prepared = match self.take_warm_dit(&mut warm, task, &adaln)? {
            Some(prepared) => prepared,
            None => {
                let phase = PhaseLog::start("dit_load");
                let dit = self.load_task_dit(task.partition())?;
                // The 26.02 GB lever: project the whole schedule's modulation and release
                // `adaln_proj`. Every timestep this run evaluates at is enumerated in `adaln`, so
                // the eviction is safe.
                let prepared = PreparedJointDit::prepare(dit, adaln)?;
                phase.done();
                prepared
            }
        };
        debug_assert_eq!(patch, prepared.dit().config().patch_size);
        let mut layout = make_layout()?;
        PackedBreakdown::of(&layout, &text_tags).log(task);
        let (video_rows, audio_rows) = initial_latents(&geometry, patch, seed, &self.device)?;
        // The anchors LEAD the video row stream; the scheduler then writes only the tail.
        let video_rows = prepend_condition_rows(&layout, condition_rows.as_ref(), &video_rows)?;
        let held = continuity
            .as_ref()
            .map(|c| crate::continuity::HeldRows::new(&c.plan, &mut layout, &video_rows))
            .transpose()?;
        let mut model = JointDit::from_prepared(prepared, layout.clone(), &context)?;
        if let Some(carry) = continuity.as_ref() {
            model.set_protection(&carry.plan, &video_rows, schedule.num_evals())?;
        }
        // Per-layer (and, on the budgeted fallback, per-attention-chunk) cancellation: a forward
        // over a long packed sequence is minutes, far too coarse for a step-boundary check alone.
        model.set_cancel(&req.cancel);
        // SW-7522: a NAG request's negative caption rows, after the generated video.
        if let Some((negative, nag)) = negative.as_ref().zip(resolved_nag) {
            model.bind_negative(negative, nag)?;
        }
        if let Some(request) = req
            .extensions
            .h3
            .as_ref()
            .and_then(|h3| h3.veda.as_ref())
            .filter(|v| v.enabled)
        {
            model.prepare_veda(
                request,
                self.veda_component.as_deref(),
                self.veda_report.clone(),
            );
        }
        drop((context, negative));

        let total = schedule.num_evals() as u32;
        let mut on_step = |completed: usize| {
            on_progress(Progress::Step {
                current: completed as u32,
                total,
            });
        };
        let h3_terminal_telemetry = req
            .extensions
            .h3
            .as_ref()
            .is_some_and(|h3| h3.terminal_telemetry);
        let mut terminal_probe = h3_terminal_telemetry.then(gen_core_telemetry::Collector::default);
        let mut observe_step = |index, elapsed| {
            if let Some(probe) = terminal_probe.as_mut() {
                probe.record(index, elapsed, terminal_device_sample(&self.device));
            }
        };
        let phase = PhaseLog::start("denoise");
        // The step curve wraps the DiT for this render only (nothing is held on the provider or
        // its warm set).
        let curved = match (step_curve, condition_rows, blurred_rows) {
            (Some(curve), Some(pristine), Some(blurred)) => Some(
                crate::step_curve::StepCurveRows::new(pristine, blurred, curve)?,
            ),
            _ => None,
        };
        let mut curved = crate::step_curve::StepCurveVelocity::new(&mut model, curved);
        let rendered = render_latents_with_continuity(
            &mut curved,
            &layout,
            &schedule,
            &video_rows,
            &audio_rows,
            patch,
            &self.device,
            &req.cancel,
            &mut on_step,
            h3_terminal_telemetry
                .then_some(&mut observe_step as &mut dyn FnMut(usize, std::time::Duration)),
            held,
            continuity.as_mut(),
        )?;
        phase.done();
        drop(curved);
        model.record_protection_execution();
        if let Some(probe) = terminal_probe {
            self.veda_report.borrow_mut().terminal_telemetry =
                Some(probe.finish(if self.device.is_cuda() {
                    "candle_cuda"
                } else {
                    "candle_cpu"
                }));
        }

        if keep {
            warm.dit = model
                .into_prepared()
                .and_then(|prepared| warm.hold((task, prepared), |w| w.dit));
        } else {
            drop(model);
        }
        drop(video_rows);
        drop(audio_rows);
        crate::dit::release_device_memory(&self.device)?;

        // --- 3. decode ------------------------------------------------------------------------
        on_progress(Progress::Decoding);
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        // The provider-render fixture's decoders (SW-6060: the plain t2va / fl2va body is a
        // provider proof target too, e.g. text-only on the reference checkpoint).
        #[cfg(test)]
        if self.fixture {
            let frames = geometry.joint.num_frames;
            return Ok(windows::VideoRender::complete(GenerationOutput::Video {
                frames: crate::render_fixture::decode_video(frames, &rendered.video)?,
                fps: MINIMAX_H3_FPS as u32,
                audio: Some(finish_audio(
                    crate::render_fixture::decode_audio(
                        &rendered.audio,
                        frames * AUDIO_SAMPLE_RATE as usize / MINIMAX_H3_FPS as usize,
                    )?,
                    &geometry,
                    continuity.as_ref().map(|carry| &carry.plan),
                )?),
            }));
        }
        let phase = PhaseLog::start("video_vae_decode");
        let frames = {
            // A warm VAE carrying both halves decodes exactly as the decode half alone does.
            let vae = match warm.video_vae.take() {
                Some(held) => held.item,
                None => MiniMaxH3VideoVae::load_decode_only(&self.root, &self.device, self.dtype)?,
            };
            let video = vae.decode(&rendered.video);
            if keep {
                warm.video_vae = warm.hold(vae, |w| w.video_vae_decode);
            } else {
                drop(vae);
            }
            crate::dit::release_device_memory(&self.device)?;
            decoded_frames_to_images(&video?)?
        };
        phase.done();
        let phase = PhaseLog::start("audio_vae_decode");
        let audio = {
            let vae = match warm.audio_vae.take() {
                Some(held) => held.item,
                None => {
                    let (cfg, w) = self.load_audio_vae()?;
                    let vae = crate::audio_vae::MiniMaxH3AudioVae::from_weights(
                        &w,
                        &cfg,
                        &self.device,
                        self.dtype,
                    )?;
                    drop(w);
                    vae
                }
            };
            let track = vae.decode_audio_track(&rendered.audio);
            if keep {
                warm.audio_vae = warm.hold(vae, |w| w.audio_decoder);
            } else {
                drop(vae);
            }
            crate::dit::release_device_memory(&self.device)?;
            track?
        };
        phase.done();
        let audio = finish_audio(
            audio,
            &geometry,
            continuity.as_ref().map(|carry| &carry.plan),
        )?;
        if frames.len() != geometry.joint.num_frames {
            return Err(CandleError::Msg(format!(
                "{MODEL_ID}: decoded {} frames for a {}-frame request",
                frames.len(),
                geometry.joint.num_frames
            )));
        }
        Ok(windows::VideoRender::complete(GenerationOutput::Video {
            frames,
            fps: MINIMAX_H3_FPS as u32,
            audio: Some(audio),
        }))
    }

    /// The **composed render** (SW-6060) — every request that is not a plain `t2va` / `fl2va` one
    /// ([`gen_core_h3::h3_task::H3TaskResolution::is_composed`]): Ref2VA, RefMods on either
    /// checkpoint, keyframes beside references, and clip continuation (guide clips).
    ///
    /// The sequence is upstream ComfyUI's one `PackedLayout`: `text | anchors | references |
    /// target audio | target video` ([`crate::denoise::PackedLayout::build_composed`]). Anchors are
    /// the first/last keyframes (on the target canvas, at frame 0 / the last frame) and the guide
    /// clips (their `17k + 5` frames on the target canvas and their cropped soundtrack, at their
    /// resolved frame); references are the native ones, then the RefMods. The prompt is presented
    /// as the resolution says ([`gen_core_h3::h3_task::H3Presentation`]). The checkpoint is
    /// `task`'s, resolved once by `resolve_task_with_resolution`.
    ///
    /// The phase order is the staged one every task uses: the vision tower and the conditioner,
    /// then the VAEs (only when something needs encoding — RefMods are stored latents), then the
    /// DiT; each is released before the next is mapped unless the warm set keeps it.
    #[allow(clippy::too_many_arguments)]
    fn generate_composed(
        &self,
        req: &GenerationRequest,
        resolution: &gen_core_h3::h3_task::H3TaskResolution,
        references: Option<&Ref2VaReferences>,
        task: MiniMaxH3Task,
        geometry: &RequestGeometry,
        schedule: &JointSchedule,
        seed: u64,
        mut continuity: Option<&mut crate::continuity::RenderContinuity>,
        (warm, keep): (&mut VideoWarm, bool),
        prepare_window: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<windows::VideoRender> {
        use crate::conditioning::{
            encode_reference_condition, keyframe_condition_rows, reference_audio_rows,
            reference_clip_to_vae_pixels, KeyframeNoise,
        };
        use crate::dit::positions::{AnchorLatentGeometry, ReferenceLatentGeometry};
        use crate::pipeline::{
            audio_track_to_encoder_input, composed_layout, prepend_condition_audio_rows,
            CANVAS_MAX_PIXELS,
        };
        use candle_gen::candle_core::Tensor;
        use gen_core_h3::h3_task::H3Presentation;

        // **The task is the caller's resolved one.** It must agree with the resolution it came
        // from — a hard refusal, not a `debug_assert`: release builds strip those, and a mismatch
        // would denoise off the other 66 GB partition.
        if task != MiniMaxH3Task::from_resolution(resolution) {
            return Err(CandleError::Msg(format!(
                "{MODEL_ID}: generate_composed was handed {task:?} for a request that resolved to \
                 {:?} on the {} checkpoint",
                resolution.task,
                resolution.checkpoint.as_str()
            )));
        }

        // SW-7522: the request's active NAG, `None` when it is off (phi or alpha 0).
        let resolved_nag = self.descriptor.capabilities.resolve_nag(req)?;
        let patch = self.task_dit_config(task)?.patch_size;
        let no_refmods: &[gen_core_h3::h3_reference::RefModReference] = &[];
        let refmods = references.map_or(no_refmods, |r| r.refmods());
        // SW-6056: every RefMod must patch cleanly at this checkpoint's patch, refused before any
        // weight is read rather than as a reshape error inside the packer.
        gen_core_h3::h3_refmod::check_refmod_patch(refmods, patch[1], patch[2])?;
        let num_frames = geometry.joint.num_frames;

        // --- 0a. anchors: first/last keyframes, then guide clips, fitted to the target canvas -----
        let mut keyframes = req.keyframes();
        let (keyframe_images, keyframe_frames): (Vec<_>, Vec<_>) = if prepare_window {
            keyframes.sort_by_key(|keyframe| keyframe.frame_idx);
            keyframes
                .iter()
                .map(|keyframe| (keyframe.image, keyframe.frame_idx as usize))
                .unzip()
        } else {
            let slots = keyframe_slots(&keyframes, num_frames)?;
            let frames = slots
                .anchors()
                .into_iter()
                .map(|anchor| match anchor {
                    KeyframeAnchor::First => 0,
                    KeyframeAnchor::Last => num_frames - 1,
                })
                .collect();
            (
                slots
                    .order()
                    .iter()
                    .map(|&index| keyframes[index].image)
                    .collect(),
                frames,
            )
        };
        // Beside native references every keyframe is a cover-cropped guide (upstream
        // AddGuide); otherwise use the grounded fl2va fit.
        let fitted_keyframes = gen_core_h3::h3_task::fit_anchor_keyframes(
            &keyframe_images,
            geometry.width,
            geometry.height,
            resolution.presentation,
        )?;
        let guide_clips = gen_core_h3::h3_task::request_guides(&req.conditioning);
        let guide_plans = gen_core_h3::h3_task::plan_guides(&guide_clips, num_frames)?;
        let trim = gen_core_h3::h3_task::output_trim(&guide_plans, num_frames)?;
        let fitted_guides: Vec<Vec<Image>> = guide_clips
            .iter()
            .zip(&guide_plans)
            .map(|(g, p)| {
                gen_core_h3::h3_task::fit_guide_frames(g, p, geometry.width, geometry.height)
            })
            .collect::<std::result::Result<_, _>>()?;

        // --- 0b. normalize every native reference onto the model's own rates and resolutions ------
        // References do NOT bind the canvas. The image short edge is range-checked AT THE READ
        // (sc-23402) rather than trusting `validate`; the resize mode is the request's (sc-26691).
        let reference_short_edge = reference_short_edge_for(req)?;
        let resize_mode = candle_gen::gen_core::effective_reference_image_resize_mode(req);
        let truncate = |a: &candle_gen::gen_core::AudioTrack| {
            gen_core_h3::truncate_reference_audio(a, num_frames, MINIMAX_H3_FPS)
        };
        let mut normalized: Vec<Ref2VaReference> = Vec::new();
        for r in references.map_or(&[][..], |r| r.as_slice()) {
            normalized.push(match r {
                Ref2VaReference::Image(img) => {
                    Ref2VaReference::Image(crate::reference::resize_reference_image(
                        img,
                        SPATIAL_STRIDE as i32,
                        geometry.width,
                        geometry.height,
                        resize_mode,
                        reference_short_edge,
                    )?)
                }
                Ref2VaReference::Video(v) => Ref2VaReference::Video(VideoReference {
                    frames: crate::reference::normalize_reference_clip(
                        &v.frames,
                        v.fps,
                        num_frames,
                        SPATIAL_STRIDE as i32,
                        CANVAS_SHORT_EDGE as i32,
                        i64::from(CANVAS_MAX_PIXELS),
                        MINIMAX_H3_FPS,
                    )?,
                    fps: MINIMAX_H3_FPS,
                    audio: v.audio.as_ref().map(truncate),
                }),
                Ref2VaReference::Audio(a) => {
                    Ref2VaReference::Audio(crate::reference::AudioReference {
                        audio: truncate(&a.audio),
                    })
                }
            });
        }
        // **Normalization must not lose a soundtrack** — the boundary's own count of audio-bearing
        // references checked against what normalization kept.
        if let Some(references) = references {
            let audio_blocks = normalized.iter().filter(|r| r.audio().is_some()).count();
            if audio_blocks != references.audio_label_count() {
                return Err(CandleError::Msg(format!(
                    "{MODEL_ID}: normalization left {audio_blocks} audio-bearing references of the \
                     {} the request carried",
                    references.audio_label_count()
                )));
            }
        }
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }

        // --- 1. the conditioner, presented as the resolution says --------------------------------
        // RefMods and guide clips are latent-only and never reach it. With native references the
        // keyframes are latent-only too (upstream `MiniMaxH3AddGuide` after
        // `MiniMaxH3ReferenceToVideo`); without them the keyframes ground the prompt as in fl2va.
        let negative = NegativePrompt::of(resolved_nag, &req.cancel);
        let (context, text_tags, negative) = match resolution.presentation {
            H3Presentation::References => self.encode_prompt_ref2va(
                &req.prompt,
                negative,
                &normalized,
                warm,
                keep,
                on_progress,
            )?,
            H3Presentation::GroundedKeyframes => {
                let refs: Vec<&Image> = fitted_keyframes.iter().collect();
                self.encode_prompt_grounded(&req.prompt, negative, &refs, warm, keep, on_progress)?
            }
            H3Presentation::Text => {
                let (context, negative) =
                    self.encode_prompt(&req.prompt, negative, warm, keep, on_progress)?;
                let tags = vec![crate::denoise::TEXT_TAG; context.dims()[1]];
                (context, tags, negative)
            }
        };
        let negative = negative_text(&context, &text_tags, negative)?;
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }

        // --- 2. the VAEs: anchors first (noise indices 0..), then native references --------------
        // SW-6059: with a denoising-step curve every condition latent — anchors, native references
        // and RefMods alike, as upstream's wrapper re-mixes all of `cond_video_latents` — also gets
        // the rows of its blurred copy, from the same latent and seeded noise.
        let step_curve = gen_core_h3::h3_refmod::request_step_curve(req);
        let blur = step_curve.is_some();
        let needs_video_vae = !fitted_keyframes.is_empty()
            || fitted_guides.iter().any(|f| !f.is_empty())
            || normalized
                .iter()
                .any(|r| !matches!(r, Ref2VaReference::Audio(_)));
        let needs_audio_encoder = normalized.iter().any(|r| r.audio().is_some())
            || guide_clips.iter().any(|g| g.audio.is_some());
        #[cfg(test)]
        let fixture = self.fixture;
        #[cfg(not(test))]
        let fixture = false;
        let phase = PhaseLog::start("condition_vae_audio_encode");
        let vae = if needs_video_vae && !fixture {
            Some(match self.take_warm_encoding_vae(warm)? {
                Some(vae) => vae,
                None => MiniMaxH3VideoVae::load(&self.root, &self.device, self.dtype)?,
            })
        } else {
            None
        };
        let audio_enc = if needs_audio_encoder && !fixture {
            Some(match warm.audio_encoder.take() {
                Some(held) => held.item,
                None => self.load_audio_encoder()?,
            })
        } else {
            None
        };
        // One visual condition latent -> (rows, blurred rows, latent dims).
        let encode_visual = |frames: &[Image],
                             index: usize|
         -> Result<(Tensor, Option<Tensor>, Vec<usize>)> {
            let c = match &vae {
                Some(vae) => {
                    let pixels = reference_clip_to_vae_pixels(frames, &self.device)?;
                    encode_reference_condition(
                        vae,
                        &pixels,
                        &KeyframeNoise::Seeded,
                        index,
                        &self.device,
                    )?
                }
                None => {
                    #[cfg(test)]
                    {
                        crate::render_fixture::encode_frames(frames, &self.device)?
                    }
                    #[cfg(not(test))]
                    {
                        return Err(CandleError::Msg(format!(
                            "{MODEL_ID}: a visual condition reached encoding with no video VAE"
                        )));
                    }
                }
            };
            let rows =
                keyframe_condition_rows(&c, patch, &KeyframeNoise::Seeded, index, &self.device)?;
            let blurred = if blur {
                Some(crate::step_curve::blurred_condition_rows(
                    &c,
                    patch,
                    &KeyframeNoise::Seeded,
                    index,
                    &self.device,
                )?)
            } else {
                None
            };
            Ok((rows, blurred, c.dims().to_vec()))
        };
        // One soundtrack -> normalized `[channels, latents, features]`, cropped to `max` latents.
        let encode_audio =
            |track: &candle_gen::gen_core::AudioTrack, max: Option<usize>| -> Result<Tensor> {
                let t = match &audio_enc {
                    Some(enc) => {
                        let wave = audio_track_to_encoder_input(track, &self.device)?;
                        let posterior = enc.encode(&wave)?;
                        // The MODE, never a sample — a soundtrack is deterministic conditioning.
                        let normed = enc.normalize(posterior.mode())?;
                        // `[B, latent_channels, latents]` -> `[channels, latents, features]`.
                        normed.permute((0, 2, 1))?.contiguous()?
                    }
                    None => {
                        #[cfg(test)]
                        {
                            crate::render_fixture::encode_audio(track, &self.device)?
                        }
                        #[cfg(not(test))]
                        {
                            return Err(CandleError::Msg(format!(
                                "{MODEL_ID}: a soundtrack reached encoding with no audio encoder"
                            )));
                        }
                    }
                };
                match max {
                    // Upstream crops the encoded latent to the track's remaining time.
                    Some(max) if t.dims()[1] > max => Ok(t.narrow(1, 0, max)?.contiguous()?),
                    _ => Ok(t),
                }
            };

        let mut condition_rows: Vec<Tensor> = Vec::new();
        let mut blurred_rows: Vec<Tensor> = Vec::new();
        let mut condition_audio_rows: Vec<Tensor> = Vec::new();
        let mut anchor_geometries: Vec<AnchorLatentGeometry> = Vec::new();
        let mut noise_index = 0usize;
        for (image, &frame_idx) in fitted_keyframes.iter().zip(&keyframe_frames) {
            let (rows, blurred, dims) = encode_visual(std::slice::from_ref(image), noise_index)?;
            noise_index += 1;
            condition_rows.push(rows);
            blurred_rows.extend(blurred);
            anchor_geometries.push(AnchorLatentGeometry {
                frame_idx,
                num_latent_frames: dims[2],
                num_audio_latents: 0,
                audio_channels: 0,
            });
        }
        for ((clip, plan), frames) in guide_clips.iter().zip(&guide_plans).zip(&fitted_guides) {
            if !frames.is_empty() {
                let (rows, blurred, dims) = encode_visual(frames, noise_index)?;
                noise_index += 1;
                if dims[2] != plan.latent_frames {
                    return Err(CandleError::Msg(format!(
                        "{MODEL_ID}: a {}-frame guide clip encoded to {} latent frames, expected {}",
                        plan.frames, dims[2], plan.latent_frames
                    )));
                }
                condition_rows.push(rows);
                blurred_rows.extend(blurred);
            }
            let (channels, latents) = match clip.audio {
                Some(track) => {
                    // Truncated to the samples the clip's remaining track can use before it
                    // is encoded (what admission prices); the latent crop below stays as the
                    // exact upstream bound.
                    let t = encode_audio(&plan.truncate_audio(track), plan.max_audio_latents)?;
                    let (c, l) = (t.dims()[0], t.dims()[1]);
                    condition_audio_rows.push(reference_audio_rows(&t)?);
                    (c, l)
                }
                None => (0, 0),
            };
            anchor_geometries.push(AnchorLatentGeometry {
                frame_idx: plan.frame_idx,
                num_latent_frames: plan.latent_frames,
                num_audio_latents: latents,
                audio_channels: channels,
            });
        }

        let mut geometries: Vec<ReferenceLatentGeometry> = Vec::new();
        let mut reference_audio_channels = Vec::new();
        for (i, r) in normalized.iter().enumerate() {
            // Audio FIRST, mirroring the packed row order.
            let num_audio_latents = if let Some(track) = r.audio() {
                let t = encode_audio(track, None)?;
                reference_audio_channels.push(t.dims()[0]);
                let latents = t.dims()[1];
                condition_audio_rows.push(reference_audio_rows(&t)?);
                latents
            } else {
                reference_audio_channels.push(0);
                0
            };
            let (frames, height, width) = match r {
                Ref2VaReference::Audio(_) => (0, 0, 0),
                Ref2VaReference::Image(img) => {
                    let (rows, blurred, s) =
                        encode_visual(std::slice::from_ref(img), noise_index + i)?;
                    condition_rows.push(rows);
                    blurred_rows.extend(blurred);
                    (s[2], s[3], s[4])
                }
                Ref2VaReference::Video(v) => {
                    // Snap DOWN to the VAE's `17n + 5` lattice so nothing is padded. Safe only
                    // because `normalize_reference_clip` refuses a clip below one whole chunk — a
                    // hard refusal here too, so release builds keep it.
                    let keep = crate::conditioning::snap_reference_frames_down(v.frames.len())
                        .min(v.frames.len());
                    if keep < crate::reference::MIN_REFERENCE_CLIP_FRAMES {
                        return Err(CandleError::Msg(format!(
                            "{MODEL_ID}: reference {i} snapped to {keep} frames, below the {}-frame \
                             `17n + 5` floor — the normalized clip reached the encoder off the \
                             lattice",
                            crate::reference::MIN_REFERENCE_CLIP_FRAMES
                        )));
                    }
                    let (rows, blurred, s) = encode_visual(&v.frames[..keep], noise_index + i)?;
                    condition_rows.push(rows);
                    blurred_rows.extend(blurred);
                    (s[2], s[3], s[4])
                }
            };
            geometries.push(ReferenceLatentGeometry {
                kind: r.kind(),
                num_latent_frames: frames,
                latent_height: height,
                latent_width: width,
                num_audio_latents,
            });
        }
        if let Some(vae) = vae {
            if keep {
                warm.video_vae = warm.hold(vae, |w| w.video_vae_decode);
            } else {
                drop(vae);
            }
        }
        if let Some(audio_enc) = audio_enc {
            if keep {
                warm.audio_encoder = warm.hold(audio_enc, |_| 0);
            } else {
                drop(audio_enc);
            }
        }
        crate::dit::release_device_memory(&self.device)?;
        phase.done();
        // --- 2b. RefMods: the stored latent at its request strength, through the SAME noise
        //         augmentation and patchify an encoded reference takes, packed after every native
        //         reference; the seeded noise index continues the count.
        {
            let (refmod_rows, refmod_blurred, refmod_geometries) =
                crate::conditioning::refmod_condition_rows_with_blur(
                    refmods,
                    patch,
                    self.dtype,
                    &KeyframeNoise::Seeded,
                    noise_index + normalized.len(),
                    &self.device,
                    blur,
                )?;
            reference_audio_channels.extend(std::iter::repeat_n(0, refmod_geometries.len()));
            geometries.extend(refmod_geometries);
            condition_rows.extend(refmod_rows);
            blurred_rows.extend(refmod_blurred.unwrap_or_default());
        }
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let condition_video = if condition_rows.is_empty() {
            None
        } else {
            Some(Tensor::cat(&condition_rows, 1)?.contiguous()?)
        };
        let condition_audio = if condition_audio_rows.is_empty() {
            None
        } else {
            Some(Tensor::cat(&condition_audio_rows, 1)?.contiguous()?)
        };
        drop((condition_rows, condition_audio_rows));

        let make_layout = || {
            composed_layout(
                geometry,
                &text_tags,
                &anchor_geometries,
                &geometries,
                &reference_audio_channels,
                patch,
                &self.device,
            )
        };
        if prepare_window {
            let layout = make_layout()?;
            let blurred = if blurred_rows.is_empty() {
                None
            } else {
                Some(Tensor::cat(&blurred_rows, 1)?.contiguous()?)
            };
            return Ok(windows::VideoRender::conditioning(
                task,
                resolution.checkpoint,
                layout,
                context,
                condition_video,
                condition_audio,
                blurred,
            ));
        }

        // --- 3. denoise on the resolved checkpoint ----------------------------------------------
        // Through `load_task_dit`, NOT a bare `MiniMaxH3Dit::load`. sc-17157 and sc-18728 landed on
        // separate branches and met here: the reference render is the exact case the seam's doc
        // comment names — a denoise path that maps its own DiT would render a `ref2va` job with the
        // caller's staged LoRA silently dropped, `Ok` and with no error. `tests/turbo_lora.rs`
        // covers the seam; the staging table below tracks this anchor.
        let adaln = crate::denoise::adaln_schedule(schedule)?;
        let prepared = match self.take_warm_dit(warm, task, &adaln)? {
            Some(prepared) => prepared,
            None => {
                let phase = PhaseLog::start("dit_load");
                let dit = self.load_task_dit(task.partition())?;
                let prepared = PreparedJointDit::prepare(dit, adaln)?;
                phase.done();
                prepared
            }
        };
        debug_assert_eq!(patch, prepared.dit().config().patch_size);
        let mut layout = make_layout()?;
        PackedBreakdown::of(&layout, &text_tags).log(task);
        let (video_rows, audio_rows) = initial_latents(geometry, patch, seed, &self.device)?;
        let video_rows = prepend_condition_rows(&layout, condition_video.as_ref(), &video_rows)?;
        let audio_rows =
            prepend_condition_audio_rows(&layout, condition_audio.as_ref(), &audio_rows)?;
        let held = continuity
            .as_ref()
            .map(|c| crate::continuity::HeldRows::new(&c.plan, &mut layout, &video_rows))
            .transpose()?;
        let mut model = JointDit::from_prepared(prepared, layout.clone(), &context)?;
        if let Some(carry) = continuity.as_ref() {
            model.set_protection(&carry.plan, &video_rows, schedule.num_evals())?;
        }
        // Per-layer (and, on the budgeted fallback, per-attention-chunk) cancellation: a forward
        // over a long packed sequence is minutes, far too coarse for a step-boundary check alone.
        model.set_cancel(&req.cancel);
        // SW-7522: a NAG request's negative caption rows, after the generated video.
        if let Some((negative, nag)) = negative.as_ref().zip(resolved_nag) {
            model.bind_negative(negative, nag)?;
        }
        if let Some(request) = req
            .extensions
            .h3
            .as_ref()
            .and_then(|h3| h3.veda.as_ref())
            .filter(|v| v.enabled)
        {
            model.prepare_veda(
                request,
                self.veda_component.as_deref(),
                self.veda_report.clone(),
            );
        }
        drop((context, negative));

        let total = schedule.num_evals() as u32;
        let mut on_step = |completed: usize| {
            on_progress(Progress::Step {
                current: completed as u32,
                total,
            });
        };
        let h3_terminal_telemetry = req
            .extensions
            .h3
            .as_ref()
            .is_some_and(|h3| h3.terminal_telemetry);
        let mut terminal_probe = h3_terminal_telemetry.then(gen_core_telemetry::Collector::default);
        let mut observe_step = |index, elapsed| {
            if let Some(probe) = terminal_probe.as_mut() {
                probe.record(index, elapsed, terminal_device_sample(&self.device));
            }
        };
        let phase = PhaseLog::start("denoise");
        // The step curve wraps the DiT for this render only (nothing is held on the provider or
        // its warm set).
        let curved = match (step_curve, condition_video.clone()) {
            (Some(curve), Some(pristine)) => Some(crate::step_curve::StepCurveRows::new(
                pristine,
                candle_gen::candle_core::Tensor::cat(&blurred_rows, 1)?.contiguous()?,
                curve,
            )?),
            _ => None,
        };
        drop(blurred_rows);
        let mut curved = crate::step_curve::StepCurveVelocity::new(&mut model, curved);
        let rendered = render_latents_with_continuity(
            &mut curved,
            &layout,
            schedule,
            &video_rows,
            &audio_rows,
            patch,
            &self.device,
            &req.cancel,
            &mut on_step,
            h3_terminal_telemetry
                .then_some(&mut observe_step as &mut dyn FnMut(usize, std::time::Duration)),
            held,
            continuity.as_deref_mut(),
        )?;
        phase.done();
        drop(curved);
        model.record_protection_execution();
        if let Some(probe) = terminal_probe {
            self.veda_report.borrow_mut().terminal_telemetry =
                Some(probe.finish(if self.device.is_cuda() {
                    "candle_cuda"
                } else {
                    "candle_cpu"
                }));
        }

        if keep {
            warm.dit = model
                .into_prepared()
                .and_then(|prepared| warm.hold((task, prepared), |w| w.dit));
        } else {
            drop(model);
        }
        drop(video_rows);
        drop(audio_rows);
        crate::dit::release_device_memory(&self.device)?;

        // --- 4. decode --------------------------------------------------------------------------
        on_progress(Progress::Decoding);
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        #[cfg(test)]
        if self.fixture {
            let frames = geometry.joint.num_frames;
            let (frames, audio) = gen_core_h3::h3_task::apply_output_trim(
                crate::render_fixture::decode_video(frames, &rendered.video)?,
                finish_audio(
                    crate::render_fixture::decode_audio(
                        &rendered.audio,
                        frames * AUDIO_SAMPLE_RATE as usize / MINIMAX_H3_FPS as usize,
                    )?,
                    geometry,
                    continuity.as_ref().map(|carry| &carry.plan),
                )?,
                trim,
                MINIMAX_H3_FPS,
            )?;
            return Ok(windows::VideoRender::complete(GenerationOutput::Video {
                frames,
                fps: MINIMAX_H3_FPS as u32,
                audio: Some(audio),
            }));
        }
        let phase = PhaseLog::start("video_vae_decode");
        let frames = {
            // A warm VAE carrying both halves decodes exactly as the decode half alone does.
            let vae = match warm.video_vae.take() {
                Some(held) => held.item,
                None => MiniMaxH3VideoVae::load_decode_only(&self.root, &self.device, self.dtype)?,
            };
            let video = vae.decode(&rendered.video);
            if keep {
                warm.video_vae = warm.hold(vae, |w| w.video_vae_decode);
            } else {
                drop(vae);
            }
            crate::dit::release_device_memory(&self.device)?;
            decoded_frames_to_images(&video?)?
        };
        phase.done();
        let phase = PhaseLog::start("audio_vae_decode");
        let audio = {
            let vae = match warm.audio_vae.take() {
                Some(held) => held.item,
                None => {
                    let (cfg, w) = self.load_audio_vae()?;
                    let vae = crate::audio_vae::MiniMaxH3AudioVae::from_weights(
                        &w,
                        &cfg,
                        &self.device,
                        self.dtype,
                    )?;
                    drop(w);
                    vae
                }
            };
            let track = vae.decode_audio_track(&rendered.audio);
            if keep {
                warm.audio_vae = warm.hold(vae, |w| w.audio_decoder);
            } else {
                drop(vae);
            }
            crate::dit::release_device_memory(&self.device)?;
            track?
        };
        phase.done();
        let audio = finish_audio(
            audio,
            geometry,
            continuity.as_ref().map(|carry| &carry.plan),
        )?;
        if frames.len() != geometry.joint.num_frames {
            return Err(CandleError::Msg(format!(
                "{MODEL_ID}: decoded {} frames for a {}-frame composed request",
                frames.len(),
                geometry.joint.num_frames
            )));
        }
        // SW-6060: drop the guided overlap the request asked to trim, picture and sound together.
        let (frames, audio) =
            gen_core_h3::h3_task::apply_output_trim(frames, audio, trim, MINIMAX_H3_FPS)?;
        Ok(windows::VideoRender::complete(GenerationOutput::Video {
            frames,
            fps: MINIMAX_H3_FPS as u32,
            audio: Some(audio),
        }))
    }

    /// The `ref2va` presentation: the vision tower over every **visual** reference, spliced into
    /// the `<Picture i>` / `<Audio j>` / `<Video k>` presentation.
    ///
    /// A waveform never reaches the tower — a standalone audio reference contributes its label and
    /// nothing else, which is why the tower's sources and the presentation entries are built in one
    /// pass rather than zipped afterwards.
    ///
    /// **Audio beside RefMods (SW-6062).** When every native reference is audio (valid only beside
    /// RefMods, `Ref2VaReferences::with_refmods`), there is nothing for the tower: the presentation
    /// is the `<Audio j>` labels then the prompt, all text rows, encoded by the text-only pass —
    /// what upstream's `MiniMaxH3ReferenceToVideo` hands its tokenizer for a lone `ref_audio`.
    #[allow(clippy::type_complexity)]
    fn encode_prompt_ref2va(
        &self,
        prompt: &str,
        negative: Option<NegativePrompt<'_>>,
        references: &[Ref2VaReference],
        warm: &mut VideoWarm,
        keep: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(
        candle_gen::candle_core::Tensor,
        Vec<u32>,
        Option<candle_gen::candle_core::Tensor>,
    )> {
        use crate::reference::{
            sample_video_condition_frames, ReferencePresentation, VIDEO_SAMPLE_FPS,
            VISION_TEMPORAL_PATCH,
        };
        let audio_only = crate::reference::references_are_audio_only(references);
        #[cfg(test)]
        if self.fixture {
            let negative = negative
                .map(|_| crate::render_fixture::negative_context(&self.device))
                .transpose()?;
            if audio_only {
                let context = crate::render_fixture::context(&self.device)?;
                let tags = vec![crate::denoise::TEXT_TAG; context.dims()[1]];
                return Ok((context, tags, negative));
            }
            let (context, tags) = crate::render_fixture::grounded_context(&self.device)?;
            return Ok((context, tags, negative));
        }

        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;
        let negative = negative
            .map(|n| n.tokenize(&tok, &self.device))
            .transpose()?;
        if audio_only {
            let presentation = vec![ReferencePresentation::Audio; references.len()];
            let (ids, mask, tags) = tok.encode_ref2va(prompt, &presentation, &self.device)?;
            let phase = PhaseLog::start("text_encoder");
            let (context, negative) = self.with_warm_conditioner(warm, keep, |te| {
                let context = conditioner_forward(te, &ids, &mask, None, on_progress)?;
                Ok((context, encode_negative(te, negative, on_progress)?))
            })?;
            phase.done();
            if context.dims()[1] != tags.len() {
                return Err(CandleError::Msg(format!(
                    "{MODEL_ID}: the audio-label context has {} rows but {} modality tags",
                    context.dims()[1],
                    tags.len()
                )));
            }
            return Ok((context, tags, negative));
        }

        // The tower's sources, in **sequence order** — the order the pad runs appear in, which is
        // what `forward_with_references` consumes them in.
        let mut sources: Vec<crate::text_encoder::VisionSource<'_>> = Vec::new();
        // Per reference: how many tower sources it contributes, and its block timestamps.
        let mut plan: Vec<(usize, Vec<f64>)> = Vec::new();
        for r in references {
            match r {
                Ref2VaReference::Audio(_) => plan.push((0, Vec::new())),
                Ref2VaReference::Image(img) => {
                    sources.push(crate::text_encoder::VisionSource::Image(img));
                    plan.push((1, Vec::new()));
                }
                Ref2VaReference::Video(v) => {
                    let (indices, timestamps) = sample_video_condition_frames(
                        v.frames.len(),
                        MINIMAX_H3_FPS,
                        VIDEO_SAMPLE_FPS,
                        VISION_TEMPORAL_PATCH,
                    )?;
                    // One tower input per merged group — the block the tokenizer presents — not one
                    // per sampled frame. A trailing partial group repeats its last frame, exactly
                    // as its timestamp label does.
                    let groups =
                        crate::reference::condition_frame_groups(&indices, VISION_TEMPORAL_PATCH);
                    if groups.len() != timestamps.len() {
                        return Err(CandleError::Msg(format!(
                            "{MODEL_ID}: a reference clip sampled {} frame group(s) for {} block \
                             timestamp(s)",
                            groups.len(),
                            timestamps.len()
                        )));
                    }
                    for &(first, second) in &groups {
                        sources.push(crate::text_encoder::VisionSource::FramePair(
                            &v.frames[first],
                            &v.frames[second],
                        ));
                    }
                    plan.push((groups.len(), timestamps));
                }
            }
        }
        if sources.is_empty() {
            return Err(CandleError::Msg(format!(
                "{MODEL_ID}: a ref2va request carries no visual reference for the conditioner — a \
                 waveform never reaches it"
            )));
        }

        let phase = PhaseLog::start("vision_tower");
        let grounded = self.with_vision_tower(warm, keep, |vision| {
            crate::text_encoder::run_vision_sources(vision, &sources, &self.device)
        })?;
        phase.done();

        // The presentation, from the tower's per-source counts.
        let mut cursor = 0usize;
        let mut presentation: Vec<ReferencePresentation> = Vec::with_capacity(references.len());
        for (r, (n_sources, timestamps)) in references.iter().zip(&plan) {
            match r {
                Ref2VaReference::Audio(_) => presentation.push(ReferencePresentation::Audio),
                Ref2VaReference::Image(_) => {
                    presentation.push(ReferencePresentation::Image {
                        num_tokens: grounded.counts[cursor],
                    });
                    cursor += 1;
                }
                Ref2VaReference::Video(v) => {
                    // One block per merged frame pair; every block of one clip shares a token count.
                    let num_tokens = grounded.counts[cursor];
                    presentation.push(ReferencePresentation::Video {
                        num_tokens,
                        timestamps: timestamps.clone(),
                        has_audio: v.audio.is_some(),
                    });
                    cursor += n_sources;
                }
            }
        }

        let phase = PhaseLog::start("text_encoder");
        let (ids, mask, tags) = tok.encode_ref2va(prompt, &presentation, &self.device)?;
        let (context, negative) = self.with_warm_conditioner(warm, keep, |te| {
            let context = candle_gen::gen_core::with_prompt_encoding(on_progress, || {
                te.forward_with_references(
                    &ids,
                    &mask,
                    &grounded.embeds,
                    &grounded.deepstack,
                    &grounded.grids,
                )
            });
            // Before the staged scope's device release, as the inline pass dropped it.
            drop(grounded);
            Ok((context?, encode_negative(te, negative, on_progress)?))
        })?;
        phase.done();
        if context.dims()[1] != tags.len() {
            return Err(CandleError::Msg(format!(
                "{MODEL_ID}: the ref2va context has {} rows but {} modality tags",
                context.dims()[1],
                tags.len()
            )));
        }
        Ok((context, tags, negative))
    }
}

impl MiniMaxH3 {
    /// The audio VAE **encoder**, built from the same three FL2VA source documents the decoder
    /// reads its constructor arguments from.
    ///
    /// Loaded at [`crate::audio_vae_encoder::ENCODER_DTYPE`] — **f32, never `self.dtype`**.
    /// diffusers pins this component with `_keep_in_fp32_modules = ["encoder", …, "mean_proj",
    /// "logs_proj"]` — the weight-normed convolutions and Snake activations degrade audibly under
    /// bf16 — and a reference soundtrack encoded at the wrong precision conditions the render with
    /// no diagnostic. `the_audio_encoder_is_pinned_to_f32_not_the_provider_dtype` scans this body.
    fn load_audio_encoder(&self) -> Result<crate::audio_vae_encoder::MiniMaxH3AudioVaeEncoder> {
        use crate::audio_vae_encoder::ENCODER_DTYPE;
        let cfg = self.audio_vae_config()?;
        let shards = candle_gen::loader::sorted_safetensors(
            &self.root.join("audio_vae"),
            "minimax-h3 audio vae",
        )?;
        let w = candle_gen::Weights::from_files(&shards, &self.device, ENCODER_DTYPE)?;
        crate::audio_vae_encoder::MiniMaxH3AudioVaeEncoder::from_weights(
            &w,
            &cfg,
            &self.device,
            ENCODER_DTYPE,
        )
    }

    /// The audio VAE's config triple plus its weight map.
    ///
    /// The config comes from the FL2VA **source triple** (`config.json` + `config.yaml` +
    /// `metadata.json`) when the snapshot ships it, because that is where the reference's
    /// constructor kwargs actually live; the diffusers-repackaged `audio_vae/config.json` alone is
    /// not sufficient (see `crate::audio_config`). A snapshot without the triple falls back to the
    /// declared defaults, which those documents are asserted to reproduce exactly.
    fn load_audio_vae(
        &self,
    ) -> Result<(
        crate::audio_config::MiniMaxH3AudioVaeConfig,
        candle_gen::Weights,
    )> {
        let cfg = self.audio_vae_config()?;
        let shards = candle_gen::loader::sorted_safetensors(
            &self.root.join("audio_vae"),
            "minimax-h3 audio vae",
        )?;
        let w = candle_gen::Weights::from_files(&shards, &self.device, self.dtype)?;
        Ok((cfg, w))
    }

    /// The audio VAE's constructor arguments, shared by the decode and encode halves.
    ///
    /// Split out so the two halves cannot disagree about the geometry — `encoder_rates` fixes the
    /// hop length the encode half pads to *and* the `decoder_rates` the decode half upsamples by,
    /// and two independent readers of the same triple is exactly how those drift.
    fn audio_vae_config(&self) -> Result<crate::audio_config::MiniMaxH3AudioVaeConfig> {
        let src = self.root.join("FL2VA").join("audio_vae");
        if !src.join("config.yaml").is_file() {
            return Ok(crate::audio_config::MiniMaxH3AudioVaeConfig::default());
        }
        let read = |name: &str| -> Result<String> {
            std::fs::read_to_string(src.join(name)).map_err(|e| {
                CandleError::Msg(format!(
                    "{MODEL_ID}: read {}: {e}",
                    src.join(name).display()
                ))
            })
        };
        candle_gen::gen_core::__model_input_result!(
            crate::audio_config::MiniMaxH3AudioVaeConfig::from_source_files(
                &read("config.json")?,
                &read("config.yaml")?,
                &read("metadata.json")?,
            )
            .map_err(CandleError::from),
            "candle-gen-minimax-h3::model::MiniMaxH3::audio_vae_config/configuration",
            Configuration,
            &[
                src.join("config.json"),
                src.join("config.yaml"),
                src.join("metadata.json")
            ]
        )
    }
}

/// Fit the decoded soundtrack to the clip and **check what came back**, for every generate arm.
///
/// Hoisted rather than written twice. The two arms had diverged on exactly this: the base arm
/// checked the decoded rate and channel count, the `ref2va` arm did not — so a decode that returned
/// mono, or 16 kHz, produced a silently wrong soundtrack on one path and a typed error on the other.
/// Two generate arms disagreeing about a sanity assertion is this epic's signature shape, so the
/// assertion has one home.
fn finish_audio(
    audio: candle_gen::gen_core::AudioTrack,
    geometry: &RequestGeometry,
    carry: Option<&gen_core_h3::h3_continuity::H3CarryPlan>,
) -> Result<candle_gen::gen_core::AudioTrack> {
    validate_audio_format(crate::pipeline::fit_audio_to_continuity(
        audio, geometry, carry,
    )?)
}

fn validate_audio_format(
    audio: candle_gen::gen_core::AudioTrack,
) -> Result<candle_gen::gen_core::AudioTrack> {
    if audio.sample_rate != AUDIO_SAMPLE_RATE || audio.channels != AUDIO_OUTPUT_CHANNELS {
        return Err(CandleError::Msg(format!(
            "{MODEL_ID}: the decoded soundtrack is {} Hz / {} channels, expected \
             {AUDIO_SAMPLE_RATE} / {AUDIO_OUTPUT_CHANNELS}",
            audio.sample_rate, audio.channels
        )));
    }
    Ok(audio)
}

/// **Refuse a conditioning strength rather than ignore it** (sc-19571).
///
/// `Conditioning::Keyframe` carries a `strength` that its docs define as a `1 − strength` denoise
/// mask, and SceneWorks exposes it as the first/last-frame conditioning sliders. MiniMax-H3 has no
/// such mask: an anchor is mixed at the checkpoint's own trained-in
/// [`KEYFRAME_NOISE_AUG_T`](crate::conditioning::KEYFRAME_NOISE_AUG_T) = `0.999` and its rows are
/// told they sit at exactly that `t`. That number is a property of how the released model was
/// trained, not a knob, so there is nothing a caller-supplied strength could weight without
/// inventing a regime the checkpoint never saw.
///
/// Byte-for-byte the same rule as the MLX lane's `reject_keyframe_strength` — a control that one
/// backend refuses and the other silently drops is the divergence this epic keeps paying for.
fn reject_keyframe_strength(keyframes: &[candle_gen::gen_core::KeyframeRef<'_>]) -> Result<()> {
    for k in keyframes {
        if k.strength != 1.0 {
            return Err(CandleError::Msg(format!(
                "{MODEL_ID}: keyframe conditioning strength is not supported (got {}) — a \
                 MiniMax-H3 anchor is held at the checkpoint's own trained-in noise augmentation \
                 t = {}, with no denoise mask to weight; use strength 1.0",
                k.strength,
                crate::conditioning::KEYFRAME_NOISE_AUG_T
            )));
        }
    }
    Ok(())
}

/// Resolve a request's keyframes onto `fl2va`'s two anchor slots, refusing a conditioning strength
/// first.
///
/// The index contract — `0` is the FIRST frame, `num_frames - 1` or `-1` the LAST, anything else a
/// typed refusal with nothing clamped — is [`gen_core_h3::h3_keyframe::resolve_keyframe_slots`],
/// shared with the MLX engine (sc-26691: this port used to resolve `frame_idx.max(0)`, which turned
/// `-1` into the FIRST frame while MLX read it as the LAST).
pub fn keyframe_slots(
    keyframes: &[candle_gen::gen_core::KeyframeRef<'_>],
    num_frames: usize,
) -> Result<crate::keyframe::KeyframeSlots> {
    reject_keyframe_strength(keyframes)?;
    crate::keyframe::resolve_keyframe_slots(keyframes.iter().map(|k| k.frame_idx), num_frames)
        .map_err(|e| CandleError::Msg(format!("{MODEL_ID}: {e}")))
}

/// Which end of the clip each keyframe anchors, in packed order (first, then last).
///
/// `fl2va` has exactly two slots — the first frame and the last — so a request that anchors the
/// same end twice, or names a frame index that is neither end, is a typed error rather than a
/// render that quietly moved it. Positional with [`keyframe_slots`]`.order()`, which says which
/// request keyframe fills each anchor.
pub fn keyframe_anchors(
    keyframes: &[candle_gen::gen_core::KeyframeRef<'_>],
    num_frames: usize,
) -> Result<Vec<KeyframeAnchor>> {
    Ok(keyframe_slots(keyframes, num_frames)?.anchors())
}

/// Map a request's **ordered** conditioning onto `ref2va`'s reference list.
///
/// Returns `None` when the request carries no reference of any modality, which is what makes this
/// the `t2va` / `fl2va` discriminator as well.
///
/// # Order is taken from the request and never re-sorted
///
/// [`GenerationRequest::conditioning`] is a `Vec`, and `ref2va`'s order is semantic — it fixes the
/// `"<Picture i>"` / `"<Audio j>"` / `"<Video k>"` labels **and** advances the shared rotary clock.
/// So this walks the vector once and preserves position. Grouping by modality first (the obvious
/// implementation, and what [`keyframe_anchors`] legitimately does for `fl2va`'s two fixed slots)
/// would silently rewrite the request.
///
/// # The `ReferenceVideo` decision, and the two carriers it replaced
///
/// A `ref2va` video reference maps to `Conditioning::ReferenceVideo` — a carrier added to gen-core
/// for this task, rather than either of the two video variants that already existed:
///
/// * **`VideoSync` is the wrong meaning.** Its contract is video→audio Foley — the whole-clip
///   visual condition an audio decoder attends to for a *silent clip* — and its own docs say the
///   frames "are **not** spliced into a video latent". Both halves are false here.
/// * **`VideoClip` is the right *mechanism* but the wrong *vocabulary*.** Its payload is
///   `{frames, frame_idx, strength}`, and a reference can use none of the latter two: `frame_idx`
///   is a position in the generated timeline, which is exactly what a reference does not have, and
///   `strength` is a `1 − strength` denoise mask, where reference rows are fully pinned at the
///   checkpoint's own conditioning timestep. It also cannot carry a clip's **own frame rate** or
///   **own soundtrack**, both of which [`crate::reference::VideoReference`] requires: a rate that
///   was lost is a reference conditioned on at the wrong speed with nothing to raise about it.
pub(crate) fn request_references(req: &GenerationRequest) -> Result<Option<Ref2VaReferences>> {
    use candle_gen::gen_core::Conditioning;

    let mut refs: Vec<Ref2VaReference> = Vec::new();
    for c in &req.conditioning {
        match c {
            Conditioning::Reference { image, .. } => {
                refs.push(Ref2VaReference::Image(image.clone()));
            }
            Conditioning::ReferenceAudio { audio, .. } => {
                refs.push(Ref2VaReference::Audio(crate::reference::AudioReference {
                    audio: audio.clone(),
                }));
            }
            Conditioning::ReferenceVideo { frames, fps, audio } => {
                refs.push(Ref2VaReference::Video(VideoReference {
                    frames: frames.clone(),
                    // The clip's own rate, carried by the variant. Range-checked by
                    // `Ref2VaReferences::new`, which owns every ref2va rule at the engine boundary.
                    fps: f64::from(*fps),
                    audio: audio.clone(),
                }));
            }
            // RefMods are collected below by the shared resolver; keyframes and guide clips are
            // anchors, resolved by `keyframe_anchors` / `gen_core_h3::h3_task::plan_guides`;
            // everything else is refused upstream by `Capabilities::accepts`, which default-denies
            // any kind this descriptor does not advertise.
            _ => {}
        }
    }
    // SW-6056: the request's effective RefMods (zero strength dropped), packed after every native
    // reference. Which checkpoint they ride on is `gen_core_h3::h3_task`'s decision (SW-6060).
    let refmods = gen_core_h3::h3_refmod::request_refmods(
        &req.conditioning,
        gen_core_h3::h3_refmod::request_composition(req),
    )?;
    if refs.is_empty() && refmods.is_empty() {
        return Ok(None);
    }
    Ok(Some(Ref2VaReferences::with_refmods(refs, refmods)?))
}

/// The request's effective reference-image short edge, **range-checked at the read** (sc-23402).
///
/// [`MiniMaxH3::generate_composed`] reads the knob through here rather than calling
/// [`candle_gen::gen_core::effective_reference_image_short_edge`] directly, because
/// [`MiniMaxH3::generate_impl`] does not route through [`Generator::validate`] the way the MLX port
/// does. Without this, the 1024..=2048 range would hold only for a caller that validated first, and
/// [`crate::reference::normalize_reference_image`] admits any positive edge — so an unvalidated 8192
/// would be encoded rather than refused.
///
/// The refusal is [`candle_gen::gen_core::validate_reference_image_short_edge`]'s own, so the message
/// a `generate`-path caller sees is identical to the one `validate` produces.
fn reference_short_edge_for(req: &GenerationRequest) -> Result<i32> {
    candle_gen::gen_core::validate_reference_image_short_edge(MODEL_ID, req)
        .map_err(|e| CandleError::Msg(e.to_string()))?;
    Ok(candle_gen::gen_core::effective_reference_image_short_edge(req) as i32)
}

fn record_h3_adapter_observations(loaded_adapter_count: usize) {
    // The job-local DiT folds these adapters, but no byte-bound installation receipt survives.
    candle_gen::execution::unobserved_adapters(
        loaded_adapter_count,
        "candle-gen-minimax-h3/src/model.rs",
    );
}

fn uses_continuity(req: &GenerationRequest) -> bool {
    req.extensions.h3.as_ref().is_some_and(|h3| {
        h3.continuity.is_some()
            || h3
                .protection
                .as_ref()
                .is_some_and(|protection| !protection.is_identity())
    })
}

/// The negative prompt of an active NAG request (SW-7522), encoded by the same conditioner pass as
/// the positive caption so a staged render maps the 66 GB conditioner once. It is encoded alone, as
/// a text caption: the positive caption's vision rows, if any, are shared by both branches
/// ([`gen_core_h3::h3_image_nag::NegativeEdit::ReuseVision`]).
#[derive(Clone, Copy)]
struct NegativePrompt<'a> {
    prompt: &'a str,
    cancel: &'a gen_core::CancelFlag,
}

impl<'a> NegativePrompt<'a> {
    fn of(nag: Option<&'a gen_core::NagConfig>, cancel: &'a gen_core::CancelFlag) -> Option<Self> {
        nag.map(|nag| Self {
            prompt: &nag.negative_prompt,
            cancel,
        })
    }

    fn tokenize(
        self,
        tok: &MiniMaxH3Tokenizer,
        device: &candle_gen::candle_core::Device,
    ) -> Result<NegativeIds<'a>> {
        let (ids, mask) = tok.encode_prompt(self.prompt, device)?;
        Ok(NegativeIds {
            ids,
            mask,
            cancel: self.cancel,
        })
    }
}

/// A [`NegativePrompt`]'s token ids.
struct NegativeIds<'a> {
    ids: candle_gen::candle_core::Tensor,
    mask: candle_gen::candle_core::Tensor,
    cancel: &'a gen_core::CancelFlag,
}

/// The negative caption's context, after the positive one in the same conditioner scope.
fn encode_negative(
    te: &MiniMaxH3TextEncoder,
    negative: Option<NegativeIds<'_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Option<candle_gen::candle_core::Tensor>> {
    let Some(negative) = negative else {
        return Ok(None);
    };
    if negative.cancel.is_cancelled() {
        return Err(CandleError::Canceled);
    }
    conditioner_forward(te, &negative.ids, &negative.mask, None, on_progress).map(Some)
}

/// The DiT's negative caption: the positive caption's vision prefix (shared, `0` rows for a text
/// presentation), then the negative prompt's own text rows.
fn negative_text(
    positive: &candle_gen::candle_core::Tensor,
    positive_tags: &[u32],
    negative: Option<candle_gen::candle_core::Tensor>,
) -> Result<Option<crate::dit::NegativeText>> {
    negative
        .map(|own| {
            let own_tags = vec![crate::denoise::TEXT_TAG; own.dim(1)?];
            crate::dit::NegativeText::after_shared(
                (positive, positive_tags),
                gen_core_h3::h3_image_nag::vision_prefix_rows(positive_tags),
                own,
                &own_tags,
            )
        })
        .transpose()
}

fn validate_scene_attention_layers(blocks: &[usize], layers: usize) -> gen_core::Result<()> {
    if blocks.iter().any(|&block| block >= layers) {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: a scene attention block exceeds the selected checkpoint's {layers} layers"
        )));
    }
    Ok(())
}

fn commit_continuity(
    req: &GenerationRequest,
    publication: Option<gen_core_h3::h3_continuity::H3CarryPublication>,
) -> gen_core::Result<()> {
    if let Some(publication) = publication {
        if req.cancel.is_cancelled() {
            return Err(gen_core::Error::Canceled);
        }
        publication.commit();
    }
    Ok(())
}

impl MiniMaxH3 {
    fn report_for_output(
        &self,
        req: &GenerationRequest,
        output: GenerationOutput,
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let mut report = gen_core::GenerationReport::from_output(output);
        report.family_report = Some(gen_core::FamilyExecutionReport::Veda(Box::new(
            self.veda_report.borrow().clone(),
        )));
        report.nag = self
            .descriptor
            .capabilities
            .resolve_nag(req)?
            .map(|nag| nag.execution_report(req.steps.unwrap_or(DEFAULT_STEPS)));
        Ok(report)
    }

    fn validate_video_request(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<crate::continuity::RenderContinuity>> {
        self.validate_video_request_mode(req, false)
    }

    fn validate_video_request_mode(
        &self,
        req: &GenerationRequest,
        window: bool,
    ) -> gen_core::Result<Option<crate::continuity::RenderContinuity>> {
        if let Some(veda) = req.extensions.h3.as_ref().and_then(|h3| h3.veda.as_ref()) {
            veda.validate(50, req.steps.unwrap_or(DEFAULT_STEPS) as usize)
                .map_err(candle_gen::gen_core::Error::Msg)?;
        }
        self.descriptor
            .capabilities
            .validate_request(MODEL_ID, req)?;
        // SW-7522: NAG runs the dense shared attention; Veda's sparse kernels have no NAG branch.
        let active_nag = self.descriptor.capabilities.resolve_nag(req)?.is_some();
        gen_core_h3::h3_image_nag::refuse_video_nag_with_veda(MODEL_ID, req, active_nag)?;
        gen_core_h3::h3_image_nag::refuse_video_nag_with_selective_protection(
            MODEL_ID, req, active_nag,
        )?;
        if req.prompt.trim().is_empty() {
            return Err(candle_gen::gen_core::Error::Msg(format!(
                "{MODEL_ID}: prompt must not be empty"
            )));
        }
        // **The `ref2va` reference gate, at the engine boundary** (sc-17157). Every cap — 9 images,
        // 3 clips, 3 audio, 12 combined — plus the audio-is-never-alone rule and the
        // both-tasks-at-once refusal, all before a single weight is read.
        //
        // Enforced here and not only at the API for the reason the whole epic exists: a pipeline
        // handed conditioning it cannot consume does not fail, it renders a plausible clip that
        // silently ignored the thirteenth reference. `Ref2VaReferences` is constructible only
        // through its validating constructor, so the render path cannot reach a reference list
        // that skipped this.
        //
        // This is also where the task's OWN checkpoint is required to be present: `ref2va` needs
        // `transformer_ref/`, and this runs before a single weight is read. See
        // [`task_component_dirs`] for why that is not a `load`-time check.
        let (task, references, resolution) = self.resolve_task_with_resolution(req)?;

        // sc-19571 — the conditioning-strength refusal runs at the request boundary, not deep
        // inside a render that has already mapped the text encoder.
        reject_keyframe_strength(&req.keyframes())?;

        // sc-23402 — the reference-image short edge, refused here for the same reason: this is the
        // only gate that runs before any weight is read. Unconditional rather than ref2va-only, so
        // a value typed onto a request carrying no image reference is still caught.
        candle_gen::gen_core::validate_reference_image_short_edge(MODEL_ID, req)?;

        // **The area budget runs HERE, not only inside `generate`** (sc-17152).
        //
        // `Capabilities::max_size` is a per-edge bound and can never constrain a product, so it was
        // never the area gate — it only *looked* like one while it sat at 1344, because a square
        // inside the budget was arithmetically impossible above it. Raising it to
        // [`MAX_CANVAS_EDGE`] removes that accident, and without this call `1536 x 1536` (2.3x the
        // budget) would pass `validate` and be refused only once `request_geometry` ran, deep
        // inside a render that has already mapped the text encoder.
        //
        // The MLX provider has always run the gate at its validate boundary
        // (`mlx-gen-minimax-h3::model::validate_request`); this is the Candle lane converging on it
        // rather than a new rule. `request_geometry` is the same helper `generate` resolves
        // through, so the two cannot disagree about what is renderable.
        //
        // It runs *after* `resolve_task` so sc-17157's error ordering is unchanged — the task's own
        // checkpoint is still reported before any geometry-dependent refusal — and the resolved
        // geometry is reused by the clip-length floor below rather than resolved a second time.
        let geometry = self.request_geometry(req)?;

        // **The clip-length floor, on the same side of the boundary as everything else** (sc-17157).
        //
        // `MIN_REFERENCE_CLIP_FRAMES` was enforced only inside `normalize_reference_clip`, whose
        // sole production caller is `generate_composed`. So `validate` ADMITTED a short clip that
        // `generate` then refused — precisely the late failure this method exists to prevent, and
        // one the crate's own tests had frozen in place by building 4-frame clips and asserting
        // they validate.
        //
        // # Why here and not in `resolve_task`
        //
        // The surviving frame count depends on the request's `num_frames`, so the check needs the
        // geometry. Putting it in `resolve_task` would mean calling `request_geometry` there, and
        // `resolve_task` is reached from `generate_impl` too — geometry would be resolved twice per
        // render, and a t2va/fl2va request carrying no clip at all would start failing INSIDE task
        // selection on an error that has nothing to do with which checkpoint it needs.
        //
        // `validate` is where request admission already lives, and the "single decision point"
        // property `resolve_task` is documented for is about the CHECKPOINT, which is untouched.
        // The reference caps — 9 images, 3 clips, 12 total, audio-never-alone — are likewise
        // enforced outside `resolve_task`, in `Ref2VaReferences::new`. So this follows the crate's
        // existing shape rather than departing from it, and error ordering stays legible: the
        // task's own checkpoint first, then the geometry-dependent admission.
        if let Some(references) = references {
            for r in references.as_slice() {
                if let Ref2VaReference::Video(v) = r {
                    crate::reference::normalized_clip_frame_count(
                        v.frames.len(),
                        v.fps,
                        geometry.joint.num_frames,
                        MINIMAX_H3_FPS,
                    )?;
                }
            }
        }
        // SW-6060: every guide clip must fit the resolved clip and its overlap trim must be legal.
        let guides = gen_core_h3::h3_task::plan_guides(
            &gen_core_h3::h3_task::request_guides(&req.conditioning),
            geometry.joint.num_frames,
        )?;
        gen_core_h3::h3_task::output_trim(&guides, geometry.joint.num_frames)?;
        let build_plan = if window {
            crate::drivers::render_window_plan_for_request_geometry
        } else {
            crate::drivers::render_video_plan_for_request_geometry
        };
        let render_plan = build_plan(
            req,
            geometry.width,
            geometry.height,
            geometry.joint.num_frames as u32,
        )?;
        if !uses_continuity(req) {
            return Ok(None);
        }
        let cfg = self.task_dit_config(task)?;
        if cfg.in_channels != crate::config::LATENT_CHANNELS
            || cfg.audio_in_channels != crate::audio_config::AUDIO_LATENT_CHANNELS
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: checkpoint video and audio latent widths are incompatible with native continuity"
            )));
        }
        let [pt, ph, pw] = cfg.patch_size;
        let g = geometry.joint;
        if pt != 1 || ph == 0 || pw == 0 || g.latent_height % ph != 0 || g.latent_width % pw != 0 {
            return Err(gen_core::Error::Msg(format!(
                "{MODEL_ID}: continuity requires a unit temporal patch and a canvas divisible by the selected checkpoint's spatial patch"
            )));
        }
        let carry_geometry = gen_core::h3_continuity::H3CarryGeometry {
            width: geometry.width,
            height: geometry.height,
            frames: g.num_frames,
            video_rows_per_latent: (g.latent_height / ph) * (g.latent_width / pw),
            video_features: crate::config::LATENT_CHANNELS * ph * pw,
            audio_channels: AUDIO_OUTPUT_CHANNELS as usize,
            audio_features: crate::audio_config::AUDIO_LATENT_CHANNELS,
        };
        let mut seal = None;
        let plan = gen_core_h3::h3_continuity::prepare_with_weights(
            req,
            &carry_geometry,
            resolution.checkpoint,
            || {
                let weights = self.continuity_weights_seal(task)?;
                let digest = weights.digest();
                seal = Some(weights);
                Ok(digest)
            },
        )?;
        let device_bytes = render_plan
            .continuity_memory_allowance()
            .map_or(0, |memory| memory.device_bytes);
        let Some(plan) = plan else {
            return Ok(None);
        };
        if let Some(protection) = plan.protection() {
            validate_scene_attention_layers(protection.attention_blocks(), cfg.num_layers)?;
        }
        let weights = seal.ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{MODEL_ID}: continuity state has no verified weight sources"
            ))
        })?;
        Ok(Some(crate::continuity::RenderContinuity::new(
            plan,
            weights,
            device_bytes,
        )))
    }
}

impl Generator for MiniMaxH3 {
    /// The warm set a resident request left on the device, credited per held component at the
    /// bytes the request that kept it priced it at (a held VAE at its decode half). `None` when
    /// nothing is held, or while a render holds the set (no credit is the safe answer).
    fn retained_weight_bytes(&self) -> Option<u64> {
        let warm = match self.warm.try_lock() {
            Ok(warm) => warm,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        let held = warm.held_bytes();
        (held > 0).then_some(held)
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        self.validate_video_request(req).map(|_| ())
    }

    fn request_workspace_bound(
        &self,
        req: &GenerationRequest,
    ) -> candle_gen::gen_core::Result<Option<candle_gen::gen_core::RequestWorkspaceBound>> {
        let veda_req = candle_gen::gen_core::veda::workspace::Request::from(req);
        Ok(
            crate::memory_strategy::veda_workspace_bound_for_contract(veda_req, &self.contract)?
                .map(candle_gen::gen_core::RequestWorkspaceBound::SparseAttention),
        )
    }

    /// SW-7522: the NAG bytes the caller adds, and no more. With native allocation facts the H3 row
    /// bound every native pricer reads already packs the negative caption and the NAG workspace
    /// rows, so this is `Some(0)`; without them the whole clip law is reported. See
    /// [`gen_core_h3::h3_image_nag::video_request_nag_workspace_bytes`].
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> candle_gen::gen_core::Result<Option<u64>> {
        gen_core_h3::h3_image_nag::video_request_nag_workspace_bytes(
            &self.descriptor.capabilities,
            req,
            self.contract
                .phase_facts
                .as_ref()
                .is_some_and(|facts| facts.native_quant.is_some()),
        )
    }

    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        Some(&self.contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &candle_gen::gen_core::MemoryRunContext,
    ) -> candle_gen::gen_core::MemorySafetyDecision {
        let bits = match crate::tier::MiniMaxH3TierPaths::staged_bits(&self.tiers.dit_dir) {
            Ok(bits) => bits,
            Err(error) => return candle_gen::gen_core::MemorySafetyDecision::rejected(error),
        };
        let quant = match bits {
            None => None,
            Some(4) => Some(Quant::Q4),
            Some(8) => Some(Quant::Q8),
            _ => {
                return candle_gen::gen_core::MemorySafetyDecision::rejected(
                    "unsupported H3 artifact tier",
                )
            }
        };
        crate::memory_strategy::safety_check_loaded_tier(
            &self.contract,
            context,
            candle_gen::gen_core::MemoryNumericTier {
                precision: Precision::Bf16,
                quant,
                component_precision_floors: &[],
            },
        )
    }

    fn prepare_memory_execution(
        &self,
        request: &GenerationRequest,
        context: &candle_gen::gen_core::MemoryRunContext,
        _plan: Option<&candle_gen::gen_core::RenderPlan>,
    ) -> candle_gen::gen_core::Result<Option<candle_gen::gen_core::MemoryRunHandle<'_>>> {
        let mut admitted = context.clone();
        if uses_continuity(request) {
            if let Some(carry) = self.validate_video_request(request)? {
                admitted.predicted_peak_bytes = gen_core::checked_byte_total(
                    MODEL_ID,
                    "continuity workspace",
                    [admitted.predicted_peak_bytes, carry.device_bytes],
                )?;
            }
        }
        candle_gen::request_scope::admit(self.memory_strategy_safety_check(&admitted))?;
        crate::memory_strategy::prepare_execution(
            &self.contract,
            self.device.clone(),
            &admitted,
            Some(request),
        )
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        _observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        if let Some(execution) = execution {
            execution.validate_admitted_request(req)?;
        }
        self.generate_with_execution_report(req, on_progress)
    }

    fn supports_video_windows(&self) -> bool {
        true
    }

    fn generate_video_windows(
        &self,
        request: &GenerationRequest,
        job: &gen_core::video_windows::VideoWindowRequest,
        sink: &mut dyn gen_core::video_windows::VideoWindowSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::video_windows::VideoWindowRun> {
        self.render_windows(request, job, sink, on_progress)
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        let (output, publication) = self.generate_impl(req, on_progress)?;
        let report = self.report_for_output(req, output)?;
        commit_continuity(req, publication)?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut publication = None;
        let completed = candle_gen::execution::capture_generation(
            self.descriptor(),
            req,
            on_progress,
            |on_progress| {
                record_h3_adapter_observations(self.adapters.len());
                let (output, staged) = self.generate_impl(req, on_progress)?;
                publication = staged;
                self.report_for_output(req, output)
            },
        )?;
        commit_continuity(req, publication)?;
        Ok(completed)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<GenerationOutput> {
        let (output, publication) = self.generate_impl(req, on_progress)?;
        commit_continuity(req, publication)?;
        Ok(output)
    }
}

/// Registry entry point.
///
/// # The load-time refusals, and why the descriptor flags cannot stand in for them
///
/// [`descriptor`] advertises LoRA/LoKr and the supported quant tiers. **Those fields
/// are declarations that gen-core reads on no path.** `Capabilities::validate_request` gates the
/// conditioning allowlist (which is what actually default-denies `VideoClip` — **not** the `ref2va`
/// kinds, which [`descriptor`] advertises and `validate` admits since sc-17157 landed the port) but
/// never looks at those declarations, and `ProviderRegistryBuilder` does not inspect a `LoadSpec`
/// either — so the concrete installer and the checks below remain load-bearing.
///
/// `reject_unknown_components` does not cover this: it validates `spec.components`, a different
/// field from `spec.adapters` and `spec.quantize`.
///
/// Since sc-18728 `spec.adapters` is **read** rather than refused — see
/// [`MiniMaxH3::load_task_dit`] — so the checks here narrowed to the two adapter-shaped knobs this
/// lane still cannot honor: `pass_scales` (LTX's two-stage schedule) and `moe_expert` (Wan's
/// dual-expert selector). Each is a field a caller can set on an
/// otherwise-valid LoRA, and each would otherwise be dropped without a word.
///
/// This is the `candle-gen-mochi` idiom — refuse at the registry entry point, which returns
/// `gen_core::Result` and can therefore carry the contract-load-bearing
/// [`candle_gen::gen_core::Error::Unsupported`] that `CandleError` has no variant for.
///
/// # Every other `LoadSpec` slot is decided too
///
/// The checks below were the ones this crate shipped first, but "declared and unenforced" is a
/// *class*, not two instances. `reject_unread_slots` closes the rest of it, and the three slots
/// that are **not** refused are each accounted for there rather than left to inference.
pub fn load(spec: &LoadSpec) -> candle_gen::gen_core::Result<Box<dyn Generator>> {
    for a in &spec.adapters {
        // `pass_scales` is LTX's per-distilled-stage knob and `moe_expert` is Wan's dual-expert
        // selector. This checkpoint has one denoise pass and one expert, so either is a knob that
        // would be silently discarded — the exact class `reject_unread_slots` exists to close, one
        // field deeper.
        if a.pass_scales.is_some() {
            return Err(candle_gen::gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: adapter {} sets `pass_scales`, which only LTX's two-stage denoise \
                 reads. MiniMax-H3 runs ONE forward per step, so a per-pass schedule has nowhere \
                 to apply and would be silently dropped.",
                a.path.display()
            )));
        }
        if a.moe_expert.is_some() {
            return Err(candle_gen::gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: adapter {} names a MoE expert, which only the Wan2.2 A14B dual-expert \
                 denoiser reads. This checkpoint is single-stream, so the selection would be \
                 silently dropped.",
                a.path.display()
            )));
        }
    }
    // `spec.quantize` is no longer refused wholesale (sc-20267): `Q4` and `Q8` are served by
    // `crate::tier` + `crate::quant`. What survives is the ONE tier this family does not publish —
    // `requested_tier` refuses `Nvfp4` by name, and it is run *here* as well as inside
    // `MiniMaxH3::load` because this is the boundary that carries the typed `Error::Unsupported`.
    requested_tier(spec)?;
    reject_unread_slots(spec)?;
    // **The adapter-file probe** (sc-18650), which refuses any configured adapter that cannot be
    // sized — absent ones included, because the contract is cached here while the factors are
    // installed per render in `MiniMaxH3::load_task_dit`, so an exact 0 at this instant is not an
    // exact 0 for the render. `MiniMaxH3::load` runs it too, inside `contract_for` — this call is
    // here for the same reason `requested_tier` is: that path returns `CandleError`, which has no
    // `Unsupported` variant, so the refusal reaches a registry caller as an opaque `Msg` unless the
    // typed check also runs at this boundary. It costs one `stat` per adapter.
    //
    // It is deliberately **after** the two foreign-knob refusals above, so those unread settings
    // retain their specific diagnostics before the shared adapter-file sizing probe runs.
    crate::memory_strategy::adapter_overlay_bytes(spec)?;
    Ok(Box::new(MiniMaxH3::load(spec)?))
}

/// **Refuse every `LoadSpec` slot this provider does not read**, naming the ones the caller set.
///
/// The same defect class as the `adapters` / `quantize` checks above, one field over. A caller that
/// stages a ControlNet, an IP-Adapter, a PiD decoder, a face-ID bundle or an external text-encoder
/// snapshot for this model gets weights that **nothing in this crate ever opens** — grep `src/` and
/// `tests/` for any of these fields and the only hits are this function and the guard that proves
/// it. Silently discarding them is precisely what this provider was already caught doing with
/// `spec.adapters`.
///
/// This is the `candle-gen-flux2` accumulate-and-name idiom (`edit_provider.rs`), which reports
/// *every* offending slot in one message rather than only the first: a caller fixing them one round
/// trip at a time is a worse contract than one that lists them. The refusal is
/// `Error::Unsupported`, matching the sibling refusals in `candle-gen-mochi`, `candle-gen-wan` and
/// `candle-gen-ltx` for `control` / `extra_controls` / `ip_adapter`.
///
/// # The three slots that are deliberately NOT here
///
/// * **`spec.components`** — already refused, by `reject_unknown_components` inside
///   [`MiniMaxH3::load`], against this model's (empty) `required_components`.
/// * **`spec.offload_policy`** — deliberately *overridden*, not ignored: [`OFFLOAD_POLICY`] wins and
///   [`MiniMaxH3::offload_policy`] reports the enforced value, so the override is observable rather
///   than silent. Refusing a `Resident` request would break every caller that never asked for
///   staging; see the module docs.
/// * **`spec.load_shape`** — read by the metadata-only factory and retained for request-time
///   streaming. Deferred loads validate source migration support before materialization;
///   the request chooses whether the prepared host stack executes under a window.
fn reject_unread_slots(spec: &LoadSpec) -> candle_gen::gen_core::Result<()> {
    reject_unread_slots_for(spec, MODEL_ID)
}

/// [`reject_unread_slots`] under another engine id of this crate — MiniMax-H3-Image (SW-7091)
/// reads none of these slots either.
pub(crate) fn reject_unread_slots_for(
    spec: &LoadSpec,
    model_id: &str,
) -> candle_gen::gen_core::Result<()> {
    let mut unread: Vec<&str> = Vec::new();
    if spec.control.is_some() {
        unread.push("control");
    }
    if !spec.extra_controls.is_empty() {
        unread.push("extra_controls");
    }
    if spec.ip_adapter.is_some() {
        unread.push("ip_adapter");
    }
    if spec.pid.is_some() {
        unread.push("pid");
    }
    if spec.identity.is_some() {
        unread.push("identity");
    }
    if spec.text_encoder.is_some() {
        unread.push("text_encoder");
    }
    // `Precision::Bf16` is gen-core's "no override" sentinel, not a literal request, so only `Fp32`
    // is an ask. This provider hardcodes `DType::BF16` to match the published checkpoint's block
    // store; gen-core's own field docs say a provider that has not wired the override "rejects it
    // at `load`", which is what this is.
    if spec.precision != Precision::Bf16 {
        unread.push("precision");
    }
    if unread.is_empty() {
        return Ok(());
    }
    Err(candle_gen::gen_core::Error::Unsupported(format!(
        "{model_id}: the candle lane reads none of these LoadSpec slots — {}. No code in this \
         crate opens them, so honoring the load would render as though they were never set. \
         `control`/`extra_controls`/`ip_adapter` need the conditioning branches this lane has not \
         ported; `pid` and `identity` have no seam in this latent space; `text_encoder` is \
         co-located under the snapshot root and is not relocatable here; `precision` is pinned to \
         the checkpoint's bf16 block store. Drop the slot or pick a model that reads it.",
        unread.join(", ")
    )))
}

candle_gen::register_generators! {
    pub const REGISTRATION = descriptor => load
}

#[cfg(test)]
mod tests {
    use crate::pipeline::PATCH_SIZE;

    /// sc-26691: the logged breakdown partitions the packed sequence exactly — every row is text,
    /// condition video, generated video, reference audio or generated audio — and separates the
    /// vision-tower rows of the text stream and the conditioning rows from the denoised ones.
    #[test]
    fn the_packed_breakdown_partitions_the_sequence() {
        use super::PackedBreakdown;
        use crate::denoise::{JointGeometry, PackedLayout, TEXT_TAG};
        use candle_gen::candle_core::Device;
        let dev = Device::Cpu;
        let geometry = JointGeometry::new(5, 2, 2).unwrap();
        // fl2va with a first-frame anchor and two vision-tagged rows inside the text stream.
        let tags = [TEXT_TAG, TEXT_TAG + 1, TEXT_TAG + 1, TEXT_TAG, TEXT_TAG];
        let layout = PackedLayout::build(
            geometry,
            [1, 2, 2],
            &tags,
            1,
            &[crate::dit::positions::KeyframeAnchor::First],
            &dev,
        )
        .unwrap();
        let b = PackedBreakdown::of(&layout, &tags);
        assert_eq!(b.text, 5);
        assert_eq!(b.text_vision, 2);
        assert!(b.condition_video > 0, "{b:?}");
        assert_eq!(b.reference_audio, 0);
        assert_eq!(
            b.text + b.condition_video + b.video + b.reference_audio + b.audio,
            b.seq_len,
            "{b:?}"
        );
        // t2va: nothing is conditioning.
        let plain = PackedLayout::build(geometry, [1, 2, 2], &[TEXT_TAG; 5], 1, &[], &dev).unwrap();
        let b = PackedBreakdown::of(&plain, &[TEXT_TAG; 5]);
        assert_eq!(
            (b.text_vision, b.condition_video, b.reference_audio),
            (0, 0, 0)
        );
        assert_eq!(b.text + b.video + b.audio, b.seq_len, "{b:?}");
    }
    /// Complements the real header/packing math tests: a stock literal at the render call site
    /// must not survive merely because a helper can express the selected geometry.
    #[test]
    fn render_wires_selected_patch_and_actual_reference_channels_before_conditioning() {
        let src = include_str!("model.rs")
            .split("\n#[cfg(test)]\n")
            .next()
            .unwrap();
        assert!(
            !src.contains("PATCH_SIZE"),
            "render conditioning cannot use the stock patch constant"
        );
        let compact: String = src.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(
            compact
                .matches("letpatch=self.task_dit_config(task)?.patch_size;")
                .count(),
            2
        );
        // SW-6060: the composed body encodes every anchor and native reference through one
        // visual encoder closure, at the selected patch.
        assert_eq!(
            compact
                .matches(
                    "keyframe_condition_rows(&c,patch,&KeyframeNoise::Seeded,index,&self.device)"
                )
                .count(),
            1
        );
        // SW-6059: the fl2va keyframes and the composed anchors, references and RefMods build
        // blurred rows exactly when the request carries a step curve, and both renders wrap the DiT
        // in it.
        assert!(compact.contains("build_condition_rows_with_blur(&vae,&pixels,&anchors,patch,&crate::conditioning::KeyframeNoise::Seeded,&self.device,step_curve.is_some(),)"));
        assert_eq!(
            compact
                .matches("letstep_curve=gen_core_h3::h3_refmod::request_step_curve(req);")
                .count(),
            2
        );
        assert!(compact.contains("letblur=step_curve.is_some();"));
        assert!(compact.contains(
            "letblurred=ifblur{Some(crate::step_curve::blurred_condition_rows(&c,patch,&KeyframeNoise::Seeded,index,&self.device,)?)}"
        ));
        assert!(compact.contains("refmod_condition_rows_with_blur(refmods,patch,self.dtype,&KeyframeNoise::Seeded,noise_index+normalized.len(),&self.device,blur,)"));
        assert_eq!(
            compact
                .matches("crate::step_curve::StepCurveVelocity::new(&mutmodel,curved);")
                .count(),
            2
        );
        assert_eq!(
            compact
                .matches("render_latents_with_continuity(&mutcurved,")
                .count(),
            2
        );
        assert!(compact.contains("reference_audio_channels.push(t.dims()[0]);"));
        assert!(compact.contains("composed_layout(geometry,&text_tags,&anchor_geometries,&geometries,&reference_audio_channels,patch"));
    }

    #[test]
    fn selected_task_patch_header_is_resolved_without_tensor_payloads() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().join("tier/transformer");
        let reference = base.with_file_name("transformer_ref");
        std::fs::create_dir_all(&base).unwrap();
        std::fs::create_dir_all(&reference).unwrap();
        let root = staged_root_with_reference(&tmp);
        let mut model = MiniMaxH3::load(&LoadSpec::new(WeightsSource::Dir(root))).unwrap();
        model.tiers.dit_dir = base.clone();
        model.tiers.reference_dit_dir = reference.clone();
        let stock = r#"{"num_attention_heads":56,"attention_head_dim":128,"hidden_size":5376,"num_layers":50,"num_refiner_layers":2,"ffn_dim":14336,"in_channels":24,"audio_in_channels":32,"patch_size":[1,2,2],"text_dim":5120,"freq_dim":256,"time_embed_hidden_dim":5376,"time_embed_dim":2688,"rope_freq_dim":16,"rope_theta":10000.0,"norm_eps":0.00001,"qk_norm_eps":0.00001,"final_norm_eps":0.00001}"#;
        std::fs::write(base.join("config.json"), stock).unwrap();
        std::fs::write(
            reference.join("config.json"),
            stock.replace("[1,2,2]", "[1,1,1]"),
        )
        .unwrap();
        // These selected tier directories have no shards: any accidental DiT load fails.
        assert_eq!(
            model
                .task_dit_config(MiniMaxH3Task::T2va)
                .unwrap()
                .patch_size,
            [1, 2, 2]
        );
        assert_eq!(
            model
                .task_dit_config(MiniMaxH3Task::Fl2va)
                .unwrap()
                .patch_size,
            [1, 2, 2]
        );
        assert_eq!(
            model
                .task_dit_config(MiniMaxH3Task::Ref2va)
                .unwrap()
                .patch_size,
            [1, 1, 1]
        );
        std::fs::write(
            base.join("config.json"),
            stock.replace("[1,2,2]", "[1,1,1]"),
        )
        .unwrap();
        assert_eq!(
            model
                .task_dit_config(MiniMaxH3Task::Fl2va)
                .unwrap()
                .patch_size,
            [1, 1, 1]
        );
        std::fs::remove_file(base.join("config.json")).unwrap();
        let error = model
            .task_dit_config(MiniMaxH3Task::T2va)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("no task config")
                && error.contains("transformer")
                && error.contains("reimport")
                && error.contains("select a partition"),
            "{error}"
        );
        assert!(
            error.contains(base.join("config.json").to_str().unwrap()),
            "{error}"
        );
        assert_eq!(
            model
                .task_dit_config(MiniMaxH3Task::Ref2va)
                .unwrap()
                .patch_size,
            [1, 1, 1]
        );
    }

    #[test]
    fn sparse_requests_preserve_native_task_tier_and_adapter_staging() {
        use candle_gen::gen_core::{AdapterKind, VedaRequest};
        for (bits, quant, expected) in [
            (None, None, None),
            (Some(4), Some(Quant::Q4), Some(crate::tier::Tier::Q4)),
            (Some(8), Some(Quant::Q8), Some(crate::tier::Tier::Q8)),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let root = staged_root_with_reference(&tmp);
            stage_component(&root, "FL2VA");
            stage_component_at(&root.join(BASE_DIT_PARTITION), bits);
            stage_component_at(&root.join(REFERENCE_DIT_PARTITION), bits);
            let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
            spec.quantize = quant;
            let missing = tmp.path().join("missing-predictor.safetensors");
            spec.components.insert(
                crate::veda::COMPONENT.into(),
                WeightsSource::File(missing.clone()),
            );
            let turbo = tmp.path().join("turbo.safetensors");
            let style = tmp.path().join("style.safetensors");
            std::fs::write(&turbo, [0u8; 8]).unwrap();
            std::fs::write(&style, [0u8; 8]).unwrap();
            spec.adapters = vec![
                adapter_spec(turbo, AdapterKind::Lora, None, None),
                adapter_spec(style, AdapterKind::Lora, None, None),
            ];
            load(&spec).expect("native registry accepts optional sparse staging at every tier");
            let model = MiniMaxH3::load(&spec).unwrap();
            assert_eq!(model.requested_tier(), expected);
            assert_eq!(model.veda_component.as_ref(), Some(&missing));
            assert_eq!(model.dtype, DType::BF16);
            assert_eq!(model.adapters.len(), spec.adapters.len());
            for (actual, expected) in model.adapters.iter().zip(&spec.adapters) {
                assert_eq!(actual.path, expected.path);
                assert_eq!(actual.kind, expected.kind);
                assert_eq!(actual.scale, expected.scale);
                assert_eq!(actual.pass_scales, expected.pass_scales);
                assert_eq!(actual.moe_expert, expected.moe_expert);
            }
            let mut request = request(1344, 768);
            request.extensions.h3_mut().veda = Some(VedaRequest {
                enabled: true,
                ..Default::default()
            });
            model.validate(&request).unwrap();
            assert_eq!(model.resolve_task(&request).unwrap().0, MiniMaxH3Task::T2va);
            use candle_gen::gen_core::Conditioning;
            for indices in [vec![0], vec![123], vec![0, 123]] {
                request.conditioning = indices
                    .iter()
                    .map(|&frame_idx| Conditioning::Keyframe {
                        image: ref_image(64, 64),
                        frame_idx,
                        strength: 1.0,
                    })
                    .collect();
                model.validate(&request).unwrap();
                assert_eq!(
                    model.resolve_task(&request).unwrap().0,
                    MiniMaxH3Task::Fl2va
                );
                assert_eq!(
                    request
                        .keyframes()
                        .iter()
                        .map(|k| k.frame_idx)
                        .collect::<Vec<_>>(),
                    indices
                );
            }
            request.conditioning = vec![
                Conditioning::ReferenceVideo {
                    frames: vec![ref_image(64, 64); 30],
                    fps: 30.0,
                    audio: Some(ref_track()),
                },
                ref_conditioning(),
                Conditioning::ReferenceAudio {
                    audio: ref_track(),
                    strength: None,
                },
                ref_conditioning(),
            ];
            model.validate(&request).unwrap();
            let (task, references) = model.resolve_task(&request).unwrap();
            assert_eq!(task, MiniMaxH3Task::Ref2va);
            let refs = references.unwrap();
            use crate::reference::ReferenceKind::{Audio, Image as I, Video};
            assert_eq!(
                refs.as_slice().iter().map(|r| r.kind()).collect::<Vec<_>>(),
                [Video, I, Audio, I]
            );
            if let Ref2VaReference::Video(clip) = &refs.as_slice()[0] {
                assert_eq!(clip.frames.len(), 30);
                assert_eq!(clip.fps, 30.0);
                assert_eq!(clip.audio.as_ref().unwrap().samples, ref_track().samples);
            } else {
                panic!("reference clip order must be preserved");
            }
            assert_eq!(model.requested_tier(), expected);

            assert!(
                !missing.exists(),
                "offload/load must not fetch or require optional predictor"
            );
            assert_eq!(model.veda_report.borrow().predictor_load_attempts, 0);
        }
    }

    #[test]
    fn malformed_veda_controls_fail_at_native_request_boundary() {
        let generator = validator();
        for enabled in [false, true] {
            for bad in [
                candle_gen::gen_core::VedaBudget::KeyTiles(0),
                candle_gen::gen_core::VedaBudget::SparsityPercent(f64::NAN),
                candle_gen::gen_core::VedaBudget::SparsityPercent(100.0),
            ] {
                let mut request = request(1344, 768);
                request.extensions.h3_mut().veda = Some(candle_gen::gen_core::VedaRequest {
                    enabled,
                    generated: bad,
                    ..Default::default()
                });
                let error = generator.validate(&request).unwrap_err().to_string();
                assert!(error.contains("generated: Veda"), "{error}");
            }
            for steps in [4, 8, 50] {
                let mut request = request(1344, 768);
                request.steps = Some(steps);
                request.extensions.h3_mut().veda = Some(candle_gen::gen_core::VedaRequest {
                    enabled,
                    full_attention_steps: vec![steps as usize],
                    ..Default::default()
                });
                let error = generator.validate(&request).unwrap_err().to_string();
                assert!(error.contains("zero-based index"), "{error}");
                request
                    .extensions
                    .h3_mut()
                    .veda
                    .as_mut()
                    .unwrap()
                    .full_attention_steps = vec![steps as usize - 1];
                request
                    .extensions
                    .h3_mut()
                    .veda
                    .as_mut()
                    .unwrap()
                    .full_attention_layers = vec![50];
                assert!(generator
                    .validate(&request)
                    .unwrap_err()
                    .to_string()
                    .contains("full_attention_layers"));
                request
                    .extensions
                    .h3_mut()
                    .veda
                    .as_mut()
                    .unwrap()
                    .full_attention_layers = vec![49];
                generator.validate(&request).unwrap();
            }
        }
    }

    /// Every component directory a flat (untiered) snapshot must carry — the four
    /// [`MiniMaxH3::load`] ends up requiring when nothing is staged, since an unstaged tier resolves
    /// to `root/transformer` and `root/text_encoder`.
    ///
    /// The **flat-layout** statement of the requirement: what a snapshot must hold to load with no
    /// component overrides, which is what the load-refusal tests drive and what the staging helpers
    /// build. Production iterates [`TIER_AGNOSTIC_COMPONENT_DIRS`] plus the two *resolved* tier dirs
    /// instead, so a staged tier is never held to the root.
    ///
    /// Declared **inside** this module rather than at file scope with a `#[cfg(test)]` attribute:
    /// `production_source` splits model.rs at the first `\n#[cfg(test)]\n`, so a file-scope one would
    /// truncate every source-scan guard in this module to the code above it — which is exactly what
    /// `body_of` caught when it was written that way.
    const REQUIRED_COMPONENT_DIRS: [&str; 4] = [
        crate::tier::TEXT_ENCODER_COMPONENT,
        BASE_DIT_PARTITION,
        "vae",
        "audio_vae",
    ];

    use super::*;

    struct AdapterReportFixture(ModelDescriptor);

    impl Generator for AdapterReportFixture {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }

        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            candle_gen::execution::rng_scheme("adapter-report-fixture");
            candle_gen::execution::draw("initial_noise", 7, 0);
            candle_gen::execution::without_schedule("fixture", "single-step", "flow");
            candle_gen::execution::policy("decoder", serde_json::json!("fixture"));
            candle_gen::execution::runtime(&Device::Cpu, DType::F32);
            Ok(GenerationOutput::Video {
                frames: vec![Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                }],
                fps: 1,
                audio: None,
            })
        }
    }

    #[test]
    fn h3_report_refuses_loaded_adapters_without_receipt_but_allows_clean_attempt() {
        use candle_gen::gen_core::generator::ExecutionIdentity;

        let fixture = AdapterReportFixture(descriptor());
        let req = GenerationRequest::default();
        let clean = candle_gen::execution::capture_with(&fixture, &req, &mut |_| {}, || {
            record_h3_adapter_observations(0);
        })
        .unwrap();
        assert!(matches!(
            clean.execution,
            ExecutionIdentity::Resolved { .. }
        ));
        let adapted = candle_gen::execution::capture_with(&fixture, &req, &mut |_| {}, || {
            record_h3_adapter_observations(2);
        })
        .unwrap();
        let ExecutionIdentity::Unavailable { reason } = adapted.execution else {
            panic!("loaded adapters need an applied-stack receipt")
        };
        assert!(reason
            .missing_facts
            .iter()
            .any(|fact| fact.contains("selected adapter count 2")));
    }

    /// **The offload policy is forced, not echoed** — the tripwire the measured `vramGbByTier`
    /// depends on.
    ///
    /// `OffloadPolicy` is advisory in gen-core, so the plausible regression is a `load` that reads
    /// `spec.offload_policy` "like every other provider does". That would leave the manifest number
    /// admitting a card against a sequential peak while the render ran resident — a ~3.5x
    /// under-estimate that fails as an OOM in the middle of a 20-minute render, not at admission.
    ///
    /// Asserting `Sequential` alone would be a false green (it is also the value a `Sequential`
    /// request would echo), so the load below asks for **`Resident`** and the assertion is that it
    /// did not get it.
    #[test]
    fn the_offload_policy_is_forced_sequential_even_when_resident_is_requested() {
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        let spec =
            LoadSpec::new(WeightsSource::Dir(root)).with_offload_policy(OffloadPolicy::Resident);
        assert_eq!(spec.offload_policy, OffloadPolicy::Resident);

        let model = MiniMaxH3::load(&spec).unwrap();
        assert_eq!(
            model.offload_policy(),
            OffloadPolicy::Sequential,
            "a Resident request must NOT be honored: the manifest's measured vramGbByTier is a \
             sequential-phase peak"
        );
        assert_eq!(OFFLOAD_POLICY, OffloadPolicy::Sequential);
        assert_ne!(model.offload_policy(), spec.offload_policy);
    }

    /// Every resolution SceneWorks advertises for `minimax_h3` and `minimax_h3_ref`.
    ///
    /// Copied from `config/manifests/builtin.models.jsonc` — both partitions declare this exact
    /// list, and it drives the resolution `<select>` in `apps/web/src/resolutionOverride.js`. A
    /// bucket the menu offers and the engine refuses is a submit error the user cannot avoid, so
    /// this list is the acceptance criterion rather than an illustration.
    const ADVERTISED_BUCKETS: [(u32, u32); 9] = [
        (1536, 672),
        (672, 1536),
        (1344, 768),
        (768, 1344),
        (1024, 768),
        (768, 1024),
        (768, 768),
        (576, 320),
        (320, 576),
    ];

    /// A generator over a staged-but-empty snapshot — enough to drive `validate`, which reads no
    /// weights.
    ///
    /// It stages through [`staged_root`] rather than bare `create_dir_all`: sc-19573's
    /// [`require_component`] refuses a component directory carrying no `.safetensors` shard, so a
    /// directory-only root no longer loads at all.
    pub(super) fn validator() -> MiniMaxH3 {
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        let model = MiniMaxH3::load(&LoadSpec::new(WeightsSource::Dir(root))).unwrap();
        // The tempdir may drop here: for the `t2va` requests this drives, `validate` touches no
        // filesystem — `task_component_dirs(T2va)` is empty — which is the point.
        model
    }

    /// SW-6059: RefMod composition through the **real provider render** — `Generator::generate`,
    /// request resolution, the warm decision, `generate_composed`, the step-curve wrapper, the
    /// prepared packed DiT and the scheduler — on one provider instance, with the committed tiny
    /// DiT and the fixture conditioner and decoders (`crate::render_fixture`). Sequential requests
    /// reproduce exactly regardless of what ran between them, and each composition control (step
    /// curve, retention) changes the render.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn refmod_composition_renders_through_the_provider_and_inherits_no_prior_state() {
        use candle_gen::gen_core::refmod::{
            RefModComposition, RefModCurveDirection, RefModCurveEnvelope, RefModCurveShape,
            RefModEntryOptions, RefModLatentTensor, RefModSourceDtype,
        };
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root_with_reference(&tmp);
        crate::render_fixture::write_partition_configs(&root);
        let mut generator = MiniMaxH3::load(&LoadSpec::new(WeightsSource::Dir(root))).unwrap();
        generator.fixture = true;
        generator.device = Device::Cpu;
        generator.dtype = DType::F32;
        let latent = |frames: usize, seed: f32| {
            RefModLatentTensor::new(
                [24, frames, 4, 4],
                (0..24 * frames * 16)
                    .map(|i| ((i as f32) * 0.041 + seed).sin() * 1.3)
                    .collect(),
                RefModSourceDtype::F16,
            )
            .unwrap()
        };
        let request = |seed: f32, composition: Option<RefModComposition>| {
            let mut r = GenerationRequest {
                prompt: "a portrait".into(),
                width: 256,
                height: 256,
                frames: Some(124),
                seed: Some(6059),
                steps: Some(3),
                conditioning: vec![
                    candle_gen::gen_core::Conditioning::RefModLatent {
                        latent: latent(2, seed),
                        strength: 0.8,
                        options: RefModEntryOptions {
                            copies: 2,
                            ..Default::default()
                        },
                    },
                    candle_gen::gen_core::Conditioning::RefModLatent {
                        latent: latent(1, seed + 0.5),
                        strength: 1.0,
                        options: Default::default(),
                    },
                ],
                ..Default::default()
            };
            r.extensions.h3_mut().refmods = composition;
            r
        };
        let render = |r: &GenerationRequest| -> Vec<u8> {
            let Ok(GenerationOutput::Video { frames, .. }) = generator.generate(r, &mut |_| {})
            else {
                panic!("a video render")
            };
            assert_eq!(frames.len(), 124);
            frames[0].pixels.clone()
        };
        let curved = RefModComposition {
            retention: 0.7,
            step_curve: Some(RefModCurveEnvelope {
                direction: RefModCurveDirection::Constant,
                shape: RefModCurveShape::Linear,
                value: 0.25,
            }),
            ..Default::default()
        };
        let a = request(0.0, Some(curved.clone()));
        let first = render(&a);
        // Other compositions in between: no curve, other RefMods, other retention.
        let plain = render(&request(0.0, None));
        let other = render(&request(2.0, Some(curved.clone())));
        let retained = render(&request(
            0.0,
            Some(RefModComposition {
                retention: 0.2,
                ..curved.clone()
            }),
        ));
        let again = render(&a);
        assert_eq!(first, again, "a warm provider carries no composition state");
        assert_ne!(first, plain, "the step curve changes the render");
        assert_ne!(first, other, "the RefMods change the render");
        assert_ne!(first, retained, "retention changes the render");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::refmod_composition_renders_through_the_provider_and_inherits_no_prior_state");
    }

    /// SW-6060 provider-render helpers: the fixture generator (committed tiny DiT, fixture
    /// conditioner, VAE/audio encoders and decoders — `crate::render_fixture`) and deterministic
    /// media. The Candle twins of the MLX `model::tests::sw6060` helpers.
    mod sw6060 {
        use super::*;
        use candle_gen::gen_core::refmod::{RefModLatentTensor, RefModSourceDtype};
        use candle_gen::gen_core::{AudioTrack, Conditioning};

        pub(super) fn fixture_generator() -> (tempfile::TempDir, MiniMaxH3) {
            let tmp = tempfile::tempdir().unwrap();
            let root = staged_root_with_reference(&tmp);
            crate::render_fixture::write_partition_configs(&root);
            let mut generator = MiniMaxH3::load(&LoadSpec::new(WeightsSource::Dir(root))).unwrap();
            generator.fixture = true;
            generator.device = Device::Cpu;
            generator.dtype = DType::F32;
            (tmp, generator)
        }

        pub(super) fn picture(w: u32, h: u32, seed: u8) -> Image {
            Image {
                width: w,
                height: h,
                pixels: (0..w * h * 3)
                    .map(|i| ((i as u64 * 7 + u64::from(seed) * 31) % 251) as u8)
                    .collect(),
            }
        }

        pub(super) fn soundtrack(seconds: f64, seed: f32) -> AudioTrack {
            let n = (seconds * 32_000.0) as usize;
            AudioTrack {
                samples: (0..n * 2)
                    .map(|i| ((i as f32) * 0.0007 + seed).sin() * 0.4)
                    .collect(),
                sample_rate: AUDIO_SAMPLE_RATE,
                channels: 2,
                stems: Vec::new(),
            }
        }

        pub(super) fn refmod(frames: usize, seed: f32) -> Conditioning {
            Conditioning::RefModLatent {
                latent: RefModLatentTensor::new(
                    [24, frames, 4, 4],
                    (0..24 * frames * 16)
                        .map(|i| ((i as f32) * 0.041 + seed).sin() * 1.3)
                        .collect(),
                    RefModSourceDtype::F16,
                )
                .unwrap(),
                strength: 1.0,
                options: Default::default(),
            }
        }

        pub(super) fn request(conditioning: Vec<Conditioning>) -> GenerationRequest {
            GenerationRequest {
                prompt: "a portrait".into(),
                width: 256,
                height: 256,
                frames: Some(124),
                seed: Some(6060),
                steps: Some(3),
                conditioning,
                ..Default::default()
            }
        }

        pub(super) fn render(
            generator: &MiniMaxH3,
            r: &GenerationRequest,
        ) -> (Vec<Image>, AudioTrack) {
            match generator.generate(r, &mut |_| {}) {
                Ok(GenerationOutput::Video {
                    frames,
                    audio: Some(audio),
                    ..
                }) => (frames, audio),
                Ok(_) => panic!("a video render with audio"),
                Err(e) => panic!("render failed: {e}"),
            }
        }

        /// A tiny LoRA on the fixture DiT's `transformer_blocks.0.ff.net.2` (`[64, 32]`), rank 2.
        pub(super) fn tiny_lora(dir: &std::path::Path) -> PathBuf {
            let a: Vec<f32> = (0..2 * 32)
                .map(|i| ((i as f32) * 0.37).sin() * 0.5)
                .collect();
            let b: Vec<f32> = (0..64 * 2)
                .map(|i| ((i as f32) * 0.23).cos() * 0.5)
                .collect();
            let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let (a_bytes, b_bytes) = (bytes(&a), bytes(&b));
            let views = vec![
                (
                    "transformer_blocks.0.ff.net.2.lora_A.weight".to_string(),
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::F32,
                        vec![2, 32],
                        &a_bytes,
                    )
                    .unwrap(),
                ),
                (
                    "transformer_blocks.0.ff.net.2.lora_B.weight".to_string(),
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::F32,
                        vec![64, 2],
                        &b_bytes,
                    )
                    .unwrap(),
                ),
            ];
            let meta = std::collections::HashMap::from([
                ("format".to_string(), "pt".to_string()),
                ("alpha".to_string(), "2".to_string()),
            ]);
            let path = dir.join("tiny_lora.safetensors");
            safetensors::serialize_to_file(views, &Some(meta), &path).unwrap();
            path
        }
    }

    /// SW-6060: RefMods compose with first/last keyframes through the **real provider render** —
    /// `Generator::generate`, the shared task resolver (the base checkpoint, grounded keyframe
    /// presentation), `generate_composed`, the composed packed layout (keyframe anchors on the target
    /// canvas then RefMod rows), the prepared packed DiT and the scheduler. Both the keyframes and
    /// the RefMods reach the render; an explicit reference checkpoint is honoured.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn refmods_compose_with_first_last_keyframes_through_the_provider() {
        use candle_gen::gen_core::Conditioning;
        use sw6060::*;
        let (_root, generator) = fixture_generator();
        let keyframes = |seed: u8| {
            vec![
                Conditioning::Keyframe {
                    image: picture(256, 256, seed),
                    frame_idx: 0,
                    strength: 1.0,
                },
                Conditioning::Keyframe {
                    image: picture(256, 256, seed.wrapping_add(9)),
                    frame_idx: -1,
                    strength: 1.0,
                },
            ]
        };
        let with_refmod = |kf: u8, rm: f32| {
            let mut c = keyframes(kf);
            c.push(refmod(2, rm));
            request(c)
        };
        let a = with_refmod(1, 0.0);
        let (task, _, resolution) = generator.resolve_task_with_resolution(&a).unwrap();
        assert_eq!(task, MiniMaxH3Task::Fl2va);
        assert_eq!(resolution.checkpoint, gen_core::H3Checkpoint::Base);
        assert!(resolution.is_composed());
        let (first, audio) = render(&generator, &a);
        assert_eq!(first.len(), 124);
        assert_eq!(audio.channels, 2);
        assert_eq!(render(&generator, &a).0[0].pixels, first[0].pixels);
        let other_refmod = render(&generator, &with_refmod(1, 3.0)).0;
        assert_ne!(
            other_refmod[0].pixels, first[0].pixels,
            "the RefMod reaches the render"
        );
        let other_keyframes = render(&generator, &with_refmod(77, 0.0)).0;
        assert_ne!(
            other_keyframes[0].pixels, first[0].pixels,
            "the keyframes reach the render"
        );
        let mut on_reference = with_refmod(1, 0.0);
        on_reference.extensions.h3_mut().checkpoint = Some(gen_core::H3Checkpoint::Reference);
        assert_eq!(
            generator.resolve_task(&on_reference).unwrap().0,
            MiniMaxH3Task::Ref2va
        );
        assert_eq!(render(&generator, &on_reference).0.len(), 124);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::refmods_compose_with_first_last_keyframes_through_the_provider");
    }

    /// SW-7522 AC2 through the **real provider render**: on the text-to-video arm, first/last
    /// keyframes beside a RefMod (vision-grounded caption, anchor rows) and native references
    /// (vision-grounded caption, reference clip with its soundtrack, standalone audio), NAG off
    /// (phi or alpha 0) renders bit-identically to a request without NAG and reports nothing; an
    /// active NAG binds the negative caption, changes the render and reports every step guided.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn video_nag_through_the_provider_is_bit_identical_off_and_guides_every_route() {
        use candle_gen::gen_core::{Conditioning, NagConfig, NagExecutionReport};
        use sw6060::*;
        let (_root, generator) = fixture_generator();
        // Beside a RefMod, so the keyframes take the composed arm, whose condition VAE the fixture
        // provides; the plain fl2va arm shares its negative caption and DiT binding with t2va.
        let keyframes = vec![
            Conditioning::Keyframe {
                image: picture(256, 256, 1),
                frame_idx: 0,
                strength: 1.0,
            },
            Conditioning::Keyframe {
                image: picture(256, 256, 10),
                frame_idx: -1,
                strength: 1.0,
            },
            refmod(2, 0.0),
        ];
        let references = vec![
            Conditioning::Reference {
                image: picture(128, 96, 3),
                strength: None,
            },
            Conditioning::ReferenceVideo {
                frames: (0..24).map(|i| picture(96, 64, i)).collect(),
                fps: 24.0,
                audio: Some(soundtrack(1.0, 0.3)),
            },
            Conditioning::ReferenceAudio {
                audio: soundtrack(0.5, 1.1),
                strength: None,
            },
        ];
        let with_nag = |req: &GenerationRequest, phi: f32, alpha: f32| {
            let mut req = req.clone();
            req.features.nag = Some(NagConfig {
                negative_prompt: "blurry, distorted".into(),
                phi,
                tau: 2.5,
                alpha,
            });
            req
        };
        let report = |req: &GenerationRequest| {
            let report = generator.generate_with_report(req, &mut |_| {}).unwrap();
            let Some(GenerationOutput::Video {
                frames,
                audio: Some(audio),
                ..
            }) = report.output
            else {
                panic!("a video render with audio")
            };
            let pixels: Vec<Vec<u8>> = frames.into_iter().map(|f| f.pixels).collect();
            (pixels, audio.samples, report.nag)
        };
        for (route, conditioning) in [
            ("t2va", vec![]),
            ("fl2va", keyframes),
            ("ref2va", references),
        ] {
            let plain = request(conditioning);
            let (task, _, resolution) = generator.resolve_task_with_resolution(&plain).unwrap();
            assert_eq!(
                resolution.is_composed(),
                route != "t2va",
                "{route}: {task:?}"
            );
            assert_eq!(
                resolution.presentation,
                match route {
                    "t2va" => gen_core_h3::h3_task::H3Presentation::Text,
                    "fl2va" => gen_core_h3::h3_task::H3Presentation::GroundedKeyframes,
                    _ => gen_core_h3::h3_task::H3Presentation::References,
                },
                "{route}"
            );
            let (frames, audio, nag) = report(&plain);
            assert_eq!(nag, None, "{route}");
            let off: &[(f32, f32)] = if route == "t2va" {
                &[(0.0, 0.25), (4.0, 0.0)]
            } else {
                &[(0.0, 0.25)]
            };
            for &(phi, alpha) in off {
                let (off_frames, off_audio, off_nag) = report(&with_nag(&plain, phi, alpha));
                assert_eq!(off_nag, None, "{route}: NAG off reports nothing");
                assert!(
                    off_frames == frames,
                    "{route}: NAG off is bit-identical video"
                );
                assert!(
                    off_audio == audio,
                    "{route}: NAG off is bit-identical audio"
                );
            }
            let (guided, _, guided_nag) = report(&with_nag(&plain, 4.0, 0.25));
            assert_eq!(
                guided_nag,
                Some(NagExecutionReport {
                    phi: 4.0,
                    tau: 2.5,
                    alpha: 0.25,
                    active_steps: 3,
                }),
                "{route}"
            );
            assert_eq!(guided.len(), frames.len(), "{route}");
            assert!(
                guided != frames,
                "{route}: the negative prompt reaches the render"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::video_nag_through_the_provider_is_bit_identical_off_and_guides_every_route");
    }

    /// SW-6062: an audio reference whose only visual partner is a RefMod — refused before,
    /// accepted by upstream — renders through the **real provider render**: the shared resolver
    /// picks the reference checkpoint and the References presentation, the prompt is presented as
    /// the `<Audio 1>` label and the prompt through the text-only pass (no vision tower), and the
    /// audio reference's rows then the RefMod's rows are packed. Both reach the render; the audio
    /// reference alone is still refused.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn an_audio_reference_partnered_only_by_a_refmod_renders_through_the_provider() {
        use candle_gen::gen_core::Conditioning;
        use sw6060::*;
        let (_root, generator) = fixture_generator();
        let audio = |seed: f32| Conditioning::ReferenceAudio {
            audio: soundtrack(2.0, seed),
            strength: None,
        };
        let with = |audio_seed: f32, refmod_seed: f32| {
            request(vec![audio(audio_seed), refmod(2, refmod_seed)])
        };
        let a = with(0.0, 0.0);
        let (task, _, resolution) = generator.resolve_task_with_resolution(&a).unwrap();
        assert_eq!(task, MiniMaxH3Task::Ref2va);
        assert_eq!(
            resolution.presentation,
            gen_core_h3::h3_task::H3Presentation::References
        );
        let (first, first_audio) = render(&generator, &a);
        assert_eq!(first.len(), 124);
        let (again, again_audio) = render(&generator, &a);
        assert_eq!(again[0].pixels, first[0].pixels, "deterministic");
        assert_eq!(again_audio.samples, first_audio.samples);
        let other_refmod = render(&generator, &with(0.0, 3.0)).0;
        assert_ne!(
            other_refmod[0].pixels, first[0].pixels,
            "the RefMod reaches the render"
        );
        let (other_video, other_audio) = render(&generator, &with(1.7, 0.0));
        assert!(
            other_video[0].pixels != first[0].pixels || other_audio.samples != first_audio.samples,
            "the audio reference reaches the render"
        );
        let alone = generator
            .generate(&request(vec![audio(0.0)]), &mut |_| {})
            .expect_err("audio alone is still refused")
            .to_string();
        assert!(alone.contains("audio"), "{alone}");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::an_audio_reference_partnered_only_by_a_refmod_renders_through_the_provider");
    }

    /// SW-6060: clip continuation through the **real provider render** — a first clip with a
    /// RefMod on the base checkpoint, then a continuation whose guide clip is the first clip's
    /// last 22 frames and their soundtrack at frame 0, with the same RefMod, trimmed of the
    /// overlap. The guide's motion and audio context both reach the render, the RefMod is carried
    /// on the same checkpoint across both clips, and the trim drops exactly the 22 guided frames
    /// and their audio.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn clip_continuation_with_refmods_trims_the_overlap_through_the_provider() {
        use candle_gen::gen_core::{AudioTrack, Conditioning};
        use sw6060::*;
        let (_root, generator) = fixture_generator();
        let base = |mut r: GenerationRequest| {
            r.extensions.h3_mut().checkpoint = Some(gen_core::H3Checkpoint::Base);
            r
        };
        let clip1 = base(request(vec![refmod(2, 0.0)]));
        assert_eq!(
            generator.resolve_task(&clip1).unwrap().0,
            MiniMaxH3Task::T2va
        );
        let (frames1, audio1) = render(&generator, &clip1);
        assert_eq!(frames1.len(), 124);
        let tail = frames1[124 - 22..].to_vec();
        let start = (102.0 * 32_000.0 / 24.0) as usize;
        let tail_audio = AudioTrack {
            samples: audio1.samples[start * 2..].to_vec(),
            ..audio1.clone()
        };
        let continuation = |rm: Option<f32>, audio: bool, trim: bool| {
            let mut c = vec![Conditioning::GuideClip {
                frames: tail.clone(),
                audio: audio.then(|| tail_audio.clone()),
                frame_idx: 0,
                trim_overlap: trim,
            }];
            if let Some(seed) = rm {
                c.push(refmod(2, seed));
            }
            base(request(c))
        };
        let clip2 = continuation(Some(0.0), true, true);
        assert_eq!(
            generator
                .resolve_task_with_resolution(&clip2)
                .unwrap()
                .2
                .checkpoint,
            gen_core::H3Checkpoint::Base,
            "the continuation keeps clip 1's checkpoint"
        );
        let (trimmed, trimmed_audio) = render(&generator, &clip2);
        let (untrimmed, untrimmed_audio) =
            render(&generator, &continuation(Some(0.0), true, false));
        assert_eq!(untrimmed.len(), 124);
        assert_eq!(trimmed.len(), 124 - 22, "the 22 guided frames are trimmed");
        let dropped = (22.0 * 32_000.0 / 24.0) as usize;
        assert_eq!(
            trimmed_audio.samples.len(),
            untrimmed_audio.samples.len() - dropped * 2,
            "the guided frames' audio is trimmed with them"
        );
        assert_eq!(
            &trimmed_audio.samples[..64],
            &untrimmed_audio.samples[dropped * 2..dropped * 2 + 64]
        );
        let no_refmod = render(&generator, &continuation(None, true, false)).0;
        assert_ne!(no_refmod[0].pixels, untrimmed[0].pixels);
        let no_audio = render(&generator, &continuation(Some(0.0), false, false)).0;
        assert_ne!(no_audio[0].pixels, untrimmed[0].pixels);
        assert_ne!(untrimmed[0].pixels, frames1[0].pixels);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::clip_continuation_with_refmods_trims_the_overlap_through_the_provider");
    }

    /// SW-6060: Ref2VA with native image, video-with-soundtrack and audio references plus RefMods
    /// and an H3 LoRA through the **real provider render** — the reference checkpoint, the Ref2VA
    /// presentation, native rows then RefMod rows, the adapter folded onto the task DiT. The LoRA
    /// and the RefMods each change the render; a first-frame keyframe composes beside the
    /// references.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn ref2va_native_references_with_refmods_and_a_lora_through_the_provider() {
        use candle_gen::gen_core::Conditioning;
        use sw6060::*;
        let (root, generator) = fixture_generator();
        let natives = || {
            vec![
                Conditioning::Reference {
                    image: picture(128, 96, 3),
                    strength: None,
                },
                Conditioning::ReferenceVideo {
                    frames: (0..24).map(|i| picture(96, 64, i)).collect(),
                    fps: 24.0,
                    audio: Some(soundtrack(1.0, 0.3)),
                },
                Conditioning::ReferenceAudio {
                    audio: soundtrack(0.5, 1.1),
                    strength: None,
                },
            ]
        };
        let with = |rm: Option<f32>| {
            let mut c = natives();
            if let Some(seed) = rm {
                c.push(refmod(1, seed));
            }
            request(c)
        };
        let a = with(Some(0.0));
        let (task, _, resolution) = generator.resolve_task_with_resolution(&a).unwrap();
        assert_eq!(task, MiniMaxH3Task::Ref2va);
        assert_eq!(
            resolution.presentation,
            gen_core_h3::h3_task::H3Presentation::References
        );
        let plain = render(&generator, &a).0;
        assert_eq!(plain.len(), 124);
        assert_ne!(
            render(&generator, &with(None)).0[0].pixels,
            plain[0].pixels,
            "the RefMod reaches the render beside native references"
        );
        let mut lora = generator;
        lora.adapters = vec![adapter_spec(
            tiny_lora(root.path()),
            candle_gen::gen_core::AdapterKind::Lora,
            None,
            None,
        )];
        let adapted = render(&lora, &a).0;
        assert_eq!(adapted.len(), 124);
        assert_ne!(
            adapted[0].pixels, plain[0].pixels,
            "the LoRA folds onto the ref2va DiT"
        );
        let mut keyed = with(Some(0.0));
        keyed.conditioning.insert(
            0,
            Conditioning::Keyframe {
                image: picture(256, 256, 5),
                frame_idx: 0,
                strength: 1.0,
            },
        );
        let keyed_frames = render(&lora, &keyed).0;
        assert_ne!(keyed_frames[0].pixels, adapted[0].pixels);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::ref2va_native_references_with_refmods_and_a_lora_through_the_provider");
    }

    /// SW-6060: guide clips validate against the resolved clip before any weight is read — a
    /// continuation fits; a guide past the end, an interior trim and an audio-only trim are
    /// refused; an audio-only guide composes on the base checkpoint; text-only on an explicit
    /// reference checkpoint validates.
    #[test]
    fn guide_clips_are_validated_at_the_boundary() {
        use candle_gen::gen_core::{AudioTrack, Conditioning};
        let generator = validator();
        let guide = |n: usize, frame_idx: i32, trim: bool| Conditioning::GuideClip {
            frames: vec![ref_image(576, 320); n],
            audio: Some(AudioTrack {
                samples: vec![0.0; 32_000 * 2],
                sample_rate: AUDIO_SAMPLE_RATE,
                channels: 2,
                stems: Vec::new(),
            }),
            frame_idx,
            trim_overlap: trim,
        };
        let with = |c: Vec<Conditioning>| GenerationRequest {
            frames: Some(124),
            conditioning: c,
            ..request(576, 320)
        };
        generator.validate(&with(vec![guide(22, 0, true)])).unwrap();
        let e = generator
            .validate(&with(vec![guide(22, 110, false)]))
            .unwrap_err();
        assert!(e.to_string().contains("does not fit"), "{e}");
        let e = generator
            .validate(&with(vec![guide(1, 50, true)]))
            .unwrap_err();
        assert!(e.to_string().contains("inside the clip"), "{e}");
        let audio_only = with(vec![guide(0, 0, false)]);
        generator.validate(&audio_only).unwrap();
        let (task, resolution) = MiniMaxH3Task::resolve_request(&audio_only).unwrap();
        assert_eq!(task, MiniMaxH3Task::Fl2va);
        assert!(resolution.is_composed());
        let e = generator
            .validate(&with(vec![guide(0, 0, true)]))
            .unwrap_err();
        assert!(e.to_string().contains("carries no frames"), "{e}");
        let mut text_on_ref = with(Vec::new());
        text_on_ref.extensions.h3_mut().checkpoint = Some(gen_core::H3Checkpoint::Reference);
        assert_eq!(
            MiniMaxH3Task::resolve_request(&text_on_ref).unwrap().0,
            MiniMaxH3Task::Ref2va
        );
    }

    /// SW-6060 (disabled comparison on the reference checkpoint): only zero-strength RefMods on an
    /// explicit reference checkpoint render **identically** to the same request with no RefMods,
    /// through the real provider render (the plain text-to-video body on `transformer_ref`).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn zero_strength_refmods_on_the_reference_checkpoint_render_as_none_through_the_provider() {
        use candle_gen::gen_core::Conditioning;
        use sw6060::*;
        let (_root, generator) = fixture_generator();
        let on_reference = |conditioning: Vec<Conditioning>| {
            let mut r = request(conditioning);
            r.extensions.h3_mut().checkpoint = Some(gen_core::H3Checkpoint::Reference);
            r
        };
        let mut zero = refmod(2, 0.0);
        if let Conditioning::RefModLatent { strength, .. } = &mut zero {
            *strength = 0.0;
        }
        let disabled = on_reference(vec![zero]);
        let none = on_reference(Vec::new());
        for r in [&disabled, &none] {
            let (task, _, resolution) = generator.resolve_task_with_resolution(r).unwrap();
            assert_eq!(task, MiniMaxH3Task::Ref2va);
            assert!(!resolution.is_composed());
        }
        let (a, a_audio) = render(&generator, &disabled);
        let (b, b_audio) = render(&generator, &none);
        assert_eq!(a.len(), 124);
        assert_eq!(a, b, "zero strength renders exactly as no RefMod");
        assert_eq!(a_audio, b_audio);
        let enabled = render(&generator, &on_reference(vec![refmod(2, 0.0)])).0;
        assert_ne!(
            enabled[0].pixels, a[0].pixels,
            "a non-zero RefMod does change it"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::zero_strength_refmods_on_the_reference_checkpoint_render_as_none_through_the_provider");
    }

    /// SW-6060: RefMods beside first/last keyframes on the **base** checkpoint with an H3 LoRA,
    /// through the real provider render — the adapter folds onto the base DiT on the composed path.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn refmods_and_keyframes_on_base_with_a_lora_through_the_provider() {
        use candle_gen::gen_core::Conditioning;
        use sw6060::*;
        let (root, generator) = fixture_generator();
        let r = request(vec![
            Conditioning::Keyframe {
                image: picture(256, 256, 2),
                frame_idx: 0,
                strength: 1.0,
            },
            Conditioning::Keyframe {
                image: picture(256, 256, 11),
                frame_idx: -1,
                strength: 1.0,
            },
            refmod(2, 0.0),
        ]);
        let (task, _, resolution) = generator.resolve_task_with_resolution(&r).unwrap();
        assert_eq!(task, MiniMaxH3Task::Fl2va);
        assert_eq!(resolution.checkpoint, gen_core::H3Checkpoint::Base);
        let plain = render(&generator, &r).0;
        let mut lora = generator;
        lora.adapters = vec![adapter_spec(
            tiny_lora(root.path()),
            candle_gen::gen_core::AdapterKind::Lora,
            None,
            None,
        )];
        let adapted = render(&lora, &r).0;
        assert_eq!(adapted.len(), 124);
        assert_ne!(
            adapted[0].pixels, plain[0].pixels,
            "the LoRA folds onto the base DiT"
        );
        assert_eq!(render(&lora, &r).0, adapted);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::refmods_and_keyframes_on_base_with_a_lora_through_the_provider");
    }

    /// SW-6060: a **Turbo-shaped** request — a distillation adapter, a reduced step count and the
    /// turbo video shift — with RefMods and a first-frame keyframe, through the real provider
    /// render. Each Turbo knob reaches the render beside the RefMods.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn turbo_shaped_refmod_request_through_the_provider() {
        use candle_gen::gen_core::Conditioning;
        use sw6060::*;
        let (root, mut generator) = fixture_generator();
        generator.adapters = vec![adapter_spec(
            tiny_lora(root.path()),
            candle_gen::gen_core::AdapterKind::Lora,
            None,
            None,
        )];
        let turbo = |steps: u32, shift: Option<f32>| {
            let mut r = request(vec![
                Conditioning::Keyframe {
                    image: picture(256, 256, 4),
                    frame_idx: 0,
                    strength: 1.0,
                },
                refmod(2, 0.5),
                refmod(1, 1.5),
            ]);
            r.steps = Some(steps);
            r.scheduler_shift = shift;
            r
        };
        let fast = render(&generator, &turbo(4, Some(6.0))).0;
        assert_eq!(fast.len(), 124);
        assert_ne!(
            render(&generator, &turbo(4, None)).0[0].pixels,
            fast[0].pixels,
            "the turbo shift reaches the schedule"
        );
        assert_ne!(
            render(&generator, &turbo(2, Some(6.0))).0[0].pixels,
            fast[0].pixels,
            "the step count reaches the schedule"
        );
        let mut bare = generator;
        bare.adapters.clear();
        assert_ne!(
            render(&bare, &turbo(4, Some(6.0))).0[0].pixels,
            fast[0].pixels,
            "the adapter reaches the DiT"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::turbo_shaped_refmod_request_through_the_provider");
    }

    fn request(width: u32, height: u32) -> GenerationRequest {
        GenerationRequest {
            prompt: "a slow pan across a rainy street at night".into(),
            width,
            height,
            frames: Some(124),
            ..Default::default()
        }
    }

    /// An omitted seed must draw from gen-core's shared policy, not re-use Candle's former zero
    /// fallback. Two requests therefore get fresh, nonzero resolved seeds before either task path
    /// begins loading weights.
    #[test]
    fn unseeded_requests_resolve_fresh_nonzero_shared_seeds() {
        let first = resolve_seed(&request(64, 64));
        let second = resolve_seed(&request(64, 64));

        assert_ne!(first, 0, "gen-core's default seed must not use zero");
        assert_ne!(second, 0, "gen-core's default seed must not use zero");
        assert_ne!(
            first, second,
            "separate unseeded requests must not retain Candle's constant fallback"
        );
    }

    /// A caller-supplied seed is resolved before the `t2va` / keyframe (`fl2va`) / reference
    /// (`ref2va`) split, so every partition receives the exact explicit value for its initial
    /// noise. The keyframe posterior keeps its own fixed stream; `conditioning` covers that
    /// request-independent stream separately.
    #[test]
    fn explicit_seed_stays_stable_across_main_and_keyframe_request_paths() {
        const EXPLICIT_SEED: u64 = 0x1234_5678_9ABC_DEF0;
        let mut req = request(64, 64);
        req.seed = Some(EXPLICIT_SEED);

        for (has_keyframes, has_references, expected_partition) in [
            (false, false, BASE_DIT_PARTITION),
            (true, false, BASE_DIT_PARTITION),
            (false, true, REFERENCE_DIT_PARTITION),
        ] {
            let task = MiniMaxH3Task::from_resolution(
                &gen_core_h3::h3_task::resolve_task(
                    gen_core_h3::h3_task::H3ConditioningShape {
                        keyframes: usize::from(has_keyframes),
                        native_references: usize::from(has_references),
                        ..Default::default()
                    },
                    None,
                )
                .unwrap(),
            );
            assert_eq!(task.partition(), expected_partition);
            assert_eq!(resolve_seed(&req), EXPLICIT_SEED);
        }

        let geometry =
            resolve_geometry(req.width, req.height, req.frames.unwrap() as usize).unwrap();
        let (video_a, audio_a) =
            initial_latents(&geometry, PATCH_SIZE, resolve_seed(&req), &Device::Cpu).unwrap();
        let (video_b, audio_b) =
            initial_latents(&geometry, PATCH_SIZE, resolve_seed(&req), &Device::Cpu).unwrap();
        let flat = |tensor: &candle_gen::candle_core::Tensor| {
            tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        };
        assert_eq!(flat(&video_a), flat(&video_b));
        assert_eq!(flat(&audio_a), flat(&audio_b));
    }

    /// **The per-edge ceiling is the widest canvas the model's own resolver emits** (sc-17152).
    ///
    /// The number is *derived here*, not restated: a maintained literal inside the test that exists
    /// to catch a wrong literal proves nothing. The sweep walks the model's whole legal aspect
    /// range and asks [`crate::keyframe::resolve_canvas_size`] — the arithmetic that turns a
    /// reference's ratio into a canvas — for each canvas, then asserts `max_size` equals the widest
    /// edge that came back. A ceiling below it would refuse a canvas the model resolves to on its
    /// own; above it would advertise an edge nothing can produce.
    #[test]
    fn the_capability_ceiling_is_the_widest_canvas_the_resolver_emits() {
        const STEPS: u32 = 40_000;
        let mut widest = 0u32;
        for i in 0..=STEPS {
            let ratio = crate::keyframe::MIN_ASPECT_RATIO
                + (crate::keyframe::MAX_ASPECT_RATIO - crate::keyframe::MIN_ASPECT_RATIO)
                    * f64::from(i)
                    / f64::from(STEPS);
            let (h, w) = crate::keyframe::resolve_canvas_size(
                ratio,
                1.0,
                SPATIAL_STRIDE as i32,
                CANVAS_SHORT_EDGE as i32,
                i64::from(crate::pipeline::CANVAS_MAX_PIXELS),
            )
            .unwrap();
            widest = widest.max(w as u32).max(h as u32);
        }
        assert_eq!(
            descriptor().capabilities.max_size,
            widest,
            "max_size must be the widest edge `resolve_canvas_size` can emit across 1:4..=4:1"
        );
        assert_eq!(descriptor().capabilities.max_size, MAX_CANVAS_EDGE);

        // The advertised menu must fit under it — this is the defect the story was filed for.
        let advertised = ADVERTISED_BUCKETS
            .iter()
            .flat_map(|&(w, h)| [w, h])
            .max()
            .unwrap();
        assert!(
            advertised <= descriptor().capabilities.max_size,
            "SceneWorks advertises a {advertised} px edge; the engine ceiling is {}",
            descriptor().capabilities.max_size
        );
    }

    /// **Every advertised bucket validates** — the user-visible half of sc-17152.
    #[test]
    fn every_advertised_resolution_bucket_validates() {
        let model = validator();
        for (w, h) in ADVERTISED_BUCKETS {
            // The manifest list must itself be inside the checkpoint's envelope, or the engine is
            // right to refuse and the manifest is the thing that is wrong.
            assert!(
                u64::from(w) * u64::from(h) <= u64::from(crate::pipeline::CANVAS_MAX_PIXELS),
                "{w}x{h} is over the area budget"
            );
            model
                .validate(&request(w, h))
                .unwrap_or_else(|e| panic!("{w}x{h} is advertised but refused: {e}"));
        }
    }

    /// **Raising the per-edge ceiling did not widen the area envelope** (sc-17152).
    ///
    /// Both shapes here are *inside* `max_size` on both edges and 32-aligned, so the per-edge gate
    /// and the stride gate are both satisfied and only the area gate can refuse them — asserted
    /// explicitly, because a refusal that came from the edge gate would make this test pass while
    /// proving the opposite of what it claims. The error is named rather than checked with
    /// `is_err`.
    ///
    /// This also pins that the area gate runs from **`validate`** on this lane. Before sc-17152 it
    /// did not: `validate` ran only the shared capability floor, and `resolve_geometry` was reached
    /// only once `generate` resolved geometry. That was invisible while `max_size` was 1344,
    /// because no square inside a 1344 ceiling can exceed the area budget.
    #[test]
    fn an_over_area_canvas_is_still_refused_by_the_area_gate() {
        let model = validator();
        let caps = &model.descriptor().capabilities;
        for (w, h) in [(1536u32, 1536u32), (1344u32, 1344u32)] {
            assert!(
                w <= caps.max_size && h <= caps.max_size,
                "{w}x{h} must be INSIDE the per-edge ceiling or this proves nothing"
            );
            assert!(w.is_multiple_of(SPATIAL_STRIDE) && h.is_multiple_of(SPATIAL_STRIDE));
            assert!(u64::from(w) * u64::from(h) > u64::from(crate::pipeline::CANVAS_MAX_PIXELS));

            let e = model.validate(&request(w, h)).unwrap_err().to_string();
            assert!(e.contains("canvas budget"), "{w}x{h}: {e}");
            assert!(
                !e.contains("outside supported range"),
                "{w}x{h} must be refused by the AREA gate, not the per-edge gate: {e}"
            );
        }

        // The one shape the raised ceiling newly admits: the 4:1 canvas the resolver itself emits.
        // The short edge is derived — the ceiling divides the area budget exactly, which is what
        // makes `MAX_CANVAS_EDGE x short` sit at the budget rather than over it.
        let short = crate::pipeline::CANVAS_MAX_PIXELS / MAX_CANVAS_EDGE;
        assert_eq!(short * MAX_CANVAS_EDGE, crate::pipeline::CANVAS_MAX_PIXELS);
        assert!(short.is_multiple_of(SPATIAL_STRIDE));
        for (w, h) in [(MAX_CANVAS_EDGE, short), (short, MAX_CANVAS_EDGE)] {
            model
                .validate(&request(w, h))
                .unwrap_or_else(|e| panic!("{w}x{h} is the resolver's own 4:1 canvas: {e}"));
        }

        // …and one stride past it on the long edge is outside the per-edge ceiling again.
        let e = model
            .validate(&request(MAX_CANVAS_EDGE + SPATIAL_STRIDE, short))
            .unwrap_err()
            .to_string();
        assert!(e.contains("outside supported range"), "{e}");
    }

    /// This file's **production** source: the test module removed, then full-line comments stripped.
    ///
    /// Both exclusions are load-bearing, and each was observed to matter:
    ///
    /// * **The test module goes first.** This module's own staging table names every anchor the
    ///   guard searches for, so scanning the whole file finds the guard's own string literals and
    ///   the scan proves nothing about the code. The MLX sibling drops it for the same reason.
    /// * **Then comments.** Prose legitimately narrates the call sites — the module docs discuss
    ///   `drop` and the device release directly — so counting comment lines would make the gate
    ///   track the documentation rather than the code.
    fn production_source() -> String {
        let whole = include_str!("model.rs");
        let production = whole
            .split_once("\n#[cfg(test)]\n")
            .map_or(whole, |(before, _)| before);
        assert!(
            production.len() < whole.len(),
            "expected a `#[cfg(test)]` module in model.rs; if it moved, this scan is reading the \
             whole file and would match the test module's own anchor literals"
        );
        production
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The brace-matched body of one function, located by a signature that must be unique.
    fn body_of(src: &str, signature: &str) -> String {
        let start = src.find(signature).unwrap_or_else(|| {
            panic!(
                "model.rs no longer contains `{signature}`. This guard would otherwise silently \
                 stop watching a renamed function, so it fails instead of passing vacuously"
            )
        });
        assert!(
            !src[start + signature.len()..].contains(signature),
            "`{signature}` appears more than once; this scan reads only the first"
        );
        let open = start
            + src[start..]
                .find('{')
                .expect("a function signature is followed by a body");
        let mut depth = 0usize;
        for (i, c) in src[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return src[open..open + i + 1].to_owned();
                    }
                }
                _ => {}
            }
        }
        panic!("unbalanced braces while extracting `{signature}`")
    }

    /// The explicit device release. Dropping the Rust binding alone is not enough — candle
    /// hands the pages back to its own allocator, so without this the next phase maps on top.
    const RELEASE: &str = "crate::dit::release_device_memory(";

    /// One staged phase: a name for the message, the source anchors that MAP its component,
    /// and the source anchors that RELEASE it.
    type Phase = (
        &'static str,
        &'static [&'static str],
        &'static [&'static str],
    );

    /// **Every heavy-component map anchor this file may contain.**
    ///
    /// Read by `every_heavy_map_is_inside_a_staged_phase`, which asserts each occurrence in the
    /// production source is inside a tabled staging function or inside a delegated helper. A new
    /// heavy component must be added here *and* to [`staged_phases`], or the two disagree loudly.
    const MAP_ANCHORS: &[&str] = &[
        // `load_from_dir` since sc-20267 — the DiT is mapped from the RESOLVED tier directory, so the
        // anchor moved with it. `MiniMaxH3Dit::load(` is the flat-layout wrapper and no longer appears
        // on any render path; `the_dit_is_mapped_from_the_resolved_tier_dir` pins that, so this scan
        // cannot go back to watching a name production stopped using.
        "MiniMaxH3Dit::load_from_dir(",
        "MiniMaxH3VideoVae::load(",
        "MiniMaxH3VideoVae::load_decode_only(",
        "load_vision_tower(",
        "Weights::from_files(",
        "Weights::from_files_filtered_host_packed(",
        "MiniMaxH3TextEncoder::from_weights(",
        "MiniMaxH3AudioVae::from_weights(",
        "MiniMaxH3AudioVaeEncoder::from_weights(",
    ];

    /// Helpers that are themselves a tabled map anchor: the phase that calls them owns their
    /// staging, so the maps *inside* them are covered by the caller's entry.
    ///
    /// `load_task_dit` is the third (sc-18728): it is the single seam that maps a DiT partition and
    /// folds any staged LoRA onto it, so both render paths name `self.load_task_dit(` as their map
    /// anchor and the inner `MiniMaxH3Dit::load` lives one call deeper. Exempting it here is only
    /// safe because the pairing below is asserted in both directions — a helper listed here that no
    /// phase actually names as a map would be an uncovered hole, and reds.
    ///
    /// `load_conditioner` is the fourth: the one conditioner load site, which `with_conditioner`
    /// names as its map and releases after the encode. (MiniMax-H3-Image's resident route also
    /// calls it and deliberately keeps the encoder warm across requests; that caller lives in
    /// `image_model.rs`, whose warm set is priced by `admission::warm_estimate`.)
    const DELEGATED_HELPERS: &[&str] = &[
        "fn load_audio_encoder(",
        "fn load_audio_vae(",
        "fn load_task_dit(",
        "fn load_conditioner(",
    ];

    /// **The staged phases of every staging function in this file, in source order** — the table
    /// `every_heavy_component_is_released_before_the_next_one_is_mapped` walks.
    ///
    /// `the_offload_policy_is_forced_sequential_even_when_resident_is_requested` asserts
    /// `MiniMaxH3::offload_policy()`, and that is a real guard against a `load` that starts echoing
    /// `spec.offload_policy`. It is also *all* it is: `self.offload` is read by nothing on any
    /// render path. Delete every `drop` and every device release from `generate_impl` and that test
    /// stays green, while the manifest's measured `vramGbByTier` silently stops describing the
    /// render — the true peak becomes the ~143 GB **sum** of the components instead of their max,
    /// and the worker admits cards against a number 3.5x too small.
    ///
    /// So the guard walks the staged phases of the **four** staging functions in this file's own
    /// production source. Each phase must map its component, drop it, and release the device —
    /// **before** the next phase maps anything. Deleting any single `drop(...)`, or any single
    /// `crate::dit::release_device_memory(...)`, makes it red on its own; each was mutated
    /// individually to prove it, not as a set.
    ///
    /// # The table is not trusted to be complete
    ///
    /// A hardcoded phase table is only as exhaustive as whoever last edited it, so
    /// `every_heavy_map_is_inside_a_staged_phase` reads the same production source for **every**
    /// heavy-component map anchor in [`MAP_ANCHORS`] and asserts each occurrence falls inside a
    /// tabled function — or inside a helper that is itself a tabled map anchor. A fifth staging
    /// function, or a heavy map hidden in a new helper like `load_audio_encoder`, reds there rather
    /// than being silently uncovered.
    ///
    /// # What a source scan can and cannot see
    ///
    /// It **cannot** observe device bytes. It proves the releases are written and ordered, not that
    /// the allocator returned pages, and it says nothing about a component held alive by a path it
    /// does not name. The thing that *would* observe that is a weights-free behavioral seam — the
    /// MLX sibling's `MemoryExecutionRegistration` shape, with per-route fixtures a harness executes
    /// without a checkpoint — and that is sc-18660's scope. Nothing in this crate can execute
    /// `generate_impl` without a ~143 GB snapshot, so this is the strongest guard available at this
    /// size: deliberately blunt, in exchange for being exact about the regression that was live.
    ///
    /// # The warm path is the deliberate exception
    ///
    /// A resident request keeps the components it loads warm between requests instead of dropping
    /// them — only after `memory_strategy::video_warm_estimate` says they fit the device together
    /// (see the module docs). Each phase therefore reads `if keep { warm.… = Some(…) } else {
    /// drop(…) }`: the staged branch still drops and releases exactly as this table pins, and the
    /// device release still follows every phase on both branches.
    fn staged_phases() -> [(&'static str, &'static [Phase]); 4] {
        [
            // Every staged conditioner pass — t2va, fl2va, ref2va and the training caption batch —
            // delegates its lifetime to this scope; pin the map and release at their owner.
            (
                "fn with_conditioner<T>(",
                &[(
                    "the 66.7 GB Qwen3-VL-32B text encoder",
                    &["load_conditioner("],
                    &["drop(te);"],
                )],
            ),
            // The fl2va and ref2va presentations both run the tower through this scope.
            (
                "fn with_vision_tower<T>(",
                &[(
                    "the Qwen3-VL vision tower",
                    &["load_vision_tower("],
                    &["drop(vision);"],
                )],
            ),
            (
                "fn render(",
                &[
                    (
                        "the 10.4 GB video VAE, keyframe encode",
                        &["MiniMaxH3VideoVae::load("],
                        &["drop(vae);"],
                    ),
                    (
                        // `load_task_dit` is the single seam that maps the partition AND folds any
                        // staged LoRA (sc-18728), so the anchor tracks it rather than the inner
                        // `MiniMaxH3Dit::load` — which is now one call deeper and outside this
                        // function's body, where a scan of `render` cannot see it.
                        "the 66.3 GB DiT",
                        &["self.load_task_dit("],
                        &["drop(model);"],
                    ),
                    (
                        "the 10.4 GB video VAE, decode",
                        &["MiniMaxH3VideoVae::load_decode_only("],
                        &["drop(vae);"],
                    ),
                    (
                        "the audio VAE, decode",
                        &["self.load_audio_vae(", "MiniMaxH3AudioVae::from_weights("],
                        &["drop(w);", "drop(vae);"],
                    ),
                ],
            ),
            // The `ref2va` render. **The DiT phase is the one that matters for sc-17157**: it maps
            // ONE 66 GB partition, chosen by `MiniMaxH3Task::partition()`, and drops it before the
            // decode VAEs. The two partitions are byte-identical in size, so a build that mapped
            // both would double the sequential peak the manifest admits cards against.
            (
                "fn generate_composed(",
                &[
                    (
                        "the 10.4 GB video VAE + the audio VAE encoder, reference encode",
                        &["MiniMaxH3VideoVae::load(", "self.load_audio_encoder("],
                        &["drop(vae);", "drop(audio_enc);"],
                    ),
                    (
                        // Same seam as `render`'s DiT phase: `load_task_dit` maps the partition
                        // AND folds any staged LoRA, so the inner `MiniMaxH3Dit::load` is one call
                        // deeper and outside this function's body.
                        "the 66.3 GB task DiT",
                        &["self.load_task_dit("],
                        &["drop(model);"],
                    ),
                    (
                        "the 10.4 GB video VAE, decode",
                        &["MiniMaxH3VideoVae::load_decode_only("],
                        &["drop(vae);"],
                    ),
                    (
                        "the audio VAE, decode",
                        &["self.load_audio_vae(", "MiniMaxH3AudioVae::from_weights("],
                        &["drop(w);", "drop(vae);"],
                    ),
                ],
            ),
        ]
    }

    /// **The staging itself is pinned — not merely the policy field.** See [`staged_phases`] and
    /// the long note above it for what this scan can and cannot see.
    #[test]
    fn every_heavy_component_is_released_before_the_next_one_is_mapped() {
        let staged = staged_phases();
        let src = production_source();
        for (signature, phases) in staged {
            let body = body_of(&src, signature);
            // An unbalanced brace inside a string literal defeats the matcher, and a body that ran
            // long would scan a sibling's staging as its own. Fail loudly on that rather than
            // passing on borrowed evidence. (Overrunning the last function instead hits EOF, which
            // `body_of` reports as unbalanced braces.)
            for (other, _) in staged {
                assert!(
                    other == signature || !body.contains(other),
                    "the extracted body of `{signature}` ran into `{other}`"
                );
            }

            let mut cursor = 0usize;
            for (phase, maps, releases) in phases {
                let mut first_map = usize::MAX;
                for m in *maps {
                    let at = cursor
                        + body[cursor..].find(m).unwrap_or_else(|| {
                            panic!(
                                "{signature} / {phase}: `{m}` no longer appears after the previous \
                                 phase's device release. Either the component is gone or the phase \
                                 order changed, and the measured sequential peak describes neither"
                            )
                        });
                    first_map = first_map.min(at);
                }
                let mut last_release = first_map;
                for r in *releases {
                    let at = first_map
                        + body[first_map..].find(r).unwrap_or_else(|| {
                            panic!(
                                "{signature} / {phase}: `{r}` is missing after the component is \
                                 mapped. A heavy component mapped and never dropped turns the \
                                 sequential peak into a SUM, and the manifest's measured \
                                 vramGbByTier admits cards against the max"
                            )
                        });
                    last_release = last_release.max(at);
                }
                cursor = last_release
                    + body[last_release..].find(RELEASE).unwrap_or_else(|| {
                        panic!(
                            "{signature} / {phase}: no `{RELEASE}` between this phase's last drop \
                             and the end of the function"
                        )
                    })
                    + RELEASE.len();
            }

            // Exhaustive for this function: a phase added without a release must not be able to
            // hide behind the phases that have one.
            let found = body.matches(RELEASE).count();
            assert_eq!(
                found,
                phases.len(),
                "{signature} has {found} `{RELEASE}` call(s) for {} pinned phase(s) — if a phase \
                 was added, add it to the table in this test so it is pinned too",
                phases.len()
            );
        }
    }

    /// **Every render arm evicts the AdaLN projections, so the contract's exclusion is honest.**
    ///
    /// `memory_strategy::adaln_component` declares 26.02 GB of DiT weights as
    /// `PrecomputedThenEvicted`. sc-17157 added a **second** render arm (`generate_composed`), and a
    /// doc comment cannot see a third; an arm that kept the projections resident would leave the
    /// contract declaring a saving that render does not deliver — the OOM direction.
    ///
    /// Both arms build their velocity model through `JointDit::from_prepared`, whose
    /// `PreparedJointDit` is either the warm one or `PreparedJointDit::prepare`'s, and `prepare`
    /// always evicts (`dit::model` has no resident variant of it). So: the production source must
    /// construct no `JointDit::new(` at all (the only constructor that takes a residency), and
    /// each arm must prepare its freshly mapped DiT. The counts are derived, not maintained.
    #[test]
    fn every_joint_dit_construction_evicts_the_adaln_projections() {
        let src = production_source();
        assert_eq!(
            src.matches("JointDit::new(").count(),
            0,
            "a render arm constructs `JointDit::new`, which can keep the AdaLN projections \
             resident; build it from a `PreparedJointDit` instead"
        );
        for arm in ["fn render(", "fn generate_composed("] {
            let body = body_of(&src, arm);
            assert_eq!(
                body.matches("PreparedJointDit::prepare(").count(),
                1,
                "{arm} must evict through `PreparedJointDit::prepare` when it maps the DiT"
            );
            assert_eq!(
                body.matches("JointDit::from_prepared(").count(),
                1,
                "{arm} must build its velocity model from the prepared (evicted) DiT"
            );
        }
    }

    /// **No heavy component is mapped outside a staged phase.**
    ///
    /// The table in [`staged_phases`] is hand-written, so on its own it pins only what someone
    /// remembered to list. This closes that: every occurrence of every anchor in [`MAP_ANCHORS`]
    /// must fall inside one of the tabled function bodies, or inside a [`DELEGATED_HELPERS`] body
    /// whose caller lists it as a map anchor. A sixth staging function — or a heavy map dropped
    /// into a new helper, which is exactly the shape `load_audio_encoder` has — reds here.
    ///
    /// Both halves of the pairing are asserted: every delegated helper must really be named as a
    /// map anchor by some phase, so the exemption list cannot quietly grow into a hole.
    #[test]
    fn every_heavy_map_is_inside_a_staged_phase() {
        let src = production_source();
        let staged = staged_phases();

        // The covered spans: the tabled function bodies, plus the delegated helpers'.
        let mut covered: Vec<String> = staged
            .iter()
            .map(|(signature, _)| body_of(&src, signature))
            .collect();
        for helper in DELEGATED_HELPERS {
            // `fn load_audio_vae(` -> `self.load_audio_vae(` (a method) or `load_conditioner(` (a
            // free function), the anchor a phase must name.
            let call = helper.trim_start_matches("fn ");
            let anchor = format!("self.{call}");
            let named = staged
                .iter()
                .flat_map(|(_, phases)| phases.iter())
                .any(|(_, maps, _)| maps.contains(&anchor.as_str()) || maps.contains(&call));
            assert!(
                named,
                "`{helper}` is exempted as a delegated helper but no phase names `{anchor}` as a \
                 map — the exemption would then be an uncovered hole"
            );
            covered.push(body_of(&src, helper));
        }

        for anchor in MAP_ANCHORS {
            let total = src.matches(anchor).count();
            let inside: usize = covered
                .iter()
                .map(|body| body.matches(anchor).count())
                .sum();
            assert!(
                total > 0,
                "`{anchor}` no longer appears in model.rs; if the component moved, this scan is \
                 watching nothing"
            );
            assert_eq!(
                inside,
                total,
                "{} of {total} `{anchor}` occurrence(s) in model.rs sit OUTSIDE every staged \
                 phase. A heavy component mapped outside the staging is invisible to the phase \
                 table and turns the measured sequential peak into a sum",
                total - inside
            );
        }
    }

    /// A resident request on a device with no CUDA free-memory figure — or on a source whose
    /// headers cannot price a warm set — keeps nothing warm and stages, and so does a staged
    /// request. (Off CUDA both answers are `false` whatever the request; the staged/streamed
    /// predicate itself is pinned by `crate::warm`'s tests.) Every warm slot starts empty, and
    /// nothing held is nothing credited.
    #[test]
    fn a_request_that_cannot_price_or_fit_its_warm_set_stages() {
        let tmp = tempfile::tempdir().unwrap();
        let model = MiniMaxH3::load(&LoadSpec::new(WeightsSource::Dir(staged_root(&tmp)))).unwrap();
        let mut warm = VideoWarm::default();
        assert!(warm.is_empty());
        let resident = request(1344, 768);
        assert!(crate::warm::keeps_components_warm(&resident));
        assert!(!model
            .decide_warm(&resident, MiniMaxH3Task::T2va, 50, None, &mut warm)
            .unwrap());
        let mut staged = request(1344, 768);
        staged.memory = Some(candle_gen::gen_core::GenerationMemory {
            stage_residency: true,
            ..Default::default()
        });
        assert!(!model
            .decide_warm(&staged, MiniMaxH3Task::T2va, 50, None, &mut warm)
            .unwrap());
        assert!(warm.is_empty());

        assert_eq!(warm.held_bytes(), 0);
        assert_eq!(
            model.retained_weight_bytes(),
            None,
            "nothing held, nothing credited"
        );
    }

    /// **The audio VAE's encode half is pinned to f32 and does NOT follow the provider's dtype.**
    ///
    /// diffusers' `_keep_in_fp32_modules` is the contract, and the whole of it lives at one call
    /// site. The plausible regression is a tidy-up to `self.dtype` — which is `BF16` — producing a
    /// reference soundtrack encoded at the wrong precision with no diagnostic and no shape change.
    /// Asserting `posterior.dtype() == F32` in the parity suite cannot see this: that follows from
    /// the dtype the *test* passed in.
    #[test]
    fn the_audio_encoder_is_pinned_to_f32_not_the_provider_dtype() {
        use crate::audio_vae_encoder::ENCODER_DTYPE;
        assert_eq!(ENCODER_DTYPE, DType::F32);
        // ...and the provider's own dtype is genuinely a different one, or the pin is vacuous.
        let tmp = tempfile::tempdir().unwrap();
        let model = MiniMaxH3::load(&LoadSpec::new(WeightsSource::Dir(staged_root(&tmp)))).unwrap();
        assert_eq!(model.dtype, DType::BF16);
        assert_ne!(model.dtype, ENCODER_DTYPE);

        // Three: the `use`, the weight map, and the encoder itself. Both consumers must read it —
        // a map at bf16 feeding an f32 encoder is the same defect one layer up.
        let body = body_of(&production_source(), "fn load_audio_encoder(");
        assert_eq!(
            body.matches("ENCODER_DTYPE").count(),
            3,
            "both the weight map and the encoder must be built at ENCODER_DTYPE: {body}"
        );
        assert!(
            !body.contains("self.dtype"),
            "load_audio_encoder must not read the provider's bf16 store dtype: {body}"
        );
    }

    /// A staged snapshot root with every unconditionally-required component dir — enough for
    /// `load` to succeed.
    ///
    /// Each directory carries a **shard**, because a component dir is only satisfied by one: an
    /// empty directory was accepted until sc-17157's review, which is the same mid-render failure
    /// the load-time check exists to eliminate.
    pub(super) fn staged_root(tmp: &tempfile::TempDir) -> PathBuf {
        let root = tmp.path().to_path_buf();
        for c in REQUIRED_COMPONENT_DIRS {
            stage_component(&root, c);
        }
        root
    }

    /// One component directory with a single (empty) `.safetensors` shard and a **dense**
    /// `config.json` in it.
    ///
    /// The `config.json` is not decoration: since sc-20267 `MiniMaxH3::load` resolves the tier and
    /// requires each tiered component's `config.json` — the marker file whose `quantization` block
    /// says which tier is staged, and the file `MiniMaxH3Dit::load_from_dir` would open at render time
    /// anyway. `mlx_gen_minimax_h3::model::load` probes it eagerly too. A component with no
    /// `config.json` is the interrupted-download shape, so a fixture without one is not a
    /// well-formed snapshot.
    fn stage_component(root: &Path, component: &str) {
        stage_component_at(&root.join(component), None);
    }

    /// [`stage_component`] at an explicit directory, optionally carrying a **packed** tier marker at
    /// `bits` and [`candle_gen::quant::MLX_GROUP_SIZE`].
    ///
    /// `None` writes a dense config (no `quantization` block) — the `bf16` tier's shape.
    fn stage_component_at(dir: &Path, packed_bits: Option<i32>) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("model-00001-of-00001.safetensors"), []).unwrap();
        let config = match packed_bits {
            Some(bits) => format!(
                r#"{{"quantization": {{"bits": {bits}, "group_size": {}}}}}"#,
                candle_gen::quant::MLX_GROUP_SIZE
            ),
            None => r#"{"num_layers": 50}"#.to_owned(),
        };
        std::fs::write(dir.join("config.json"), config).unwrap();
    }

    /// A staged **packed tier** DiT directory outside the snapshot root, as a component override — the
    /// split-install shape the manifest's per-tier subtrees produce.
    fn staged_tier_dit(tmp: &tempfile::TempDir, tier: &str, bits: i32) -> PathBuf {
        let dir = tmp.path().join("tiers").join(tier).join(BASE_DIT_PARTITION);
        stage_component_at(&dir, Some(bits));
        dir
    }

    /// A staged root that also carries the `ref2va` reference partition.
    fn staged_root_with_reference(tmp: &tempfile::TempDir) -> PathBuf {
        let root = staged_root(tmp);
        stage_component(&root, REFERENCE_DIT_PARTITION);
        root
    }

    /// A `LoadSpec` adapter spec at `path` and `kind`, with the two model-specific knobs optional.
    fn adapter_spec(
        path: PathBuf,
        kind: candle_gen::gen_core::AdapterKind,
        pass_scales: Option<Vec<f32>>,
        moe_expert: Option<candle_gen::gen_core::MoeExpert>,
    ) -> AdapterSpec {
        AdapterSpec {
            path,
            scale: 1.0,
            kind,
            pass_scales,
            moe_expert,
        }
    }

    /// A **real** sparse `.safetensors` adapter beside the staged snapshot, at roughly the published
    /// `lightx2v/Minimax-h3-Turbo` export's size.
    ///
    /// The tests below used to name an absent `/turbo.safetensors`, because retention and knob
    /// refusal need no real file. Since sc-18650 an adapter that cannot be sized is refused at
    /// `load` — see `crate::memory_strategy::adapter_overlay_bytes` — so they stage one. Nothing
    /// about what they assert changes: the file is never opened at load, only `stat`ed, and it is a
    /// sibling of the component dirs rather than inside one, so no component's bytes move.
    fn staged_adapter(tmp: &tempfile::TempDir) -> PathBuf {
        let path = tmp.path().join("turbo.safetensors");
        std::fs::File::create(&path)
            .expect("adapter file")
            .set_len(636_512_768)
            .expect("sparse adapter");
        path
    }

    /// **A staged LoRA is CARRIED to the render, not dropped and not refused** (sc-18728).
    ///
    /// The predecessor of this test asserted the opposite — that `spec.adapters` was refused —
    /// because the seam did not exist. Now that it does, the property worth guarding flips: `load`
    /// must accept the spec **and** the loaded provider must still be holding it, because "accepted
    /// then discarded" is exactly the silent failure the old refusal existed to prevent, and it is
    /// indistinguishable from success at the `load` boundary alone.
    #[test]
    fn a_staged_lora_survives_load_rather_than_being_dropped() {
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);

        // Control: without adapters the same root loads and holds none.
        let bare = MiniMaxH3::load(&LoadSpec::new(WeightsSource::Dir(root.clone()))).unwrap();
        assert!(bare.adapters().is_empty());

        let spec = LoadSpec::new(WeightsSource::Dir(root)).with_adapters(vec![adapter_spec(
            staged_adapter(&tmp),
            candle_gen::gen_core::AdapterKind::Lora,
            None,
            None,
        )]);
        load(&spec).expect("a LoRA spec must load now that the seam is ported");

        let model = MiniMaxH3::load(&spec).unwrap();
        assert_eq!(
            model.adapters().len(),
            1,
            "the spec's adapters must be RETAINED — a provider that accepted and forgot them would \
             render at the base checkpoint with no error at all"
        );
        assert_eq!(model.adapters()[0].scale, 1.0);
    }

    /// **The two foreign adapter-shaped knobs this lane still cannot honor are refused by name.**
    ///
    /// Each is a field a caller can set on an otherwise-valid LoRA spec, and each is read by nothing
    /// in this crate. They are asserted **individually**, not as a set: a single "some knob is
    /// refused" arm would stay green if two of the three checks were deleted.
    ///
    /// The control at the top is what makes the arms attributable — the same path, the same scale,
    /// everything identical except the knob under test, loads cleanly.
    #[test]
    fn the_two_foreign_adapter_knobs_are_each_refused_individually() {
        use candle_gen::gen_core::{AdapterKind, MoeExpert};
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        let lora = staged_adapter(&tmp);
        let with =
            |a: AdapterSpec| LoadSpec::new(WeightsSource::Dir(root.clone())).with_adapters(vec![a]);

        // Control: a plain LoRA with neither knob set loads.
        load(&with(adapter_spec(
            lora.clone(),
            AdapterKind::Lora,
            None,
            None,
        )))
        .expect("the plain LoRA control must load — otherwise the arms prove nothing");

        for (spec, needle) in [
            (
                adapter_spec(lora.clone(), AdapterKind::Lora, Some(vec![1.0, 0.5]), None),
                "pass_scales",
            ),
            (
                adapter_spec(lora.clone(), AdapterKind::Lora, None, Some(MoeExpert::High)),
                "MoE expert",
            ),
        ] {
            // `Box<dyn Generator>` is not `Debug`, so `expect_err` is unavailable.
            let err = match load(&with(spec)) {
                Ok(_) => panic!("{needle} must be refused, not silently dropped"),
                Err(e) => e,
            };
            assert!(
                matches!(err, candle_gen::gen_core::Error::Unsupported(_)),
                "must be the contract-load-bearing Unsupported, not an opaque Msg: {err:?}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains(needle),
                "the refusal must name the knob it refused; wanted {needle:?}, got {msg}"
            );
        }
    }

    /// **The registry boundary carries the adapter-sizing refusal with its TYPED error** (sc-18650).
    ///
    /// `MiniMaxH3::load` runs the same probe inside `contract_for`, but that path returns
    /// `CandleError`, which has no `Unsupported` variant — so without the call in [`load`] a registry
    /// caller gets an opaque `Msg`. The same reason `requested_tier` is run at both boundaries.
    ///
    /// Both unsizable shapes are refused: a file that is really there and cannot be sized
    /// (`crate::adapters` reads safetensors out of a file's bytes whatever it is named, so a `.bin`
    /// export would install and be charged nothing), and one that is **absent** — exact-0 there holds
    /// only at the probe instant, while the contract is cached at load and the factors are installed
    /// per render.
    ///
    /// The final arm pins the absent-file case independently from the malformed-file case above.
    #[test]
    fn an_unsizable_adapter_is_refused_at_the_registry_boundary_with_the_typed_error() {
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        let refusal = |spec: LoadSpec| -> candle_gen::gen_core::Error {
            // `Box<dyn Generator>` is not `Debug`, so `expect_err` is unavailable.
            match load(&spec) {
                Ok(_) => panic!("an adapter that cannot be sized must be refused"),
                Err(e) => e,
            }
        };
        let with =
            |a: AdapterSpec| LoadSpec::new(WeightsSource::Dir(root.clone())).with_adapters(vec![a]);

        // Control: a real, sizable adapter loads — otherwise the arms below prove nothing.
        load(&with(adapter_spec(
            staged_adapter(&tmp),
            candle_gen::gen_core::AdapterKind::Lora,
            None,
            None,
        )))
        .expect("a sizable adapter must load");

        let misnamed = tmp.path().join("turbo.bin");
        std::fs::File::create(&misnamed)
            .unwrap()
            .set_len(636_512_768)
            .unwrap();
        for (spec, needle) in [
            (
                adapter_spec(
                    misnamed,
                    candle_gen::gen_core::AdapterKind::Lora,
                    None,
                    None,
                ),
                "turbo.bin",
            ),
            (
                adapter_spec(
                    PathBuf::from("/turbo.safetensors"),
                    candle_gen::gen_core::AdapterKind::Lora,
                    None,
                    None,
                ),
                "/turbo.safetensors",
            ),
        ] {
            let err = refusal(with(spec));
            assert!(
                matches!(err, candle_gen::gen_core::Error::Unsupported(_)),
                "must be the contract-load-bearing Unsupported, not an opaque Msg: {err:?}"
            );
            assert!(
                err.to_string().contains(needle),
                "the refusal must name the adapter it could not size; wanted {needle:?}, got {err}"
            );
        }
    }

    /// A solid RGB image of the given extent, for the reference-request fixtures.
    fn ref_image(w: u32, h: u32) -> Image {
        Image {
            width: w,
            height: h,
            pixels: vec![0u8; (w * h * 3) as usize],
        }
    }

    fn ref_track() -> candle_gen::gen_core::AudioTrack {
        candle_gen::gen_core::AudioTrack {
            samples: vec![0.0; 64],
            sample_rate: 32_000,
            channels: 1,
            stems: Vec::new(),
        }
    }

    fn ref_conditioning() -> candle_gen::gen_core::Conditioning {
        candle_gen::gen_core::Conditioning::Reference {
            image: ref_image(64, 64),
            strength: Some(1.0),
        }
    }

    /// SW-7522: the loaded generator's NAG price is the shared H3 law, keyed on whether its contract
    /// carries the native allocation facts whose row bound already packs the NAG rows. NAG off
    /// prices nothing; without native facts a negative longer than the 4096-row cap prices its rows
    /// over the whole clip, never below the one-frame shared default. Metadata only.
    #[test]
    fn video_nag_price_follows_the_native_row_bound() {
        use candle_gen::gen_core::{NagConfig, NagRequestShape};
        let tmp = tempfile::tempdir().unwrap();
        let generator = load(&LoadSpec::new(WeightsSource::Dir(
            staged_root_with_reference(&tmp),
        )))
        .unwrap();
        let native = generator
            .memory_strategy_contract()
            .and_then(|contract| contract.phase_facts.as_ref())
            .is_some_and(|facts| facts.native_quant.is_some());
        let mut req = GenerationRequest {
            prompt: "a cellist on a rooftop".into(),
            width: 1344,
            height: 768,
            frames: Some(124),
            ..Default::default()
        };
        assert_eq!(generator.request_nag_workspace_bytes(&req).unwrap(), None);
        req.features.nag = Some(NagConfig {
            negative_prompt: "a".repeat(5000),
            ..Default::default()
        });
        let capabilities = &generator.descriptor().capabilities;
        let price = generator.request_nag_workspace_bytes(&req).unwrap();
        assert_eq!(
            price,
            gen_core_h3::h3_image_nag::video_request_nag_workspace_bytes(
                capabilities,
                &req,
                native
            )
            .unwrap()
        );
        if native {
            assert_eq!(price, Some(0));
        } else {
            let default = candle_gen::gen_core::nag_request_workspace_bytes(
                capabilities,
                &req,
                NagRequestShape::of(&req),
            )
            .unwrap()
            .unwrap();
            assert!(price.unwrap() > default);
        }
    }

    /// SW-7522: the audio+video route declares the one H3 NAG capability (the shared DiT's
    /// workspace), so an active NAG validates on the text, keyframe and reference routes, resolves
    /// with every step guided, and NAG off (phi or alpha 0) resolves to nothing. CFG, a CFG negative
    /// prompt, PAG, a blank NAG prompt and NAG beside Veda sparse attention are refused, the last
    /// typed. Metadata only: no weight is read.
    #[test]
    fn video_nag_capability_resolves_reports_and_refuses_cfg_pag_and_veda() {
        use candle_gen::gen_core::{
            Conditioning, NagConfig, NagExecutionReport, PagConfig, VedaRequest,
        };
        let d = descriptor();
        let capability = gen_core_h3::h3_image_nag::minimax_h3_video_nag_capability();
        assert_eq!(d.capabilities.nag, Some(capability));
        let dit = crate::dit::MiniMaxH3DitConfig::default();
        let workspace = capability.workspace.unwrap();
        assert_eq!(
            [
                workspace.hidden_size,
                workspace.intermediate_size,
                workspace.text_embedding_width,
                workspace.image_patch_edge,
            ],
            [
                dit.num_attention_heads * dit.attention_head_dim,
                dit.ffn_dim,
                dit.text_dim,
                // One DiT row per 32 x 32 pixels of a frame: the VAE's 16x stride by the 2x2 patch.
                SPATIAL_STRIDE as usize,
            ]
            .map(|n| n as u32)
        );

        let tmp = tempfile::tempdir().unwrap();
        let generator = load(&LoadSpec::new(WeightsSource::Dir(
            staged_root_with_reference(&tmp),
        )))
        .unwrap();
        let guided = |conditioning: Vec<Conditioning>| {
            let mut req = GenerationRequest {
                prompt: "a cellist on a rooftop".into(),
                width: 1344,
                height: 768,
                conditioning,
                ..Default::default()
            };
            req.features.nag = Some(NagConfig {
                negative_prompt: "blurry, distorted".into(),
                ..Default::default()
            });
            req
        };
        let keyframe = Conditioning::Keyframe {
            image: ref_image(256, 256),
            frame_idx: 0,
            strength: 1.0,
        };
        let routes = [vec![], vec![keyframe], vec![ref_conditioning()]];
        for conditioning in &routes {
            let req = guided(conditioning.clone());
            generator.validate(&req).unwrap();
            let nag = d.capabilities.resolve_nag(&req).unwrap().unwrap();
            assert_eq!(
                nag.execution_report(DEFAULT_STEPS),
                NagExecutionReport {
                    phi: 4.0,
                    tau: 2.5,
                    alpha: 0.25,
                    active_steps: DEFAULT_STEPS,
                }
            );
        }
        for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
            let mut off = guided(vec![]);
            let nag = off.features.nag.as_mut().unwrap();
            (nag.phi, nag.alpha) = (phi, alpha);
            generator.validate(&off).unwrap();
            assert!(d.capabilities.resolve_nag(&off).unwrap().is_none());
        }

        type Change = fn(&mut GenerationRequest);
        let refused: [(&str, Change); 4] = [
            ("CFG", |r| r.guidance = Some(4.0)),
            ("a CFG negative prompt", |r| {
                r.negative_prompt = Some("low quality".into())
            }),
            ("PAG", |r| {
                r.features.pag = Some(PagConfig {
                    scale: 1.2,
                    ..Default::default()
                })
            }),
            ("a blank NAG prompt", |r| {
                r.features.nag.as_mut().unwrap().negative_prompt = " ".into()
            }),
        ];
        for (what, change) in refused {
            let mut req = guided(vec![]);
            change(&mut req);
            assert!(generator.validate(&req).is_err(), "{what}");
        }
        let veda = |mut req: GenerationRequest| {
            req.extensions.h3_mut().veda = Some(VedaRequest {
                enabled: true,
                ..Default::default()
            });
            req
        };
        for conditioning in &routes {
            assert!(matches!(
                generator.validate(&veda(guided(conditioning.clone()))),
                Err(gen_core::Error::Unsupported(message)) if message.contains("Veda")
            ));
        }
        // Veda alone, and Veda beside NAG off, still validate.
        let mut off = veda(guided(vec![]));
        off.features.nag.as_mut().unwrap().phi = 0.0;
        generator.validate(&off).unwrap();
        let mut plain = off;
        plain.features.nag = None;
        generator.validate(&plain).unwrap();
    }

    /// **All three reference modalities BIND, individually and combined** — the descriptor
    /// advertises them and `Generator::validate` admits them (sc-17157).
    ///
    /// The control is the point: before this story every one of these was a typed `Unsupported`,
    /// so a build that reverted the descriptor entry fails here rather than silently dropping
    /// Ref2VA back to a refusal.
    #[test]
    fn every_reference_modality_binds_individually_and_combined() {
        use candle_gen::gen_core::Conditioning;

        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root_with_reference(&tmp);
        let generator = load(&LoadSpec::new(WeightsSource::Dir(root))).unwrap();

        let base = GenerationRequest {
            prompt: "a cellist on a rooftop".into(),
            width: 1344,
            height: 768,
            ..Default::default()
        };
        generator.validate(&base).expect("the bare request");

        let image = ref_conditioning();
        let video = Conditioning::ReferenceVideo {
            // 24, not 4: at 24 fps source == kept, and `MIN_REFERENCE_CLIP_FRAMES` is 22.
            // A 4-frame clip is REFUSED by `validate` now, which is the point of the floor.
            frames: vec![ref_image(64, 64); 24],
            fps: 24.0,
            audio: None,
        };
        let audio = Conditioning::ReferenceAudio {
            audio: ref_track(),
            strength: None,
        };

        // Individually. Audio is never alone (`crate::reference`), so it is paired with an image —
        // and that pairing rule is asserted on its own below.
        for (name, conditioning) in [
            ("image", vec![image.clone()]),
            ("video", vec![video.clone()]),
            ("audio", vec![image.clone(), audio.clone()]),
        ] {
            let req = GenerationRequest {
                conditioning,
                ..base.clone()
            };
            generator
                .validate(&req)
                .unwrap_or_else(|e| panic!("a {name} reference must bind: {e}"));
        }

        // Combined, at the per-modality caps: 9 images + 2 clips + 1 audio = 12, the combined cap.
        let mut combined = vec![image.clone(); 9];
        combined.extend(vec![video.clone(); 2]);
        combined.push(audio.clone());
        assert_eq!(combined.len(), 12);
        generator
            .validate(&GenerationRequest {
                conditioning: combined,
                ..base.clone()
            })
            .expect("all three modalities combined, exactly at the 12-reference cap");

        // An audio-only request is refused — a waveform never reaches the conditioner.
        let e = generator
            .validate(&GenerationRequest {
                conditioning: vec![audio],
                ..base.clone()
            })
            .expect_err("audio alone leaves the visual stream unconditioned");
        assert!(e.to_string().contains("cannot be used on its own"), "{e}");

        // SW-6060: keyframes beside references compose on the reference checkpoint (upstream
        // packs `minimax_keyframes` beside `minimax_refs`); an explicit base checkpoint, which
        // cannot present the references, is refused rather than silently re-routed.
        let keyframe = Conditioning::Keyframe {
            image: ref_image(64, 64),
            frame_idx: 0,
            strength: 1.0,
        };
        let mut both = GenerationRequest {
            conditioning: vec![keyframe, image],
            ..base
        };
        generator.validate(&both).unwrap();
        assert_eq!(
            MiniMaxH3Task::resolve_request(&both).unwrap().0,
            MiniMaxH3Task::Ref2va
        );
        both.extensions.h3_mut().checkpoint = Some(gen_core::H3Checkpoint::Base);
        let e = generator
            .validate(&both)
            .expect_err("references cannot ride on an explicit base checkpoint");
        assert!(matches!(e, gen_core::Error::Unsupported(_)), "{e}");
    }

    /// **Over-cap is rejected at the ENGINE boundary**, with a message naming the cap it tripped.
    ///
    /// Each pass sends exactly one reference over one cap against a control at that same cap, so a
    /// refusal cannot be credited to a different gate — and the `12 = 9 + 2 + 1` control above
    /// shows the combined cap is not simply refusing everything.
    #[test]
    fn an_over_cap_reference_request_is_rejected_at_the_engine_boundary() {
        use candle_gen::gen_core::Conditioning;

        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root_with_reference(&tmp);
        let generator = load(&LoadSpec::new(WeightsSource::Dir(root))).unwrap();
        let base = GenerationRequest {
            prompt: "a cellist on a rooftop".into(),
            width: 1344,
            height: 768,
            ..Default::default()
        };

        let image = || ref_conditioning();
        let video = || Conditioning::ReferenceVideo {
            // 24, not 4: at 24 fps source == kept, and `MIN_REFERENCE_CLIP_FRAMES` is 22.
            // A 4-frame clip is REFUSED by `validate` now, which is the point of the floor.
            frames: vec![ref_image(64, 64); 24],
            fps: 24.0,
            audio: None,
        };
        let audio = || Conditioning::ReferenceAudio {
            audio: ref_track(),
            strength: None,
        };

        // (name, at-cap request, over-cap request, the substring the refusal must carry)
        let mut over_total = vec![image(); 9];
        over_total.extend(vec![video(); 3]);
        over_total.extend(vec![audio(); 3]);
        let mut at_total = vec![image(); 9];
        at_total.extend(vec![video(); 2]);
        at_total.push(audio());

        let mut audio_at = vec![image()];
        audio_at.extend(vec![audio(); 3]);
        let mut audio_over = vec![image()];
        audio_over.extend(vec![audio(); 4]);

        for (name, at_cap, over_cap, expect) in [
            (
                "images",
                vec![image(); 9],
                vec![image(); 10],
                "at most 9 image",
            ),
            (
                "clips",
                vec![video(); 3],
                vec![video(); 4],
                "at most 3 video",
            ),
            ("audio", audio_at, audio_over, "at most 3 audio"),
            (
                "combined",
                at_total,
                over_total,
                "at most 12 references in total",
            ),
        ] {
            generator
                .validate(&GenerationRequest {
                    conditioning: at_cap,
                    ..base.clone()
                })
                .unwrap_or_else(|e| {
                    panic!("{name}: the AT-cap request must be admitted, else the gate is off by one: {e}")
                });
            let e = match generator.validate(&GenerationRequest {
                conditioning: over_cap,
                ..base.clone()
            }) {
                Ok(()) => panic!("{name}: the over-cap request must be refused"),
                Err(e) => e.to_string(),
            };
            assert!(e.contains(expect), "{name}: {e}");
        }
    }

    /// **The task selects the checkpoint, and only `ref2va` moves.**
    ///
    /// The two partitions are structurally indistinguishable — same config, same 638 tensor names —
    /// so this mapping is the *only* thing standing between a `ref2va` request and a plausible
    /// render off the wrong 66 GB.
    #[test]
    fn the_task_picks_the_partition_and_only_ref2va_moves() {
        assert_eq!(MiniMaxH3Task::T2va.partition(), BASE_DIT_PARTITION);
        assert_eq!(MiniMaxH3Task::Fl2va.partition(), BASE_DIT_PARTITION);
        assert_eq!(MiniMaxH3Task::Ref2va.partition(), REFERENCE_DIT_PARTITION);
        assert_ne!(BASE_DIT_PARTITION, REFERENCE_DIT_PARTITION);

        // SW-6060: the shared resolver — keyframes and references compose rather than refuse.
        let task = |keyframes: usize, references: usize| {
            MiniMaxH3Task::from_resolution(
                &gen_core_h3::h3_task::resolve_task(
                    gen_core_h3::h3_task::H3ConditioningShape {
                        keyframes,
                        native_references: references,
                        ..Default::default()
                    },
                    None,
                )
                .unwrap(),
            )
        };
        assert_eq!(task(0, 0), MiniMaxH3Task::T2va);
        assert_eq!(task(1, 0), MiniMaxH3Task::Fl2va);
        assert_eq!(task(0, 1), MiniMaxH3Task::Ref2va);
        assert_eq!(task(1, 1), MiniMaxH3Task::Ref2va);
        let base = gen_core_h3::h3_task::resolve_task(
            gen_core_h3::h3_task::H3ConditioningShape {
                keyframes: 1,
                native_references: 1,
                ..Default::default()
            },
            Some(gen_core::H3Checkpoint::Base),
        )
        .unwrap_err();
        assert!(matches!(base, gen_core::Error::Unsupported(_)), "{base}");

        // Only the reference task runs the tower over references; `t2va` has no visual source.
        assert!(!MiniMaxH3Task::T2va.needs_vision_tower());
        assert!(MiniMaxH3Task::Fl2va.needs_vision_tower());
        assert!(MiniMaxH3Task::Ref2va.needs_vision_tower());
    }

    /// `request_references` preserves the request's **order** across modalities, because that order
    /// fixes the presentation labels and advances the shared rotary clock.
    ///
    /// The assertion is on the interleaved sequence, not on counts: a grouping implementation (the
    /// obvious one) produces the same counts and a different request.
    #[test]
    fn the_reference_list_keeps_the_requests_order_across_modalities() {
        use candle_gen::gen_core::Conditioning;

        let req = GenerationRequest {
            prompt: "p".into(),
            conditioning: vec![
                Conditioning::ReferenceVideo {
                    // 30 at 30 fps normalizes to 24 frames, clearing the 22-frame floor.
                    frames: vec![ref_image(64, 64); 30],
                    fps: 30.0,
                    audio: None,
                },
                ref_conditioning(),
                Conditioning::ReferenceAudio {
                    audio: ref_track(),
                    strength: None,
                },
                ref_conditioning(),
            ],
            ..Default::default()
        };
        let refs = request_references(&req).unwrap().expect("references");
        let kinds: Vec<crate::reference::ReferenceKind> =
            refs.as_slice().iter().map(|r| r.kind()).collect();
        use crate::reference::ReferenceKind::{Audio, Image as I, Video};
        assert_eq!(kinds, vec![Video, I, Audio, I]);

        // The clip's OWN rate survives the mapping — `VideoClip` could not carry it, and a rate
        // silently defaulted to 24 plays a 30 fps reference 25% fast with nothing to raise.
        match &refs.as_slice()[0] {
            crate::reference::Ref2VaReference::Video(v) => assert_eq!(v.fps, 30.0),
            other => panic!("expected a clip, got {other:?}"),
        }

        // A request with no reference of any modality is `None`, which is the t2va/fl2va
        // discriminator.
        assert!(request_references(&GenerationRequest {
            prompt: "p".into(),
            ..Default::default()
        })
        .unwrap()
        .is_none());
    }

    /// SW-6056: a RefMod-only request resolves to ref2va with no native reference (plain-text
    /// prompt), strength 0 drops the block (t2va), RefMods beside keyframes compose on the base
    /// checkpoint (SW-6060), and an out-of-range strength is refused at resolution.
    #[test]
    fn refmod_requests_resolve_to_ref2va() {
        use candle_gen::gen_core::refmod::{RefModLatentTensor, RefModSourceDtype};
        use candle_gen::gen_core::Conditioning;
        let refmod = |strength: f32| Conditioning::RefModLatent {
            latent: RefModLatentTensor::new(
                [24, 2, 8, 8],
                (0..24 * 2 * 64).map(|i| (i % 5) as f32).collect(),
                RefModSourceDtype::F16,
            )
            .unwrap(),
            strength,
            options: Default::default(),
        };
        let with = |conditioning: Vec<Conditioning>| GenerationRequest {
            prompt: "p".into(),
            conditioning,
            ..Default::default()
        };
        let refs = request_references(&with(vec![refmod(1.0)]))
            .unwrap()
            .expect("a RefMod is a reference");
        assert!(
            refs.is_empty(),
            "no native reference reaches the conditioner"
        );
        assert_eq!(refs.refmods().len(), 1);
        assert!(request_references(&with(vec![refmod(0.0)]))
            .unwrap()
            .is_none());
        let keyframe = Conditioning::Keyframe {
            image: ref_image(64, 64),
            frame_idx: 0,
            strength: 1.0,
        };
        // SW-6060: RefMods compose beside keyframes (on the base checkpoint the keyframes select).
        let composed = with(vec![keyframe, refmod(1.0)]);
        assert_eq!(
            request_references(&composed)
                .unwrap()
                .expect("the RefMod is still a reference block")
                .refmods()
                .len(),
            1
        );
        assert_eq!(
            MiniMaxH3Task::resolve_request(&composed).unwrap().0,
            MiniMaxH3Task::Fl2va
        );
        assert!(request_references(&with(vec![refmod(-0.5)])).is_err());
    }

    /// **A `q4` request RESOLVES the `q4` tier** — the inversion of the refusal this crate shipped
    /// before sc-20267, which turned every tier request into `Error::Unsupported`.
    ///
    /// This asserts on the **seam**, with non-default evidence, rather than on "it loaded": a load
    /// that silently ignored `spec.quantize` would also return `Ok`. So the staged tier dir is placed
    /// OUTSIDE the snapshot root and both halves are read back — `tier_paths().dit_dir` must be the
    /// staged path (not `root/transformer`, which is also present and dense), and `requested_tier()`
    /// must be `Q4`. A resolver that fell back to the root would produce a different path, and a
    /// mapping that dropped the request would produce `None`.
    ///
    /// **Resolution and reconcile only** — the name says so deliberately. The staged shards here are
    /// empty stubs, so nothing is decoded and no packed tensor is built; what is proven is that the
    /// request selects the tier, the on-disk marker is read, and a disagreeing tier is refused. The
    /// packed *load* is proven where weights exist: `tests/quant_policy.rs` drives real MLX triples
    /// through `crate::quant`, and the boogu tower tests drive the vision half.
    #[test]
    fn a_q4_request_resolves_and_reconciles_the_q4_tier() {
        let tmp = tempfile::tempdir().unwrap();
        // A complete flat DENSE snapshot, plus a packed q4 DiT staged elsewhere. The two disagree, so
        // whichever one the provider resolved is observable.
        let root = staged_root(&tmp);
        let staged = staged_tier_dit(&tmp, "q4", 4);

        let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone())).with_quant(Quant::Q4);
        spec.components.insert(
            crate::tier::DIT_COMPONENT.to_owned(),
            WeightsSource::Dir(staged.clone()),
        );
        // **Through the REGISTRY entry point first.** That is where the deleted refusal lived, so this
        // is the assertion that actually inverts the old test — a bare `MiniMaxH3::load` call still
        // passes with the wholesale `spec.quantize` refusal put back, which is the mutation that caught
        // this test's first draft.
        load(&spec).expect("a q4 request must be ADMITTED at the registry entry point");

        let provider =
            MiniMaxH3::load(&spec).expect("a q4 request over a staged q4 tier must load");

        assert_eq!(
            provider.requested_tier(),
            Some(crate::tier::Tier::Q4),
            "the request must reach the resolver as an asserted tier, not be dropped"
        );
        assert_eq!(
            provider.tier_paths().dit_dir,
            staged,
            "the DiT must come from the STAGED tier dir, not from root/transformer"
        );
        assert_ne!(
            provider.tier_paths().dit_dir,
            root.join(BASE_DIT_PARTITION),
            "a resolver that fell back to the root would render the dense checkpoint under a q4 request"
        );
        // The reference partition is the staged dir's SIBLING, so a split install is probed where the
        // directory actually is rather than under the snapshot root.
        assert_eq!(
            provider.tier_paths().reference_dit_dir,
            staged.with_file_name(REFERENCE_DIT_PARTITION)
        );
        // ...and the tier-agnostic components still resolve against the root.
        assert_eq!(provider.tier_paths().shared_root, root);

        // The marker really was read: the same staged dir under a q8 request is refused, so the
        // reconcile is doing work rather than accepting anything.
        let mut q8 = LoadSpec::new(WeightsSource::Dir(root)).with_quant(Quant::Q8);
        q8.components.insert(
            crate::tier::DIT_COMPONENT.to_owned(),
            WeightsSource::Dir(staged),
        );
        let err = match MiniMaxH3::load(&q8) {
            Ok(_) => panic!("a q8 request over a staged q4 tier must be refused"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("on-disk tier is authoritative"),
            "{err}"
        );
    }

    /// **`spec.quantize == None` is the third state, and it must NOT become `Tier::Bf16`.**
    ///
    /// A packed tier staged with no assertion loads — which is what MLX does
    /// (`reconcile_tier` admits `(Some(_), None)`) and what every pre-sc-19120 install needs, since
    /// the loaders recover the tier from `{base}.scales` regardless. Mapping `None` onto `Bf16` would
    /// make this a refusal and reject those installs.
    #[test]
    fn an_unasserted_request_admits_a_packed_tier_rather_than_demanding_dense() {
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        let staged = staged_tier_dit(&tmp, "q4", 4);

        let mut spec = LoadSpec::new(WeightsSource::Dir(root));
        spec.components.insert(
            crate::tier::DIT_COMPONENT.to_owned(),
            WeightsSource::Dir(staged.clone()),
        );
        assert!(spec.quantize.is_none(), "the premise of this test");
        let provider =
            MiniMaxH3::load(&spec).expect("a packed tier under NO assertion must be admitted");
        assert_eq!(
            provider.requested_tier(),
            None,
            "an absent request must stay absent — Bf16 is a positive assertion of denseness"
        );
        assert_eq!(provider.tier_paths().dit_dir, staged);

        // The group size is still validated on the unasserted path, because a mismatched group derives
        // a legal-looking wrong bit width instead of failing cleanly (sc-15154).
        let bad = tmp
            .path()
            .join("tiers")
            .join("bad")
            .join(BASE_DIT_PARTITION);
        std::fs::create_dir_all(&bad).unwrap();
        std::fs::write(bad.join("model-00001-of-00001.safetensors"), []).unwrap();
        std::fs::write(
            bad.join("config.json"),
            r#"{"quantization": {"bits": 4, "group_size": 32}}"#,
        )
        .unwrap();
        let mut spec = LoadSpec::new(WeightsSource::Dir(staged_root(&tmp)));
        spec.components.insert(
            crate::tier::DIT_COMPONENT.to_owned(),
            WeightsSource::Dir(bad),
        );
        let err = match MiniMaxH3::load(&spec) {
            Ok(_) => panic!("a group-32 tier must be refused even with no asserted tier"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("group_size 32"), "{err}");
    }

    /// **`Nvfp4` is refused by name, not mapped onto the `q4` tier.**
    ///
    /// It reports `bits() == 4`, so mapping it to `Tier::Q4` would let it reconcile *cleanly* against
    /// a `q4` marker and render int4-affine under an NVFP4 request — the silent numerics swap epic
    /// 11037's SC#5 forbids. The refusal must be the typed `Unsupported` at the registry boundary.
    #[test]
    fn an_nvfp4_request_is_refused_rather_than_reconciled_against_a_q4_marker() {
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        let staged = staged_tier_dit(&tmp, "q4", 4);

        let mut spec = LoadSpec::new(WeightsSource::Dir(root)).with_quant(Quant::Nvfp4);
        spec.components.insert(
            crate::tier::DIT_COMPONENT.to_owned(),
            WeightsSource::Dir(staged),
        );
        let err = match load(&spec) {
            Ok(_) => {
                panic!("an NVFP4 request must be refused — this family publishes no NVFP4 tier")
            }
            Err(e) => e,
        };
        assert!(
            matches!(err, candle_gen::gen_core::Error::Unsupported(_)),
            "must be the contract-load-bearing Unsupported, not an opaque Msg: {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("Nvfp4"),
            "the refusal must name the tier: {msg}"
        );
        assert!(
            msg.contains("E2M1") || msg.contains("different numerics"),
            "the refusal must say WHY it is not a q4 substitute: {msg}"
        );
        // And the advertised set agrees with the refusal.
        assert!(!descriptor()
            .capabilities
            .supported_quants
            .contains(&Quant::Nvfp4));
    }

    /// **The DiT is mapped from the RESOLVED tier dir, and the flat wrapper is off the render path.**
    ///
    /// `MAP_ANCHORS` watches `MiniMaxH3Dit::load_from_dir(`. If a render path ever went back to the
    /// `root`-joining `MiniMaxH3Dit::load(` wrapper, that scan would silently stop covering it *and*
    /// a staged tier would be ignored in favour of `root/transformer`. Both halves are asserted:
    /// the wrapper does not appear in production source, and `partition_dir` really returns the
    /// staged dirs.
    #[test]
    fn the_dit_is_mapped_from_the_resolved_tier_dir() {
        let src = production_source();
        assert!(
            src.contains("MiniMaxH3Dit::load_from_dir("),
            "the render path must map the DiT from a resolved directory"
        );
        assert!(
            !src.contains("MiniMaxH3Dit::load("),
            "the `root`-joining wrapper must not appear on any render path — it would ignore a \
             staged tier and fall back to root/transformer"
        );

        // ...and the mapping really is the staged dir, per partition.
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        let staged = staged_tier_dit(&tmp, "q4", 4);
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone())).with_quant(Quant::Q4);
        spec.components.insert(
            crate::tier::DIT_COMPONENT.to_owned(),
            WeightsSource::Dir(staged.clone()),
        );
        let provider = MiniMaxH3::load(&spec).expect("load");
        assert_eq!(provider.partition_dir(BASE_DIT_PARTITION).unwrap(), staged);
        assert_eq!(
            provider.partition_dir(REFERENCE_DIT_PARTITION).unwrap(),
            staged.with_file_name(REFERENCE_DIT_PARTITION),
            "the reference partition is the staged DiT's sibling"
        );
        assert!(
            provider.partition_dir("vae").is_err(),
            "a non-partition name is a programming error, not a silent fallback"
        );
    }

    fn write_continuity_fixture_shard(path: &Path, bytes: &[u8]) {
        let tensor =
            safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![bytes.len()], bytes)
                .unwrap();
        safetensors::serialize_to_file([("fixture.weight", tensor)], &None, path).unwrap();
    }

    #[test]
    fn carry_publication_checks_cancellation_before_calling_the_sink() {
        use gen_core::h3_continuity::{H3CarryCapture, H3CarryGeometry, H3CarrySink, H3Continuity};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let calls = Arc::new(AtomicUsize::new(0));
        for cancel_first in [true, false] {
            let mut req = request(64, 64);
            let count = Arc::clone(&calls);
            let cancel = req.cancel.clone();
            req.extensions.h3_mut().continuity = Some(H3Continuity {
                capture: Some(H3CarryCapture {
                    tail_frames: 1,
                    head_frames: None,
                    sink: H3CarrySink::new(move |_| {
                        count.fetch_add(1, Ordering::SeqCst);
                        cancel.cancel();
                    }),
                }),
                ..Default::default()
            });
            let geometry = H3CarryGeometry {
                width: 64,
                height: 64,
                frames: 124,
                video_rows_per_latent: 1,
                video_features: 1,
                audio_channels: 0,
                audio_features: 0,
            };
            let mut plan = gen_core_h3::h3_continuity::prepare(
                &req,
                &geometry,
                gen_core::H3Checkpoint::Base,
                [0; 32],
            )
            .unwrap()
            .unwrap();
            plan.record_sampling(7530, 3, 1.0, VIDEO_SIGMA_SHIFT);
            let publication = plan
                .build_publication(Some(vec![0.0]), vec![1.0], None, None, None)
                .unwrap();

            if cancel_first {
                req.cancel.cancel();
                assert!(matches!(
                    commit_continuity(&req, Some(publication)),
                    Err(gen_core::Error::Canceled)
                ));
                assert_eq!(calls.load(Ordering::SeqCst), 0);
            } else {
                commit_continuity(&req, Some(publication)).unwrap();
                assert!(
                    req.cancel.is_cancelled(),
                    "the sink requested cancellation after publication"
                );
                assert_eq!(calls.load(Ordering::SeqCst), 1);
            }
        }
    }

    #[test]
    fn split_reference_continuity_binds_the_effective_dit_weights() {
        let snapshot = tempfile::tempdir().unwrap();
        let tiers = tempfile::tempdir().unwrap();
        let root = staged_root(&snapshot);
        let base = staged_tier_dit(&tiers, "q4", 4);
        let reference = base.with_file_name(REFERENCE_DIT_PARTITION);
        stage_component_at(&reference, Some(4));
        let spec = LoadSpec::new(WeightsSource::Dir(root))
            .with_quant(Quant::Q4)
            .with_component(crate::tier::DIT_COMPONENT, WeightsSource::Dir(base.clone()));
        let provider = MiniMaxH3::load(&spec).unwrap();

        // Load the provider's paths from the existing metadata fixture, then stage tiny,
        // valid source files for the identity check. These files only represent content
        // identity, so the constructor need not price them as runnable checkpoint tensors.
        let shard = "model-00001-of-00001.safetensors";
        let reference_shard = reference.join(shard);
        write_continuity_fixture_shard(&base.join(shard), &[1]);
        write_continuity_fixture_shard(&reference_shard, &[2]);
        let base_id = provider
            .continuity_weights_seal(MiniMaxH3Task::T2va)
            .unwrap()
            .digest();
        let reference_seal = provider
            .continuity_weights_seal(MiniMaxH3Task::Ref2va)
            .unwrap();
        let reference_id = reference_seal.digest();
        assert_ne!(base_id, reference_id);
        reference_seal.verify_unchanged().unwrap();

        write_continuity_fixture_shard(&reference_shard, &[3, 4]);
        assert!(
            reference_seal.verify_unchanged().is_err(),
            "a reused source seal must reject the changed shard"
        );
        assert_ne!(
            provider
                .continuity_weights_seal(MiniMaxH3Task::Ref2va)
                .unwrap()
                .digest(),
            reference_id
        );
        assert_eq!(
            provider
                .continuity_weights_seal(MiniMaxH3Task::T2va)
                .unwrap()
                .digest(),
            base_id
        );
    }

    #[test]
    fn file_source_continuity_binds_the_effective_snapshot_codecs() {
        let snapshot = tempfile::tempdir().unwrap();
        let root = staged_root(&snapshot);
        let primary = root.join("primary.safetensors");
        write_continuity_fixture_shard(&primary, &[1]);
        let decoder = root.join("vae").join("model-00001-of-00001.safetensors");
        write_continuity_fixture_shard(&decoder, &[2]);
        let provider = MiniMaxH3::load(&LoadSpec::new(WeightsSource::File(primary))).unwrap();
        let before = provider
            .continuity_weights_seal(MiniMaxH3Task::T2va)
            .unwrap()
            .digest();

        write_continuity_fixture_shard(&decoder, &[3, 4]);
        assert_ne!(
            provider
                .continuity_weights_seal(MiniMaxH3Task::T2va)
                .unwrap()
                .digest(),
            before
        );
    }

    /// **The DiT, the text encoder and the VAEs may come from THREE DIFFERENT roots.**
    ///
    /// Not a hypothetical: the SceneWorks catalog's off-Mac tier install stages the DiT and the text
    /// encoder from the `SceneWorks/minimax-h3-mlx` rehost while the VAEs and tokenizer come from
    /// `MiniMaxAI/MiniMax-H3`, because only the two large components are published per tier. So a tier
    /// load must never assume one shared snapshot root, and the two tiered components must be resolved
    /// **independently of each other** (sc-19120) as well as of the root.
    #[test]
    fn the_two_tiered_components_resolve_from_separate_roots() {
        let tmp = tempfile::tempdir().unwrap();
        // The snapshot root carries ONLY the tier-agnostic components — no transformer/, no
        // text_encoder/. This is the off-Mac split-install shape.
        let root = tmp.path().join("shared");
        for c in TIER_AGNOSTIC_COMPONENT_DIRS {
            stage_component(&root, c);
        }
        let dit = tmp
            .path()
            .join("rehost")
            .join("q4")
            .join(BASE_DIT_PARTITION);
        stage_component_at(&dit, Some(4));
        // The TE is packed at q8 while the DiT is q4 — a legal configuration, because the engine
        // deliberately does NOT couple the two tiers (sc-19120). If it did, this load would fail.
        let te = tmp
            .path()
            .join("rehost")
            .join("q8")
            .join(crate::tier::TEXT_ENCODER_COMPONENT);
        stage_component_at(&te, Some(8));

        let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone())).with_quant(Quant::Q4);
        spec.components.insert(
            crate::tier::DIT_COMPONENT.to_owned(),
            WeightsSource::Dir(dit.clone()),
        );
        spec.components.insert(
            crate::tier::TEXT_ENCODER_COMPONENT.to_owned(),
            WeightsSource::Dir(te.clone()),
        );
        let provider = MiniMaxH3::load(&spec)
            .expect("three roots must load — the catalog's off-Mac tier install is exactly this");

        assert_eq!(provider.tier_paths().dit_dir, dit);
        assert_eq!(provider.tier_paths().text_encoder_dir, te);
        assert_eq!(provider.tier_paths().shared_root, root);
        assert!(
            !root.join(BASE_DIT_PARTITION).exists(),
            "the premise: the root really has no DiT, so a root-relative resolver would have failed"
        );
        // The asserted q4 applies to the DiT only. The TE's own tier is auto-detected from its
        // `.scales`, which is why `require_text_encoder` takes no `Tier`.
        assert_eq!(provider.requested_tier(), Some(crate::tier::Tier::Q4));
        assert_eq!(
            crate::tier::MiniMaxH3TierPaths::staged_bits(&te).unwrap(),
            Some(8),
            "a q8 text encoder beside a q4 DiT is legal and is NOT reconciled against it"
        );
    }

    /// A **dense** snapshot under an explicit `q4` request is refused — H3 does not quantize at load.
    #[test]
    fn a_tier_request_over_a_dense_snapshot_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        let spec = LoadSpec::new(WeightsSource::Dir(root)).with_quant(Quant::Q4);
        let err = match MiniMaxH3::load(&spec) {
            Ok(_) => panic!("a q4 request over a dense snapshot cannot be satisfied"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("does not quantize at load"),
            "{err}"
        );
    }

    /// **Every `LoadSpec` slot this provider does not read is refused, and each is proven alone.**
    ///
    /// `spec.adapters` and `spec.quantize` were the two this crate shipped first, but "declared and
    /// unenforced" is a *class*. `control`, `extra_controls` and `ip_adapter` are explicitly refused
    /// by `candle-gen-mochi`, `candle-gen-wan` and `candle-gen-ltx` — the very sibling idiom this
    /// provider cites — and H3 reads none of them, nor `pid`, `identity`, `text_encoder` or a
    /// non-default `precision`. Staging any of them produced a clean load and a render that behaved
    /// as though the caller had never set it.
    ///
    /// Each pass mutates exactly ONE slot against a control that loads the SAME fixture with the
    /// slot unset, so a refusal cannot be credited to a different slot or to a broken root. The
    /// message assertion reads the generated slot LIST, not the static prose (which names several
    /// slots and would satisfy a substring check even with the guard deleted) — so deleting any one
    /// `if` in `reject_unread_slots` fails exactly one pass.
    #[test]
    fn every_unread_loadspec_slot_is_refused_and_names_itself() {
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        let src = || WeightsSource::Dir(root.clone());

        for slot in [
            "control",
            "extra_controls",
            "ip_adapter",
            "pid",
            "identity",
            "text_encoder",
            "precision",
        ] {
            // The control, re-run every pass: the same root with the slot unset must still load.
            load(&LoadSpec::new(src())).unwrap_or_else(|e| {
                panic!(
                    "{slot}: the bare spec must load — otherwise the refusal proves nothing: {e}"
                )
            });

            let mut spec = LoadSpec::new(src());
            match slot {
                "control" => spec.control = Some(src()),
                "extra_controls" => spec.extra_controls = vec![src()],
                "ip_adapter" => spec.ip_adapter = Some(src()),
                "pid" => {
                    spec.pid = Some(candle_gen::gen_core::PidWeights {
                        checkpoint: src(),
                        gemma: src(),
                    })
                }
                "identity" => {
                    spec.identity = Some(candle_gen::gen_core::IdentityWeights {
                        encoder: Some(src()),
                        eva: None,
                        face_dir: None,
                    })
                }
                "text_encoder" => spec.text_encoder = Some(src()),
                // `Precision::Bf16` is gen-core's "no override" sentinel, so `Fp32` is the only ask.
                "precision" => spec.precision = Precision::Fp32,
                other => unreachable!("unhandled slot `{other}`"),
            }

            let err = match load(&spec) {
                Ok(_) => panic!(
                    "`{slot}` was set and the load SUCCEEDED — nothing in this crate reads it, so \
                     the render would silently ignore the caller's weights"
                ),
                Err(e) => e,
            };
            assert!(
                matches!(err, candle_gen::gen_core::Error::Unsupported(_)),
                "{slot}: must be the contract-load-bearing Unsupported, not an opaque Msg: {err:?}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains(&format!("slots — {slot}.")),
                "the refusal must NAME the offending slot in its list so a caller knows what to \
                 drop: {msg}"
            );
        }
    }

    /// The three `LoadSpec` slots that are decided but deliberately **not** refused stay that way.
    ///
    /// Component staging remains enforced and a supported deferred source is retained as such.
    #[test]
    fn the_residency_knobs_are_overridden_rather_than_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        // Deferred capability inspects real headers; a zero-byte placeholder is not a source.
        for component in [BASE_DIT_PARTITION, crate::tier::TEXT_ENCODER_COMPONENT] {
            candle_gen::candle_core::safetensors::save(
                &std::collections::HashMap::<String, candle_gen::candle_core::Tensor>::new(),
                root.join(component)
                    .join("model-00001-of-00001.safetensors"),
            )
            .unwrap();
        }
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_offload_policy(OffloadPolicy::Resident)
            .with_load_shape(candle_gen::gen_core::LoadShape::DeferredMaterialization);
        load(&spec).unwrap_or_else(|e| {
            panic!("the residency knobs are honored by override, not refused, but load failed: {e}")
        });

        // ...and an unknown named component IS refused, one layer down.
        let unknown = LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_component("transformer_ref", WeightsSource::Dir(root));
        assert!(
            load(&unknown).is_err(),
            "an unrecognized named component must be refused by reject_unknown_components"
        );
    }

    /// A snapshot missing any one of the unconditionally-required component directories fails at
    /// `load`, naming the **path** — not twenty minutes later inside a phase.
    ///
    /// The assertion is on `root.join(missing)`, not on the bare component name: the refusal
    /// message used to interpolate `{REQUIRED_COMPONENT_DIRS:?}`, which names every component, so
    /// `e.contains(missing)` could not fail whatever the loader did.
    ///
    /// An **empty** component directory is refused too, and by the same check. `is_dir()` alone was
    /// the gate, so a shard-less `transformer_ref/` — the shape an interrupted download leaves —
    /// loaded clean and failed mid-render, which is precisely what this check exists to prevent.
    #[test]
    fn a_missing_or_empty_component_fails_the_load_and_names_its_path() {
        for missing in REQUIRED_COMPONENT_DIRS {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().to_path_buf();
            for c in REQUIRED_COMPONENT_DIRS.iter().filter(|c| **c != missing) {
                stage_component(&root, c);
            }
            let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
            let path = root.join(missing).display().to_string();

            let e = match MiniMaxH3::load(&spec) {
                Ok(_) => panic!("a snapshot without `{missing}/` must not load"),
                Err(e) => e.to_string(),
            };
            assert!(e.contains(&path), "{missing} absent: {e}");

            // Present but EMPTY: still refused, and the message says why.
            std::fs::create_dir_all(root.join(missing)).unwrap();
            let e = match MiniMaxH3::load(&spec) {
                Ok(_) => panic!("an empty `{missing}/` must not load — it fails mid-render"),
                Err(e) => e.to_string(),
            };
            assert!(
                e.contains(&path) && e.contains("no `.safetensors` shard"),
                "{e}"
            );

            // Control: the same root with a shard in it loads, so the refusals are attributable.
            stage_component(&root, missing);
            MiniMaxH3::load(&spec).expect("the control must load, else the refusals prove nothing");
        }
    }

    /// **`transformer_ref` is required of the `ref2va` REQUEST, not of the snapshot** (sc-17157).
    ///
    /// The blast radius is the point. A base-only install is the *ordinary* off-Mac shape: every
    /// `transformer_ref` row in SceneWorks' manifest is `platforms: ["macos"]` and the off-Mac
    /// artifact set carries none, so such an install has no catalog route to the partition.
    /// Requiring it in `load` would fail provider construction outright and take `t2va` and `fl2va`
    /// offline with it — a whole model offline for a capability neither of them uses. So this asserts
    /// both halves: such a snapshot **loads and serves the other two tasks**, and a reference request
    /// against it is refused at the engine boundary, before a weight is read, naming the missing
    /// directory.
    ///
    /// The refusal has to be loud precisely because `ref2va` **is** ported here (sc-17157, landed):
    /// `descriptor` advertises all three reference kinds and `validate` admits them, so the arm is
    /// reachable on a snapshot that cannot serve it.
    ///
    /// (Two retracted premises are recorded in the module docs: the sc-19517 "not published" claim,
    /// and a later "default-denies `ref2va` until sc-17157" claim. Neither is asserted here.)
    #[test]
    fn a_ref2va_request_needs_the_reference_partition_but_the_other_tasks_do_not() {
        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root(&tmp);
        assert!(!root.join(REFERENCE_DIT_PARTITION).exists());

        let generator = load(&LoadSpec::new(WeightsSource::Dir(root.clone())))
            .expect("a base-only snapshot must still construct the provider");

        let base = GenerationRequest {
            prompt: "a cellist on a rooftop".into(),
            width: 1344,
            height: 768,
            ..Default::default()
        };
        generator.validate(&base).expect("t2va must still work");
        generator
            .validate(&GenerationRequest {
                conditioning: vec![candle_gen::gen_core::Conditioning::Keyframe {
                    image: ref_image(64, 64),
                    frame_idx: 0,
                    strength: 1.0,
                }],
                ..base.clone()
            })
            .expect("fl2va must still work");

        // ...and the reference request is refused, naming the path it needs.
        let e = match generator.validate(&GenerationRequest {
            conditioning: vec![ref_conditioning()],
            ..base.clone()
        }) {
            Ok(()) => panic!("a ref2va request must not be admitted without transformer_ref/"),
            Err(e) => e.to_string(),
        };
        let path = root.join(REFERENCE_DIT_PARTITION).display().to_string();
        assert!(e.contains(&path), "the refusal must name the path: {e}");
        // The refusal attributes the gap to the ARTIFACT fact — the catalog rows are macOS-only —
        // and names the partition. Both negative assertions pin retracted premises OUT of
        // user-facing text: sc-19517's "not published", and the later "until sc-17157 lands the
        // port" (sc-17157 landed, and this provider advertises `ref2va`).
        assert!(e.contains("macOS-only"), "{e}");
        assert!(e.contains(REFERENCE_DIT_PARTITION), "{e}");
        assert!(
            !e.contains("sc-19517"),
            "the retracted hosting premise must not reappear in user-facing text: {e}"
        );
        assert!(
            !e.contains("sc-17157"),
            "sc-17157 LANDED — a refusal must not describe the port as pending: {e}"
        );

        // Control: stage the partition and the very same request is admitted.
        stage_component(&root, REFERENCE_DIT_PARTITION);
        load(&LoadSpec::new(WeightsSource::Dir(root)))
            .unwrap()
            .validate(&GenerationRequest {
                conditioning: vec![ref_conditioning()],
                ..base
            })
            .expect("with transformer_ref/ present the request is admitted");
    }

    /// **A `ref2va` REQUEST resolves to the reference partition** — the request→loader half of the
    /// checkpoint decision, weights-free.
    ///
    /// `tests/ref2va_checkpoint.rs` proves the DiT loader honours the partition it is handed and
    /// that both load sites take theirs from `task.partition()` and from nowhere else. This is the
    /// other end of that chain: a real [`GenerationRequest`] carrying each reference kind, driven
    /// through the **same** `resolve_task` that `generate_impl` consumes. Neither half alone is the
    /// claim; together they are.
    #[test]
    fn a_reference_request_resolves_to_the_reference_partition() {
        use candle_gen::gen_core::Conditioning;

        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root_with_reference(&tmp);
        let model = MiniMaxH3::load(&LoadSpec::new(WeightsSource::Dir(root))).unwrap();
        let base = GenerationRequest {
            prompt: "a cellist on a rooftop".into(),
            width: 1344,
            height: 768,
            ..Default::default()
        };

        for (name, conditioning) in [
            ("image", vec![ref_conditioning()]),
            (
                "video",
                vec![Conditioning::ReferenceVideo {
                    // 24 frames at 24 fps — see the floor note above.
                    frames: vec![ref_image(64, 64); 24],
                    fps: 24.0,
                    audio: None,
                }],
            ),
            (
                "audio",
                vec![
                    ref_conditioning(),
                    Conditioning::ReferenceAudio {
                        audio: ref_track(),
                        strength: None,
                    },
                ],
            ),
        ] {
            let (task, references) = model
                .resolve_task(&GenerationRequest {
                    conditioning,
                    ..base.clone()
                })
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(task, MiniMaxH3Task::Ref2va, "{name}");
            assert!(references.is_some(), "{name}");
            assert_eq!(
                task.partition(),
                REFERENCE_DIT_PARTITION,
                "{name}: a reference request must denoise from the reference partition"
            );
        }

        // The negative halves: without references the very same call stays on the base partition.
        let (task, references) = model.resolve_task(&base).unwrap();
        assert_eq!(task, MiniMaxH3Task::T2va);
        assert!(references.is_none());
        assert_eq!(task.partition(), BASE_DIT_PARTITION);

        let (task, _) = model
            .resolve_task(&GenerationRequest {
                conditioning: vec![Conditioning::Keyframe {
                    image: ref_image(64, 64),
                    frame_idx: 0,
                    strength: 1.0,
                }],
                ..base
            })
            .unwrap();
        assert_eq!(task, MiniMaxH3Task::Fl2va);
        assert_eq!(task.partition(), BASE_DIT_PARTITION);
    }

    /// **`validate` refuses exactly the clips `generate` would refuse** (sc-17157).
    ///
    /// `MIN_REFERENCE_CLIP_FRAMES` used to be enforced only inside `normalize_reference_clip`,
    /// which runs deep inside `generate_composed`. `validate` therefore ADMITTED a short clip that
    /// `generate` then rejected, after the video VAE and the audio encoder had been mapped — the
    /// late-failure shape this whole story removes. Four tests in this module had frozen the defect
    /// in place by building 4-frame clips and asserting they validate; they now build clips that
    /// clear the floor, and this is the negative half they were missing.
    ///
    /// The last loop drives BOTH sides on the same inputs, so "the boundary and the render agree"
    /// is executed rather than asserted.
    #[test]
    fn validate_refuses_a_clip_shorter_than_the_vae_chunk_floor() {
        use candle_gen::gen_core::Conditioning;

        use crate::reference::MIN_REFERENCE_CLIP_FRAMES;

        let tmp = tempfile::tempdir().unwrap();
        let root = staged_root_with_reference(&tmp);
        let model = MiniMaxH3::load(&LoadSpec::new(WeightsSource::Dir(root.clone()))).unwrap();
        let generator = load(&LoadSpec::new(WeightsSource::Dir(root))).unwrap();
        let base = GenerationRequest {
            prompt: "a cellist on a rooftop".into(),
            width: 1344,
            height: 768,
            ..Default::default()
        };
        let clip = |frames: usize, fps: f32| GenerationRequest {
            conditioning: vec![Conditioning::ReferenceVideo {
                frames: vec![ref_image(64, 64); frames],
                fps,
                audio: None,
            }],
            ..base.clone()
        };

        // The default geometry is well above the floor, so it is the FLOOR that bites below and not
        // the `num_frames` truncation.
        let num_frames = model.request_geometry(&base).unwrap().joint.num_frames;
        assert!(num_frames > MIN_REFERENCE_CLIP_FRAMES, "{num_frames}");

        // Clips that normalize BELOW 22, including the 13..=21 window the floor exists for —
        // `sample_video_condition_frames`' own minimum is 13, so that window was reachable.
        for (frames, fps) in [(4usize, 24.0f32), (21, 24.0), (4, 30.0), (26, 30.0)] {
            let e = match generator.validate(&clip(frames, fps)) {
                Ok(()) => panic!(
                    "{frames} frames at {fps} fps normalizes below the floor and must be refused \
                     by validate, not by generate"
                ),
                Err(e) => e.to_string(),
            };
            assert!(
                e.contains(&format!("{MIN_REFERENCE_CLIP_FRAMES}-frame floor"))
                    && e.contains("17n + 5"),
                "{frames}@{fps}: the refusal must name the floor it hit: {e}"
            );
        }

        // Controls: AT the floor is admitted, so this is a floor and not a ban on clips.
        for (frames, fps) in [(22usize, 24.0f32), (24, 24.0), (28, 30.0)] {
            generator.validate(&clip(frames, fps)).unwrap_or_else(|e| {
                panic!("{frames}@{fps} clears the floor and must validate: {e}")
            });
        }

        // **The two sides agree on the same input.** What `validate` admits the render path admits,
        // and what it refuses the render path refuses. That gap IS the defect, so it is the thing
        // asserted rather than each side's behavior separately.
        for (frames, fps) in [(4usize, 24.0f32), (21, 24.0), (22, 24.0), (30, 30.0)] {
            let by_validate = generator.validate(&clip(frames, fps)).is_ok();
            let by_render = crate::reference::normalize_reference_clip(
                &vec![ref_image(64, 64); frames],
                f64::from(fps),
                num_frames,
                SPATIAL_STRIDE as i32,
                CANVAS_SHORT_EDGE as i32,
                i64::from(crate::pipeline::CANVAS_MAX_PIXELS),
                MINIMAX_H3_FPS,
            )
            .is_ok();
            assert_eq!(
                by_validate, by_render,
                "{frames}@{fps}: validate and the render path disagree — that gap IS the defect"
            );
        }
    }

    /// The descriptor advertises what this lane can actually do — and, just as load-bearing, does
    /// **not** advertise what it cannot.
    #[test]
    fn the_descriptor_advertises_only_the_ported_surface() {
        let d = descriptor();
        assert_eq!(d.id, "minimax_h3");
        assert_eq!(d.backend, "candle");
        assert_eq!(d.modality, Modality::Video);
        // Guidance-distilled.
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_guidance);
        assert!(!d.capabilities.supports_true_cfg);
        // `fl2va` plus all three `ref2va` kinds (sc-17157), RefMods (SW-6056) and guide clips
        // (SW-6060) — and NOT `VideoClip`, the LTX in-context-clip mechanism this model does not
        // have, which default-deny turns into a typed `Unsupported`.
        assert_eq!(
            d.capabilities.conditioning,
            vec![
                ConditioningKind::Keyframe,
                ConditioningKind::Reference,
                ConditioningKind::ReferenceVideo,
                ConditioningKind::ReferenceAudio,
                ConditioningKind::RefModLatent,
                ConditioningKind::GuideClip,
            ]
        );
        assert!(!d
            .capabilities
            .conditioning
            .contains(&ConditioningKind::VideoClip));
        // **The turbo LoRA seam IS ported** (sc-18728) — and this bit is only an advertisement:
        // gen-core reads `supports_lora` on no path, so what a consumer can rely on is
        // `crate::adapters`, exercised end-to-end in `tests/turbo_lora.rs`.
        assert!(d.capabilities.supports_lora);
        // LoKr is backed by the same real DiT install seam as LoRA; this remains an advertisement,
        // so `turbo_lora::` numerically exercises the reachable Kronecker path.
        assert!(d.capabilities.supports_lokr);
        // **The tier loader IS ported** (sc-20267) — `crate::tier` resolves the per-tier component
        // dirs and `crate::quant` builds the packed bases. Like `supports_lora` this is only an
        // advertisement; the enforcement is the reconcile plus the `Nvfp4` refusal in `load`.
        assert_eq!(
            d.capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8],
            "the two tiers `mlx_gen_minimax_h3::convert` publishes and this lane reads"
        );
        // `Nvfp4` is deliberately absent: it reports 4 bits, so advertising it would let an NVFP4
        // request reconcile against a `q4` marker and render the wrong tier silently.
        assert!(!d.capabilities.supported_quants.contains(&Quant::Nvfp4));
        // The residency lifecycle IS wired — and forced — so the discovery signal says so. This is
        // the bit a consumer reads to know whether `OffloadPolicy::Sequential` bounds the peak here
        // or is a silent no-op; `false` would tell the fit-gate to size this render at the SUM of
        // the components. It moves in lockstep with `OFFLOAD_POLICY` and the staging tripwire.
        assert!(d.capabilities.supports_sequential_offload);
        assert_eq!(OFFLOAD_POLICY, OffloadPolicy::Sequential);
        assert_eq!(
            d.capabilities.size_floor,
            SizeFloor::RangeCheckedOnGrid { multiple: 32 }
        );
    }

    /// Keyframe anchors come from `frame_idx` and only the two ends exist. An interior index is a
    /// typed error naming the field, not a keyframe quietly moved to frame 0.
    #[test]
    fn keyframe_anchors_admit_only_the_two_ends() {
        let img = Image {
            width: 32,
            height: 32,
            pixels: vec![0; 32 * 32 * 3],
        };
        let kf = |idx: i32| candle_gen::gen_core::KeyframeRef {
            image: &img,
            frame_idx: idx,
            strength: 1.0,
        };
        assert_eq!(keyframe_anchors(&[], 124).unwrap(), Vec::new());
        assert_eq!(
            keyframe_anchors(&[kf(0)], 124).unwrap(),
            vec![KeyframeAnchor::First]
        );
        // A last-frame-only request is a payload shape, not a mode of its own.
        assert_eq!(
            keyframe_anchors(&[kf(123)], 124).unwrap(),
            vec![KeyframeAnchor::Last]
        );
        assert_eq!(
            keyframe_anchors(&[kf(0), kf(123)], 124).unwrap(),
            vec![KeyframeAnchor::First, KeyframeAnchor::Last]
        );
        // An interior frame has no conditioning row to occupy.
        let e = keyframe_anchors(&[kf(60)], 124).unwrap_err().to_string();
        assert!(e.contains("interior frame"), "{e}");
        // The same end twice is arity-legal and semantically impossible.
        let e = keyframe_anchors(&[kf(0), kf(0)], 124)
            .unwrap_err()
            .to_string();
        assert!(e.contains("same end of the clip"), "{e}");
    }

    /// sc-26691 — `-1` is the LAST frame (MLX's public contract), never clamped to the first, and
    /// any other negative or out-of-range index is refused. The pre-fix `frame_idx.max(0)` resolved
    /// `[0, -1]` to `[First, First]` and `[-1]` to `[First]`.
    #[test]
    fn keyframe_minus_one_is_the_last_frame_and_bad_indices_are_refused() {
        let img = Image {
            width: 32,
            height: 32,
            pixels: vec![0; 32 * 32 * 3],
        };
        let kf = |idx: i32| candle_gen::gen_core::KeyframeRef {
            image: &img,
            frame_idx: idx,
            strength: 1.0,
        };
        assert_eq!(
            keyframe_anchors(&[kf(-1)], 124).unwrap(),
            vec![KeyframeAnchor::Last]
        );
        assert_eq!(
            keyframe_anchors(&[kf(0), kf(-1)], 124).unwrap(),
            vec![KeyframeAnchor::First, KeyframeAnchor::Last]
        );
        // Request order does not matter: the packed order is first-then-last, and `order()` maps
        // each anchor back to its request keyframe.
        let slots = keyframe_slots(&[kf(-1), kf(0)], 124).unwrap();
        assert_eq!(
            slots.anchors(),
            vec![KeyframeAnchor::First, KeyframeAnchor::Last]
        );
        assert_eq!(slots.order(), vec![1, 0]);
        for bad in [-2, 124, 125] {
            let e = keyframe_anchors(&[kf(bad)], 124).unwrap_err().to_string();
            assert!(
                e.starts_with(MODEL_ID) && e.contains(&bad.to_string()),
                "{e}"
            );
        }
    }

    /// sc-19571 — **refuse, do not ignore.** MiniMax-H3 anchors at the checkpoint's trained-in
    /// `KEYFRAME_NOISE_AUG_T`, so `Keyframe.strength` has nothing to weight here; a request that
    /// asks for a partial pin must be told so rather than rendered as a full one. This gate lives in
    /// `keyframe_anchors`, which BOTH `validate` and the render route through, so the two cannot
    /// disagree.
    ///
    /// Mutation guard: delete the `reject_keyframe_strength` call at the top of `keyframe_anchors`
    /// and the two `unwrap_err`s below panic while the full-pin assertions still pass.
    #[test]
    fn keyframe_anchors_refuse_a_conditioning_strength() {
        let img = Image {
            width: 32,
            height: 32,
            pixels: vec![0; 32 * 32 * 3],
        };
        let kf = |idx: i32, strength: f32| candle_gen::gen_core::KeyframeRef {
            image: &img,
            frame_idx: idx,
            strength,
        };
        // A full pin — the only thing the checkpoint expresses — is admitted.
        assert_eq!(
            keyframe_anchors(&[kf(0, 1.0), kf(123, 1.0)], 124).unwrap(),
            vec![KeyframeAnchor::First, KeyframeAnchor::Last]
        );
        // Anything else is refused, on either slot, with the mechanism named.
        let e = keyframe_anchors(&[kf(0, 0.6)], 124)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("conditioning strength is not supported") && e.contains("0.999"),
            "{e}"
        );
        let e = keyframe_anchors(&[kf(0, 1.0), kf(123, 0.2)], 124)
            .unwrap_err()
            .to_string();
        assert!(e.contains("conditioning strength is not supported"), "{e}");
    }

    /// The candle twin of MLX's `validate_refuses_a_reference_image_short_edge_outside_1024_to_2048`.
    ///
    /// Without it, deleting the `validate_reference_image_short_edge` call from this port's
    /// `validate` reds nothing — the gen-core unit test covers the helper, not the call site, and the
    /// call site is the only thing that runs before the 53 GB text encoder maps.
    #[test]
    fn validate_refuses_a_reference_image_short_edge_outside_1024_to_2048() {
        let model = validator();
        let with = |edge: u32| GenerationRequest {
            extensions: candle_gen::gen_core::FamilyExtensions {
                h3: Some(candle_gen::gen_core::H3Extension {
                    reference_image_short_edge: Some(edge),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..request(576, 320)
        };

        for bad in [1023u32, 2049] {
            let e = model.validate(&with(bad)).unwrap_err().to_string();
            assert!(
                e.contains("reference_image_short_edge")
                    && e.contains(&bad.to_string())
                    && e.contains("1024..=2048"),
                "{bad}: {e}"
            );
        }
        model.validate(&with(1024)).expect("1024 is admitted");
        model.validate(&with(2048)).expect("2048 is admitted");
        model
            .validate(&request(576, 320))
            .expect("an absent knob is vacuous");
    }

    /// The `generate` path enforces the range **itself**, not by trusting a prior `validate`.
    ///
    /// `generate_impl` does not call `Generator::validate` (the MLX port does), and
    /// `normalize_reference_image` accepts any positive edge — so the read
    /// `generate_composed` goes through is the gate, and this drives that read directly: no weights,
    /// no device.
    #[test]
    fn the_generate_path_read_refuses_an_out_of_range_reference_short_edge() {
        let with = |edge: u32| GenerationRequest {
            extensions: candle_gen::gen_core::FamilyExtensions {
                h3: Some(candle_gen::gen_core::H3Extension {
                    reference_image_short_edge: Some(edge),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..request(576, 320)
        };

        let e = reference_short_edge_for(&with(8192))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("reference_image_short_edge")
                && e.contains("8192")
                && e.contains("1024..=2048"),
            "{e}"
        );
        assert!(reference_short_edge_for(&with(1023)).is_err());
        assert!(reference_short_edge_for(&with(2049)).is_err());

        // ...and it still resolves the admitted values, including the absent default.
        assert_eq!(reference_short_edge_for(&with(1024)).unwrap(), 1024);
        assert_eq!(reference_short_edge_for(&with(2048)).unwrap(), 2048);
        assert_eq!(reference_short_edge_for(&request(576, 320)).unwrap(), 2048);

        // The render path must READ through the checked helper. Without this, reverting
        // `generate_composed` to `effective_reference_image_short_edge(req)` would leave every
        // assertion above green while an unvalidated edge flowed straight into
        // `normalize_reference_image` — the defect this test exists for.
        let body = body_of(&production_source(), "fn generate_composed(");
        assert!(
            body.contains("reference_short_edge_for(req)?"),
            "generate_composed must resolve the short edge through the range-checked helper"
        );
        assert!(
            !body.contains("effective_reference_image_short_edge"),
            "generate_composed must NOT read the knob directly, bypassing the range check"
        );
    }

    /// The step bound is a real gate, not a comment: every step is a full 33 B forward.
    #[test]
    fn the_step_bound_is_enforced() {
        assert_eq!(DEFAULT_STEPS, 50);
        assert_eq!(MAX_STEPS, 200);
        const { assert!(DEFAULT_STEPS < MAX_STEPS) };
    }
}

#[cfg(test)]
mod continuity_model_proof;

mod windows;

#[cfg(all(test, feature = "model-inference-proof"))]
mod windows_model_proof;

#[cfg(all(test, feature = "model-inference-proof"))]
mod protection_model_proof;
