//! Backend-neutral component residency and phase-order driver.
//!
//! Image backends differ in tensor materialization and allocator cleanup, but not in the ownership
//! rule: retain reloadable phase loaders, optionally cache one warm text/heavy pair, and when a
//! request selects staged residency run text before heavy without overlapping their lifetimes.  This
//! module owns that shared state machine. Backend crates provide only [`ResidencyRuntime`] hooks and
//! their tensor phase bodies.

use crate::{
    CancelFlag, Error, LoadPhase, OffloadPolicy, Progress, ResidencyPhaseKind, ResidencySurface,
    StagedWeightSchedule,
};
use std::marker::PhantomData;
use std::sync::{Mutex, MutexGuard};

/// Explicit R1 residency policy for a single model component derived from [`ResidencySurface`]
/// or [`StagedWeightSchedule`] (`SW-7014` / `MEM-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComponentResidencyPolicy {
    /// Retain the component warmly across phases and requests.
    KeepResident,
    /// Shed the component immediately after `ResidencyPhaseKind` completes and flush backend caches
    /// before loading downstream components.
    DropAfterPhase(ResidencyPhaseKind),
    /// Keep the component across intra-request downstream phases and reload fresh per request.
    ReloadPerRequest,
}

/// One component-lifetime declaration bound to a pipeline phase (`SW-7014`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentLifetimeEdge {
    pub component_id: String,
    pub phase: ResidencyPhaseKind,
    pub policy: ComponentResidencyPolicy,
}

impl ComponentLifetimeEdge {
    pub fn new(
        component_id: impl Into<String>,
        phase: ResidencyPhaseKind,
        policy: ComponentResidencyPolicy,
    ) -> Self {
        Self {
            component_id: component_id.into(),
            phase,
            policy,
        }
    }
}

/// Typed component-residency plan driving R1 drops, DiT shedding, and reloads in
/// [`ResidencyStageDriver`] (`SW-7014` / `ENG-13`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ComponentLifetimes {
    pub edges: Vec<ComponentLifetimeEdge>,
}

impl ComponentLifetimes {
    /// Pure resident baseline: keep all components resident with no inter-phase shedding.
    pub fn resident() -> Self {
        Self { edges: Vec::new() }
    }

    /// Derive typed R1 component lifetimes from a route's primary [`ResidencySurface`].
    ///
    /// - Resident-only graphs (neither `supports_sequential_offload` nor
    ///   `unconditionally_engages_staged_residency`, or with no droppable phase nodes) yield
    ///   [`ComponentResidencyPolicy::KeepResident`] for every edge.
    /// - Staged graphs map droppable phase nodes to
    ///   [`ComponentResidencyPolicy::DropAfterPhase`] on first occurrence and subsequent
    ///   non-droppable or reused nodes to [`ComponentResidencyPolicy::ReloadPerRequest`].
    pub fn from_residency_surface(surface: &ResidencySurface) -> Self {
        let staging_capable =
            surface.supports_sequential_offload || surface.unconditionally_engages_staged_residency;
        let has_droppable = surface
            .lifetime_graph
            .iter()
            .any(|node| node.droppable_after_phase);
        let stage_active = staging_capable && has_droppable;
        let mut dropped_before = std::collections::BTreeSet::<&'static str>::new();
        let mut edges = Vec::new();
        for node in &surface.lifetime_graph {
            for &component in &node.components {
                let policy = if !stage_active {
                    ComponentResidencyPolicy::KeepResident
                } else if node.droppable_after_phase && !dropped_before.contains(component) {
                    dropped_before.insert(component);
                    ComponentResidencyPolicy::DropAfterPhase(node.phase)
                } else {
                    ComponentResidencyPolicy::ReloadPerRequest
                };
                edges.push(ComponentLifetimeEdge::new(component, node.phase, policy));
            }
        }
        Self { edges }
    }

    /// Construct canonical component lifetimes for an explicit [`StagedWeightSchedule`].
    pub fn for_staged_schedule(schedule: StagedWeightSchedule) -> Self {
        let denoise_policy = match schedule {
            StagedWeightSchedule::TwoStage => ComponentResidencyPolicy::ReloadPerRequest,
            StagedWeightSchedule::ThreeStage => {
                ComponentResidencyPolicy::DropAfterPhase(ResidencyPhaseKind::Denoise)
            }
        };
        Self {
            edges: vec![
                ComponentLifetimeEdge::new(
                    "text_encoder",
                    ResidencyPhaseKind::PromptEncode,
                    ComponentResidencyPolicy::DropAfterPhase(ResidencyPhaseKind::PromptEncode),
                ),
                ComponentLifetimeEdge::new("denoiser", ResidencyPhaseKind::Denoise, denoise_policy),
                ComponentLifetimeEdge::new(
                    "decoder",
                    ResidencyPhaseKind::Decode,
                    ComponentResidencyPolicy::ReloadPerRequest,
                ),
            ],
        }
    }

    /// Return all edges converted to [`ComponentResidencyPolicy::KeepResident`] (e.g. when R1
    /// staging is off for a request while preserving component inventory).
    pub fn as_resident(&self) -> Self {
        Self {
            edges: self
                .edges
                .iter()
                .map(|edge| ComponentLifetimeEdge {
                    component_id: edge.component_id.clone(),
                    phase: edge.phase,
                    policy: ComponentResidencyPolicy::KeepResident,
                })
                .collect(),
        }
    }

    /// True if any component drops immediately after `phase`.
    pub fn drops_after_phase(&self, phase: ResidencyPhaseKind) -> bool {
        self.edges.iter().any(
            |edge| matches!(edge.policy, ComponentResidencyPolicy::DropAfterPhase(p) if p == phase),
        )
    }

    /// True when phase-A text/conditioning encoders drop before downstream denoiser loads.
    pub fn drop_after_prompt_encode(&self) -> bool {
        self.drops_after_phase(ResidencyPhaseKind::PromptEncode)
            || self.drops_after_phase(ResidencyPhaseKind::ConditioningEncode)
    }

    /// True when the denoiser (DiT/UNet) sheds immediately after `Denoise` before `Decode`.
    pub fn shed_dit_before_decode(&self) -> bool {
        self.drops_after_phase(ResidencyPhaseKind::Denoise)
    }

    /// True if any component requires per-request reload rather than warm residency.
    pub fn reloads_per_request(&self) -> bool {
        self.edges
            .iter()
            .any(|edge| !matches!(edge.policy, ComponentResidencyPolicy::KeepResident))
    }

    /// Classify the staged weight schedule implied by this lifetime plan, or `None` if resident.
    pub fn staged_schedule(&self) -> Option<StagedWeightSchedule> {
        if self.shed_dit_before_decode() {
            Some(StagedWeightSchedule::ThreeStage)
        } else if self.drop_after_prompt_encode() {
            Some(StagedWeightSchedule::TwoStage)
        } else {
            None
        }
    }

    /// Look up the declared policy for `component_id` (first matching edge).
    pub fn policy_for(&self, component_id: &str) -> Option<ComponentResidencyPolicy> {
        self.edges
            .iter()
            .find(|edge| edge.component_id == component_id)
            .map(|edge| edge.policy)
    }

    /// Chronological stage order for component liveness checks (`SW-7015`).
    const fn phase_stage_order(phase: ResidencyPhaseKind) -> u8 {
        match phase {
            ResidencyPhaseKind::PromptEncode => 0,
            ResidencyPhaseKind::ConditioningEncode => 1,
            ResidencyPhaseKind::Denoise => 2,
            ResidencyPhaseKind::Upsample => 3,
            ResidencyPhaseKind::Decode => 4,
            ResidencyPhaseKind::AudioSynthesize => 5,
        }
    }

    /// Return deduplicated component identifiers declared live during `phase` according to
    /// [`ComponentResidencyPolicy`]. Components whose edge introduces them at or before `phase`
    /// remain live unless they carry `DropAfterPhase(drop_phase)` with `drop_phase < phase`.
    pub fn components_live_in_phase(&self, phase: ResidencyPhaseKind) -> Vec<String> {
        let target = Self::phase_stage_order(phase);
        let mut live = Vec::new();
        for edge in &self.edges {
            if Self::phase_stage_order(edge.phase) > target {
                continue;
            }
            let dropped_earlier = matches!(
                edge.policy,
                ComponentResidencyPolicy::DropAfterPhase(drop_phase)
                    if Self::phase_stage_order(drop_phase) < target
            );
            if !dropped_earlier && !live.iter().any(|id| id == &edge.component_id) {
                live.push(edge.component_id.clone());
            }
        }
        live
    }
}

/// Backend behavior at a component-release boundary.
///
/// MLX flushes its allocator cache after a component drops. Candle deliberately does nothing here:
/// its device synchronization is a fallible, request-local operation supplied as the
/// `materialize_before_text_drop` closure to [`ResidencyStageDriver::run_two_phase`].
pub trait ResidencyRuntime {
    type Error: From<Error>;

    fn after_component_drop();

    /// True only for an explicit process-fatal provider error. The driver suppresses its own
    /// component destructors and backend cleanup before the worker abandons the owner. Providers
    /// remain responsible for GPU-backed locals that unwind before returning this error.
    fn is_process_poisoned(_error: &Self::Error) -> bool {
        false
    }

    /// True when an error must suppress GPU cleanup (`after_component_drop` and device-sync
    /// materialization fences on failure) per `PIPE-15` (`ProviderPoisoned` and
    /// `ProcessPoisoned`). Defaults to [`Self::is_process_poisoned`].
    fn suppresses_cleanup(error: &Self::Error) -> bool {
        Self::is_process_poisoned(error)
    }
}

type RuntimeResult<R, T> = std::result::Result<T, <R as ResidencyRuntime>::Error>;
type TextLoader<Text, R> =
    Box<dyn Fn(bool, Option<&CancelFlag>) -> RuntimeResult<R, Text> + Send + Sync>;
type HeavyLoader<Heavy, R> =
    Box<dyn Fn(bool, bool, Option<&CancelFlag>) -> RuntimeResult<R, Heavy> + Send + Sync>;
type WarmLoader<Text, Heavy, R> =
    Box<dyn Fn(bool) -> RuntimeResult<R, (Text, Heavy)> + Send + Sync>;

struct ResidentPair<Text, Heavy> {
    text: Text,
    heavy: Heavy,
    streamable: bool,
}

struct Loaders<Text, Heavy, R: ResidencyRuntime> {
    load_text: TextLoader<Text, R>,
    load_heavy: HeavyLoader<Heavy, R>,
    load_warm: Option<WarmLoader<Text, Heavy, R>>,
}

/// A heavy render bundle whose denoise-only component can be shed before decode.
pub trait StagedHeavy {
    type Light;
    type DecodeView<'a>
    where
        Self: 'a,
        Self::Light: 'a;

    fn shed_dit(self) -> Self::Light;
    fn decode_view(&self) -> Self::DecodeView<'_>;
    fn light_view(light: &Self::Light) -> Self::DecodeView<'_>;
}

/// Shared ownership and request-scoped scheduling for a phase-A component and heavy render bundle.
pub struct Residency<Text, Heavy, R: ResidencyRuntime> {
    loaders: Loaders<Text, Heavy, R>,
    warm: Mutex<Option<ResidentPair<Text, Heavy>>>,
    rebuildable: bool,
    default_stage_residency: bool,
    on_staged: Option<Box<dyn Fn() + Send + Sync>>,
    runtime: PhantomData<R>,
}

impl<Text, Heavy, R: ResidencyRuntime> Residency<Text, Heavy, R> {
    /// Construct an in-memory resident-only value. It cannot rebuild after a staged request.
    pub fn resident(text: Text, heavy: Heavy) -> Self {
        Self {
            loaders: Loaders {
                load_text: Box::new(|_, _| {
                    Err(Error::Msg("resident-only source cannot reload text".into()).into())
                }),
                load_heavy: Box::new(|_, _, _| {
                    Err(
                        Error::Msg("resident-only source cannot reload heavy components".into())
                            .into(),
                    )
                }),
                load_warm: None,
            },
            warm: Mutex::new(Some(ResidentPair {
                text,
                heavy,
                streamable: false,
            })),
            rebuildable: false,
            default_stage_residency: false,
            on_staged: None,
            runtime: PhantomData,
        }
    }

    /// Compatibility constructor for fixed sequential-policy providers.
    pub fn sequential(
        load_text: impl Fn() -> RuntimeResult<R, Text> + Send + Sync + 'static,
        load_heavy: impl Fn(bool) -> RuntimeResult<R, Heavy> + Send + Sync + 'static,
    ) -> Self {
        Self {
            loaders: Loaders {
                load_text: Box::new(move |_, _| load_text()),
                load_heavy: Box::new(move |use_pid, _, _| load_heavy(use_pid)),
                load_warm: None,
            },
            warm: Mutex::new(None),
            rebuildable: true,
            default_stage_residency: true,
            on_staged: None,
            runtime: PhantomData,
        }
    }

    /// Construct request-scoped residency from independent text and heavy loaders.
    pub fn request_scoped(
        load_text: impl Fn(bool) -> RuntimeResult<R, Text> + Send + Sync + 'static,
        load_heavy: impl Fn(bool, bool) -> RuntimeResult<R, Heavy> + Send + Sync + 'static,
    ) -> Self {
        Self {
            loaders: Loaders {
                load_text: Box::new(move |streamable, _| load_text(streamable)),
                load_heavy: Box::new(move |use_pid, streamable, _| load_heavy(use_pid, streamable)),
                load_warm: None,
            },
            warm: Mutex::new(None),
            rebuildable: true,
            default_stage_residency: false,
            on_staged: None,
            runtime: PhantomData,
        }
    }

    /// Construct request-scoped residency for a provider whose warm aggregate has a distinct loader.
    pub fn request_scoped_with_resident(
        load_warm: impl Fn(bool) -> RuntimeResult<R, (Text, Heavy)> + Send + Sync + 'static,
        load_text: impl Fn(bool) -> RuntimeResult<R, Text> + Send + Sync + 'static,
        load_heavy: impl Fn(bool, bool) -> RuntimeResult<R, Heavy> + Send + Sync + 'static,
    ) -> Self {
        Self {
            loaders: Loaders {
                load_text: Box::new(move |streamable, _| load_text(streamable)),
                load_heavy: Box::new(move |use_pid, streamable, _| load_heavy(use_pid, streamable)),
                load_warm: Some(Box::new(load_warm)),
            },
            warm: Mutex::new(None),
            rebuildable: true,
            default_stage_residency: false,
            on_staged: None,
            runtime: PhantomData,
        }
    }

    /// Construct request-scoped residency whose staged loaders can observe the active request's
    /// cancellation flag. The distinct warm aggregate remains request-independent; only loads that
    /// occur inside [`ResidencyStageDriver`] receive the flag.
    pub fn request_scoped_with_resident_cancelable(
        load_warm: impl Fn(bool) -> RuntimeResult<R, (Text, Heavy)> + Send + Sync + 'static,
        load_text: impl Fn(bool, &CancelFlag) -> RuntimeResult<R, Text> + Send + Sync + 'static,
        load_heavy: impl Fn(bool, bool, &CancelFlag) -> RuntimeResult<R, Heavy> + Send + Sync + 'static,
    ) -> Self {
        Self {
            loaders: Loaders {
                load_text: Box::new(move |streamable, cancel| {
                    let Some(cancel) = cancel else {
                        return Err(Into::<R::Error>::into(Error::Msg(
                            "cancel-aware text loader used outside a request-scoped staged load"
                                .into(),
                        )));
                    };
                    load_text(streamable, cancel)
                }),
                load_heavy: Box::new(move |use_pid, streamable, cancel| {
                    let Some(cancel) = cancel else {
                        return Err(Into::<R::Error>::into(Error::Msg(
                            "cancel-aware heavy loader used outside a request-scoped staged load"
                                .into(),
                        )));
                    };
                    load_heavy(use_pid, streamable, cancel)
                }),
                load_warm: Some(Box::new(load_warm)),
            },
            warm: Mutex::new(None),
            rebuildable: true,
            default_stage_residency: false,
            on_staged: None,
            runtime: PhantomData,
        }
    }

    /// Compatibility dispatch for providers that still intentionally use a load-time policy.
    pub fn from_policy(
        policy: OffloadPolicy,
        load_text: impl Fn() -> RuntimeResult<R, Text> + Send + Sync + 'static,
        load_heavy: impl Fn(bool) -> RuntimeResult<R, Heavy> + Send + Sync + 'static,
    ) -> RuntimeResult<R, Self> {
        match policy {
            OffloadPolicy::Resident => {
                let residency = Self::request_scoped(
                    move |_| load_text(),
                    move |use_pid, _| load_heavy(use_pid),
                );
                {
                    let mut warm = residency.warm()?;
                    residency.ensure_warm_locked(&mut warm, false)?;
                }
                Ok(residency)
            }
            OffloadPolicy::Sequential => Ok(Self::sequential(load_text, load_heavy)),
        }
    }

    /// [`from_policy`](Self::from_policy) for a provider whose components have a **materialization
    /// shape** as well as a phase schedule (SC-15524).
    ///
    /// The two axes are independent and this is the constructor that keeps them so. `policy` still
    /// supplies the *default* phase staging — `Resident` eager-loads the warm pair now and defaults
    /// to unstaged, `Sequential` defers and defaults to staged — which a request-scoped selection may
    /// then override per request. The extra `streamable` argument threaded into both loaders is the
    /// other axis: whether this request wants components built in a re-materializable form (ladder
    /// rung 4). `from_policy` cannot express it, because its loaders take no such argument, so a
    /// provider adopting rung 4 while keeping the legacy policy default had no seam to use.
    ///
    /// The eager warm pair is built in the NON-streamable form, matching `from_policy`; a later
    /// streamable request evicts and rebuilds it, which `ensure_warm_locked` already owns.
    pub fn request_scoped_from_policy(
        policy: OffloadPolicy,
        load_text: impl Fn(bool) -> RuntimeResult<R, Text> + Send + Sync + 'static,
        load_heavy: impl Fn(bool, bool) -> RuntimeResult<R, Heavy> + Send + Sync + 'static,
    ) -> RuntimeResult<R, Self> {
        let mut residency = Self::request_scoped(load_text, load_heavy);
        match policy {
            OffloadPolicy::Resident => {
                let mut warm = residency.warm()?;
                residency.ensure_warm_locked(&mut warm, false)?;
                drop(warm);
            }
            OffloadPolicy::Sequential => residency.default_stage_residency = true,
        }
        Ok(residency)
    }

    /// Compatibility dispatch for a distinct, lazily loaded warm aggregate.
    pub fn from_policy_with_resident(
        policy: OffloadPolicy,
        load_resident: impl Fn() -> RuntimeResult<R, (Text, Heavy)> + Send + Sync + 'static,
        load_text: impl Fn() -> RuntimeResult<R, Text> + Send + Sync + 'static,
        load_heavy: impl Fn(bool) -> RuntimeResult<R, Heavy> + Send + Sync + 'static,
    ) -> RuntimeResult<R, Self> {
        match policy {
            OffloadPolicy::Resident => {
                let mut residency = Self::request_scoped_with_resident(
                    move |_| load_resident(),
                    move |_| load_text(),
                    move |use_pid, _| load_heavy(use_pid),
                );
                residency.default_stage_residency = false;
                Ok(residency)
            }
            OffloadPolicy::Sequential => Ok(Self::sequential(load_text, load_heavy)),
        }
    }

    pub fn with_staged_advisory(mut self, advisory: impl Fn() + Send + Sync + 'static) -> Self {
        self.on_staged = Some(Box::new(advisory));
        self
    }

    /// Legacy fixed-policy discriminator. Request-scoped callers pass their selection explicitly.
    pub fn is_sequential(&self) -> bool {
        self.default_stage_residency
    }

    /// Whether this residency owner can evict warm weights and reload components per request/phase.
    ///
    /// Returns `false` for non-rebuildable [`Self::resident`] sources so R1 stage drivers reject
    /// staged or rematerialized execution honestly instead of pretending to drop/reload components.
    pub fn supports_staged_residency(&self) -> bool {
        self.rebuildable
    }

    /// Default R1 stage-residency posture derived from the construction policy.
    pub fn default_stage_residency(&self) -> bool {
        self.default_stage_residency
    }

    /// Whether a warm pair is currently cached in memory.
    pub fn is_warm_loaded(&self) -> RuntimeResult<R, bool> {
        Ok(self.warm()?.is_some())
    }

    /// Construct a [`ResidencyStageDriver`] driven by `execution` (when present) or the fallback
    /// `(default_lifetimes, fallback_stage, fallback_streamable)` parameters (`SW-7014` / `ENG-13`).
    pub fn stage_driver<'a>(
        &'a self,
        execution: Option<&'a crate::PreparedMemoryExecution>,
        default_lifetimes: ComponentLifetimes,
        fallback_stage: bool,
        fallback_streamable: bool,
    ) -> RuntimeResult<R, ResidencyStageDriver<'a, Text, Heavy, R>> {
        ResidencyStageDriver::from_execution(
            self,
            execution,
            default_lifetimes,
            fallback_stage,
            fallback_streamable,
        )
    }

    pub fn with_resident_parts<T>(
        &self,
        f: impl FnOnce(&Text, &Heavy) -> T,
    ) -> RuntimeResult<R, Option<T>> {
        let warm = self.warm()?;
        Ok(warm.as_ref().map(|pair| f(&pair.text, &pair.heavy)))
    }

    /// Evict a warm pair before a backend-specific multi-stage path starts loading its first phase.
    /// Ordinary two-phase callers should use [`ResidencyStageDriver`], which
    /// keeps the lifecycle lock for the whole request. This escape hatch is for already-established
    /// serialized video-like phase bodies whose order is intentionally not collapsed into this seam.
    pub fn evict_warm(&self) -> RuntimeResult<R, bool> {
        self.ensure_rebuildable("evict warm components")?;
        let mut warm = self.warm()?;
        Ok(Self::evict_warm_locked(&mut warm))
    }

    fn warm(&self) -> RuntimeResult<R, MutexGuard<'_, Option<ResidentPair<Text, Heavy>>>> {
        self.warm
            .lock()
            .map_err(|_| Error::Msg("component-residency mutex poisoned".into()).into())
    }

    fn ensure_rebuildable(&self, action: &str) -> RuntimeResult<R, ()> {
        if self.rebuildable {
            Ok(())
        } else {
            Err(Error::Unsupported(format!(
                "resident-only component source cannot {action} because it has no reload loaders"
            ))
            .into())
        }
    }

    fn evict_warm_locked(warm: &mut Option<ResidentPair<Text, Heavy>>) -> bool {
        let Some(pair) = warm.take() else {
            return false;
        };
        drop(pair);
        R::after_component_drop();
        true
    }

    /// Whether the next [`Self::ensure_warm_locked`] on this pair will actually load components.
    ///
    /// The warm arms consult this **before** calling it so the phase boundaries they emit precede
    /// the load they describe. A populated warm pair reports no component-loading phases;
    /// `Loading(EncodingPrompt)` still reports the per-request prompt computation.
    fn warm_needs_load(warm: &Option<ResidentPair<Text, Heavy>>, streamable: bool) -> bool {
        match warm {
            None => true,
            Some(pair) => pair.streamable != streamable,
        }
    }

    /// Populate the warm pair if it is missing.
    ///
    /// **This deliberately emits no [`Progress`].** A warm load puts both components in memory
    /// before the prompt encode, so emitting from here produced back-to-back
    /// `Loading(TextEncoder)`/`Loading(Renderer)` ahead of the encode and left the
    /// conditioning/denoise boundary the memory contracts declare unobservable (sc-22738). The
    /// `ResidencyStageDriver` warm arms own that emission instead, gated on
    /// [`Self::warm_needs_load`] so the events still mean "a load happened".
    fn ensure_warm_locked(
        &self,
        warm: &mut Option<ResidentPair<Text, Heavy>>,
        streamable: bool,
    ) -> RuntimeResult<R, ()> {
        if !self.rebuildable && (streamable || warm.is_none()) {
            return Err(Error::Unsupported(
                "resident-only component source cannot change materialization shape or reload"
                    .into(),
            )
            .into());
        }
        if warm
            .as_ref()
            .is_some_and(|pair| pair.streamable != streamable)
        {
            Self::evict_warm_locked(warm);
        }
        if warm.is_some() {
            return Ok(());
        }

        let (text, heavy) = if let Some(load_warm) = &self.loaders.load_warm {
            match load_warm(streamable) {
                Ok(pair) => pair,
                Err(error) => {
                    if !R::suppresses_cleanup(&error) {
                        R::after_component_drop();
                    }
                    return Err(error);
                }
            }
        } else {
            let text = match (self.loaders.load_text)(streamable, None) {
                Ok(text) => text,
                Err(error) => {
                    if !R::suppresses_cleanup(&error) {
                        R::after_component_drop();
                    }
                    return Err(error);
                }
            };
            // Warm residents deliberately load the reusable PiD superset once. Per-request
            // `use_pid` selects the decode path; it must not narrow the cross-request warm pair.
            let heavy = match (self.loaders.load_heavy)(true, streamable, None) {
                Ok(heavy) => heavy,
                Err(error) => {
                    if R::is_process_poisoned(&error) {
                        std::mem::forget(text);
                    } else {
                        drop(text);
                        if !R::suppresses_cleanup(&error) {
                            R::after_component_drop();
                        }
                    }
                    return Err(error);
                }
            };
            (text, heavy)
        };
        *warm = Some(ResidentPair {
            text,
            heavy,
            streamable,
        });
        Ok(())
    }

    /// Run an established backend-specific staged body while keeping this owner's lifecycle lock.
    ///
    /// This is intentionally not a second phase-order driver: the backend closure retains its
    /// genuine three-or-more phase schedule. The shared owner only guarantees that a concurrent warm
    /// request cannot repopulate the evicted pair while that schedule is in flight.
    pub fn run_exclusive_staged<Out>(
        &self,
        cancel: &CancelFlag,
        body: impl FnOnce() -> RuntimeResult<R, Out>,
    ) -> RuntimeResult<R, Out> {
        check_cancel::<R>(cancel)?;
        self.ensure_rebuildable("enter an exclusive staged request")?;
        let mut warm = self.warm()?;
        Self::evict_warm_locked(&mut warm);
        let result = body();
        drop(warm);
        result
    }
}

/// R1 stage driver relocated into the runner layer and driven by explicit [`ComponentLifetimes`]
/// plus optional [`PreparedMemoryExecution`](crate::PreparedMemoryExecution) (`SW-7014` / `ENG-13`).
pub struct ResidencyStageDriver<'a, Text, Heavy, R: ResidencyRuntime> {
    residency: &'a Residency<Text, Heavy, R>,
    lifetimes: ComponentLifetimes,
    stage_residency: bool,
    streamable: bool,
    execution: Option<&'a crate::PreparedMemoryExecution>,
}

impl<'a, Text, Heavy, R: ResidencyRuntime> ResidencyStageDriver<'a, Text, Heavy, R> {
    /// Construct a stage driver enforcing non-rebuildable `Resident` honesty upfront.
    pub fn new(
        residency: &'a Residency<Text, Heavy, R>,
        lifetimes: ComponentLifetimes,
        stage_residency: bool,
        streamable: bool,
    ) -> RuntimeResult<R, Self> {
        let effective_lifetimes = if stage_residency {
            lifetimes
        } else {
            lifetimes.as_resident()
        };
        if stage_residency
            || streamable
            || (effective_lifetimes.reloads_per_request() && stage_residency)
        {
            residency.ensure_rebuildable("stage or rematerialize components")?;
        }
        Ok(Self {
            residency,
            lifetimes: effective_lifetimes,
            stage_residency,
            streamable,
            execution: None,
        })
    }

    /// Derive R1 stage execution parameters from an admitted [`PreparedMemoryExecution`] when
    /// supplied, falling back cleanly to explicit route defaults for standalone execution.
    pub fn from_execution(
        residency: &'a Residency<Text, Heavy, R>,
        execution: Option<&'a crate::PreparedMemoryExecution>,
        default_lifetimes: ComponentLifetimes,
        fallback_stage: bool,
        fallback_streamable: bool,
    ) -> RuntimeResult<R, Self> {
        let (lifetimes, stage_residency, streamable) = match execution {
            Some(exec) => {
                let stage = fallback_stage || exec.stage_residency();
                let streamable = fallback_streamable || exec.transformer_window.is_some();
                let base_lifetimes = exec
                    .component_lifetimes
                    .clone()
                    .unwrap_or(default_lifetimes);
                (base_lifetimes, stage, streamable)
            }
            None => (default_lifetimes, fallback_stage, fallback_streamable),
        };
        let mut driver = Self::new(residency, lifetimes, stage_residency, streamable)?;
        driver.execution = execution;
        Ok(driver)
    }

    pub fn lifetimes(&self) -> &ComponentLifetimes {
        &self.lifetimes
    }

    pub fn stage_residency(&self) -> bool {
        self.stage_residency
    }

    pub fn streamable(&self) -> bool {
        self.streamable
    }

    pub fn execution(&self) -> Option<&'a crate::PreparedMemoryExecution> {
        self.execution
    }

    pub fn selected_memory(&self) -> Option<crate::GenerationMemory> {
        self.execution.and_then(|exec| exec.memory)
    }

    pub fn selected_strategy(&self) -> Option<crate::MemoryStrategy> {
        self.execution.map(|exec| exec.selection.strategy)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_two_phase<Encoded, Out>(
        &self,
        cancel: &CancelFlag,
        use_pid: bool,
        on_progress: &mut dyn FnMut(Progress),
        encode: impl FnOnce(&Text) -> RuntimeResult<R, Encoded>,
        materialize_before_text_drop: impl FnOnce(Option<&Encoded>) -> RuntimeResult<R, ()>,
        render: impl FnOnce(&Heavy, Encoded, &mut dyn FnMut(Progress)) -> RuntimeResult<R, Out>,
    ) -> RuntimeResult<R, Out> {
        self.run_two_phase_with_prepare(
            cancel,
            use_pid,
            on_progress,
            |_| Ok(()),
            |text, ()| encode(text),
            materialize_before_text_drop,
            render,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_two_phase_with_prepare<Prepared, Encoded, Out>(
        &self,
        cancel: &CancelFlag,
        use_pid: bool,
        on_progress: &mut dyn FnMut(Progress),
        prepare: impl FnOnce(&mut dyn FnMut(Progress)) -> RuntimeResult<R, Prepared>,
        encode: impl FnOnce(&Text, Prepared) -> RuntimeResult<R, Encoded>,
        materialize_before_text_drop: impl FnOnce(Option<&Encoded>) -> RuntimeResult<R, ()>,
        render: impl FnOnce(&Heavy, Encoded, &mut dyn FnMut(Progress)) -> RuntimeResult<R, Out>,
    ) -> RuntimeResult<R, Out> {
        check_cancel::<R>(cancel)?;
        if self.stage_residency || self.streamable {
            self.residency
                .ensure_rebuildable("stage or rematerialize components")?;
        }
        let mut warm = self.residency.warm()?;
        if self.stage_residency {
            if let Some(advisory) = &self.residency.on_staged {
                advisory();
            }
            Residency::<Text, Heavy, R>::evict_warm_locked(&mut warm);
        }
        check_cancel::<R>(cancel)?;
        let prepared = prepare(on_progress)?;
        check_cancel::<R>(cancel)?;
        if !self.stage_residency {
            let loading = Residency::<Text, Heavy, R>::warm_needs_load(&warm, self.streamable);
            if loading {
                on_progress(Progress::Loading(LoadPhase::TextEncoder));
            }
            self.residency
                .ensure_warm_locked(&mut warm, self.streamable)?;
            let pair = warm
                .as_ref()
                .ok_or_else(|| Error::Msg("warm residency was not populated".into()))
                .map_err(Into::<R::Error>::into)?;
            let encoded =
                match crate::with_prompt_encoding(on_progress, || encode(&pair.text, prepared)) {
                    Ok(encoded) => encoded,
                    Err(error) => {
                        let (err, _) = run_failure_cleanup_fence::<R>(error, || {
                            materialize_before_text_drop(None)
                        });
                        return Err(err);
                    }
                };
            check_cancel::<R>(cancel)?;
            if loading {
                on_progress(Progress::Loading(LoadPhase::Renderer));
            }
            let result = render(&pair.heavy, encoded, on_progress);
            drop(warm);
            return result;
        }

        let result = if self.lifetimes.drop_after_prompt_encode() {
            run_two_phase::<R, _, _, _, _>(
                cancel,
                on_progress,
                || (self.residency.loaders.load_text)(self.streamable, Some(cancel)),
                |text| encode(text, prepared),
                materialize_before_text_drop,
                || (self.residency.loaders.load_heavy)(use_pid, self.streamable, Some(cancel)),
                render,
            )
        } else {
            run_co_resident_reload_two_phase::<R, _, _, _, _>(
                cancel,
                on_progress,
                || (self.residency.loaders.load_text)(self.streamable, Some(cancel)),
                |text| encode(text, prepared),
                materialize_before_text_drop,
                || (self.residency.loaders.load_heavy)(use_pid, self.streamable, Some(cancel)),
                render,
            )
        };
        drop(warm);
        result
    }
}

impl<'a, Text, Heavy: StagedHeavy, R: ResidencyRuntime> ResidencyStageDriver<'a, Text, Heavy, R> {
    #[allow(clippy::too_many_arguments)]
    pub fn run_three_phase_with_prepare<Prepared, Encoded, Mid, Out, WarmFence>(
        &self,
        cancel: &CancelFlag,
        use_pid: bool,
        on_progress: &mut dyn FnMut(Progress),
        synchronize_warm: Option<WarmFence>,
        prepare: impl FnOnce(&mut dyn FnMut(Progress)) -> RuntimeResult<R, Prepared>,
        encode: impl FnOnce(&Text, Prepared) -> RuntimeResult<R, Encoded>,
        materialize_encoded: impl FnOnce(Option<&Encoded>) -> RuntimeResult<R, ()>,
        denoise: impl FnOnce(&Heavy, Encoded, &mut dyn FnMut(Progress)) -> RuntimeResult<R, Mid>,
        materialize_mid: impl FnOnce(Option<&Mid>) -> RuntimeResult<R, ()>,
        decode: impl FnOnce(
            Heavy::DecodeView<'_>,
            Mid,
            &mut dyn FnMut(Progress),
        ) -> RuntimeResult<R, Out>,
    ) -> RuntimeResult<R, Out>
    where
        WarmFence: FnOnce() -> RuntimeResult<R, ()>,
    {
        check_cancel::<R>(cancel)?;
        if self.stage_residency || self.streamable {
            self.residency
                .ensure_rebuildable("stage or rematerialize components")?;
        }
        let mut warm = self.residency.warm()?;
        if self.stage_residency {
            if let Some(advisory) = &self.residency.on_staged {
                advisory();
            }
            if warm.is_some() {
                if let Some(fence) = synchronize_warm {
                    fence()?;
                }
            }
            Residency::<Text, Heavy, R>::evict_warm_locked(&mut warm);
        }
        let prepared = prepare(on_progress)?;
        check_cancel::<R>(cancel)?;
        if !self.stage_residency {
            let loading = Residency::<Text, Heavy, R>::warm_needs_load(&warm, self.streamable);
            if loading {
                on_progress(Progress::Loading(LoadPhase::TextEncoder));
            }
            self.residency
                .ensure_warm_locked(&mut warm, self.streamable)?;
            let pair = warm
                .as_ref()
                .ok_or_else(|| Error::Msg("warm residency was not populated".into()))
                .map_err(Into::<R::Error>::into)?;
            let encoded =
                match crate::with_prompt_encoding(on_progress, || encode(&pair.text, prepared)) {
                    Ok(encoded) => encoded,
                    Err(primary) => {
                        let (err, _) =
                            run_failure_cleanup_fence::<R>(primary, || materialize_encoded(None));
                        return Err(err);
                    }
                };
            check_cancel::<R>(cancel)?;
            if loading {
                on_progress(Progress::Loading(LoadPhase::Renderer));
            }
            let mid = match denoise(&pair.heavy, encoded, on_progress) {
                Ok(mid) => mid,
                Err(primary) => {
                    let (err, _) =
                        run_failure_cleanup_fence::<R>(primary, || materialize_mid(None));
                    return Err(err);
                }
            };
            check_cancel::<R>(cancel)?;
            let result = decode(pair.heavy.decode_view(), mid, on_progress);
            drop(warm);
            return result;
        }
        on_progress(Progress::Loading(LoadPhase::TextEncoder));
        let text = match (self.residency.loaders.load_text)(self.streamable, Some(cancel)) {
            Ok(text) => text,
            Err(error) => {
                if !R::suppresses_cleanup(&error) {
                    R::after_component_drop();
                }
                return Err(error);
            }
        };
        let mut encode_cleanup_suppressed = false;
        let encoded = match crate::with_prompt_encoding(on_progress, || encode(&text, prepared)) {
            Ok(encoded) => match materialize_encoded(Some(&encoded)) {
                Ok(()) => Ok(encoded),
                Err(error) => {
                    if R::is_process_poisoned(&error) {
                        std::mem::forget(encoded);
                    }
                    Err(error)
                }
            },
            Err(primary) => {
                let (err, suppressed) =
                    run_failure_cleanup_fence::<R>(primary, || materialize_encoded(None));
                encode_cleanup_suppressed = suppressed;
                Err(err)
            }
        };
        if encoded.as_ref().err().is_some_and(R::is_process_poisoned) {
            std::mem::forget(text);
            return Err(encoded.err().expect("checked poisoned error"));
        }
        let suppress_text_cleanup =
            encode_cleanup_suppressed || encoded.as_ref().err().is_some_and(R::suppresses_cleanup);
        let retained_text = if self.lifetimes.drop_after_prompt_encode() {
            drop(text);
            if !suppress_text_cleanup {
                R::after_component_drop();
            }
            None
        } else {
            Some(text)
        };
        let encoded = match encoded {
            Ok(encoded) => encoded,
            Err(err) => {
                if let Some(text) = retained_text {
                    drop(text);
                    if !suppress_text_cleanup {
                        R::after_component_drop();
                    }
                }
                return Err(err);
            }
        };
        if let Err(err) = check_cancel::<R>(cancel) {
            if let Some(text) = retained_text {
                drop(text);
                if !R::suppresses_cleanup(&err) {
                    R::after_component_drop();
                }
            }
            return Err(err);
        }
        on_progress(Progress::Loading(LoadPhase::Renderer));
        let heavy =
            match (self.residency.loaders.load_heavy)(use_pid, self.streamable, Some(cancel)) {
                Ok(heavy) => heavy,
                Err(error) => {
                    if R::is_process_poisoned(&error) {
                        std::mem::forget(encoded);
                        std::mem::forget(retained_text);
                    } else {
                        drop(encoded);
                        drop(retained_text);
                        if !R::suppresses_cleanup(&error) {
                            R::after_component_drop();
                        }
                    }
                    return Err(error);
                }
            };
        let denoised =
            check_cancel::<R>(cancel).and_then(|()| denoise(&heavy, encoded, on_progress));
        let mut mid_cleanup_suppressed = false;
        let mid = match denoised {
            Ok(mid) => match materialize_mid(Some(&mid)) {
                Ok(()) => check_cancel::<R>(cancel).map(|()| mid),
                Err(error) => {
                    if R::is_process_poisoned(&error) {
                        std::mem::forget(mid);
                    }
                    Err(error)
                }
            },
            Err(primary) => {
                let (err, suppressed) =
                    run_failure_cleanup_fence::<R>(primary, || materialize_mid(None));
                mid_cleanup_suppressed = suppressed;
                Err(err)
            }
        };
        let shed_dit = self.lifetimes.shed_dit_before_decode();
        let result = match mid {
            Ok(mid) if shed_dit => {
                let light = heavy.shed_dit();
                R::after_component_drop();
                let res = decode(Heavy::light_view(&light), mid, on_progress);
                if res.as_ref().err().is_some_and(R::is_process_poisoned) {
                    std::mem::forget(light);
                    std::mem::forget(retained_text);
                    return res;
                }
                let suppress_light_cleanup = res.as_ref().err().is_some_and(R::suppresses_cleanup);
                drop(light);
                if !suppress_light_cleanup {
                    R::after_component_drop();
                }
                res
            }
            Ok(mid) => {
                let res = decode(heavy.decode_view(), mid, on_progress);
                if res.as_ref().err().is_some_and(R::is_process_poisoned) {
                    std::mem::forget(heavy);
                    std::mem::forget(retained_text);
                    return res;
                }
                let suppress_heavy_cleanup = res.as_ref().err().is_some_and(R::suppresses_cleanup);
                drop(heavy);
                if !suppress_heavy_cleanup {
                    R::after_component_drop();
                }
                res
            }
            Err(primary) => {
                if R::is_process_poisoned(&primary) {
                    std::mem::forget(heavy);
                    std::mem::forget(retained_text);
                    return Err(primary);
                }
                let suppressed = mid_cleanup_suppressed || R::suppresses_cleanup(&primary);
                drop(heavy);
                if !suppressed {
                    R::after_component_drop();
                }
                Err(primary)
            }
        };
        if let Some(text) = retained_text {
            let suppress = result.as_ref().err().is_some_and(R::suppresses_cleanup);
            drop(text);
            if !suppress {
                R::after_component_drop();
            }
        }
        drop(warm);
        result
    }
}

#[allow(clippy::too_many_arguments)]
fn run_co_resident_reload_two_phase<R, Text, Heavy, Encoded, Out>(
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    load_text: impl FnOnce() -> RuntimeResult<R, Text>,
    encode: impl FnOnce(&Text) -> RuntimeResult<R, Encoded>,
    materialize_before_text_drop: impl FnOnce(Option<&Encoded>) -> RuntimeResult<R, ()>,
    load_heavy: impl FnOnce() -> RuntimeResult<R, Heavy>,
    render: impl FnOnce(&Heavy, Encoded, &mut dyn FnMut(Progress)) -> RuntimeResult<R, Out>,
) -> RuntimeResult<R, Out>
where
    R: ResidencyRuntime,
{
    check_cancel::<R>(cancel)?;
    on_progress(Progress::Loading(LoadPhase::TextEncoder));
    let text = match load_text() {
        Ok(text) => text,
        Err(error) => {
            if !R::suppresses_cleanup(&error) {
                R::after_component_drop();
            }
            return Err(error);
        }
    };
    let mut encode_cleanup_suppressed = false;
    let encoded = match crate::with_prompt_encoding(on_progress, || encode(&text)) {
        Ok(encoded) => match materialize_before_text_drop(Some(&encoded)) {
            Ok(()) => Ok(encoded),
            Err(error) => {
                if R::is_process_poisoned(&error) {
                    std::mem::forget(encoded);
                }
                Err(error)
            }
        },
        Err(error) => {
            let (err, suppressed) =
                run_failure_cleanup_fence::<R>(error, || materialize_before_text_drop(None));
            encode_cleanup_suppressed = suppressed;
            Err(err)
        }
    };
    if encoded.as_ref().err().is_some_and(R::is_process_poisoned) {
        std::mem::forget(text);
        return Err(encoded.err().expect("checked poisoned error"));
    }
    let encoded = match encoded {
        Ok(encoded) => encoded,
        Err(error) => {
            let suppress = encode_cleanup_suppressed || R::suppresses_cleanup(&error);
            drop(text);
            if !suppress {
                R::after_component_drop();
            }
            return Err(error);
        }
    };
    if let Err(err) = check_cancel::<R>(cancel) {
        drop(text);
        R::after_component_drop();
        return Err(err);
    }
    on_progress(Progress::Loading(LoadPhase::Renderer));
    let heavy = match load_heavy() {
        Ok(heavy) => heavy,
        Err(error) => {
            if R::is_process_poisoned(&error) {
                std::mem::forget(encoded);
                std::mem::forget(text);
            } else {
                drop(encoded);
                drop(text);
                if !R::suppresses_cleanup(&error) {
                    R::after_component_drop();
                }
            }
            return Err(error);
        }
    };
    let result = check_cancel::<R>(cancel).and_then(|()| render(&heavy, encoded, on_progress));
    if result.as_ref().err().is_some_and(R::is_process_poisoned) {
        std::mem::forget(heavy);
        std::mem::forget(text);
        return result;
    }
    let suppress_cleanup = result.as_ref().err().is_some_and(R::suppresses_cleanup);
    drop(heavy);
    drop(text);
    if !suppress_cleanup {
        R::after_component_drop();
    }
    result
}

/// The one shared two-phase order driver used by both backend adapters.
#[allow(clippy::too_many_arguments)]
pub fn run_two_phase<R, Text, Heavy, Encoded, Out>(
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    load_text: impl FnOnce() -> RuntimeResult<R, Text>,
    encode: impl FnOnce(&Text) -> RuntimeResult<R, Encoded>,
    materialize_before_text_drop: impl FnOnce(Option<&Encoded>) -> RuntimeResult<R, ()>,
    load_heavy: impl FnOnce() -> RuntimeResult<R, Heavy>,
    render: impl FnOnce(&Heavy, Encoded, &mut dyn FnMut(Progress)) -> RuntimeResult<R, Out>,
) -> RuntimeResult<R, Out>
where
    R: ResidencyRuntime,
{
    check_cancel::<R>(cancel)?;
    on_progress(Progress::Loading(LoadPhase::TextEncoder));
    let text = match load_text() {
        Ok(text) => text,
        Err(error) => {
            if !R::suppresses_cleanup(&error) {
                R::after_component_drop();
            }
            return Err(error);
        }
    };
    let mut encode_cleanup_suppressed = false;
    let encoded = match crate::with_prompt_encoding(on_progress, || encode(&text)) {
        Ok(encoded) => match materialize_before_text_drop(Some(&encoded)) {
            Ok(()) => Ok(encoded),
            Err(error) => {
                if R::is_process_poisoned(&error) {
                    std::mem::forget(encoded);
                }
                Err(error)
            }
        },
        Err(error) => {
            let (err, suppressed) =
                run_failure_cleanup_fence::<R>(error, || materialize_before_text_drop(None));
            encode_cleanup_suppressed = suppressed;
            Err(err)
        }
    };
    if encoded.as_ref().err().is_some_and(R::is_process_poisoned) {
        std::mem::forget(text);
        return Err(encoded.err().expect("checked poisoned error"));
    }
    let suppress_text_cleanup =
        encode_cleanup_suppressed || encoded.as_ref().err().is_some_and(R::suppresses_cleanup);
    drop(text);
    if !suppress_text_cleanup {
        R::after_component_drop();
    }
    let encoded = encoded?;

    check_cancel::<R>(cancel)?;
    on_progress(Progress::Loading(LoadPhase::Renderer));
    let heavy = match load_heavy() {
        Ok(heavy) => heavy,
        Err(error) => {
            if R::is_process_poisoned(&error) {
                std::mem::forget(encoded);
            } else if !R::suppresses_cleanup(&error) {
                R::after_component_drop();
            }
            return Err(error);
        }
    };
    let result = check_cancel::<R>(cancel).and_then(|()| render(&heavy, encoded, on_progress));
    if result.as_ref().err().is_some_and(R::is_process_poisoned) {
        std::mem::forget(heavy);
        return result;
    }
    let suppress_heavy_cleanup = result.as_ref().err().is_some_and(R::suppresses_cleanup);
    drop(heavy);
    if !suppress_heavy_cleanup {
        R::after_component_drop();
    }
    result
}

fn run_failure_cleanup_fence<R: ResidencyRuntime>(
    primary: R::Error,
    cleanup_fence: impl FnOnce() -> RuntimeResult<R, ()>,
) -> (R::Error, bool) {
    if R::suppresses_cleanup(&primary) {
        return (primary, true);
    }
    match cleanup_fence() {
        Ok(()) => (primary, false),
        Err(cleanup) => {
            if R::is_process_poisoned(&cleanup) {
                (cleanup, true)
            } else {
                (primary, R::suppresses_cleanup(&cleanup))
            }
        }
    }
}

fn check_cancel<R: ResidencyRuntime>(cancel: &CancelFlag) -> RuntimeResult<R, ()> {
    if cancel.is_cancelled() {
        Err(Error::Canceled.into())
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    static CLEANUPS: AtomicUsize = AtomicUsize::new(0);

    struct Runtime;
    impl ResidencyRuntime for Runtime {
        type Error = Error;
        fn after_component_drop() {
            CLEANUPS.fetch_add(1, Ordering::SeqCst);
        }
    }

    static POISON_CLEANUPS: AtomicUsize = AtomicUsize::new(0);
    struct PoisonRuntime;
    impl ResidencyRuntime for PoisonRuntime {
        type Error = Error;
        fn after_component_drop() {
            POISON_CLEANUPS.fetch_add(1, Ordering::SeqCst);
        }
        fn is_process_poisoned(error: &Self::Error) -> bool {
            matches!(error, Error::ProcessPoisoned(_))
        }
        fn suppresses_cleanup(error: &Self::Error) -> bool {
            !error.allows_gpu_cleanup()
        }
    }

    struct Witness {
        name: &'static str,
        log: Arc<Mutex<Vec<&'static str>>>,
    }
    impl Drop for Witness {
        fn drop(&mut self) {
            // Keep a primary ordering assertion failure visible rather than aborting on a
            // second panic from its poisoned test log while components unwind.
            self.log
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(self.name);
        }
    }

    struct EncodedDrop(Arc<AtomicUsize>);
    impl Drop for EncodedDrop {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn typed_poison_skips_component_drop_and_cleanup_at_each_two_phase_fault() {
        for fault in ["encode", "load-heavy", "render"] {
            POISON_CLEANUPS.store(0, Ordering::SeqCst);
            let log = Arc::new(Mutex::new(Vec::new()));
            let text_log = Arc::clone(&log);
            let heavy_log = Arc::clone(&log);
            let encoded_drops = Arc::new(AtomicUsize::new(0));
            let encoded_drops_for_encode = Arc::clone(&encoded_drops);
            let materialize_calls = AtomicUsize::new(0);
            let result: Result<(), Error> = run_two_phase::<PoisonRuntime, _, _, _, _>(
                &CancelFlag::new(),
                &mut |_| {},
                || {
                    Ok(Witness {
                        name: "drop-text",
                        log: text_log,
                    })
                },
                |_| {
                    if fault == "encode" {
                        Err(Error::ProcessPoisoned(fault.into()))
                    } else {
                        Ok((fault == "load-heavy").then(|| EncodedDrop(encoded_drops_for_encode)))
                    }
                },
                |_| {
                    materialize_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                },
                || {
                    if fault == "load-heavy" {
                        Err(Error::ProcessPoisoned(fault.into()))
                    } else {
                        Ok(Witness {
                            name: "drop-heavy",
                            log: heavy_log,
                        })
                    }
                },
                |_, _, _| Err(Error::ProcessPoisoned(fault.into())),
            );
            assert!(matches!(result, Err(Error::ProcessPoisoned(ref detail)) if detail == fault));
            assert_eq!(
                materialize_calls.load(Ordering::SeqCst),
                usize::from(fault != "encode")
            );
            assert_eq!(
                *log.lock().unwrap(),
                if fault == "encode" {
                    vec![]
                } else {
                    vec!["drop-text"]
                },
                "fault={fault}"
            );
            assert_eq!(
                POISON_CLEANUPS.load(Ordering::SeqCst),
                usize::from(fault != "encode"),
                "fault={fault}"
            );
            assert_eq!(encoded_drops.load(Ordering::SeqCst), 0, "fault={fault}");
        }
    }

    fn prepared_owner(log: &Arc<Mutex<Vec<&'static str>>>) -> Residency<Witness, Witness, Runtime> {
        let text_log = Arc::clone(log);
        let heavy_log = Arc::clone(log);
        let owner = Residency::<Witness, Witness, Runtime>::request_scoped(
            move |_| {
                text_log.lock().unwrap().push("load-text");
                Ok(Witness {
                    name: "drop-text",
                    log: Arc::clone(&text_log),
                })
            },
            move |_, _| {
                heavy_log.lock().unwrap().push("load-heavy");
                Ok(Witness {
                    name: "drop-heavy",
                    log: Arc::clone(&heavy_log),
                })
            },
        );
        owner
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                false,
                false,
            )
            .unwrap()
            .run_two_phase(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                |_| Ok(()),
                |_| Ok(()),
                |_, (), _| Ok(()),
            )
            .unwrap();
        log.lock().unwrap().clear();
        owner
    }

    struct ThreeWitness {
        dit: Witness,
        ae: Witness,
    }
    impl StagedHeavy for ThreeWitness {
        type Light = Witness;
        type DecodeView<'a> = &'a Witness;
        fn shed_dit(self) -> Self::Light {
            drop(self.dit);
            self.ae
        }
        fn decode_view(&self) -> Self::DecodeView<'_> {
            &self.ae
        }
        fn light_view(light: &Self::Light) -> Self::DecodeView<'_> {
            light
        }
    }

    static THREE_POISON_CLEANUPS: AtomicUsize = AtomicUsize::new(0);
    struct ThreePoisonRuntime;
    impl ResidencyRuntime for ThreePoisonRuntime {
        type Error = Error;
        fn after_component_drop() {
            THREE_POISON_CLEANUPS.fetch_add(1, Ordering::SeqCst);
        }
        fn is_process_poisoned(error: &Self::Error) -> bool {
            matches!(error, Error::ProcessPoisoned(_))
        }
        fn suppresses_cleanup(error: &Self::Error) -> bool {
            !error.allows_gpu_cleanup()
        }
    }

    #[test]
    fn typed_poison_skips_three_phase_fences_and_owned_component_drops() {
        for fault in ["encode", "load-heavy", "denoise", "decode"] {
            THREE_POISON_CLEANUPS.store(0, Ordering::SeqCst);
            let log = Arc::new(Mutex::new(Vec::new()));
            let text_log = Arc::clone(&log);
            let heavy_log = Arc::clone(&log);
            let encoded_drops = Arc::new(AtomicUsize::new(0));
            let encoded_drops_for_encode = Arc::clone(&encoded_drops);
            let owner = Residency::<Witness, ThreeWitness, ThreePoisonRuntime>::request_scoped(
                move |_| {
                    Ok(Witness {
                        name: "drop-text",
                        log: Arc::clone(&text_log),
                    })
                },
                move |_, _| {
                    if fault == "load-heavy" {
                        Err(Error::ProcessPoisoned(fault.into()))
                    } else {
                        Ok(ThreeWitness {
                            dit: Witness {
                                name: "drop-dit",
                                log: Arc::clone(&heavy_log),
                            },
                            ae: Witness {
                                name: "drop-ae",
                                log: Arc::clone(&heavy_log),
                            },
                        })
                    }
                },
            );
            let result: Result<(), Error> = owner
                .stage_driver(
                    None,
                    ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::ThreeStage),
                    true,
                    false,
                )
                .unwrap()
                .run_three_phase_with_prepare(
                    &CancelFlag::new(),
                    false,
                    &mut |_| {},
                    None::<fn() -> Result<(), Error>>,
                    |_| Ok(()),
                    |_, ()| {
                        if fault == "encode" {
                            Err(Error::ProcessPoisoned(fault.into()))
                        } else {
                            Ok((fault == "load-heavy")
                                .then(|| EncodedDrop(encoded_drops_for_encode)))
                        }
                    },
                    |_| {
                        log.lock().unwrap().push("encoded-fence");
                        Ok(())
                    },
                    |_, _, _| {
                        if fault == "denoise" {
                            Err(Error::ProcessPoisoned(fault.into()))
                        } else {
                            Ok(())
                        }
                    },
                    |_| {
                        log.lock().unwrap().push("mid-fence");
                        Ok(())
                    },
                    |_, (), _| Err(Error::ProcessPoisoned(fault.into())),
                );
            assert!(matches!(result, Err(Error::ProcessPoisoned(ref detail)) if detail == fault));
            let expected = match fault {
                "encode" => vec![],
                "load-heavy" => vec!["encoded-fence", "drop-text"],
                "denoise" => vec!["encoded-fence", "drop-text"],
                _ => vec!["encoded-fence", "drop-text", "mid-fence", "drop-dit"],
            };
            assert_eq!(*log.lock().unwrap(), expected, "fault={fault}");
            assert_eq!(
                THREE_POISON_CLEANUPS.load(Ordering::SeqCst),
                match fault {
                    "encode" => 0,
                    "load-heavy" | "denoise" => 1,
                    _ => 2,
                },
                "fault={fault}"
            );
            assert_eq!(encoded_drops.load(Ordering::SeqCst), 0, "fault={fault}");
        }
    }

    #[test]
    fn provider_poisoned_suppresses_gpu_cleanup_without_misclassifying_as_process_poisoned() {
        // 1. Two-phase staged faults across load-text / encode / load-heavy / render.
        for fault in ["load-text", "encode", "load-heavy", "render"] {
            POISON_CLEANUPS.store(0, Ordering::SeqCst);
            let log = Arc::new(Mutex::new(Vec::new()));
            let text_log = Arc::clone(&log);
            let heavy_log = Arc::clone(&log);
            let encoded_drops = Arc::new(AtomicUsize::new(0));
            let encoded_drops_for_encode = Arc::clone(&encoded_drops);
            let materialize_calls = AtomicUsize::new(0);
            let result: Result<(), Error> = run_two_phase::<PoisonRuntime, _, _, _, _>(
                &CancelFlag::new(),
                &mut |_| {},
                || {
                    if fault == "load-text" {
                        Err(Error::ProviderPoisoned(fault.into()))
                    } else {
                        Ok(Witness {
                            name: "drop-text",
                            log: text_log,
                        })
                    }
                },
                |_| {
                    if fault == "encode" {
                        Err(Error::ProviderPoisoned(fault.into()))
                    } else {
                        Ok((fault == "load-heavy").then(|| EncodedDrop(encoded_drops_for_encode)))
                    }
                },
                |_| {
                    materialize_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                },
                || {
                    if fault == "load-heavy" {
                        Err(Error::ProviderPoisoned(fault.into()))
                    } else {
                        Ok(Witness {
                            name: "drop-heavy",
                            log: heavy_log,
                        })
                    }
                },
                |_, _, _| Err(Error::ProviderPoisoned(fault.into())),
            );
            assert!(
                matches!(result, Err(Error::ProviderPoisoned(ref detail)) if detail == fault),
                "fault={fault}: {result:?}"
            );
            let expected_materializes = match fault {
                "load-text" | "encode" => 0,
                _ => 1,
            };
            assert_eq!(
                materialize_calls.load(Ordering::SeqCst),
                expected_materializes,
                "fault={fault}"
            );
            let expected_drops = match fault {
                "load-text" => vec![],
                "encode" | "load-heavy" => vec!["drop-text"],
                _ => vec!["drop-text", "drop-heavy"],
            };
            assert_eq!(*log.lock().unwrap(), expected_drops, "fault={fault}");
            let expected_cleanups = match fault {
                "load-text" | "encode" => 0,
                _ => 1,
            };
            assert_eq!(
                POISON_CLEANUPS.load(Ordering::SeqCst),
                expected_cleanups,
                "fault={fault} must suppress GPU cleanup on the failing ProviderPoisoned phase"
            );
            assert_eq!(
                encoded_drops.load(Ordering::SeqCst),
                usize::from(fault == "load-heavy"),
                "ProviderPoisoned must drop owned locals instead of leaking like ProcessPoisoned"
            );
        }

        // 2. Warm ensure_warm_locked + warm encode faults suppress GPU cleanup and drop owned locals.
        for warm_fault in ["load-warm", "load-text", "load-heavy", "warm-encode"] {
            POISON_CLEANUPS.store(0, Ordering::SeqCst);
            let log = Arc::new(Mutex::new(Vec::new()));
            let materialize_calls = AtomicUsize::new(0);
            let result: Result<(), Error> = if warm_fault == "load-warm" {
                let owner =
                    Residency::<Witness, Witness, PoisonRuntime>::request_scoped_with_resident(
                        |_| Err(Error::ProviderPoisoned(warm_fault.into())),
                        |_| unreachable!(),
                        |_, _| unreachable!(),
                    );
                owner
                    .stage_driver(
                        None,
                        ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                        false,
                        false,
                    )
                    .and_then(|driver| {
                        driver.run_two_phase(
                            &CancelFlag::new(),
                            false,
                            &mut |_| {},
                            |_| Ok(()),
                            |_| {
                                materialize_calls.fetch_add(1, Ordering::SeqCst);
                                Ok(())
                            },
                            |_, _, _| Ok(()),
                        )
                    })
            } else {
                let text_log = Arc::clone(&log);
                let heavy_log = Arc::clone(&log);
                let owner = Residency::<Witness, Witness, PoisonRuntime>::request_scoped(
                    move |_| {
                        if warm_fault == "load-text" {
                            Err(Error::ProviderPoisoned(warm_fault.into()))
                        } else {
                            Ok(Witness {
                                name: "drop-text",
                                log: Arc::clone(&text_log),
                            })
                        }
                    },
                    move |_, _| {
                        if warm_fault == "load-heavy" {
                            Err(Error::ProviderPoisoned(warm_fault.into()))
                        } else {
                            Ok(Witness {
                                name: "drop-heavy",
                                log: Arc::clone(&heavy_log),
                            })
                        }
                    },
                );
                owner
                    .stage_driver(
                        None,
                        ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                        false,
                        false,
                    )
                    .and_then(|driver| {
                        driver.run_two_phase(
                            &CancelFlag::new(),
                            false,
                            &mut |_| {},
                            |_| Err::<(), _>(Error::ProviderPoisoned(warm_fault.into())),
                            |_| {
                                materialize_calls.fetch_add(1, Ordering::SeqCst);
                                Ok(())
                            },
                            |_, _, _| Ok(()),
                        )
                    })
            };
            assert!(
                matches!(result, Err(Error::ProviderPoisoned(ref detail)) if detail == warm_fault),
                "warm_fault={warm_fault}: {result:?}"
            );
            assert_eq!(POISON_CLEANUPS.load(Ordering::SeqCst), 0, "{warm_fault}");
            assert_eq!(materialize_calls.load(Ordering::SeqCst), 0, "{warm_fault}");
            let expected_drops = match warm_fault {
                "load-heavy" => vec!["drop-text"],
                "warm-encode" => vec!["drop-text", "drop-heavy"],
                _ => vec![],
            };
            assert_eq!(*log.lock().unwrap(), expected_drops, "{warm_fault}");
        }

        // 3. Three-phase warm and staged faults with ProviderPoisoned suppress fences/cleanups
        // while keeping owned component drops intact.
        for (staged, fault) in [
            (false, "encode"),
            (false, "denoise"),
            (true, "load-text"),
            (true, "encode"),
            (true, "load-heavy"),
            (true, "denoise"),
            (true, "decode"),
        ] {
            THREE_POISON_CLEANUPS.store(0, Ordering::SeqCst);
            let log = Arc::new(Mutex::new(Vec::new()));
            let text_log = Arc::clone(&log);
            let heavy_log = Arc::clone(&log);
            let encoded_drops = Arc::new(AtomicUsize::new(0));
            let encoded_drops_for_encode = Arc::clone(&encoded_drops);
            let owner = Residency::<Witness, ThreeWitness, ThreePoisonRuntime>::request_scoped(
                move |_| {
                    if fault == "load-text" {
                        Err(Error::ProviderPoisoned(fault.into()))
                    } else {
                        Ok(Witness {
                            name: "drop-text",
                            log: Arc::clone(&text_log),
                        })
                    }
                },
                move |_, _| {
                    if fault == "load-heavy" {
                        Err(Error::ProviderPoisoned(fault.into()))
                    } else {
                        Ok(ThreeWitness {
                            dit: Witness {
                                name: "drop-dit",
                                log: Arc::clone(&heavy_log),
                            },
                            ae: Witness {
                                name: "drop-ae",
                                log: Arc::clone(&heavy_log),
                            },
                        })
                    }
                },
            );
            let result: Result<(), Error> = owner
                .stage_driver(
                    None,
                    ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::ThreeStage),
                    staged,
                    false,
                )
                .unwrap()
                .run_three_phase_with_prepare(
                    &CancelFlag::new(),
                    false,
                    &mut |_| {},
                    None::<fn() -> Result<(), Error>>,
                    |_| Ok(()),
                    |_, ()| {
                        if fault == "encode" {
                            Err(Error::ProviderPoisoned(fault.into()))
                        } else {
                            Ok((fault == "load-heavy")
                                .then(|| EncodedDrop(encoded_drops_for_encode)))
                        }
                    },
                    |_| {
                        log.lock().unwrap().push("encoded-fence");
                        Ok(())
                    },
                    |_, _, _| {
                        if fault == "denoise" {
                            Err(Error::ProviderPoisoned(fault.into()))
                        } else {
                            Ok(())
                        }
                    },
                    |_| {
                        log.lock().unwrap().push("mid-fence");
                        Ok(())
                    },
                    |_, (), _| Err(Error::ProviderPoisoned(fault.into())),
                );
            assert!(
                matches!(result, Err(Error::ProviderPoisoned(ref detail)) if detail == fault),
                "staged={staged} fault={fault}: {result:?}"
            );
            assert_eq!(
                encoded_drops.load(Ordering::SeqCst),
                usize::from(staged && fault == "load-heavy")
            );
            let (expected_log, expected_cleanups) = if !staged {
                (vec![], 0)
            } else {
                match fault {
                    "load-text" => (vec![], 0),
                    "encode" => (vec!["drop-text"], 0),
                    "load-heavy" => (vec!["encoded-fence", "drop-text"], 1),
                    "denoise" => (vec!["encoded-fence", "drop-text", "drop-dit", "drop-ae"], 1),
                    _ => (
                        vec![
                            "encoded-fence",
                            "drop-text",
                            "mid-fence",
                            "drop-dit",
                            "drop-ae",
                        ],
                        2,
                    ),
                }
            };
            assert_eq!(
                *log.lock().unwrap(),
                expected_log,
                "staged={staged} fault={fault}"
            );
            assert_eq!(
                THREE_POISON_CLEANUPS.load(Ordering::SeqCst),
                expected_cleanups,
                "staged={staged} fault={fault}"
            );
        }
    }
    fn prepared_three_owner(
        log: &Arc<Mutex<Vec<&'static str>>>,
    ) -> Residency<Witness, ThreeWitness, Runtime> {
        let text_log = log.clone();
        let heavy_log = log.clone();
        let owner = Residency::<Witness, ThreeWitness, Runtime>::request_scoped(
            move |_| {
                text_log.lock().unwrap().push("load-text");
                Ok(Witness {
                    name: "drop-text",
                    log: text_log.clone(),
                })
            },
            move |_, _| {
                heavy_log.lock().unwrap().push("load-heavy");
                Ok(ThreeWitness {
                    dit: Witness {
                        name: "drop-dit",
                        log: heavy_log.clone(),
                    },
                    ae: Witness {
                        name: "drop-ae",
                        log: heavy_log.clone(),
                    },
                })
            },
        );
        owner
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                false,
                false,
            )
            .unwrap()
            .run_two_phase(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                |_| Ok(()),
                |_| Ok(()),
                |_, (), _| Ok(()),
            )
            .unwrap();
        log.lock().unwrap().clear();
        owner
    }

    #[test]
    fn prepared_three_phase_fences_warm_under_lock_then_drops_dit_before_decode() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let owner = prepared_three_owner(&log);
        let settings = (2032u32, 64u32, 7u32, 3.5f64, 2u32, vec![11u8, 7, 11]);
        let output = owner
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::ThreeStage),
                true,
                false,
            )
            .unwrap()
            .run_three_phase_with_prepare(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                Some(|| {
                    assert!(matches!(
                        owner.warm.try_lock(),
                        Err(std::sync::TryLockError::WouldBlock)
                    ));
                    log.lock().unwrap().push("warm-fence");
                    Ok(())
                }),
                |_| {
                    assert_eq!(
                        *log.lock().unwrap(),
                        vec!["warm-fence", "drop-text", "drop-dit", "drop-ae"]
                    );
                    log.lock().unwrap().push("pup");
                    Ok(settings.clone())
                },
                |_, prepared| {
                    assert_eq!(prepared, settings);
                    log.lock().unwrap().push("encode");
                    Ok(prepared)
                },
                |value| {
                    assert!(value.is_some());
                    log.lock().unwrap().push("text-fence");
                    Ok(())
                },
                |_, encoded, _| {
                    assert_eq!(encoded, settings);
                    log.lock().unwrap().push("denoise");
                    Ok(encoded)
                },
                |mid| {
                    assert_eq!(mid, Some(&settings));
                    log.lock().unwrap().push("mid-fence");
                    Ok(())
                },
                |_, mid, _| {
                    assert_eq!(log.lock().unwrap().last(), Some(&"drop-dit"));
                    log.lock().unwrap().push("decode");
                    Ok(mid)
                },
            )
            .unwrap();
        assert_eq!(output, settings);
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "warm-fence",
                "drop-text",
                "drop-dit",
                "drop-ae",
                "pup",
                "load-text",
                "encode",
                "text-fence",
                "drop-text",
                "load-heavy",
                "denoise",
                "mid-fence",
                "drop-dit",
                "decode",
                "drop-ae"
            ]
        );
    }

    #[test]
    fn prepared_three_phase_failed_warm_fence_retains_cache_and_never_prepares() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let owner = prepared_three_owner(&log);
        let result: crate::Result<()> = owner
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::ThreeStage),
                true,
                false,
            )
            .unwrap()
            .run_three_phase_with_prepare(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                Some(|| {
                    log.lock().unwrap().push("failed-warm-fence");
                    Err(Error::Msg("warm fence failed".into()))
                }),
                |_| -> crate::Result<()> { panic!("PUP must not start") },
                |_, ()| Ok(()),
                |_| Ok(()),
                |_, (), _| Ok(()),
                |_| Ok(()),
                |_, (), _| Ok(()),
            );
        assert!(matches!(result,Err(Error::Msg(message))if message=="warm fence failed"));
        assert!(owner.warm.lock().unwrap().is_some());
        assert_eq!(*log.lock().unwrap(), vec!["failed-warm-fence"]);
    }

    #[test]
    fn prepared_three_phase_resident_does_not_fence_or_evict_warm_weights() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let owner = prepared_three_owner(&log);
        let output = owner
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::ThreeStage),
                false,
                false,
            )
            .unwrap()
            .run_three_phase_with_prepare(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                Some(|| -> crate::Result<()> {
                    panic!("resident warm owner must not be fenced for eviction")
                }),
                |_| {
                    log.lock().unwrap().push("pup");
                    Ok(37)
                },
                |_, n| Ok(n),
                |_| panic!("resident text remains owned"),
                |_, n, _| Ok(n),
                |_| panic!("resident DiT remains owned"),
                |_, n, _| Ok(n),
            )
            .unwrap();
        assert_eq!(output, 37);
        assert!(owner.warm.lock().unwrap().is_some());
        assert_eq!(*log.lock().unwrap(), vec!["pup"]);
    }

    #[test]
    fn prepared_three_phase_denoise_error_attempts_cleanup_without_masking_primary() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let owner = prepared_three_owner(&log);
        let result: crate::Result<()> = owner
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::ThreeStage),
                true,
                false,
            )
            .unwrap()
            .run_three_phase_with_prepare(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                Some(|| Ok(())),
                |_| Ok(()),
                |_, ()| Ok(()),
                |_| Ok(()),
                |_, (), _| {
                    log.lock().unwrap().push("denoise-error");
                    Err(Error::Msg("primary denoise error".into()))
                },
                |mid: Option<&()>| {
                    assert!(mid.is_none());
                    log.lock().unwrap().push("mid-error-fence");
                    Err(Error::Msg("cleanup failure".into()))
                },
                |_, (), _| -> crate::Result<()> { panic!("decode after error") },
            );
        assert!(matches!(result,Err(Error::Msg(message))if message=="primary denoise error"));
        let events = log.lock().unwrap();
        assert!(events.ends_with(&["denoise-error", "mid-error-fence", "drop-dit", "drop-ae"]));
    }

    #[test]
    fn prepared_staged_request_evicts_warm_before_vlm_and_holds_the_lifecycle_lock() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let owner = prepared_owner(&log);
        let output = owner
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                true,
                false,
            )
            .unwrap()
            .run_two_phase_with_prepare(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                |_| {
                    assert_eq!(log.lock().unwrap().clone(), vec!["drop-text", "drop-heavy"]);
                    assert!(matches!(
                        owner.warm.try_lock(),
                        Err(std::sync::TryLockError::WouldBlock)
                    ));
                    log.lock().unwrap().push("pup");
                    Ok(17_u32)
                },
                |_, prepared| {
                    assert_eq!(prepared, 17);
                    log.lock().unwrap().push("encode");
                    Ok(prepared)
                },
                |_| {
                    log.lock().unwrap().push("materialize");
                    Ok(())
                },
                |_, encoded, _| {
                    log.lock().unwrap().push("render");
                    Ok(encoded)
                },
            )
            .unwrap();
        assert_eq!(output, 17);
        assert_eq!(
            log.lock().unwrap().clone(),
            vec![
                "drop-text",
                "drop-heavy",
                "pup",
                "load-text",
                "encode",
                "materialize",
                "drop-text",
                "load-heavy",
                "render",
                "drop-heavy",
            ]
        );
        assert!(owner.with_resident_parts(|_, _| ()).unwrap().is_none());
    }

    #[test]
    fn prepared_resident_request_keeps_warm_parts_and_prepares_before_encoding() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let owner = prepared_owner(&log);
        owner
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                false,
                false,
            )
            .unwrap()
            .run_two_phase_with_prepare(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                |_| {
                    assert!(log.lock().unwrap().is_empty());
                    log.lock().unwrap().push("pup");
                    Ok(())
                },
                |_, ()| {
                    log.lock().unwrap().push("encode");
                    Ok(())
                },
                |_| panic!("resident path does not materialize a staged encoder"),
                |_, (), _| {
                    log.lock().unwrap().push("render");
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(log.lock().unwrap().clone(), vec!["pup", "encode", "render"]);
        assert!(owner.with_resident_parts(|_, _| ()).unwrap().is_some());
    }

    #[test]
    fn prepared_request_preserves_primary_error_and_releases_its_lock() {
        for stage in [false, true] {
            let log = Arc::new(Mutex::new(Vec::new()));
            let owner = prepared_owner(&log);
            let result: crate::Result<()> = owner
                .stage_driver(
                    None,
                    ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                    stage,
                    false,
                )
                .unwrap()
                .run_two_phase_with_prepare(
                    &CancelFlag::new(),
                    false,
                    &mut |_| {},
                    |_| {
                        log.lock().unwrap().push("pup-error");
                        Err::<(), _>(Error::Msg("primary preparation error".into()))
                    },
                    |_, ()| panic!("no image encode after failed preparation"),
                    |_| Err(Error::Msg("secondary materialization error".into())),
                    |_, (), _| panic!("no image render after failed preparation"),
                );
            assert!(
                matches!(result, Err(Error::Msg(ref message)) if message == "primary preparation error")
            );
            let expected = if stage {
                vec!["drop-text", "drop-heavy", "pup-error"]
            } else {
                vec!["pup-error"]
            };
            assert_eq!(log.lock().unwrap().clone(), expected);
            assert_eq!(
                owner.with_resident_parts(|_, _| ()).unwrap().is_some(),
                !stage
            );
        }
    }

    #[test]
    fn prepared_request_checks_cancellation_before_and_after_vlm_without_image_work() {
        for stage in [false, true] {
            for cancel_before in [false, true] {
                let log = Arc::new(Mutex::new(Vec::new()));
                let owner = prepared_owner(&log);
                let cancel = CancelFlag::new();
                if cancel_before {
                    cancel.cancel();
                }
                let result: crate::Result<()> = owner
                    .stage_driver(
                        None,
                        ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                        stage,
                        false,
                    )
                    .unwrap()
                    .run_two_phase_with_prepare(
                        &cancel,
                        false,
                        &mut |_| {},
                        |_| {
                            log.lock().unwrap().push("pup-cancel");
                            cancel.cancel();
                            Ok(())
                        },
                        |_, ()| panic!("no image encode after cancellation"),
                        |_| panic!("no materialization after cancellation before image load"),
                        |_, (), _| panic!("no image render after cancellation"),
                    );
                assert!(matches!(result, Err(Error::Canceled)));
                let expected = if cancel_before {
                    vec![]
                } else if stage {
                    vec!["drop-text", "drop-heavy", "pup-cancel"]
                } else {
                    vec!["pup-cancel"]
                };
                assert_eq!(log.lock().unwrap().clone(), expected);
                assert_eq!(
                    owner.with_resident_parts(|_, _| ()).unwrap().is_some(),
                    cancel_before || !stage
                );
            }
        }
    }

    #[test]
    fn warm_staged_warm_sequence_evicts_before_load_and_repopulates_later() {
        CLEANUPS.store(0, Ordering::SeqCst);
        let log = Arc::new(Mutex::new(Vec::new()));
        let text_log = Arc::clone(&log);
        let heavy_log = Arc::clone(&log);
        let residency = Residency::<Witness, Witness, Runtime>::request_scoped(
            move |_| {
                text_log.lock().unwrap().push("load-text");
                Ok(Witness {
                    name: "drop-text",
                    log: Arc::clone(&text_log),
                })
            },
            move |_, _| {
                heavy_log.lock().unwrap().push("load-heavy");
                Ok(Witness {
                    name: "drop-heavy",
                    log: Arc::clone(&heavy_log),
                })
            },
        );
        let cancel = CancelFlag::new();

        let run = |stage, log: &Arc<Mutex<Vec<&'static str>>>| {
            residency
                .stage_driver(
                    None,
                    ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                    stage,
                    false,
                )?
                .run_two_phase(
                    &cancel,
                    false,
                    &mut |_| {},
                    |_| {
                        log.lock().unwrap().push("encode");
                        Ok(())
                    },
                    |_| {
                        log.lock().unwrap().push("materialize");
                        Ok(())
                    },
                    |_, _, _| {
                        log.lock().unwrap().push("render");
                        Ok(())
                    },
                )
        };

        run(false, &log).unwrap();
        run(true, &log).unwrap();
        run(false, &log).unwrap();
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "load-text",
                "load-heavy",
                "encode",
                "render",
                "drop-text",
                "drop-heavy",
                "load-text",
                "encode",
                "materialize",
                "drop-text",
                "load-heavy",
                "render",
                "drop-heavy",
                "load-text",
                "load-heavy",
                "encode",
                "render",
            ]
        );
    }

    #[test]
    fn resident_only_rejects_eviction_before_losing_its_warm_pair() {
        let residency = Residency::<u8, u8, Runtime>::resident(2, 3);
        let callbacks = AtomicUsize::new(0);
        let progress = Mutex::new(Vec::new());
        let run = |stage_residency, streamable| {
            residency
                .stage_driver(
                    None,
                    ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                    stage_residency,
                    streamable,
                )?
                .run_two_phase(
                    &CancelFlag::new(),
                    false,
                    &mut |event| progress.lock().unwrap().push(event),
                    |text| {
                        callbacks.fetch_add(1, Ordering::SeqCst);
                        Ok(*text)
                    },
                    |_| {
                        callbacks.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    },
                    |heavy, encoded, _| {
                        callbacks.fetch_add(1, Ordering::SeqCst);
                        Ok(*heavy + encoded)
                    },
                )
        };

        for (stage_residency, streamable) in [(true, false), (false, true)] {
            let error: Error = run(stage_residency, streamable).unwrap_err();
            assert!(
                matches!(error, Error::Unsupported(message) if message.contains("resident-only"))
            );
            assert_eq!(callbacks.load(Ordering::SeqCst), 0);
            assert!(progress.lock().unwrap().is_empty());
        }
        let error: Error = residency.evict_warm().unwrap_err();
        assert!(matches!(error, Error::Unsupported(message) if message.contains("resident-only")));
        let body_calls = AtomicUsize::new(0);
        let error: Error = residency
            .run_exclusive_staged(&CancelFlag::new(), || {
                body_calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(error, Error::Unsupported(message) if message.contains("resident-only")));
        assert_eq!(body_calls.load(Ordering::SeqCst), 0);

        assert_eq!(run(false, false).unwrap(), 5);
        // Only encode/render execute: the warm path must not acquire a materialization fence.
        assert_eq!(callbacks.load(Ordering::SeqCst), 2);
        assert_eq!(
            *progress.lock().unwrap(),
            [
                Progress::Loading(LoadPhase::EncodingPrompt),
                Progress::PromptEncodingComplete
            ]
        );
        assert_eq!(
            residency
                .with_resident_parts(|text, heavy| *text + *heavy)
                .unwrap(),
            Some(5)
        );
    }

    #[test]
    fn every_residency_accessor_fails_closed_after_mutex_poisoning() {
        let residency = Residency::<u8, u8, Runtime>::request_scoped(|_| Ok(2), |_, _| Ok(3));
        let ordinary_run = || {
            residency
                .stage_driver(
                    None,
                    ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                    false,
                    false,
                )?
                .run_two_phase(
                    &CancelFlag::new(),
                    false,
                    &mut |_| {},
                    |text| Ok(*text),
                    |_| Ok(()),
                    |heavy, encoded, _| Ok(*heavy + encoded),
                )
        };
        assert_eq!(ordinary_run().unwrap(), 5);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = residency.warm.lock().unwrap();
            panic!("poison residency for the fail-closed policy test");
        }));

        let assert_poison = |error: Error| {
            assert!(
                matches!(error, Error::Msg(message) if message == "component-residency mutex poisoned")
            );
        };
        assert_poison(residency.with_resident_parts(|_, _| ()).unwrap_err());
        assert_poison(ordinary_run().unwrap_err());
        assert_poison(residency.evict_warm().unwrap_err());
    }

    #[test]
    fn staged_cancel_after_encode_releases_text_and_never_loads_heavy() {
        CLEANUPS.store(0, Ordering::SeqCst);
        let heavy_loads = Arc::new(AtomicUsize::new(0));
        let observed_heavy_loads = Arc::clone(&heavy_loads);
        let residency = Residency::<u8, u8, Runtime>::request_scoped(
            |_| Ok(2),
            move |_, _| {
                observed_heavy_loads.fetch_add(1, Ordering::SeqCst);
                Ok(3)
            },
        );
        let cancel = CancelFlag::new();
        let cancel_at_boundary = cancel.clone();
        let result: Result<(), Error> = residency
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                true,
                false,
            )
            .unwrap()
            .run_two_phase(
                &cancel,
                false,
                &mut |_| {},
                |_| Ok(4),
                |_| {
                    cancel_at_boundary.cancel();
                    Ok(())
                },
                |_, _, _| Ok(()),
            );

        assert!(matches!(result, Err(Error::Canceled)));
        assert_eq!(heavy_loads.load(Ordering::SeqCst), 0);
        assert_eq!(CLEANUPS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn lazy_resident_compatibility_loader_stays_warm() {
        let warm_loads = Arc::new(AtomicUsize::new(0));
        let observed_warm_loads = Arc::clone(&warm_loads);
        let residency = Residency::<u8, u8, Runtime>::from_policy_with_resident(
            OffloadPolicy::Resident,
            move || {
                observed_warm_loads.fetch_add(1, Ordering::SeqCst);
                Ok((2, 3))
            },
            || Ok(20),
            |_| Ok(30),
        )
        .unwrap();
        assert!(!residency.is_sequential());
        assert_eq!(warm_loads.load(Ordering::SeqCst), 0);

        let run = || {
            residency
                .stage_driver(
                    None,
                    ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                    false,
                    false,
                )?
                .run_two_phase(
                    &CancelFlag::new(),
                    false,
                    &mut |_| {},
                    |text| Ok(*text),
                    |_| Ok(()),
                    |heavy, encoded, _| Ok(*heavy + encoded),
                )
        };
        assert_eq!(run().unwrap(), 5);
        assert_eq!(run().unwrap(), 5);
        assert_eq!(warm_loads.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn eager_resident_policy_retains_loaders_for_a_later_staged_request() {
        let text_loads = Arc::new(AtomicUsize::new(0));
        let heavy_loads = Arc::new(AtomicUsize::new(0));
        let observed_text = Arc::clone(&text_loads);
        let observed_heavy = Arc::clone(&heavy_loads);
        let residency = Residency::<u8, u8, Runtime>::from_policy(
            OffloadPolicy::Resident,
            move || {
                observed_text.fetch_add(1, Ordering::SeqCst);
                Ok(2)
            },
            move |_| {
                observed_heavy.fetch_add(1, Ordering::SeqCst);
                Ok(3)
            },
        )
        .unwrap();
        assert_eq!(text_loads.load(Ordering::SeqCst), 1);
        assert_eq!(heavy_loads.load(Ordering::SeqCst), 1);

        let output = residency
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                true,
                false,
            )
            .unwrap()
            .run_two_phase(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                |text| Ok(*text),
                |_| Ok(()),
                |heavy, encoded, _| Ok(*heavy + encoded),
            )
            .unwrap();
        assert_eq!(output, 5);
        assert_eq!(text_loads.load(Ordering::SeqCst), 2);
        assert_eq!(heavy_loads.load(Ordering::SeqCst), 2);
    }

    static WARM_FAILURE_CLEANUPS: AtomicUsize = AtomicUsize::new(0);
    struct WarmFailureRuntime;
    impl ResidencyRuntime for WarmFailureRuntime {
        type Error = Error;
        fn after_component_drop() {
            WARM_FAILURE_CLEANUPS.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn warm_heavy_load_failure_releases_the_partial_text_phase() {
        WARM_FAILURE_CLEANUPS.store(0, Ordering::SeqCst);
        let residency = Residency::<u8, u8, WarmFailureRuntime>::request_scoped(
            |_| Ok(2),
            |_, _| Err(Error::Msg("heavy failed".into())),
        );
        let result: Result<(), Error> = residency
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                false,
                false,
            )
            .unwrap()
            .run_two_phase(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                |_| Ok(()),
                |_| Ok(()),
                |_, _, _| Ok(()),
            );
        assert!(matches!(result, Err(Error::Msg(ref message)) if message == "heavy failed"));
        assert_eq!(WARM_FAILURE_CLEANUPS.load(Ordering::SeqCst), 1);
    }

    trait TraceRuntime: ResidencyRuntime<Error = Error> {
        fn trace() -> &'static Mutex<Vec<&'static str>>;
    }

    struct CandleTraceRuntime;
    static CANDLE_TRACE: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    impl ResidencyRuntime for CandleTraceRuntime {
        type Error = Error;
        fn after_component_drop() {
            CANDLE_TRACE.lock().unwrap().push("release");
        }
    }
    impl TraceRuntime for CandleTraceRuntime {
        fn trace() -> &'static Mutex<Vec<&'static str>> {
            &CANDLE_TRACE
        }
    }

    struct MlxTraceRuntime;
    static MLX_TRACE: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    impl ResidencyRuntime for MlxTraceRuntime {
        type Error = Error;
        fn after_component_drop() {
            MLX_TRACE.lock().unwrap().push("release");
        }
    }
    impl TraceRuntime for MlxTraceRuntime {
        fn trace() -> &'static Mutex<Vec<&'static str>> {
            &MLX_TRACE
        }
    }

    struct TraceWitness<R: TraceRuntime> {
        drop_event: &'static str,
        runtime: PhantomData<R>,
    }
    impl<R: TraceRuntime> Drop for TraceWitness<R> {
        fn drop(&mut self) {
            R::trace().lock().unwrap().push(self.drop_event);
        }
    }

    fn staged_trace<R: TraceRuntime>() -> Vec<&'static str> {
        R::trace().lock().unwrap().clear();
        run_two_phase::<R, _, _, _, _>(
            &CancelFlag::new(),
            &mut |progress| match progress {
                Progress::Loading(LoadPhase::TextEncoder) => {
                    R::trace().lock().unwrap().push("load-text")
                }
                Progress::Loading(LoadPhase::EncodingPrompt) => {
                    R::trace().lock().unwrap().push("open-encoding")
                }
                Progress::PromptEncodingComplete => {
                    R::trace().lock().unwrap().push("close-encoding")
                }
                Progress::Loading(LoadPhase::Renderer) => {
                    R::trace().lock().unwrap().push("load-heavy")
                }
                _ => {}
            },
            || {
                Ok(TraceWitness::<R> {
                    drop_event: "drop-text",
                    runtime: PhantomData,
                })
            },
            |_| {
                R::trace().lock().unwrap().push("encode");
                Ok(())
            },
            |_| {
                R::trace().lock().unwrap().push("materialize");
                Ok(())
            },
            || {
                Ok(TraceWitness::<R> {
                    drop_event: "drop-heavy",
                    runtime: PhantomData,
                })
            },
            |_, _, _| {
                R::trace().lock().unwrap().push("render");
                Ok(())
            },
        )
        .unwrap();
        R::trace().lock().unwrap().clone()
    }

    #[test]
    fn both_backend_adapters_share_phase_order_and_release_points() {
        let candle = staged_trace::<CandleTraceRuntime>();
        let mlx = staged_trace::<MlxTraceRuntime>();
        assert_eq!(candle, mlx);
        assert_eq!(
            candle,
            vec![
                "load-text",
                "open-encoding",
                "encode",
                "close-encoding",
                "materialize",
                "drop-text",
                "release",
                "load-heavy",
                "render",
                "drop-heavy",
                "release",
            ]
        );
    }

    /// The warm (resident) arm's per-request lifecycle boundaries (sc-22738).
    ///
    /// Every shipped MLX Mage-Flow tier runs `MemoryStrategy::Resident`, i.e. this arm. It used to
    /// emit `Loading(TextEncoder)` and `Loading(Renderer)` back to back from the warm *load*, so
    /// the conditioning/denoise boundary the memory contract declares did not exist on a cold
    /// request, and no boundary at all existed on a warm one. Both `run_two_phase*` and
    /// `run_three_phase*` on [`ResidencyStageDriver`] now open conditioning before the text
    /// component is touched and the renderer phase after the prompt encode, on every request.
    fn warm_arm_boundary_log(
        residency: &Residency<u8, u8, Runtime>,
        log: &Arc<Mutex<Vec<&'static str>>>,
    ) {
        let sink_log = Arc::clone(log);
        let encode_log = Arc::clone(log);
        let render_log = Arc::clone(log);
        let output = residency
            .stage_driver(
                None,
                ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::TwoStage),
                false,
                false,
            )
            .unwrap()
            .run_two_phase(
                &CancelFlag::new(),
                false,
                &mut |progress| match progress {
                    Progress::Loading(LoadPhase::TextEncoder) => {
                        sink_log.lock().unwrap().push("open-conditioning")
                    }
                    Progress::Loading(LoadPhase::EncodingPrompt) => {
                        sink_log.lock().unwrap().push("open-encoding")
                    }
                    Progress::PromptEncodingComplete => {
                        sink_log.lock().unwrap().push("close-encoding")
                    }
                    Progress::Loading(LoadPhase::Renderer) => {
                        sink_log.lock().unwrap().push("open-renderer")
                    }
                    _ => {}
                },
                |text| {
                    encode_log.lock().unwrap().push("encode");
                    Ok(*text)
                },
                |_| Ok(()),
                |heavy, encoded, _| {
                    render_log.lock().unwrap().push("render");
                    Ok(*heavy + encoded)
                },
            )
            .unwrap();
        assert_eq!(output, 5);
    }

    #[test]
    fn the_warm_arm_opens_the_renderer_phase_after_the_prompt_encode() {
        let residency = Residency::<u8, u8, Runtime>::request_scoped(|_| Ok(2), |_, _| Ok(3));
        let log = Arc::new(Mutex::new(Vec::new()));
        warm_arm_boundary_log(&residency, &log);
        assert_eq!(
            *log.lock().unwrap(),
            vec!["open-conditioning", "open-encoding", "encode", "close-encoding", "open-renderer", "render"],
            "the renderer boundary must not be paired with the text-encoder one ahead of the encode"
        );
    }

    /// A request that reuses the warm pair reports prompt encoding without a component load.
    /// Physical-load observers must distinguish encoding from TextEncoder/Renderer loading.
    #[test]
    fn a_warm_cache_hit_reports_no_load_boundary() {
        let residency = Residency::<u8, u8, Runtime>::request_scoped(|_| Ok(2), |_, _| Ok(3));
        let first = Arc::new(Mutex::new(Vec::new()));
        warm_arm_boundary_log(&residency, &first);
        assert_eq!(
            *first.lock().unwrap(),
            vec![
                "open-conditioning",
                "open-encoding",
                "encode",
                "close-encoding",
                "open-renderer",
                "render"
            ]
        );
        let second = Arc::new(Mutex::new(Vec::new()));
        warm_arm_boundary_log(&residency, &second);
        assert_eq!(
            *second.lock().unwrap(),
            vec!["open-encoding", "encode", "close-encoding", "render"]
        );
    }

    /// A minimal [`StagedHeavy`] so the three-phase driver can be exercised without a backend.
    struct StagedByte(u8);
    impl StagedHeavy for StagedByte {
        type Light = u8;
        type DecodeView<'a> = u8;

        fn shed_dit(self) -> u8 {
            self.0
        }
        fn decode_view(&self) -> u8 {
            self.0
        }
        fn light_view(light: &u8) -> u8 {
            *light
        }
    }

    #[test]
    fn both_arms_of_the_three_phase_driver_report_the_same_boundary_sequence() {
        let boundaries = |stage_residency: bool| -> Vec<&'static str> {
            let residency = Residency::<u8, StagedByte, Runtime>::request_scoped(
                |_| Ok(2),
                |_, _| Ok(StagedByte(3)),
            );
            let log = Arc::new(Mutex::new(Vec::new()));
            let sink_log = Arc::clone(&log);
            let encode_log = Arc::clone(&log);
            let denoise_log = Arc::clone(&log);
            let decode_log = Arc::clone(&log);
            residency
                .stage_driver(
                    None,
                    ComponentLifetimes::for_staged_schedule(StagedWeightSchedule::ThreeStage),
                    stage_residency,
                    false,
                )
                .unwrap()
                .run_three_phase_with_prepare(
                    &CancelFlag::new(),
                    false,
                    &mut |progress| match progress {
                        Progress::Loading(LoadPhase::TextEncoder) => {
                            sink_log.lock().unwrap().push("open-conditioning")
                        }
                        Progress::Loading(LoadPhase::EncodingPrompt) => {
                            sink_log.lock().unwrap().push("open-encoding")
                        }
                        Progress::PromptEncodingComplete => {
                            sink_log.lock().unwrap().push("close-encoding")
                        }
                        Progress::Loading(LoadPhase::Renderer) => {
                            sink_log.lock().unwrap().push("open-renderer")
                        }
                        _ => {}
                    },
                    None::<fn() -> crate::Result<()>>,
                    |_| Ok(()),
                    |text, ()| {
                        encode_log.lock().unwrap().push("encode");
                        Ok(*text)
                    },
                    |_| Ok(()),
                    |heavy: &StagedByte, encoded, _| {
                        denoise_log.lock().unwrap().push("denoise");
                        Ok(heavy.0 + encoded)
                    },
                    |_| Ok(()),
                    |_, mid, _| {
                        decode_log.lock().unwrap().push("decode");
                        Ok(mid)
                    },
                )
                .unwrap();
            let out = log.lock().unwrap().clone();
            out
        };
        let expected = vec![
            "open-conditioning",
            "open-encoding",
            "encode",
            "close-encoding",
            "open-renderer",
            "denoise",
            "decode",
        ];
        assert_eq!(boundaries(false), expected, "warm arm");
        assert_eq!(boundaries(true), expected, "staged arm");
    }

    #[test]
    fn component_lifetimes_derives_two_stage_three_stage_and_resident_from_surface() {
        use crate::{
            ResidencyPhaseKind, ResidencyPhaseNode, ResidencySurface, StagedWeightSchedule,
        };

        let three_stage_surface = ResidencySurface {
            lifetime_graph: vec![
                ResidencyPhaseNode::new(
                    ResidencyPhaseKind::PromptEncode,
                    ["clip_l", "t5_xxl"],
                    true,
                ),
                ResidencyPhaseNode::new(ResidencyPhaseKind::ConditioningEncode, ["vae"], true),
                ResidencyPhaseNode::new(ResidencyPhaseKind::Denoise, ["transformer"], true),
                ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["vae"], false),
            ],
            supports_sequential_offload: true,
            unconditionally_engages_staged_residency: false,
            ..Default::default()
        };
        let three = ComponentLifetimes::from_residency_surface(&three_stage_surface);
        assert!(three.drop_after_prompt_encode());
        assert!(three.shed_dit_before_decode());
        assert_eq!(
            three.staged_schedule(),
            Some(StagedWeightSchedule::ThreeStage)
        );
        assert_eq!(
            three.policy_for("clip_l"),
            Some(ComponentResidencyPolicy::DropAfterPhase(
                ResidencyPhaseKind::PromptEncode
            ))
        );
        assert_eq!(
            three.policy_for("transformer"),
            Some(ComponentResidencyPolicy::DropAfterPhase(
                ResidencyPhaseKind::Denoise
            ))
        );
        // First node (`ConditioningEncode`) marks `vae` dropped; later `Decode` reloads fresh.
        assert_eq!(
            three
                .edges
                .iter()
                .filter(|edge| edge.component_id == "vae")
                .map(|edge| edge.policy)
                .collect::<Vec<_>>(),
            vec![
                ComponentResidencyPolicy::DropAfterPhase(ResidencyPhaseKind::ConditioningEncode),
                ComponentResidencyPolicy::ReloadPerRequest,
            ]
        );

        let two_stage_surface = ResidencySurface {
            lifetime_graph: vec![
                ResidencyPhaseNode::new(ResidencyPhaseKind::PromptEncode, ["text_encoder"], true),
                ResidencyPhaseNode::new(ResidencyPhaseKind::Denoise, ["transformer"], false),
                ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["vae"], false),
            ],
            supports_sequential_offload: true,
            unconditionally_engages_staged_residency: false,
            ..Default::default()
        };
        let two = ComponentLifetimes::from_residency_surface(&two_stage_surface);
        assert!(two.drop_after_prompt_encode());
        assert!(!two.shed_dit_before_decode());
        assert_eq!(two.staged_schedule(), Some(StagedWeightSchedule::TwoStage));

        let resident_only = ResidencySurface {
            supports_sequential_offload: false,
            unconditionally_engages_staged_residency: false,
            ..three_stage_surface
        };
        let res_lifetimes = ComponentLifetimes::from_residency_surface(&resident_only);
        assert!(!res_lifetimes.drop_after_prompt_encode());
        assert!(!res_lifetimes.shed_dit_before_decode());
        assert_eq!(res_lifetimes.staged_schedule(), None);
        assert!(res_lifetimes
            .edges
            .iter()
            .all(|edge| edge.policy == ComponentResidencyPolicy::KeepResident));
    }

    #[test]
    fn residency_stage_driver_enforces_r1_drops_sheds_reloads_and_resident_honesty() {
        use crate::{
            CfgBatching, FfnChunk, GenerationMemory, GenerationRequest, GraphEvalCadence,
            MemoryBackendRealization, MemoryBudget, MemoryCalibrationIdentity, MemoryGeometry,
            MemoryMode, MemoryNumericTier, MemoryOptimizationAuthority, MemoryParameterRanges,
            MemoryPhaseFacts, MemoryProviderContract, MemoryRunContext, MemorySelection,
            MemoryStrategy, MemoryStrategyParameters, MemoryStrategySupport, Precision,
            PrefixKvCacheMode, Quant, ResidencyPhaseKind, ResidencyPhaseNode, ResidencySurface,
            StagedWeightSchedule,
        };

        let mut contract = MemoryProviderContract::compatibility_default(
            "stage-driver-test",
            MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        for strategy in [
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            let cap = contract
                .strategies
                .iter_mut()
                .find(|c| c.strategy == strategy)
                .unwrap();
            cap.support = MemoryStrategySupport::Implemented;
        }
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == MemoryStrategy::BoundedDecode)
            .unwrap()
            .parameters = MemoryParameterRanges {
            decode_tile_edges: vec![512],
            decode_overlaps: vec![64],
            ..Default::default()
        };
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == MemoryStrategy::BoundedAttention)
            .unwrap()
            .parameters = MemoryParameterRanges {
            attention_chunk_sizes: vec![2048],
            ..Default::default()
        };
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .parameters = MemoryParameterRanges {
            transformer_window_sizes: vec![4],
            transformer_window_components: vec![crate::TransformerComponent::Both],
            ..Default::default()
        };
        contract.architecture_facts.transformer_blocks = Some(8);
        contract.phase_facts = Some(MemoryPhaseFacts::staged(StagedWeightSchedule::ThreeStage));
        contract.load_shape = crate::LoadShape::DeferredMaterialization;
        let tier = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        };
        contract.calibration = Some(MemoryCalibrationIdentity {
            abi: crate::MEMORY_CALIBRATION_ABI,
            fingerprint: "stage-driver-test".to_owned(),
            load_shape: contract.load_shape,
        });

        let context = MemoryRunContext {
            selection: MemorySelection {
                strategy: MemoryStrategy::BoundedTransformerResidency,
                tier,
                parameters: MemoryStrategyParameters {
                    stage_residency: Some(true),
                    decode_tile_edge: Some(512),
                    decode_overlap: Some(64),
                    attention_chunk_size: Some(2048),
                    transformer_window_size: Some(4),
                    transformer_window_component: Some(crate::TransformerComponent::Both),
                },
            },
            optimization_authority: MemoryOptimizationAuthority::Calibrated,
            calibration_abi: crate::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: "stage-driver-test".to_owned(),
            load_shape: contract.load_shape,
            mode: MemoryMode::TextToImage,
            has_reference: false,
            use_pid: false,
            has_phases: true,
            geometry: MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            reference_resources: None,
            overlay: None,
            budget: MemoryBudget {
                total_bytes: 16 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 8 * 1024 * 1024 * 1024,
            cache_state: crate::MemoryCacheState::Cold,
            evidence_revision: "rev-1".to_owned(),
            low_res_start: None,
        };

        let surface = ResidencySurface {
            lifetime_graph: vec![
                ResidencyPhaseNode::new(ResidencyPhaseKind::PromptEncode, ["text"], true),
                ResidencyPhaseNode::new(ResidencyPhaseKind::Denoise, ["dit"], true),
                ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["vae"], false),
            ],
            supports_sequential_offload: true,
            unconditionally_engages_staged_residency: false,
            ..Default::default()
        };
        let execution = crate::PreparedMemoryExecution::from_contract(&contract, &context)
            .unwrap()
            .with_component_lifetimes(Some(ComponentLifetimes::from_residency_surface(&surface)));

        let mut req = GenerationRequest {
            width: 1024,
            height: 1024,
            memory: Some(GenerationMemory {
                graph_eval_cadence: Some(GraphEvalCadence::new(4).unwrap()),
                ffn_chunk: Some(FfnChunk::new(2).unwrap()),
                cfg_batching: Some(CfgBatching::Sequential),
                prefix_kv_cache: Some(PrefixKvCacheMode::Prefill),
                ..Default::default()
            }),
            ..Default::default()
        };
        execution.apply_to_request(&mut req);
        let mem = req.memory.unwrap();
        assert!(mem.stage_residency);
        assert_eq!(mem.decode_tile_edge, Some(512));
        assert_eq!(mem.decode_overlap, Some(64));
        assert_eq!(mem.attention_chunk_size, Some(2048));
        assert_eq!(mem.transformer_window_size, Some(4));
        assert_eq!(
            mem.graph_eval_cadence,
            Some(GraphEvalCadence::new(4).unwrap())
        );
        assert_eq!(mem.ffn_chunk, Some(FfnChunk::new(2).unwrap()));
        assert_eq!(mem.cfg_batching, Some(CfgBatching::Sequential));
        assert_eq!(mem.prefix_kv_cache, Some(PrefixKvCacheMode::Prefill));

        // 1. Rebuildable Residency executes drops, DiT shed, and second-request reloads.
        let log = Arc::new(Mutex::new(Vec::new()));
        let text_log = Arc::clone(&log);
        let heavy_log = Arc::clone(&log);
        let residency = Residency::<Witness, ThreeWitness, Runtime>::request_scoped(
            move |streamable| {
                text_log.lock().unwrap().push(if streamable {
                    "load-text-stream"
                } else {
                    "load-text"
                });
                Ok(Witness {
                    name: "drop-text",
                    log: Arc::clone(&text_log),
                })
            },
            move |_, streamable| {
                heavy_log.lock().unwrap().push(if streamable {
                    "load-heavy-stream"
                } else {
                    "load-heavy"
                });
                Ok(ThreeWitness {
                    dit: Witness {
                        name: "drop-dit",
                        log: Arc::clone(&heavy_log),
                    },
                    ae: Witness {
                        name: "drop-ae",
                        log: Arc::clone(&heavy_log),
                    },
                })
            },
        );
        assert!(residency.supports_staged_residency());

        for _ in 0..2 {
            let driver = residency
                .stage_driver(
                    Some(&execution),
                    ComponentLifetimes::resident(),
                    false,
                    false,
                )
                .unwrap();
            assert!(driver.stage_residency());
            assert!(driver.streamable());
            assert_eq!(
                driver.selected_strategy(),
                Some(MemoryStrategy::BoundedTransformerResidency)
            );
            driver
                .run_three_phase_with_prepare(
                    &CancelFlag::new(),
                    false,
                    &mut |_| {},
                    None::<fn() -> std::result::Result<(), Error>>,
                    |_| Ok(driver.selected_memory().unwrap()),
                    |_, selected| {
                        assert!(selected.stage_residency);
                        log.lock().unwrap().push("encode");
                        Ok(selected)
                    },
                    |_| Ok(()),
                    |_, selected, _| {
                        assert_eq!(selected.attention_chunk_size, Some(2048));
                        assert_eq!(selected.transformer_window_size, Some(4));
                        log.lock().unwrap().push("denoise");
                        Ok(selected)
                    },
                    |_| Ok(()),
                    |_, selected, _| {
                        assert_eq!(selected.decode_tile_edge, Some(512));
                        log.lock().unwrap().push("decode");
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "load-text-stream",
                "encode",
                "drop-text",
                "load-heavy-stream",
                "denoise",
                "drop-dit",
                "decode",
                "drop-ae",
                "load-text-stream",
                "encode",
                "drop-text",
                "load-heavy-stream",
                "denoise",
                "drop-dit",
                "decode",
                "drop-ae",
            ]
        );

        // 2. Non-rebuildable Resident source refuses R1 staging / streamability honestly upfront.
        let fixed_resident = Residency::<u8, u8, Runtime>::resident(1, 2);
        assert!(!fixed_resident.supports_staged_residency());
        let refused = fixed_resident.stage_driver(
            Some(&execution),
            ComponentLifetimes::resident(),
            false,
            false,
        );
        assert!(matches!(refused, Err(Error::Unsupported(msg)) if msg.contains("resident-only")));
    }

    #[test]
    fn residency_stage_driver_from_execution_preserves_monotonic_fallback_stage_and_streamable() {
        use crate::{
            MemoryBackendRealization, MemoryBudget, MemoryCalibrationIdentity, MemoryGeometry,
            MemoryMode, MemoryNumericTier, MemoryOptimizationAuthority, MemoryPhaseFacts,
            MemoryProviderContract, MemoryRunContext, MemorySelection, MemoryStrategy,
            MemoryStrategySupport, Precision, ResidencyPhaseKind, ResidencyPhaseNode,
            ResidencySurface, StagedWeightSchedule,
        };

        let mut contract = MemoryProviderContract::compatibility_default(
            "fallback-driver-test",
            MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == MemoryStrategy::StagedResidency)
            .unwrap()
            .support = MemoryStrategySupport::Implemented;
        contract.phase_facts = Some(MemoryPhaseFacts::staged(StagedWeightSchedule::ThreeStage));
        contract.load_shape = crate::LoadShape::DeferredMaterialization;
        let tier = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: None,
            component_precision_floors: &[],
        };
        contract.calibration = Some(MemoryCalibrationIdentity {
            abi: crate::MEMORY_CALIBRATION_ABI,
            fingerprint: "fallback-driver-test".to_owned(),
            load_shape: contract.load_shape,
        });

        // Resident admission: `stage_residency() == false`, `transformer_window == None`.
        let context = MemoryRunContext {
            selection: MemorySelection {
                strategy: MemoryStrategy::Resident,
                tier,
                parameters: Default::default(),
            },
            optimization_authority: MemoryOptimizationAuthority::Calibrated,
            calibration_abi: crate::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: "fallback-driver-test".to_owned(),
            load_shape: contract.load_shape,
            mode: MemoryMode::TextToImage,
            has_reference: false,
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: 512,
                height: 512,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            reference_resources: None,
            overlay: None,
            budget: MemoryBudget {
                total_bytes: 16 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 4 * 1024 * 1024 * 1024,
            cache_state: crate::MemoryCacheState::Cold,
            evidence_revision: "rev-1".to_owned(),
            low_res_start: None,
        };
        let surface = ResidencySurface {
            lifetime_graph: vec![
                ResidencyPhaseNode::new(ResidencyPhaseKind::PromptEncode, ["text"], true),
                ResidencyPhaseNode::new(ResidencyPhaseKind::Denoise, ["dit"], true),
                ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["vae"], false),
            ],
            supports_sequential_offload: true,
            unconditionally_engages_staged_residency: false,
            ..Default::default()
        };
        let resident_exec = crate::PreparedMemoryExecution::from_contract(&contract, &context)
            .unwrap()
            .with_component_lifetimes(Some(ComponentLifetimes::from_residency_surface(&surface)));
        assert!(!resident_exec.stage_residency());
        assert!(resident_exec.transformer_window.is_none());

        let log = Arc::new(Mutex::new(Vec::new()));
        let text_log = Arc::clone(&log);
        let heavy_log = Arc::clone(&log);
        let residency = Residency::<Witness, ThreeWitness, Runtime>::request_scoped(
            move |streamable| {
                text_log.lock().unwrap().push(if streamable {
                    "load-text-stream"
                } else {
                    "load-text"
                });
                Ok(Witness {
                    name: "drop-text",
                    log: Arc::clone(&text_log),
                })
            },
            move |_, streamable| {
                heavy_log.lock().unwrap().push(if streamable {
                    "load-heavy-stream"
                } else {
                    "load-heavy"
                });
                Ok(ThreeWitness {
                    dit: Witness {
                        name: "drop-dit",
                        log: Arc::clone(&heavy_log),
                    },
                    ae: Witness {
                        name: "drop-ae",
                        log: Arc::clone(&heavy_log),
                    },
                })
            },
        );

        // Case A: `fallback_stage = true` (e.g. `OffloadPolicy::Sequential`) with a `Resident`
        // execution (`stage_residency() == false`) must remain staged and run text -> drop -> heavy.
        let staged_driver = residency
            .stage_driver(
                Some(&resident_exec),
                ComponentLifetimes::from_residency_surface(&surface),
                true,
                false,
            )
            .unwrap();
        assert!(
            staged_driver.stage_residency(),
            "fallback_stage=true must not be un-staged by a Resident execution"
        );
        assert!(!staged_driver.streamable());
        staged_driver
            .run_three_phase_with_prepare(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                None::<fn() -> std::result::Result<(), Error>>,
                |_| Ok(()),
                |_, ()| {
                    log.lock().unwrap().push("encode");
                    Ok(())
                },
                |_| Ok(()),
                |_, (), _| {
                    log.lock().unwrap().push("denoise");
                    Ok(())
                },
                |_| Ok(()),
                |_, (), _| {
                    log.lock().unwrap().push("decode");
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "load-text",
                "encode",
                "drop-text",
                "load-heavy",
                "denoise",
                "drop-dit",
                "decode",
                "drop-ae",
            ]
        );

        // Case B: `fallback_streamable = true` (e.g. DeferredMaterialization load-required stream)
        // with a non-R4 execution (`transformer_window == None`) must preserve `streamable == true`.
        log.lock().unwrap().clear();
        let stream_driver = residency
            .stage_driver(
                Some(&resident_exec),
                ComponentLifetimes::from_residency_surface(&surface),
                false,
                true,
            )
            .unwrap();
        assert!(!stream_driver.stage_residency());
        assert!(
            stream_driver.streamable(),
            "fallback_streamable=true must not be cleared by a non-R4 execution"
        );
        stream_driver
            .run_two_phase(
                &CancelFlag::new(),
                false,
                &mut |_| {},
                |_| {
                    log.lock().unwrap().push("encode");
                    Ok(())
                },
                |_| Ok(()),
                |_, (), _| {
                    log.lock().unwrap().push("render");
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            *log.lock().unwrap(),
            vec!["load-text-stream", "load-heavy-stream", "encode", "render"]
        );
    }
}
