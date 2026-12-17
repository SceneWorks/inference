//! The A14B two-expert denoise: boundary crossing, ranges and the staged expert swap.

use super::denoise::curated_phase;
use super::*;
use mlx_gen::gen_core::render::video::VideoModelCoordinate;
use mlx_gen::MoeExpert;

pub fn wan_expert_rule(
    num_train_timesteps: usize,
    boundary_timestep: f32,
) -> VideoModelRule<MoeExpert> {
    VideoModelRule::AtOrAbove {
        coordinate: VideoModelCoordinate::TruncatedTimestep {
            num_train_timesteps,
        },
        threshold: boundary_timestep,
        high: MoeExpert::High,
        low: MoeExpert::Low,
    }
}

/// One MoE expert: a full transformer + its own (per-model) embedded contexts + guidance scale.
/// Wan2.2-A14B's "MoE" is two complete checkpoints, not token routing — each carries its own
/// `text_embedding`, so contexts are embedded per expert.
pub struct Expert<'a> {
    pub transformer: &'a WanTransformer,
    /// `embed_text` output for this expert (cond).
    pub ctx_cond: Array,
    /// `embed_text` output for this expert (uncond); `None` ⇒ CFG disabled for this expert.
    pub ctx_uncond: Option<Array>,
    /// This expert's guidance scale (the `low`/`high` of the dual `sample_guide_scale`).
    pub guidance: f32,
}

/// First step index whose integer timestep drops **below** `boundary_timestep` — the single high→low
/// MoE crossing (sc-12736, mirroring candle's `crossing_index`). Steps `0..k` run the high-noise
/// expert (`t ≥ boundary_timestep`), `k..steps` the low-noise expert. The flow-match integer timesteps
/// are monotonically non-increasing (built from a decreasing σ schedule), so this prefix/suffix split
/// is **exactly** the per-step `t ≥ boundary_timestep` choice the resident loop makes — returns
/// `timesteps.len()` if the boundary is never crossed (all high), `0` if it is crossed at the first
/// step (all low). Pure + GPU-free, so both the resident [`denoise_moe`] and the sequential
/// expert-swap share it and a unit test can pin the split against the per-step rule.
pub fn crossing_index(timesteps: &[f32], boundary_timestep: f32) -> usize {
    timesteps
        .iter()
        .position(|&t| t < boundary_timestep)
        .unwrap_or(timesteps.len())
}

/// Run the denoise steps `range` on a **single** expert through [`WanNativeDriver`], carrying the
/// request-owned [`mlx_gen::driver::DriverRunState`] solver history across compatible expert
/// crossings (`PIPE-3`, `PIPE-7`, `SW-6968`).
///
/// Both the resident MoE loop ([`denoise_moe`]) and the sequential expert-swap drive the
/// **identical** typed driver slice over their respective step ranges: when `range.start == 0`
/// the slice enters via `Start/Reset`, and when `range.start > 0` it continues via `Continue/Carry`
/// so the multistep `FlowUniPC` / `FlowDpmpp2m` history survives the expert swap bit-for-bit.
/// An empty `range` is a no-op (never builds an unused `StepCache`).
#[allow(clippy::too_many_arguments)]
pub fn denoise_expert_slice(
    kind: SolverKind,
    num_train_timesteps: usize,
    total_steps: usize,
    shift: f32,
    e: &Expert,
    grid: (usize, usize, usize),
    y: Option<&Array>,
    latents: &mut Array,
    range: std::ops::Range<usize>,
    phase: usize,
    cancel: &CancelFlag,
    driver_state: &mut mlx_gen::driver::DriverRunState,
    on_step: &mut dyn FnMut(usize),
    nag: Option<WanNagRequest<'_>>,
) -> Result<()> {
    if range.is_empty() {
        return Ok(());
    }
    // Never carry cached block-0 / tail residuals across an MoE high→low expert swap.
    mlx_gen::step_cache::reset_cache();
    // NAG (SW-7522) binds this expert's own projection of the negative prompt for its own range.
    let cache = build_cache_nag(e.transformer, &e.ctx_cond, e.ctx_uncond.as_ref(), grid, nag)?;
    let driver = WanNativeDriver::new(
        "wan_native_moe",
        kind,
        num_train_timesteps,
        total_steps,
        shift,
        |x: &Array, step: usize, t: f32| {
            mlx_gen::step_cache::begin_step(step, total_steps);
            predict(e.transformer, x, t, &cache, e.guidance, y)
        },
    );
    let (transition, history) = if range.start == 0 {
        (
            mlx_gen::driver::SliceTransition::Start,
            mlx_gen::driver::DriverHistoryPolicy::Reset,
        )
    } else {
        (
            mlx_gen::driver::SliceTransition::Continue,
            mlx_gen::driver::DriverHistoryPolicy::Carry,
        )
    };
    let mut on_progress = |progress: Progress| {
        if let Progress::Step { current, .. } = progress {
            on_step(current as usize);
        }
    };
    let mut hooks = mlx_gen::driver::StepHooks::new(&mut on_progress);
    let out = mlx_gen::driver::run_mlx_driver_slices(
        &driver,
        [mlx_gen::driver::SliceSpec {
            pass: 0,
            phase,
            span: range,
            transition,
            history,
            geometry: None,
            request_boundary_estimate: false,
        }],
        mlx_gen::gen_core::BoundaryState::XSigma(latents.clone()),
        total_steps,
        0,
        cancel,
        None,
        driver_state,
        &mut hooks,
        |_, out, _| Ok(out),
    )?;
    *latents = match out {
        mlx_gen::gen_core::BoundaryState::XSigma(x)
        | mlx_gen::gen_core::BoundaryState::CleanEstimate { latent: x, .. }
        | mlx_gen::gen_core::BoundaryState::RouteSpecific { state: x, .. } => x,
    };
    Ok(())
}

/// The dual-expert MoE denoise loop (Wan2.2-A14B). The **high-noise** expert runs while the integer
/// timestep is `≥ boundary_timestep` (`config.boundary · num_train_timesteps`, e.g. `0.875 · 1000 =
/// 875`) and the **low-noise** expert below it — switching the transformer, the per-expert contexts,
/// and the per-expert guidance together. Reduces to [`denoise`] when both experts are the same model.
///
/// This is the **resident** path: BOTH experts are held resident by the caller for the whole loop. The
/// single high→low boundary crossing is a prefix/suffix split ([`crossing_index`] + two
/// [`denoise_expert_slice`] calls sharing one request-owned [`mlx_gen::driver::DriverRunState`]
/// via `Carry`), so it is bit-exact to the single-scheduler choice — and drives the *identical*
/// per-step math the sequential expert-swap (sc-12736) drives, so the residency change stays
/// numerics-preserving.
///
/// `y` is the optional I2V-14B channel-concat conditioning `[20, F, H, W]` ([`build_i2v_y`]),
/// concatenated onto each forward's noise latent (see `predict`); `None` for T2V. It is constant
/// across steps and shared by both experts (the conditioning doesn't change with the noise level).
#[allow(clippy::too_many_arguments)]
pub fn denoise_moe(
    low: &Expert,
    high: &Expert,
    boundary_timestep: f32,
    kind: SolverKind,
    num_train_timesteps: usize,
    steps: usize,
    shift: f32,
    init_noise: &Array,
    y: Option<&Array>,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<Array> {
    denoise_moe_nag(
        low,
        high,
        boundary_timestep,
        kind,
        num_train_timesteps,
        steps,
        shift,
        init_noise,
        y,
        cancel,
        on_step,
        None,
    )
}

/// [`denoise_moe`] with the request's NAG (SW-7522): each expert binds its own projection of the
/// negative prompt for the steps it runs, so guidance stays on across the high→low switch. `nag:
/// None` is exactly [`denoise_moe`].
#[allow(clippy::too_many_arguments)]
pub fn denoise_moe_nag(
    low: &Expert,
    high: &Expert,
    boundary_timestep: f32,
    kind: SolverKind,
    num_train_timesteps: usize,
    steps: usize,
    shift: f32,
    init_noise: &Array,
    y: Option<&Array>,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    nag: Option<WanNagRequest<'_>>,
) -> Result<Array> {
    let sigmas = compute_sigmas(steps, shift, num_train_timesteps);
    let timesteps = crate::scheduler::integer_timesteps(&sigmas, num_train_timesteps);
    mlx_gen::video_execution::sampling(
        "wan",
        &format!("{kind:?}"),
        "flow_velocity",
        serde_json::json!({"low_guidance_bits":low.guidance.to_bits(),"high_guidance_bits":high.guidance.to_bits(),"shift_bits":shift.to_bits()}),
    );
    mlx_gen::video_execution::schedule("wan", &sigmas);

    // sc-2957: compiled elementwise glue (bit-exact, ~14% faster/step) — see `denoise`. Scoped +
    // restored on drop by the RAII guard (F-006/F-007) instead of leaking into later work.
    let _compile_glue = crate::transformer::CompileGlueGuard::enable();

    // The grid is shared — the channel-concat `y` doesn't change F/H/W and each expert's contexts are
    // constant across steps. The single high→low crossing: high runs `0..k` (`t ≥ boundary`), low runs
    // `k..steps`. One request-owned `DriverRunState` carries multistep solver history across the split.
    let grid = low.transformer.patch_grid(init_noise);
    let k = crossing_index(&timesteps, boundary_timestep);
    let mut latents = init_noise.clone();
    let mut driver_state = mlx_gen::driver::DriverRunState::new();
    denoise_expert_slice(
        kind,
        num_train_timesteps,
        steps,
        shift,
        high,
        grid,
        y,
        &mut latents,
        0..k,
        0,
        cancel,
        &mut driver_state,
        on_step,
        nag,
    )?;
    denoise_expert_slice(
        kind,
        num_train_timesteps,
        steps,
        shift,
        low,
        grid,
        y,
        &mut latents,
        k..timesteps.len(),
        1,
        cancel,
        &mut driver_state,
        on_step,
        nag,
    )?;
    Ok(latents)
}

/// The dual-expert MoE denoise loop driven by a **curated unified solver** (epic 7114, sc-7121) — the
/// additive fold onto the shared gen-core solver library, alongside the native [`denoise_moe`]. Same
/// rationale as [`denoise_curated`]: the native `unipc`/`dpmpp2m` (flow-SNR) stay native (N1), and this
/// path serves the gen-core-only curated solvers. The boundary expert swap is applied inside the
/// predict closure (the integer timestep `(σ·num_train).trunc()` is compared to `boundary_timestep`),
/// so a multi-eval solver re-evaluates the correct expert at its intermediate σ.
#[allow(clippy::too_many_arguments)]
pub fn denoise_moe_curated(
    low: &Expert,
    high: &Expert,
    boundary_timestep: f32,
    sampler_name: &str,
    num_train_timesteps: usize,
    steps: usize,
    shift: f32,
    init_noise: &Array,
    y: Option<&Array>,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    let phase = curated_phase(
        sampler_name,
        compute_sigmas(steps, shift, num_train_timesteps),
        seed,
        init_noise.shape(),
        WanVae::VAE_TILING,
        u32::from(y.is_some()),
        wan_expert_rule(num_train_timesteps, boundary_timestep),
    )?;
    denoise_moe_curated_prepared(
        low,
        high,
        &phase,
        sampler_name,
        num_train_timesteps,
        init_noise,
        y,
        cancel,
        on_progress,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_moe_curated_prepared(
    low: &Expert,
    high: &Expert,
    phase: &VideoDenoisePhase<MoeExpert>,
    sampler_name: &str,
    num_train_timesteps: usize,
    init_noise: &Array,
    y: Option<&Array>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    nag: Option<WanNagRequest<'_>>,
) -> Result<Array> {
    let _compile_glue = crate::transformer::CompileGlueGuard::enable();
    let grid = low.transformer.patch_grid(init_noise);
    let low_cache = build_cache_nag(
        low.transformer,
        &low.ctx_cond,
        low.ctx_uncond.as_ref(),
        grid,
        nag,
    )?;
    let high_cache = build_cache_nag(
        high.transformer,
        &high.ctx_cond,
        high.ctx_uncond.as_ref(),
        grid,
        nag,
    )?;
    mlx_gen::video_execution::curated_sampling(
        "wan_curated",
        sampler_name,
        "flow_velocity",
        serde_json::json!({"low_guidance_bits":low.guidance.to_bits(),"high_guidance_bits":high.guidance.to_bits()}),
    );
    mlx_gen::video_execution::schedule("wan_curated", &phase.sigmas);
    let time = VideoModelCoordinate::TruncatedTimestep {
        num_train_timesteps,
    };
    let mut last_slot: Option<MoeExpert> = None;
    mlx_gen::sampler::run_video_flow_sampler(
        phase,
        None,
        init_noise.clone(),
        cancel,
        on_progress,
        |x, sigma, slot| {
            if last_slot != Some(slot) {
                mlx_gen::step_cache::reset_cache();
                last_slot = Some(slot);
            }
            let t = time.at_sigma(sigma);
            let (e, cache) = match slot {
                MoeExpert::High => (high, &high_cache),
                MoeExpert::Low => (low, &low_cache),
            };
            predict(e.transformer, x, t, cache, e.guidance, y)
        },
    )
}

/// Keep the prepared expert across adjacent evaluations. Release the outgoing weights
/// and cache before loading the incoming slot, including when cancellation races eviction or load.
pub(super) fn select_curated_expert<'a, E>(
    active: &'a mut Option<(MoeExpert, E)>,
    slot: MoeExpert,
    cancel: &CancelFlag,
    mut release: impl FnMut(E),
    load: impl FnOnce(MoeExpert) -> Result<E>,
) -> Result<&'a E> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    if active.as_ref().is_none_or(|(current, _)| *current != slot) {
        mlx_gen::step_cache::reset_cache();
        if let Some((_, outgoing)) = active.take() {
            release(outgoing);
        }
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let incoming = load(slot)?;
        if cancel.is_cancelled() {
            release(incoming);
            return Err(Error::Canceled);
        }
        *active = Some((slot, incoming));
    }
    Ok(&active.as_ref().expect("selected expert").1)
}

/// Guard a curated sequential-swap session so that any early exit (initial `High` load cancel,
/// `build_cache` error, mid-sampler cancel/error, or unwind) drops all acquired expert tensors
/// FIRST (inside `body`) and THEN runs `cleanup` (flushing MLX's Metal buffer cache), except when
/// `Error::ProcessPoisoned` indicates the backend itself must not be touched (`WGT-5`, `PIPE-15`).
fn with_curated_swap_cleanup<T>(
    cleanup: impl FnOnce(),
    body: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let clear_guard = mlx_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(cleanup);
    let result = body();
    if matches!(&result, Err(Error::ProcessPoisoned(_))) {
        clear_guard.commit();
    } else {
        clear_guard.abort();
    }
    result
}

/// Sequential-residency twin of [`denoise_moe_curated`]. The curated solver remains in control of
/// every model evaluation (including Heun / DPM++ SDE sub-evaluations); this wrapper changes only
/// which expert is resident for that evaluation. Curated sigma trajectories are monotonically
/// descending, so there is at most one high→low transition. On that transition the outgoing expert
/// is dropped and its MLX buffers are flushed before the incoming expert is loaded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_moe_curated_swapped(
    phase: &VideoDenoisePhase<MoeExpert>,
    sampler_name: &str,
    num_train_timesteps: usize,
    init_noise: &Array,
    y: Option<&Array>,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    nag: Option<WanNagRequest<'_>>,
    mut load: impl FnMut(bool) -> Result<(WanTransformer, Array, Option<Array>, f32)>,
) -> Result<Array> {
    let _compile_glue = crate::transformer::CompileGlueGuard::enable();
    let time = VideoModelCoordinate::TruncatedTimestep {
        num_train_timesteps,
    };
    with_curated_swap_cleanup(mlx_rs::memory::clear_cache, || {
        let mut prepare = |slot| {
            let (transformer, cond, uncond, guidance) = load(slot == MoeExpert::High)?;
            if cancel.is_cancelled() {
                drop((transformer, cond, uncond));
                return Err(Error::Canceled);
            }
            let grid = transformer.patch_grid(init_noise);
            let cache = build_cache_nag(&transformer, &cond, uncond.as_ref(), grid, nag)?;
            Ok((transformer, cache, guidance))
        };
        let release = |outgoing| {
            mlx_gen::sc20686::mark_phase("load");
            drop(outgoing);
            mlx_rs::memory::clear_cache();
        };
        let mut active = None;
        // High owns its adapter match receipt even when the first model evaluation selects Low.
        let guidance =
            select_curated_expert(&mut active, MoeExpert::High, cancel, release, &mut prepare)?.2;
        mlx_gen::video_execution::curated_sampling(
            "wan_curated",
            sampler_name,
            "flow_velocity",
            serde_json::json!({"guidance_bits":guidance.to_bits()}),
        );
        mlx_gen::video_execution::schedule("wan_curated", &phase.sigmas);
        let result = mlx_gen::sampler::run_video_flow_sampler(
            phase,
            None,
            init_noise.clone(),
            cancel,
            on_progress,
            |x, sigma, slot| {
                let t = time.at_sigma(sigma);
                let (transformer, cache, guidance) =
                    select_curated_expert(&mut active, slot, cancel, release, &mut prepare)?;
                predict(transformer, x, t, cache, *guidance, y)
            },
        );
        drop(active);
        result
    })
}

/// Drive the A14B high→low MoE expert swap so the two ~8-9 GB experts are **never co-resident**
/// (sc-12736, epic 12732 — the mlx Pillar-1 win, the residency twin of candle's `staged_expert_swap`):
/// load the high expert, `use_high` it over steps `0..k`, DROP it + `evict`, then load the low expert
/// and `use_low` it over `k..steps`. Each expert is loaded, used, then **explicitly dropped before the
/// next loads** — the evict-then-load discipline: MLX frees the dropped expert's arrays to its buffer
/// cache and `evict` (`mlx_rs::memory::clear_cache`) returns them to the OS *before* the incoming
/// expert materializes, so the peak is one expert, not both. A naive "load low, then drop high" would
/// momentarily co-reside both and the footprint would NOT drop; the ordering here is the whole point.
///
/// There is exactly ONE boundary crossing per denoise (`t ≥ boundary` ⇒ high, below ⇒ low; flow-match
/// timesteps decrease monotonically), so at most one swap. An expert whose step range is empty
/// (`k == 0` all-low, or `k == steps` all-high) is skipped entirely — it never loads.
///
/// Callers must `eval` any output that must survive the drop (the latents) *before* the expert is
/// dropped, or MLX's lazy graph would keep the expert's weights referenced and freeing it would reclaim
/// nothing — [`denoise_expert_slice`] already `eval`s the latents after every step, so by the time `use_high`
/// returns they are materialized and independent of the expert.
///
/// Generic over the expert type `E` and threaded state `St` so a weight-free unit test can pin the
/// never-co-resident property with a lightweight liveness witness — no GPU, no real weights — exactly as
/// the resident/sequential parity rests on [`denoise_expert_slice`]. The load closures receive `&mut St` so
/// they can emit their [`Progress::Loading`] before the (heavy) load; the use closures receive `&mut St`
/// to advance the shared scheduler/latents.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn staged_expert_swap<E, St>(
    k: usize,
    steps: usize,
    state: &mut St,
    load_high: impl FnOnce(&mut St) -> Result<E>,
    use_high: impl FnOnce(&E, &mut St) -> Result<()>,
    load_low: impl FnOnce(&mut St) -> Result<E>,
    use_low: impl FnOnce(&E, &mut St) -> Result<()>,
    evict: impl FnMut() -> Result<()>,
) -> Result<()> {
    staged_expert_swap_cancelable(
        k,
        steps,
        &CancelFlag::new(),
        state,
        load_high,
        use_high,
        load_low,
        use_low,
        evict,
    )
}

fn run_swap_step_with_cleanup<T>(
    work: impl FnOnce() -> Result<T>,
    evict: &mut impl FnMut() -> Result<()>,
) -> Result<T> {
    let mut original_err = None;
    let outcome = mlx_gen::gen_core::run_with_cleanup_policy(
        || match work() {
            Ok(v) => Ok(v),
            Err(err) => {
                let classified = match &err {
                    Error::ProviderPoisoned(m) => {
                        mlx_gen::gen_core::Error::ProviderPoisoned(m.clone())
                    }
                    Error::ProcessPoisoned(m) => {
                        mlx_gen::gen_core::Error::ProcessPoisoned(m.clone())
                    }
                    _ => mlx_gen::gen_core::Error::Msg(String::new()),
                };
                original_err = Some(err);
                Err(classified)
            }
        },
        || {
            let _ = evict();
        },
    );
    match outcome {
        Ok(v) => Ok(v),
        Err(_) => Err(original_err.expect("run_swap_step_with_cleanup error preserved")),
    }
}

/// Cancellation-aware counterpart of `staged_expert_swap` (`WGT-5`, `PIPE-15`).
///
/// Polls `cancel` before and after each expert load and guarantees via
/// [`mlx_gen::gen_core::run_with_cleanup_policy`] that any loaded expert is dropped AND `evict()`
/// runs on cancellation or request-local errors (while suppressing GPU cleanup on
/// `ProviderPoisoned` / `ProcessPoisoned`), preserving the never-co-resident invariant and leaving
/// the pipeline clean for the next request.
#[allow(clippy::too_many_arguments)]
pub fn staged_expert_swap_cancelable<E, St>(
    k: usize,
    steps: usize,
    cancel: &CancelFlag,
    state: &mut St,
    load_high: impl FnOnce(&mut St) -> Result<E>,
    use_high: impl FnOnce(&E, &mut St) -> Result<()>,
    load_low: impl FnOnce(&mut St) -> Result<E>,
    use_low: impl FnOnce(&E, &mut St) -> Result<()>,
    mut evict: impl FnMut() -> Result<()>,
) -> Result<()> {
    cancel.check_or(|| Error::Canceled)?;
    if k > 0 {
        let high = run_swap_step_with_cleanup(|| load_high(state), &mut evict)?;
        if cancel.is_cancelled() {
            drop(high);
            let _ = evict();
            return Err(Error::Canceled);
        }
        let use_res = use_high(&high, state);
        // Evict-then-load: drop the high expert (its arrays return to MLX's buffer cache) BEFORE the
        // low expert is ever loaded, then flush the cache to the OS — the never-co-resident invariant.
        drop(high);
        run_swap_step_with_cleanup(|| use_res, &mut evict)?;
        evict()?;
    }
    cancel.check_or(|| Error::Canceled)?;
    if k < steps {
        let low = run_swap_step_with_cleanup(|| load_low(state), &mut evict)?;
        if cancel.is_cancelled() {
            drop(low);
            let _ = evict();
            return Err(Error::Canceled);
        }
        let use_res = use_low(&low, state);
        drop(low);
        run_swap_step_with_cleanup(|| use_res, &mut evict)?;
        evict()?;
    }
    Ok(())
}

#[cfg(test)]
mod swap_cancel_tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    struct SwapWitness<'a> {
        live: &'a Cell<usize>,
        peak: &'a Cell<usize>,
        log: &'a RefCell<Vec<&'static str>>,
        drop_tag: &'static str,
    }
    impl<'a> SwapWitness<'a> {
        fn new(
            live: &'a Cell<usize>,
            peak: &'a Cell<usize>,
            log: &'a RefCell<Vec<&'static str>>,
            born_tag: &'static str,
            drop_tag: &'static str,
        ) -> Self {
            let now = live.get() + 1;
            live.set(now);
            if now > peak.get() {
                peak.set(now);
            }
            log.borrow_mut().push(born_tag);
            Self {
                live,
                peak,
                log,
                drop_tag,
            }
        }
    }
    impl Drop for SwapWitness<'_> {
        fn drop(&mut self) {
            self.live.set(self.live.get() - 1);
            self.log.borrow_mut().push(self.drop_tag);
            let _ = self.peak.get();
        }
    }

    #[test]
    fn mlx_staged_expert_swap_cancels_mid_swap_releases_state_and_subsequent_request_recovers() {
        let live = Cell::new(0usize);
        let peak = Cell::new(0usize);
        let log = RefCell::new(Vec::<&'static str>::new());

        // Case 1: cancel arrives mid-load of the replacement low expert.
        let cancel1 = CancelFlag::new();
        let mut st = ();
        let err = staged_expert_swap_cancelable(
            3,
            8,
            &cancel1,
            &mut st,
            |_| {
                Ok(SwapWitness::new(
                    &live,
                    &peak,
                    &log,
                    "load-high",
                    "drop-high",
                ))
            },
            |_, _| {
                log.borrow_mut().push("use-high");
                Ok(())
            },
            |_| {
                let _partial =
                    SwapWitness::new(&live, &peak, &log, "partial-low", "drop-partial-low");
                cancel1.cancel();
                Err::<SwapWitness<'_>, _>(Error::Canceled)
            },
            |_, _| panic!("use_low must not run after cancelled load_low"),
            || {
                log.borrow_mut().push("evict");
                Ok(())
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Canceled));
        assert_eq!(
            live.get(),
            0,
            "all partial expert state must drop on cancel"
        );
        assert_eq!(peak.get(), 1, "experts must never be co-resident");
        assert_eq!(
            *log.borrow(),
            vec![
                "load-high",
                "use-high",
                "drop-high",
                "evict",
                "partial-low",
                "drop-partial-low",
                "evict",
            ]
        );

        // Case 2: cancel arrives right after load_low returns -> low drops and evict runs.
        log.borrow_mut().clear();
        let cancel2 = CancelFlag::new();
        let err2 = staged_expert_swap_cancelable(
            3,
            8,
            &cancel2,
            &mut st,
            |_| {
                Ok(SwapWitness::new(
                    &live,
                    &peak,
                    &log,
                    "load-high",
                    "drop-high",
                ))
            },
            |_, _| Ok(()),
            |_| {
                let w = SwapWitness::new(&live, &peak, &log, "load-low", "drop-low");
                cancel2.cancel();
                Ok(w)
            },
            |_, _| panic!("use_low must not run after post-load cancel"),
            || {
                log.borrow_mut().push("evict");
                Ok(())
            },
        )
        .unwrap_err();
        assert!(matches!(err2, Error::Canceled));
        assert_eq!(live.get(), 0);
        assert_eq!(peak.get(), 1);
        assert_eq!(log.borrow().last(), Some(&"evict"));

        // Case 3: subsequent request with fresh CancelFlag runs cleanly end-to-end.
        log.borrow_mut().clear();
        let fresh = CancelFlag::new();
        staged_expert_swap_cancelable(
            3,
            8,
            &fresh,
            &mut st,
            |_| {
                Ok(SwapWitness::new(
                    &live,
                    &peak,
                    &log,
                    "load-high",
                    "drop-high",
                ))
            },
            |_, _| {
                log.borrow_mut().push("use-high");
                Ok(())
            },
            |_| Ok(SwapWitness::new(&live, &peak, &log, "load-low", "drop-low")),
            |_, _| {
                log.borrow_mut().push("use-low");
                Ok(())
            },
            || {
                log.borrow_mut().push("evict");
                Ok(())
            },
        )
        .expect("subsequent request after cancelled swap must succeed");
        assert_eq!(live.get(), 0);
        assert_eq!(peak.get(), 1);
        assert_eq!(
            *log.borrow(),
            vec![
                "load-high",
                "use-high",
                "drop-high",
                "evict",
                "load-low",
                "use-low",
                "drop-low",
                "evict",
            ]
        );
    }

    #[test]
    fn mlx_curated_slot_releases_newly_loaded_expert_on_post_load_cancel_and_recovers() {
        let live = Cell::new(0usize);
        let peak = Cell::new(0usize);
        let log = RefCell::new(Vec::<&'static str>::new());
        let mut active: Option<(MoeExpert, SwapWitness<'_>)> = None;

        let cancel = CancelFlag::new();
        let release = |w: SwapWitness<'_>| {
            drop(w);
            log.borrow_mut().push("release");
        };
        select_curated_expert(&mut active, MoeExpert::High, &cancel, release, |_| {
            Ok(SwapWitness::new(
                &live,
                &peak,
                &log,
                "load-high",
                "drop-high",
            ))
        })
        .unwrap();

        // Cancel arrives right after Low finishes loading -> Low MUST be released and slot left None!
        let err = select_curated_expert(&mut active, MoeExpert::Low, &cancel, release, |_| {
            let w = SwapWitness::new(&live, &peak, &log, "load-low", "drop-low");
            cancel.cancel();
            Ok(w)
        })
        .err();
        assert!(matches!(err, Some(Error::Canceled)));
        assert!(
            active.is_none(),
            "post-load cancel must not retain cancelled expert"
        );
        assert_eq!(live.get(), 0);
        assert_eq!(peak.get(), 1);

        // Subsequent request with fresh CancelFlag loads cleanly into the same slot.
        let fresh = CancelFlag::new();
        select_curated_expert(&mut active, MoeExpert::Low, &fresh, release, |_| {
            Ok(SwapWitness::new(
                &live,
                &peak,
                &log,
                "load-low-2",
                "drop-low-2",
            ))
        })
        .unwrap();
        assert_eq!(active.as_ref().map(|(k, _)| *k), Some(MoeExpert::Low));
        drop(active);
        assert_eq!(live.get(), 0);
    }

    #[test]
    fn curated_swap_cleanup_flushes_cache_after_initial_high_cancel_or_build_cache_error() {
        let live = Cell::new(0usize);
        let peak = Cell::new(0usize);
        let log = RefCell::new(Vec::<&'static str>::new());

        // Case 1: initial `select_curated_expert(High)` cancels inside `prepare` AFTER loading High
        // (before `build_cache` completes) -> High MUST drop first, then `clear_cache` runs!
        let cancel = CancelFlag::new();
        let err = with_curated_swap_cleanup(
            || log.borrow_mut().push("clear-cache"),
            || -> Result<()> {
                let mut active: Option<(MoeExpert, SwapWitness<'_>)> = None;
                let release = |w: SwapWitness<'_>| {
                    drop(w);
                    log.borrow_mut().push("release");
                };
                let prepare = |_slot| -> Result<SwapWitness<'_>> {
                    let loaded = SwapWitness::new(&live, &peak, &log, "load-high", "drop-high");
                    cancel.cancel();
                    if cancel.is_cancelled() {
                        drop(loaded);
                        return Err(Error::Canceled);
                    }
                    Ok(loaded)
                };
                let _ =
                    select_curated_expert(&mut active, MoeExpert::High, &cancel, release, prepare)?;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Canceled));
        assert_eq!(live.get(), 0);
        assert_eq!(
            *log.borrow(),
            vec!["load-high", "drop-high", "clear-cache"],
            "initial High prepare cancel must drop weights BEFORE flushing MLX cache"
        );

        // Case 2: initial `build_cache` fails with a non-poison error -> High drops, then `clear_cache`.
        log.borrow_mut().clear();
        let fresh = CancelFlag::new();
        let err2 = with_curated_swap_cleanup(
            || log.borrow_mut().push("clear-cache"),
            || -> Result<()> {
                let mut active: Option<(MoeExpert, SwapWitness<'_>)> = None;
                let release = |w: SwapWitness<'_>| {
                    drop(w);
                    log.borrow_mut().push("release");
                };
                let prepare = |_slot| -> Result<SwapWitness<'_>> {
                    let _loaded = SwapWitness::new(&live, &peak, &log, "load-high", "drop-high");
                    Err(Error::Msg("simulated build_cache failure".into()))
                };
                let _ =
                    select_curated_expert(&mut active, MoeExpert::High, &fresh, release, prepare)?;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(matches!(err2, Error::Msg(_)));
        assert_eq!(live.get(), 0);
        assert_eq!(
            *log.borrow(),
            vec!["load-high", "drop-high", "clear-cache"],
            "initial build_cache failure must drop weights BEFORE flushing MLX cache"
        );

        // Case 3: `Error::ProcessPoisoned` drops active witness but must NOT invoke `clear_cache`.
        log.borrow_mut().clear();
        let err3 = with_curated_swap_cleanup(
            || log.borrow_mut().push("clear-cache"),
            || -> Result<()> {
                let _loaded = SwapWitness::new(&live, &peak, &log, "load-high", "drop-high");
                Err(Error::ProcessPoisoned("poisoned backend".into()))
            },
        )
        .unwrap_err();
        assert!(matches!(err3, Error::ProcessPoisoned(_)));
        assert_eq!(live.get(), 0);
        assert_eq!(
            *log.borrow(),
            vec!["load-high", "drop-high"],
            "ProcessPoisoned must not invoke MLX clear_cache"
        );
    }

    #[test]
    fn staged_expert_swap_suppresses_evict_on_poisoned_faults() {
        for make_poison in [
            || Error::ProviderPoisoned("wedged provider".into()),
            || Error::ProcessPoisoned("wedged device".into()),
        ] {
            // 1. load_high returns poisoned -> no evict.
            let live = Cell::new(0usize);
            let peak = Cell::new(0usize);
            let log = RefCell::new(Vec::<&'static str>::new());
            let mut st = ();
            let err = staged_expert_swap_cancelable::<SwapWitness<'_>, ()>(
                2,
                4,
                &CancelFlag::new(),
                &mut st,
                |_| Err(make_poison()),
                |_, _| unreachable!(),
                |_| unreachable!(),
                |_, _| unreachable!(),
                || {
                    log.borrow_mut().push("evict");
                    Ok(())
                },
            )
            .unwrap_err();
            assert!(matches!(
                err,
                Error::ProviderPoisoned(_) | Error::ProcessPoisoned(_)
            ));
            assert_eq!(live.get(), 0);
            assert!(log.borrow().is_empty(), "load_high poison must not evict");

            // 2. use_high returns poisoned -> high drops, no evict.
            let err = staged_expert_swap_cancelable(
                2,
                4,
                &CancelFlag::new(),
                &mut st,
                |_| {
                    Ok(SwapWitness::new(
                        &live,
                        &peak,
                        &log,
                        "load-high",
                        "drop-high",
                    ))
                },
                |_, _| Err(make_poison()),
                |_| unreachable!(),
                |_, _| unreachable!(),
                || {
                    log.borrow_mut().push("evict");
                    Ok(())
                },
            )
            .unwrap_err();
            assert!(matches!(
                err,
                Error::ProviderPoisoned(_) | Error::ProcessPoisoned(_)
            ));
            assert_eq!(live.get(), 0);
            assert_eq!(*log.borrow(), vec!["load-high", "drop-high"]);

            // 3. load_low returns poisoned -> high evicted normally, low poison does NOT evict.
            log.borrow_mut().clear();
            let err = staged_expert_swap_cancelable(
                2,
                4,
                &CancelFlag::new(),
                &mut st,
                |_| {
                    Ok(SwapWitness::new(
                        &live,
                        &peak,
                        &log,
                        "load-high",
                        "drop-high",
                    ))
                },
                |_, _| Ok(()),
                |_| Err(make_poison()),
                |_, _| unreachable!(),
                || {
                    log.borrow_mut().push("evict");
                    Ok(())
                },
            )
            .unwrap_err();
            assert!(matches!(
                err,
                Error::ProviderPoisoned(_) | Error::ProcessPoisoned(_)
            ));
            assert_eq!(live.get(), 0);
            assert_eq!(*log.borrow(), vec!["load-high", "drop-high", "evict"]);

            // 4. use_low returns poisoned -> low drops, no second evict.
            log.borrow_mut().clear();
            let err = staged_expert_swap_cancelable(
                2,
                4,
                &CancelFlag::new(),
                &mut st,
                |_| {
                    Ok(SwapWitness::new(
                        &live,
                        &peak,
                        &log,
                        "load-high",
                        "drop-high",
                    ))
                },
                |_, _| Ok(()),
                |_| Ok(SwapWitness::new(&live, &peak, &log, "load-low", "drop-low")),
                |_, _| Err(make_poison()),
                || {
                    log.borrow_mut().push("evict");
                    Ok(())
                },
            )
            .unwrap_err();
            assert!(matches!(
                err,
                Error::ProviderPoisoned(_) | Error::ProcessPoisoned(_)
            ));
            assert_eq!(live.get(), 0);
            assert_eq!(
                *log.borrow(),
                vec!["load-high", "drop-high", "evict", "load-low", "drop-low"]
            );
        }
    }

    #[test]
    fn select_curated_expert_resets_step_cache_on_expert_switch() {
        use mlx_gen::gen_core::StepCacheConfig;

        let cancel = CancelFlag::new();
        let cfg = StepCacheConfig::first_block_cache(0.25);
        let x0 = Array::from_slice(&[1.0f32, 2.0, -1.0, 0.5], &[1, 2, 2]);
        let mut tail_calls = 0usize;
        let run_step = |x: &Array, tails: &mut usize| -> Array {
            mlx_gen::step_cache::run_single_stream(
                4,
                x.clone(),
                |h| Ok(mlx_rs::ops::add(&h, Array::from_f32(1.0))?),
                |h| {
                    *tails += 1;
                    Ok(mlx_rs::ops::add(&h, Array::from_f32(0.25))?)
                },
            )
            .unwrap()
        };

        let (_, tel) = mlx_gen::step_cache::with_step_cache(Some(cfg), || {
            let mut active: Option<(MoeExpert, &'static str)> = None;
            let mut x = x0.clone();

            // Step 0 (High): initial selection -> resets cache, evaluates full stack.
            mlx_gen::step_cache::begin_step(0, 6);
            let ex = select_curated_expert(
                &mut active,
                MoeExpert::High,
                &cancel,
                |_| {},
                |_| Ok("high"),
            )
            .unwrap();
            assert_eq!(*ex, "high");
            x = run_step(&x, &mut tail_calls);
            assert_eq!(tail_calls, 1);

            // Step 1 (High -> same expert): must NOT reset cache, so step 1 skips!
            mlx_gen::step_cache::begin_step(1, 6);
            let ex = select_curated_expert(
                &mut active,
                MoeExpert::High,
                &cancel,
                |_| {},
                |_| unreachable!("must reuse active High expert"),
            )
            .unwrap();
            assert_eq!(*ex, "high");
            x = run_step(&x, &mut tail_calls);
            assert_eq!(tail_calls, 1, "same expert must reuse step cache and skip");

            // Step 2 (High -> Low switch): select_curated_expert MUST call reset_cache(),
            // so even with identical block-0 residual, Low step 2 must evaluate instead of
            // reusing High's cached tail!
            mlx_gen::step_cache::begin_step(2, 6);
            let ex =
                select_curated_expert(&mut active, MoeExpert::Low, &cancel, |_| {}, |_| Ok("low"))
                    .unwrap();
            assert_eq!(*ex, "low");
            x = run_step(&x, &mut tail_calls);
            assert_eq!(
                tail_calls, 2,
                "High->Low expert switch must reset step cache and force evaluation"
            );

            // Step 3 (Low -> same expert): reuses Low's freshly cached residual and skips!
            mlx_gen::step_cache::begin_step(3, 6);
            let ex = select_curated_expert(
                &mut active,
                MoeExpert::Low,
                &cancel,
                |_| {},
                |_| unreachable!("must reuse active Low expert"),
            )
            .unwrap();
            assert_eq!(*ex, "low");
            let _ = run_step(&x, &mut tail_calls);
            assert_eq!(
                tail_calls, 2,
                "Low expert must skip on step 3 after priming"
            );
        });
        let tel = tel.expect("telemetry must be recorded");
        assert_eq!(tel.evaluated_steps, 2);
        assert_eq!(tel.skipped_steps, 2);
    }

    #[test]
    fn curated_moe_video_flow_sampler_expert_switch_resets_cache_and_zero_matches_uncached() {
        use mlx_gen::gen_core::StepCacheConfig;

        // 8-step descending sigma schedule crossing High (>= 0.5) -> Low (< 0.5) at step 4.
        let sigmas = vec![1.0f32, 0.875, 0.75, 0.625, 0.45, 0.35, 0.25, 0.125, 0.0];
        let x0 = Array::from_slice(&[1.0f32, -0.5, 0.25, 2.0], &[1, 1, 2, 2]);
        let phase = curated_phase(
            "euler",
            sigmas,
            42,
            x0.shape(),
            WanVae::VAE_TILING,
            0,
            wan_expert_rule(1000, 500.0),
        )
        .unwrap();
        let cancel = CancelFlag::new();

        let run_curated = |cfg: Option<StepCacheConfig>| {
            let mut tail_calls = 0usize;
            let mut first_low_evaluated = false;
            let mut seen_low = false;
            let (out, tel) = mlx_gen::step_cache::with_step_cache(cfg, || {
                let mut last_slot: Option<MoeExpert> = None;
                let mut prog = |_: Progress| {};
                mlx_gen::sampler::run_video_flow_sampler(
                    &phase,
                    None,
                    x0.clone(),
                    &cancel,
                    &mut prog,
                    |x, _sigma, slot| {
                        if last_slot != Some(slot) {
                            mlx_gen::step_cache::reset_cache();
                            last_slot = Some(slot);
                        }
                        let before = tail_calls;
                        let out = mlx_gen::step_cache::run_single_stream(
                            4,
                            x.clone(),
                            |h| Ok(mlx_rs::ops::add(&h, Array::from_f32(1.0))?),
                            |h| {
                                tail_calls += 1;
                                let expert_bias = match slot {
                                    MoeExpert::High => 0.2,
                                    MoeExpert::Low => -0.3,
                                };
                                Ok(mlx_rs::ops::add(&h, Array::from_f32(expert_bias))?)
                            },
                        )?;
                        if slot == MoeExpert::Low && !seen_low {
                            seen_low = true;
                            first_low_evaluated = tail_calls > before;
                        }
                        Ok(out)
                    },
                )
                .unwrap()
            });
            (out, tel, tail_calls, first_low_evaluated)
        };

        let (base, base_tel, base_tails, _) = run_curated(None);
        let (zero, zero_tel, zero_tails, _) =
            run_curated(Some(StepCacheConfig::first_block_cache(0.0)));
        let (_pos, pos_tel, pos_tails, first_low_eval) =
            run_curated(Some(StepCacheConfig::first_block_cache(0.25)));

        assert!(base_tel.is_none());
        assert_eq!(base_tails, 8);
        let diff = mlx_rs::ops::max(
            mlx_rs::ops::abs(mlx_rs::ops::subtract(&base, &zero).unwrap()).unwrap(),
            None,
        )
        .unwrap();
        mlx_gen::exec_policy::materialize(&diff).unwrap();
        assert_eq!(diff.item::<f32>(), 0.0);
        let zero_tel = zero_tel.unwrap();
        assert_eq!(zero_tel.skipped_steps, 0);
        assert_eq!(zero_tel.evaluated_steps, 8);
        assert_eq!(zero_tails, 8);

        let pos_tel = pos_tel.unwrap();
        assert!(pos_tel.skipped_steps > 0, "expected MoE skips: {pos_tel:?}");
        assert_eq!(pos_tails, pos_tel.evaluated_steps as usize);
        assert!(
            first_low_eval,
            "first Low-expert step after High->Low transition must evaluate after reset_cache"
        );
    }
}
