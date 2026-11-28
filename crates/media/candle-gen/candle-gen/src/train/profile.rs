//! Minimal source profiling for the single bounded Krea acceptance invocation.
//! No production setting or preview cadence is changed. A proof-only scope
//! selects fixed18, historical recovery6, or original/candidate paired12 updates.

#[cfg(feature = "model-inference-proof")]
use std::cell::{Cell, RefCell};

#[cfg(feature = "model-inference-proof")]
thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static PAIRED: Cell<bool> = const { Cell::new(false) };
    static RECOVERY: Cell<bool> = const { Cell::new(false) };
    static RECOVERY_REPORT: RefCell<Option<serde_json::Value>> = const { RefCell::new(None) };
    static SEGMENT: Cell<usize> = const { Cell::new(0) };
    static ATTRIBUTION: Cell<bool> = const { Cell::new(false) };
    static TIMES: RefCell<Vec<(String,f64)>> = const { RefCell::new(Vec::new()) };
    static SPAN_PROFILE: Cell<bool> = const { Cell::new(false) };
}

/// A manual bench's span profile (SW-F369): inside `f`, every [`span`] on this thread is
/// synchronized and recorded (every step, not only a first warmup), and
/// [`take_span_totals`] drains what was recorded so far. The synchronization perturbs the
/// timing it measures, so a bench reports these beside, never as, its unprofiled step times.
/// Mutually exclusive with the bounded Krea profile; state is reset on exit, panics included.
#[cfg(feature = "model-inference-proof")]
pub fn with_span_profile<T>(f: impl FnOnce() -> T) -> T {
    assert!(
        !active() && !SPAN_PROFILE.replace(true),
        "nested training span profile"
    );
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            SPAN_PROFILE.set(false);
            TIMES.with(|t| t.borrow_mut().clear());
        }
    }
    let _reset = Reset;
    f()
}

/// The spans recorded since the last call inside [`with_span_profile`]: `name → (calls,
/// inclusive synchronized seconds)`. Nested spans are each counted inclusively.
#[cfg(feature = "model-inference-proof")]
pub fn take_span_totals() -> std::collections::BTreeMap<String, (usize, f64)> {
    let mut sums = std::collections::BTreeMap::<String, (usize, f64)>::new();
    TIMES.with(|t| {
        for (name, sec) in t.borrow_mut().drain(..) {
            let v = sums.entry(name).or_default();
            v.0 += 1;
            v.1 += sec;
        }
    });
    sums
}

/// Original arithmetic selected by a measured job profile or existing proof scope.
pub fn reference_math() -> bool {
    #[cfg(feature = "model-inference-proof")]
    {
        (ACTIVE.get() && SEGMENT.get() == 0) || super::policy::legacy_e1()
    }
    #[cfg(not(feature = "model-inference-proof"))]
    {
        super::policy::legacy_e1()
    }
}

/// Whether the exact bounded acceptance invocation has opted in.
pub fn active() -> bool {
    #[cfg(feature = "model-inference-proof")]
    {
        ACTIVE.get()
    }
    #[cfg(not(feature = "model-inference-proof"))]
    {
        false
    }
}

/// Opt into the bounded experiment on this synchronous thread. Production
/// callers cannot enable it without the manual proof feature. Nested scopes
/// are rejected, and all thread-local state is restored on errors/panics.
#[cfg(feature = "model-inference-proof")]
pub fn with_bounded_krea_profile<T>(f: impl FnOnce() -> T) -> T {
    crate::ensure_reference_math_hook();
    crate::ensure_training_sdpa_hook();
    assert!(!ACTIVE.replace(true), "nested bounded training profile");
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.set(false);
            RECOVERY.set(false);
            PAIRED.set(false);
            RECOVERY_REPORT.with(|report| *report.borrow_mut() = None);
            SEGMENT.set(0);
            ATTRIBUTION.set(false);
            TIMES.with(|t| t.borrow_mut().clear());
        }
    }
    let _reset = Reset;
    SEGMENT.set(0);
    super::policy::with_historical_acceptance_current(f)
}

/// Explicit continuation of the failed M3 experiment. The eighteen-update default
/// remains separate; only six fresh candidate updates can enter this scope.
pub fn recovery_active() -> bool {
    #[cfg(feature = "model-inference-proof")]
    {
        RECOVERY.get()
    }
    #[cfg(not(feature = "model-inference-proof"))]
    {
        false
    }
}

/// Exact original-Reference versus full candidate comparison; no shared segment.
pub fn paired_active() -> bool {
    #[cfg(feature = "model-inference-proof")]
    {
        PAIRED.get()
    }
    #[cfg(not(feature = "model-inference-proof"))]
    {
        false
    }
}

#[cfg(feature = "model-inference-proof")]
pub fn with_bounded_krea_paired<T>(f: impl FnOnce() -> T) -> (T, Option<serde_json::Value>) {
    with_bounded_krea_profile(|| {
        PAIRED.set(true);
        let result = f();
        let report = RECOVERY_REPORT.with(|report| report.borrow_mut().take());
        (result, report)
    })
}

/// Complete same-process observations only; retain the candidate even on NO-GO.
#[cfg(feature = "model-inference-proof")]
pub(crate) fn finish_krea_paired(
    times: &[Vec<f64>; 3],
    losses: &[Vec<f32>; 3],
    dispatches: u64,
) -> candle_core::Result<()> {
    if !paired_active()
        || !times[1].is_empty()
        || !losses[1].is_empty()
        || [0, 2].iter().any(|&i| {
            times[i].len() != 4
                || losses[i].len() != 6
                || times[i].iter().any(|t| !t.is_finite() || *t <= 0.)
                || losses[i].iter().any(|l| !l.is_finite())
        })
    {
        candle_core::bail!("incomplete twelve-update Krea paired comparison");
    }
    let reference = times[0].iter().sum::<f64>() / 4.;
    let candidate = times[2].iter().sum::<f64>() / 4.;
    let parity = losses[0]
        .iter()
        .zip(&losses[2])
        .all(|(a, b)| (a - b).abs() <= 0.01 * a.abs().max(1.));
    let go = dispatches == 168 && parity && candidate < reference;
    let report = serde_json::json!({
        "schema_version":1, "new_optimizer_updates":12, "segment_order":[0,2],
        "warmup_updates_per_segment":2,"steady_updates_per_segment":4,
        "prior_conservative_update_charge":20,"hard_update_cap":32,"remaining_updates_after_success":0,
        "reference_steady_seconds":times[0],"candidate_steady_seconds":times[2],
        "reference_losses":losses[0],"candidate_losses":losses[2],
        "reference_mean_seconds":reference,"candidate_mean_seconds":candidate,
        "candidate_dispatches":dispatches,"loss_parity":parity,"candidate_go":go,
        "candidate_reduction_vs_original":1.-candidate/reference,
        "candidate_latency_ratio":candidate/reference,
        "candidate_seconds_saved_per_update":reference-candidate,
        "target_met":go && candidate<=0.75*reference,
        "saved_adapter_role":"actual-paired-candidate-even-on-no-go",
        "comparison":"same-process-original-reference-vs-full-candidate",
        "claim_limit":"One serial shared-GPU invocation, not an isolated benchmark. Original Reference0 then fully prepared candidate2; segment1 skipped. Identical deep initial factors, fresh zero-state optimizer and stateless seeded logical inputs; shared frozen weights/cache. Two counted warmups each. Preparation and diagnostics excluded from synchronized steady timing. Smoke, adoption, >=25percent target and convergence are separate; no weight byte attestation."
    });
    eprintln!("KREA_PROFILE_PAIRED_RESULT {report}");
    RECOVERY_REPORT.with(|state| *state.borrow_mut() = Some(report));
    Ok(())
}

/// Immutable audited scalar observations, never executable artifact content.
#[cfg(feature = "model-inference-proof")]
pub fn krea_recovery_baseline() -> serde_json::Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../../scripts/ci/krea-recovery-baseline.json"
    )))
    .expect("source-owned baseline JSON")
}

#[cfg(feature = "model-inference-proof")]
pub fn with_bounded_krea_recovery<T>(f: impl FnOnce() -> T) -> (T, Option<serde_json::Value>) {
    with_bounded_krea_profile(|| {
        RECOVERY.set(true);
        let result = f();
        let report = RECOVERY_REPORT.with(|report| report.borrow_mut().take());
        (result, report)
    })
}

/// Recovery has no saved shared adapter to restore on NO-GO. Preserve the actual
/// trained candidate for save/reload/apply, and expose adoption separately.
#[cfg(feature = "model-inference-proof")]
pub(crate) fn finish_krea_recovery(
    times: &[f64],
    losses: &[f32],
    candidate_dispatches: u64,
) -> candle_core::Result<()> {
    if !recovery_active()
        || times.len() != 4
        || losses.len() != 6
        || times.iter().any(|t| !t.is_finite() || *t <= 0.)
        || losses.iter().any(|l| !l.is_finite())
    {
        candle_core::bail!("incomplete six-update Krea recovery");
    }
    let baseline = krea_recovery_baseline();
    let shared = &baseline["reference_segments"][1]["steps"];
    let loss_parity = shared
        .as_array()
        .unwrap()
        .iter()
        .zip(losses)
        .all(|(old, new)| {
            let old: f64 = old["loss"].as_str().unwrap().parse().unwrap();
            (old - f64::from(*new)).abs() <= 0.01 * old.abs().max(1.)
        });
    let mean = |segment: usize| {
        baseline["reference_segments"][segment]["steps"]
            .as_array()
            .unwrap()
            .iter()
            .skip(2)
            .map(|step| step["seconds"].as_str().unwrap().parse::<f64>().unwrap())
            .sum::<f64>()
            / 4.
    };
    let reference = mean(0);
    let shared = mean(1);
    let candidate = times.iter().sum::<f64>() / 4.;
    let uncertainty = baseline["timing_mean_rounding_uncertainty_seconds"]
        .as_f64()
        .unwrap();
    let go_ambiguous = (candidate - shared).abs() <= uncertainty;
    let go = candidate_dispatches > 0 && loss_parity && candidate < shared - uncertainty;
    let target_ambiguous = (candidate - 0.75 * reference).abs() <= 0.75 * uncertainty;
    let target_met = go && !target_ambiguous && candidate <= 0.75 * (reference - uncertainty);
    let report = serde_json::json!({
        "schema_version": 1, "new_optimizer_updates": 6, "new_segment": 2,
        "steady_updates": 4, "prior_conservative_update_charge": 14,
        "hard_update_cap": 20, "remaining_updates_after_success": 0,
        "baseline": baseline, "reference_logged_mean_seconds": reference,
        "shared_logged_mean_seconds": shared, "candidate_mean_seconds": candidate,
        "candidate_steady_seconds": times, "candidate_losses": losses,
        "candidate_dispatches": candidate_dispatches, "loss_parity": loss_parity,
        "candidate_go": go, "go_rounding_boundary_ambiguous": go_ambiguous,
        "target_met": target_met, "target_rounding_boundary_ambiguous": target_ambiguous,
        "candidate_reduction_vs_original_logged_mean": 1. - candidate / reference,
        "saved_adapter_role": "actual-six-update-candidate-even-on-no-go",
        "shared_adapter_available": false,
        "claim_limit": "Cross-run recovery, not a new matched 18-update invocation. Original reference source/run/log identity retained; unchanged source/input closure qualification is mandatory. NO-GO never means a default Reference or saved shared-adapter success. Smoke completion does not imply attention adoption, the 25 percent target or convergence."
    });
    eprintln!("KREA_PROFILE_RECOVERY_RESULT {report}");
    RECOVERY_REPORT.with(|state| *state.borrow_mut() = Some(report));
    Ok(())
}

pub(crate) fn begin_step(segment: usize, logical_step: u32) {
    #[cfg(feature = "model-inference-proof")]
    {
        SEGMENT.set(segment);
        ATTRIBUTION.set(logical_step == 1);
    }
    #[cfg(not(feature = "model-inference-proof"))]
    let _ = (segment, logical_step);
}

/// Durable failure/budget boundary, called outside the measured step interval.
/// A start without a commit conservatively consumes one attempted update.
pub(crate) fn boundary(detail: &str) -> candle_core::Result<()> {
    #[cfg(feature = "model-inference-proof")]
    if active() || cohort_active() {
        use std::io::Write;
        let mut stderr = std::io::stderr().lock();
        let prefix = if active() {
            "KREA_PROFILE_BOUNDARY"
        } else {
            "COHORT_PROFILE_BOUNDARY"
        };
        writeln!(stderr, "{prefix} {detail}").map_err(candle_core::Error::wrap)?;
        stderr.flush().map_err(candle_core::Error::wrap)?;
    }
    let _ = detail;
    Ok(())
}

/// Synchronized wall span, enabled ONLY on the first (excluded warmup) update
/// of each segment. These are inclusive operation spans, not hardware counters
/// or independent kernel time. Steady timings have no per-operation barriers.
pub fn span<T>(
    name: &str,
    device: &candle_core::Device,
    f: impl FnOnce() -> candle_core::Result<T>,
) -> candle_core::Result<T> {
    #[cfg(feature = "model-inference-proof")]
    if (active() && ATTRIBUTION.get()) || SPAN_PROFILE.get() {
        device.synchronize()?;
        let start = std::time::Instant::now();
        let result = f()?;
        device.synchronize()?;
        TIMES.with(|t| {
            t.borrow_mut()
                .push((name.to_string(), start.elapsed().as_secs_f64()))
        });
        return Ok(result);
    }
    let _ = (name, device);
    f()
}

pub(crate) fn finish_attribution(segment: usize) {
    #[cfg(feature = "model-inference-proof")]
    if active() && ATTRIBUTION.replace(false) {
        let mut sums = std::collections::BTreeMap::<String, (usize, f64)>::new();
        TIMES.with(|t| {
            for (name, sec) in t.borrow_mut().drain(..) {
                let v = sums.entry(name).or_default();
                v.0 += 1;
                v.1 += sec;
            }
        });
        eprintln!("KREA_PROFILE_ATTRIBUTION segment={segment} synchronized_inclusive_spans={sums:?}; launches/GEMM/norm backward inferred from source; no CUDA hardware counters");
    }
    let _ = segment;
}

// sc-26857: observations for a single four-update cohort invocation. This scope
// is independent of Krea's matched experiment. Historical acceptance explicitly
// preserves Current mechanisms; comparison scopes retain their actual stage.
#[cfg(feature = "model-inference-proof")]
#[derive(Default)]
struct CohortObservation {
    expected_updates: u32,
    warmups: usize,
    started: Option<std::time::Instant>,
    step_started: Option<std::time::Instant>,
    preparation_seconds: f64,
    updates: u32,
    steps: Vec<serde_json::Value>,
    gradients: Vec<candle_core::Tensor>,
    initial: std::collections::HashMap<candle_core::TensorId, candle_core::Tensor>,
    reuse: std::collections::BTreeMap<String, u64>,
    probes: std::collections::HashSet<String>,
    initialization: Vec<serde_json::Value>,
    optimizer_initialization: Vec<serde_json::Value>,
    initial_fingerprints: std::collections::HashMap<candle_core::TensorId, String>,
    reuse_before: std::collections::BTreeMap<String, u64>,
    starts: u32,
    shared_optimizer_attempts: u32,
}

#[cfg(feature = "model-inference-proof")]
pub(super) fn comparison_initialization(value: &serde_json::Value) {
    assert!(
        value.as_object().is_some_and(|v| !v.is_empty()),
        "initialization requires actual source configuration"
    );
    COHORT.with(|state| {
        let mut state = state.borrow_mut();
        let state = state.as_mut().expect("comparison observer");
        assert_eq!(state.updates, 0, "initialization must precede updates");
        state.initialization.push(value.clone());
    });
}

#[cfg(feature = "model-inference-proof")]
fn comparison_tensor_digest(tensor: &candle_core::Tensor) -> candle_core::Result<String> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(format!("{:?}:{:?}", tensor.dtype(), tensor.dims()).as_bytes());
    // Floating trainables/optimizer tensors retain exact bits through f32 for
    // f32/f16/bf16. This diagnostic never runs inside a timed update.
    for value in tensor
        .detach()
        .to_dtype(candle_core::DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?
    {
        hash.update(value.to_bits().to_le_bytes());
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub(super) fn comparison_optimizer_initialization(
    opt: &super::optim::TrainOptimizer,
) -> candle_core::Result<()> {
    #[cfg(feature = "model-inference-proof")]
    if super::comparison::active_stage().is_some() {
        use sha2::{Digest, Sha256};
        let (tensors, meta) = opt
            .snapshot()
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let meta: std::collections::BTreeMap<_, _> = meta.into_iter().collect();
        let mut state = std::collections::BTreeMap::new();
        for (key, tensor) in tensors {
            state.insert(key, comparison_tensor_digest(&tensor)?);
        }
        let mut hash = Sha256::new();
        hash.update(serde_json::to_vec(&(&meta, &state)).expect("optimizer metadata"));
        let record = serde_json::json!({"metadata":meta,"tensor_count":state.len(),"sha256":format!("{:x}",hash.finalize()),"basis":"actual fresh TrainOptimizer::from_config before any update"});
        COHORT.with(|s| {
            let mut s = s.borrow_mut();
            let s = s.as_mut().expect("comparison observer");
            assert_eq!(
                s.updates, 0,
                "optimizer must be freshly constructed before training"
            );
            s.optimizer_initialization.push(record);
        });
    }
    let _ = opt;
    Ok(())
}

pub(super) fn comparison_optimizer_step() -> candle_core::Result<()> {
    #[cfg(feature = "model-inference-proof")]
    if super::comparison::active_stage().is_some() {
        COHORT.with(|s| {
            let mut s = s.borrow_mut();
            let s = s.as_mut().expect("comparison observer");
            if s.step_started.is_none() || s.shared_optimizer_attempts >= s.expected_updates {
                candle_core::bail!("unobserved or extra comparison optimizer attempt");
            }
            s.shared_optimizer_attempts += 1;
            Ok(())
        })?;
    }
    Ok(())
}

#[cfg(feature = "model-inference-proof")]
pub(super) fn comparison_named_initial_tensors<'a>(
    owner: &str,
    tensors: impl IntoIterator<Item = (&'a str, &'a candle_core::Tensor)>,
) -> candle_core::Result<()> {
    use sha2::{Digest, Sha256};
    let mut named = std::collections::BTreeMap::new();
    for (name, tensor) in tensors {
        if named
            .insert(name.to_owned(), comparison_tensor_digest(tensor)?)
            .is_some()
        {
            candle_core::bail!("duplicate initial state tensor name");
        }
    }
    if owner.is_empty() || named.is_empty() {
        candle_core::bail!("missing private initial state");
    }
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(&named).expect("named metadata"));
    comparison_initialization(&serde_json::json!({"kind":"actual-named-initial-tensors",
        "owner":owner,"tensor_count":named.len(),"sha256":format!("{:x}",hash.finalize())}));
    Ok(())
}
#[cfg(feature = "model-inference-proof")]
thread_local! {
    static COHORT: RefCell<Option<CohortObservation>> = const { RefCell::new(None) };
}

pub fn cohort_active() -> bool {
    #[cfg(feature = "model-inference-proof")]
    {
        COHORT.with(|state| state.borrow().is_some())
    }
    #[cfg(not(feature = "model-inference-proof"))]
    {
        false
    }
}

/// Existing manual proof cases opt in on the training thread. Four updates are
/// source-owned, and cancelled/partial/missing observer work cannot report PASS.
#[cfg(feature = "model-inference-proof")]
pub fn with_bounded_cohort<T>(output: &std::path::Path, f: impl FnOnce() -> T) -> T {
    super::policy::with_historical_acceptance_current(|| with_observation(output, 4, 1, None, f))
}

#[cfg(feature = "model-inference-proof")]
pub(super) fn with_comparison_observation<T>(
    output: &std::path::Path,
    model_id: &str,
    stage: super::comparison::ComparisonStage,
    cadence: super::comparison::ComparisonCadence,
    f: impl FnOnce() -> T,
) -> T {
    let claim_limit = match cadence {
        super::comparison::ComparisonCadence::MossRecovery => "Conditional ablations, serial shared GPU; MOSS-only failed recovery with one counted warmup and two timed single-owner updates; original failed four-update charge retained; small-sample timing, no isolated timing or convergence claim",
        super::comparison::ComparisonCadence::OrdinaryShort | super::comparison::ComparisonCadence::DepthRecovery => "Failed-only recovery, serial shared GPU; one counted single-owner warmup and one timed update per arm; original failure charges retained; descriptive single-sample timing, no variance, isolated timing or convergence claim",
        super::comparison::ComparisonCadence::RestRecovery => "Failed-only restoration recovery, serial shared GPU; one counted G+D warmup cycle and two timed G+D cycles per arm; original failure charges retained; small-sample timing, no isolated timing or convergence claim",
        _ => "Conditional ablations, serial shared GPU; one warmup per owner; three timed ordinary or restoration cycles, two timed updates per Wan expert; no isolated timing or convergence claim",
    };
    let comparison = serde_json::json!({"schema_version":1, "model":model_id,
        "stage":stage.id(), "cadence":cadence.id(), "state_reset":"fresh-native-child-process",
        "cuda_visible_devices":std::env::var("CUDA_VISIBLE_DEVICES").expect("comparison UUID"),
        "physical_index":super::comparison::required_physical_index().expect("comparison physical index"),
        "claim_limit":claim_limit});
    with_observation(
        output,
        cadence.updates(),
        cadence.warmups(),
        Some(comparison),
        || {
            let result = f();
            if cadence.expected_recovery_owners(model_id).is_some() {
                COHORT.with(|state| {
                    let state = state.borrow();
                    let state = state.as_ref().unwrap();
                    let owners: Vec<_> = state
                        .steps
                        .iter()
                        .map(|row| row["owner"].as_str().unwrap_or(""))
                        .collect();
                    assert!(
                        cadence.recovery_owners_valid(model_id, &owners),
                        "exact recovery physical owner order/count"
                    );
                });
            }
            result
        },
    )
}

#[cfg(feature = "model-inference-proof")]
fn with_observation<T>(
    output: &std::path::Path,
    expected_updates: u32,
    warmups: usize,
    comparison: Option<serde_json::Value>,
    f: impl FnOnce() -> T,
) -> T {
    crate::ensure_reference_math_hook();
    crate::ensure_training_sdpa_hook();
    assert!(!active() && !cohort_active(), "nested bounded proof scope");
    COHORT.with(|state| {
        *state.borrow_mut() = Some(CohortObservation {
            expected_updates,
            warmups,
            started: Some(std::time::Instant::now()),
            ..Default::default()
        })
    });
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            COHORT.with(|s| *s.borrow_mut() = None);
        }
    }
    let _reset = Reset;
    let result = f();
    COHORT.with(|state| {
        let state = state.borrow();
        let state = state.as_ref().unwrap();
        assert_eq!(state.updates, expected_updates, "source-owned actual optimizer update count");
        assert_eq!(state.steps.len(), expected_updates as usize, "all physical bodies must finish");
        if comparison.is_none() { assert!(!state.reuse.is_empty(), "prepared mechanism consumption must be observed"); }
        let mut report = serde_json::json!({"optimizer_updates": state.updates,
            "preparation_including_load_cache_seconds": state.preparation_seconds,
            "steps": state.steps, "mechanism_consumption": state.reuse,
            "timing_scope": "synchronized forward/backward/update; first update warmup; diagnostic scalar validation excluded"});
        if let Some(mut comparison) = comparison {
            assert_eq!(state.starts, expected_updates, "all actual starts must close");
            assert!(!state.initialization.is_empty(), "comparison needs actual canonical initialization facts");
            let mut initial: Vec<_> = state.initial_fingerprints.values().cloned().collect(); initial.sort();
            assert!(!initial.is_empty(), "comparison needs actual initial trainable tensor fingerprints");
            comparison["initialization"] = serde_json::json!(state.initialization);
            comparison["optimizer_initialization"] = serde_json::json!(state.optimizer_initialization);
            comparison["initial_trainable_fingerprints"] = serde_json::json!(initial);
            comparison["physical_starts"] = serde_json::json!(state.starts);
            comparison["physical_commits"] = serde_json::json!(state.updates);
            comparison["actual_shared_optimizer_attempts"] = serde_json::json!(state.shared_optimizer_attempts);
            comparison["fingerprint_scope"] = serde_json::json!("multiset of reached trainable dtype/shape/exact f32-representable values; not named weight-byte attestation; fresh native factory covers private state");
            report["comparison"] = comparison;
        }
        std::fs::write(output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        eprintln!("COHORT_ACCEPTANCE_METRICS {report}");
    });
    result
}

/// Called at the consuming branch (cache hit / prepared geometry / actual pack),
/// never merely at preparation. IDs/residency belong to the owning cache checks.
pub fn cohort_reuse(mechanism: &str) {
    #[cfg(feature = "model-inference-proof")]
    COHORT.with(|state| {
        if let Some(state) = state.borrow_mut().as_mut() {
            *state.reuse.entry(mechanism.into()).or_default() += 1;
        }
    });
    let _ = mechanism;
}

/// Claim one bounded reference probe during the first excluded warmup only.
pub(crate) fn cohort_claim_probe(mechanism: &str) -> bool {
    // Historical acceptance already owns these reference/model probes. The
    // timing supplement consumes only its counted native training bodies.
    if super::comparison::active_stage().is_some() {
        return false;
    }
    #[cfg(feature = "model-inference-proof")]
    {
        COHORT.with(|state| {
            let mut state = state.borrow_mut();
            let Some(state) = state.as_mut() else {
                return false;
            };
            if state.updates != 0 || !state.steps.is_empty() {
                return false;
            }
            state.probes.insert(mechanism.into())
        })
    }
    #[cfg(not(feature = "model-inference-proof"))]
    {
        let _ = mechanism;
        false
    }
}

/// A first-warmup reference comparison completes once, unlike a mechanism that
/// must be consumed repeatedly across training steps. Require both its claim and
/// its successful comparison receipt without manufacturing a repeated count.
#[cfg(feature = "model-inference-proof")]
pub fn require_cohort_probe_success(mechanism: &str) {
    COHORT.with(|state| {
        let state = state.borrow();
        let state = state.as_ref().expect("bounded cohort probe scope");
        assert!(
            state.probes.contains(mechanism),
            "bounded probe was not claimed: {mechanism}"
        );
        assert_eq!(
            state.reuse.get(mechanism).copied(),
            Some(1),
            "bounded probe must complete exactly once: {mechanism}"
        );
    });
}

pub fn cohort_begin_step(device: &candle_core::Device) -> candle_core::Result<()> {
    if !cohort_active() {
        return Ok(());
    }
    device.synchronize()?;
    #[cfg(feature = "model-inference-proof")]
    COHORT.with(|state| {
        let mut state = state.borrow_mut();
        let state = state.as_mut().unwrap();
        assert!(device.is_cuda(), "bounded cohort requires actual CUDA");
        assert!(
            state.step_started.is_none() && state.starts < state.expected_updates,
            "unexpected extra or nested physical update"
        );
        state.starts += 1;
        state.reuse_before = state.reuse.clone();
        if let Some(started) = state.started.take() {
            state.preparation_seconds = started.elapsed().as_secs_f64();
        }
        eprintln!("COHORT_UPDATE_START attempted_update={}", state.updates + 1);
        state.step_started = Some(std::time::Instant::now());
        crate::training_attention::take_training_attention_counts();
    });
    Ok(())
}

/// Capture factors before timing starts when a bespoke loop owns several experts.
/// The diagnostic copies are run-owned and included in observed device peak.
pub fn cohort_capture_initial(vars: &[candle_core::Var]) -> candle_core::Result<()> {
    #[cfg(feature = "model-inference-proof")]
    COHORT.with(|state| -> candle_core::Result<()> {
        let mut state = state.borrow_mut();
        let Some(state) = state.as_mut() else {
            return Ok(());
        };
        for var in vars {
            if let std::collections::hash_map::Entry::Vacant(entry) =
                state.initial.entry(var.as_tensor().id())
            {
                entry.insert(var.as_tensor().detach().copy()?);
                if super::comparison::active_stage().is_some() {
                    state.initial_fingerprints.insert(
                        var.as_tensor().id(),
                        comparison_tensor_digest(var.as_tensor())?,
                    );
                }
            }
        }
        Ok(())
    })?;
    let _ = vars;
    Ok(())
}

/// Clone already-produced gradients at the actual optimizer boundary. Initial
/// factor copies happen only in excluded warmup (bespoke experts can pre-capture).
pub fn cohort_before_update(
    grads: &candle_core::backprop::GradStore,
    vars: &[candle_core::Var],
) -> candle_core::Result<()> {
    #[cfg(feature = "model-inference-proof")]
    COHORT.with(|state| -> candle_core::Result<()> {
        let mut state = state.borrow_mut();
        let Some(state) = state.as_mut() else {
            return Ok(());
        };
        if state.updates >= state.expected_updates {
            candle_core::bail!("bounded proof exceeded source-owned optimizer update count");
        }
        for var in vars {
            let tensor = var.as_tensor();
            let grad = grads.get(tensor).ok_or_else(|| {
                candle_core::Error::Msg("missing reached adapter gradient".into())
            })?;
            state.gradients.push(grad.clone());
            if let std::collections::hash_map::Entry::Vacant(entry) =
                state.initial.entry(tensor.id())
            {
                entry.insert(tensor.detach().copy()?);
                if super::comparison::active_stage().is_some() {
                    state
                        .initial_fingerprints
                        .insert(tensor.id(), comparison_tensor_digest(tensor)?);
                }
            }
        }
        Ok(())
    })?;
    let _ = (grads, vars);
    Ok(())
}

pub fn cohort_after_update() {
    #[cfg(feature = "model-inference-proof")]
    COHORT.with(|s| {
        if let Some(s) = s.borrow_mut().as_mut() {
            s.updates += 1;
        }
    });
}

pub fn cohort_end_step(
    device: &candle_core::Device,
    loss: f32,
    vars: &[candle_core::Var],
    owner: &str,
) -> candle_core::Result<()> {
    if !cohort_active() {
        return Ok(());
    }
    device.synchronize()?;
    #[cfg(feature = "model-inference-proof")]
    COHORT.with(|state| -> candle_core::Result<()> {
        let mut state = state.borrow_mut(); let state = state.as_mut().unwrap();
        let seconds = state.step_started.take().expect("step started").elapsed().as_secs_f64();
        // Durable count after synchronization and after closing the timed span.
        eprintln!("COHORT_UPDATE_COMMITTED optimizer_updates={}", state.updates);
        let attention = crate::training_attention::take_training_attention_counts();
        if !loss.is_finite() { candle_core::bail!("non-finite cohort loss"); }
        let mut nonzero_gradients = 0;
        let gradient_count = state.gradients.len();
        if gradient_count == 0 { candle_core::bail!("missing optimizer gradient witnesses"); }
        for grad in state.gradients.drain(..) {
            let norm = grad.to_dtype(candle_core::DType::F32)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
            if !norm.is_finite() { candle_core::bail!("non-finite cohort gradient"); }
            nonzero_gradients += usize::from(norm > 0.);
        }
        let mut changed = false;
        for var in vars {
            let start = state.initial.get(&var.as_tensor().id()).expect("initial factor");
            let delta = (var.as_tensor() - start)?.to_dtype(candle_core::DType::F32)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
            if !delta.is_finite() { candle_core::bail!("non-finite cohort adapter update"); }
            changed |= delta > 0.;
        }
        if !changed || nonzero_gradients == 0 { candle_core::bail!("cohort optimizer produced no actual adapter update"); }
        let warmup = state.steps.len() < state.warmups;
        let mechanisms: std::collections::BTreeMap<_, _> = state.reuse.iter()
            .filter_map(|(key, count)| {
                let delta = count - state.reuse_before.get(key).copied().unwrap_or(0);
                (delta > 0).then_some((key.clone(), delta))
            }).collect();
        let mut step = serde_json::json!({"update":state.updates,"owner":owner,"warmup":warmup,
            "seconds":seconds,"loss":loss,"finite_gradients":gradient_count,"nonzero_gradients":nonzero_gradients,
            "adapter_changed":changed,"attention_candidate":attention.0,"attention_reference":attention.1});
        if super::comparison::active_stage().is_some() { step["mechanism_consumption"] = serde_json::json!(mechanisms); }
        state.steps.push(step);
        Ok(())
    })?;
    let _ = (loss, vars, owner);
    Ok(())
}

/// Require the exact mechanism branches named by a source-owned bounded case.
/// Counts describe consumption in this invocation; preparation alone cannot pass.
#[cfg(feature = "model-inference-proof")]
pub fn with_bounded_cohort_for<T>(
    output: &std::path::Path,
    required: &[&str],
    f: impl FnOnce() -> T,
) -> T {
    with_bounded_cohort(output, || {
        let result = f();
        COHORT.with(|state| {
            let state = state.borrow();
            let state = state.as_ref().unwrap();
            for mechanism in required {
                assert!(
                    state.reuse.get(*mechanism).is_some_and(|count| *count >= 2),
                    "bounded source case must repeatedly consume {mechanism}"
                );
            }
        });
        result
    })
}
