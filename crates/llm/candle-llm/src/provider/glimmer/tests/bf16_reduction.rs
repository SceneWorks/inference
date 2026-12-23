//! Failure evidence only for the guarded publisher BF16 test. Reuse the same
//! device, weights, rendered input and forward, with a fresh cache each time.
//! The caller always propagates the original frozen comparison failure.
use super::*;
use serde_json::json;

fn math_mode(device: &Device, strict: Option<bool>) -> Result<u32, String> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda::cudarc::cublas::sys::{self, cublasMath_t::*};
        let cuda = device.as_cuda_device().map_err(|e| e.to_string())?;
        cuda.cuda_stream()
            .context()
            .bind_to_thread()
            .map_err(|e| e.to_string())?;
        let blas = cuda.cublas_handle();
        if let Some(strict) = strict {
            let mode = if strict {
                CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION
            } else {
                CUBLAS_DEFAULT_MATH
            };
            // SAFETY: the single-test provider exclusively owns this handle.
            // No outstanding operations or concurrent users during a switch.
            unsafe { sys::cublasSetMathMode(*blas.handle(), mode) }
                .result()
                .map_err(|e| e.to_string())?;
        }
        // SAFETY: the live handle writes one repr(u32) field. Read the raw
        // integer so a combination of bits cannot create an invalid Rust enum.
        let mut raw = u32::MAX;
        unsafe { sys::cublasGetMathMode(*blas.handle(), (&mut raw as *mut u32).cast()) }
            .result()
            .map_err(|e| e.to_string())?;
        Ok(raw)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (device, strict);
        Err("BF16 reduction diagnostic requires CUDA".into())
    }
}

struct Restore<'a>(&'a Device);

impl Drop for Restore<'_> {
    fn drop(&mut self) {
        // Best effort on unwind. Normal completion checks the readback.
        let _ = sync_device(self.0);
        let _ = math_mode(self.0, Some(false));
    }
}

fn digest(row: &[f32]) -> String {
    core_llm::sha256_bytes_hex(&row.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
}

fn differences(expected: &[f32], actual: &[f32], width: usize) -> Vec<Value> {
    assert_eq!(expected.len(), actual.len());
    assert!(expected.len().is_multiple_of(width));
    expected
        .chunks_exact(width)
        .zip(actual.chunks_exact(width))
        .map(|(a, b)| {
            let [max_abs, rmse, cosine_distance] = reference::row_errors(a, b).unwrap();
            let worst = a
                .iter()
                .zip(b)
                .position(|(&x, &y)| (f64::from(x) - f64::from(y)).abs() == max_abs)
                .unwrap();
            let changed = a
                .iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            json!({"expected_sha256":digest(a), "actual_sha256":digest(b), "changed":changed,
               "worst":worst, "expected":a[worst], "actual":b[worst], "max_abs":max_abs,
               "rmse":rmse, "cosine_distance":cosine_distance})
        })
        .collect()
}

pub(super) fn on_failure(verdict: &Result<(), String>, diagnostic: impl FnOnce()) {
    let Err(error) = verdict else { return };
    println!(
        "GLIMMER_BF16_PRIMARY_REJECTION {}",
        json!({"accepted":false, "error":error})
    );
    // The replay owns no shared provider or mutable test state. On unwind
    // Restore resets the private handle, then the original verdict still fails.
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(diagnostic)).is_err() {
        println!(
            "GLIMMER_BF16_REDUCTION_FAILED {}",
            json!({"accepted":false,"reason":"diagnostic_unwind"})
        );
    }
}

pub(super) fn diagnose(
    case: &Case,
    model: &CausalLm,
    vision: &Vision,
    p: &g::Prompt<'_>,
    primary: &[f32],
) {
    let device = model.device();
    let replay = |capture_taps| {
        let rows = observe_rows(case, model, vision, p, capture_taps);
        sync_device(device).unwrap();
        rows
    };
    sync_device(device).unwrap();
    let before = math_mode(device, None).unwrap();
    // This test owns a fresh handle. Do not replace an unknown or combined mode.
    assert_eq!(before, 0);
    let baseline = replay(true);
    assert_eq!(digest(&baseline.observed), digest(primary));
    let restore = Restore(device);
    let strict = math_mode(device, Some(true)).unwrap();
    assert_eq!(strict, 16);
    let trial = replay(true);
    let ordinary = replay(false);
    assert_eq!(math_mode(device, None).unwrap(), strict);
    drop(restore);
    let after = math_mode(device, None).unwrap();
    assert_eq!(after, before);
    let restored = replay(false);
    let restored_taps = replay(true);
    assert_eq!(math_mode(device, None).unwrap(), before);
    assert_eq!(digest(&restored.observed), digest(primary));
    assert_eq!(digest(&restored_taps.observed), digest(primary));
    assert_eq!(digest(&trial.observed), digest(&ordinary.observed));

    // Only the unadapted logits have a frozen BF16 reference. Compare taps
    // between the two native arms without treating either as a teacher.
    let taps = TAPS
        .iter()
        .enumerate()
        .map(|(i, layer)| {
            assert_eq!(
                baseline.tapped[i].len(),
                (case.forced_ids.len() + 1) * g::HIDDEN_SIZE
            );
            let baseline_hash = digest(&baseline.tapped[i]);
            let restored_hash = digest(&restored_taps.tapped[i]);
            assert_eq!(baseline_hash, restored_hash);
            json!({"layer":layer, "baseline_sha256":baseline_hash, "restored_sha256":restored_hash,
               "strict_sha256":digest(&trial.tapped[i]),
               "rows":differences(&baseline.tapped[i],&trial.tapped[i],g::HIDDEN_SIZE)})
        })
        .collect::<Vec<_>>();
    let frozen = &case.logits.values;
    println!(
        "GLIMMER_BF16_REDUCTION_DIAGNOSTIC {}",
        json!({
            "accepted":false,"case":case.name,"math_mode":[before,strict,after],
            "frozen_sha256":digest(frozen),"primary_sha256":digest(primary),
            "strict_sha256":digest(&ordinary.observed),"restored_sha256":digest(&restored.observed),
            "baseline":differences(frozen, primary, g::VOCAB_SIZE),
            "strict":differences(frozen, &ordinary.observed, g::VOCAB_SIZE),
            "delta":differences(primary, &ordinary.observed, g::VOCAB_SIZE),
            "strict_comparison_error":case.verify_logits(&ordinary.observed).err(),
            "tap_deltas":taps,
        })
    );
}

#[test]
fn reduction_replay_only_observes_failed_verdicts() {
    let mut attempts = 0;
    on_failure(&Ok(()), || attempts += 1);
    assert_eq!(attempts, 0);
    let primary = Err("original rejection".to_string());
    on_failure(&primary, || {
        attempts += 1;
        panic!("secondary diagnostic failure");
    });
    assert_eq!(attempts, 1);
    assert_eq!(primary, Err("original rejection".to_string()));
}

#[test]
fn reduction_evidence_binds_each_f32le_row() {
    let x = [1., -2., 0., 1.];
    let y = [1., -2., 2., 1.];
    let rows = differences(&x, &y, 2);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["changed"], 0);
    assert_eq!(
        rows[0]["expected_sha256"],
        core_llm::sha256_bytes_hex(&[0, 0, 128, 63, 0, 0, 0, 192])
    );
    assert_eq!(rows[1]["changed"], 1);
    assert_eq!(rows[1]["max_abs"], 2.);
    assert_eq!(rows[1]["worst"], 0);
}
