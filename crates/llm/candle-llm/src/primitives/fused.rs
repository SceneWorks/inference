//! Fused-primitive policy and telemetry (epic sc-24128, story sc-24137).
//!
//! Moved to [`candle_layers::fused`] (`SW-6957` / `SW-F335`) and re-exported here so all internal
//! decoders and external consumers remain 100% compatible.

#[cfg(not(feature = "cuda"))]
pub use candle_layers::fused::note_not_attempted;
#[cfg(feature = "cuda")]
pub use candle_layers::fused::{attempt, outcome, try_fused};
pub use candle_layers::fused::{
    fused_kernels_enabled, fused_policy_guard, fused_tally, note_fused, note_reference,
    set_fused_kernels, FusedPolicyGuard, FusedTally, FUSED_KERNELS_ENV, REASON_CUDA_FEATURE_OFF,
    REASON_DISABLED,
};

/// `leaf`'s outputs have the same bits with the fused kernels on, which serve all of it, and off.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn assert_fused_is_the_chain(
    what: &str,
    leaf: impl Fn() -> crate::error::Result<Vec<candle_core::Tensor>>,
) {
    use candle_core::DType;
    let bits = |enabled: bool| {
        let _guard = fused_policy_guard(Some(enabled));
        let start = fused_tally();
        let outputs = leaf().unwrap();
        let tally = fused_tally().since(&start);
        let route = if enabled { "fused" } else { "reference" };
        assert_eq!(tally.label(), route, "{what}: {tally:?}");
        let bits = |t: &candle_core::Tensor| -> Vec<u32> {
            let t = t.flatten_all().unwrap();
            match t.dtype() {
                DType::U32 => t.to_vec1().unwrap(),
                // Widening is exact, so it tells every two values apart.
                _ => {
                    let t = t.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap();
                    t.into_iter().map(f32::to_bits).collect()
                }
            }
        };
        outputs
            .iter()
            .map(|t| (t.dims().to_vec(), t.dtype(), bits(t)))
            .collect::<Vec<_>>()
    };
    let (fused, chain) = (bits(true), bits(false));
    assert_eq!(fused.len(), chain.len(), "{what}");
    for (i, (fused, chain)) in fused.iter().zip(&chain).enumerate() {
        assert_eq!(
            (&fused.0, fused.1),
            (&chain.0, chain.1),
            "{what}, output {i}"
        );
        let differ = fused.2.iter().zip(&chain.2).filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "{what}, output {i}, of {}", chain.2.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tally_deltas_and_labels() {
        let start = fused_tally();
        assert_eq!(fused_tally().since(&start).label(), "none");
        note_fused();
        assert_eq!(fused_tally().since(&start).label(), "fused");
        note_reference("shape");
        let d = fused_tally().since(&start);
        assert_eq!(d.fused, 1);
        assert_eq!(d.reference, 1);
        assert_eq!(d.reference_reason, Some("shape"));
        assert_eq!(d.label(), "mixed");
        let later = fused_tally();
        note_reference("dtype");
        let d = fused_tally().since(&later);
        assert_eq!(
            d,
            FusedTally {
                fused: 0,
                reference: 1,
                reference_reason: Some("dtype")
            }
        );
        assert_eq!(d.label(), "reference");
        // A window with no reference run carries no reason even though the thread has one.
        let now = fused_tally();
        note_fused();
        assert_eq!(fused_tally().since(&now).reference_reason, None);
    }

    #[test]
    fn tally_is_per_thread() {
        let before = fused_tally();
        note_fused();
        let other = std::thread::spawn(|| {
            let start = fused_tally();
            note_reference("x");
            fused_tally().since(&start)
        })
        .join()
        .unwrap();
        assert_eq!(other.reference, 1);
        assert_eq!(fused_tally().since(&before).reference, 0);
    }

    #[test]
    fn runtime_override_beats_the_environment_and_can_be_cleared() {
        let _policy = fused_policy_guard(None);
        let from_env = fused_kernels_enabled();
        set_fused_kernels(Some(false));
        assert!(!fused_kernels_enabled());
        set_fused_kernels(Some(true));
        assert!(fused_kernels_enabled());
        set_fused_kernels(None);
        assert_eq!(fused_kernels_enabled(), from_env);
    }

    #[test]
    fn the_policy_guard_restores_the_switch_it_found() {
        // Every other policy change in this binary happens under a guard that restores, so the
        // value seen at each lock acquisition is the one the previous guard restored.
        let before = fused_policy_guard(None).found();
        {
            let _held = fused_policy_guard(Some(true));
            assert!(fused_kernels_enabled());
            set_fused_kernels(Some(false));
            assert!(!fused_kernels_enabled());
        }
        let after = fused_policy_guard(None);
        assert_eq!(
            after.found(),
            before,
            "dropping the guard restores the switch"
        );
    }

    #[test]
    fn reference_reason_names_the_switch_or_the_build() {
        let _policy = fused_policy_guard(Some(false));
        let start = fused_tally();
        #[cfg(feature = "cuda")]
        {
            assert!(!try_fused());
            let d = fused_tally().since(&start);
            assert_eq!(d.reference, 1);
            assert_eq!(d.reference_reason, Some(REASON_DISABLED));
        }
        #[cfg(not(feature = "cuda"))]
        {
            note_not_attempted();
            let d = fused_tally().since(&start);
            assert_eq!(d.reference, 1);
            assert_eq!(d.reference_reason, Some(REASON_CUDA_FEATURE_OFF));
        }
    }
}
