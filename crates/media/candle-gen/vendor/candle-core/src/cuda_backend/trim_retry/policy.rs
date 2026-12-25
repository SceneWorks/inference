//! When an allocation is tried again, without any driver call.

/// Allocate, and once more if the first try ran out of memory and `trim` gave some back. Returns
/// the last result, and whether there was a second try.
pub(super) fn allocate<T, E>(
    mut allocation: impl FnMut() -> Result<T, E>,
    out_of_memory: impl FnOnce(&E) -> bool,
    trim: impl FnOnce() -> bool,
) -> (Result<T, E>, bool) {
    match allocation() {
        Err(error) if out_of_memory(&error) && trim() => (allocation(), true),
        result => (result, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The calls of an allocation whose tries end as `tries`, when a trim gives back `freed`.
    fn calls(
        tries: &[Result<u8, &'static str>],
        freed: bool,
    ) -> (Vec<&'static str>, Result<u8, &'static str>, bool) {
        let calls = std::cell::RefCell::new(Vec::new());
        let mut tries = tries.iter();
        let allocation = || {
            calls.borrow_mut().push("allocate");
            *tries.next().expect("no further try")
        };
        let trim = || {
            calls.borrow_mut().push("trim");
            freed
        };
        let (result, retried) = allocate(allocation, |e| *e == "memory", trim);
        (calls.into_inner(), result, retried)
    }

    #[test]
    fn an_allocation_is_tried_again_only_after_a_trim_that_gave_memory_back() {
        let twice = vec!["allocate", "trim", "allocate"];
        assert_eq!(calls(&[Ok(1)], true), (vec!["allocate"], Ok(1), false));
        assert_eq!(
            calls(&[Err("memory"), Ok(2)], true),
            (twice.clone(), Ok(2), true)
        );
        assert_eq!(
            calls(&[Err("memory"), Err("memory")], true),
            (twice, Err("memory"), true)
        );
        assert_eq!(
            calls(&[Err("memory")], false),
            (vec!["allocate", "trim"], Err("memory"), false)
        );
        // Any other failure is final.
        assert_eq!(
            calls(&[Err("device")], true),
            (vec!["allocate"], Err("device"), false)
        );
    }
}
