//! An optional per-layer pre-construction gate for the decoder stack (epic 16774).
//!
//! A media consumer that reuses this engine as a text tower (Iris's Qwen3-VL encoder) on a
//! memory-capped device installs a gate that checks live OS headroom BEFORE each decoder layer's
//! graph is built, and refuses with a typed error. With no gate installed — every macOS, CUDA, CPU
//! and LLM path — the stack runs exactly as before: one `None` check per layer.

use std::cell::RefCell;

use mlx_rs::Array;

type Gate = Box<dyn FnMut(usize) -> std::result::Result<(), String>>;
type AfterHook = Box<dyn FnMut(usize, &Array) -> std::result::Result<(), String>>;

thread_local! {
    static GATE: RefCell<Option<Gate>> = const { RefCell::new(None) };
    static AFTER: RefCell<Option<AfterHook>> = const { RefCell::new(None) };
}

/// Run `body` with `gate(layer_index)` called before each decoder layer is constructed on this
/// thread. A gate error stops the stack before that layer, as [`crate::Error::Unsupported`]. The
/// previous gate (if any) is restored afterwards, including on unwind.
pub fn with_layer_gate<T>(
    gate: impl FnMut(usize) -> std::result::Result<(), String> + 'static,
    body: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<Gate>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            GATE.with(|slot| *slot.borrow_mut() = previous);
        }
    }
    let previous = GATE.with(|slot| slot.borrow_mut().replace(Box::new(gate)));
    let _restore = Restore(previous);
    body()
}

/// Run `body` with BOTH `before(layer_index)` called before each decoder layer is constructed and
/// `after(layer_index, hidden)` called after each decoder layer produces its hidden state on this
/// thread. Either hook returning `Err(msg)` stops the stack as [`crate::Error::Unsupported`]. The
/// previous hooks (if any) are restored afterwards, including on unwind.
pub fn with_layer_hooks<T>(
    before: impl FnMut(usize) -> std::result::Result<(), String> + 'static,
    after: impl FnMut(usize, &Array) -> std::result::Result<(), String> + 'static,
    body: impl FnOnce() -> T,
) -> T {
    struct Restore {
        before: Option<Gate>,
        after: Option<AfterHook>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev_before = self.before.take();
            let prev_after = self.after.take();
            GATE.with(|slot| *slot.borrow_mut() = prev_before);
            AFTER.with(|slot| *slot.borrow_mut() = prev_after);
        }
    }
    let prev_before = GATE.with(|slot| slot.borrow_mut().replace(Box::new(before)));
    let prev_after = AFTER.with(|slot| slot.borrow_mut().replace(Box::new(after)));
    let _restore = Restore {
        before: prev_before,
        after: prev_after,
    };
    body()
}

/// Consult the installed gate (if any) before constructing decoder layer `index`.
pub(crate) fn before_layer(index: usize) -> crate::Result<()> {
    let Some(mut gate) = GATE.with(|slot| slot.borrow_mut().take()) else {
        return Ok(());
    };
    let result = gate(index);
    GATE.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(gate);
        }
    });
    result.map_err(crate::Error::Unsupported)
}

/// Whether an after-layer hook is currently installed on this thread.
pub(crate) fn has_after_layer() -> bool {
    AFTER.with(|slot| slot.borrow().is_some())
}

/// Run the installed after-layer hook (if any) after decoder layer `index` completes.
pub(crate) fn after_layer(index: usize, hidden: &Array) -> crate::Result<()> {
    let Some(mut hook) = AFTER.with(|slot| slot.borrow_mut().take()) else {
        return Ok(());
    };
    let result = hook(index, hidden);
    AFTER.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(hook);
        }
    });
    result.map_err(crate::Error::Unsupported)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    #[test]
    fn no_gate_is_a_pass_through_and_a_gate_refuses_before_its_layer() {
        assert!(before_layer(0).is_ok());
        let seen = Rc::new(Cell::new(0usize));
        let sink = seen.clone();
        let refused = with_layer_gate(
            move |i| {
                sink.set(sink.get() + 1);
                if i == 2 {
                    Err("layer 2 refused".into())
                } else {
                    Ok(())
                }
            },
            || (0..5).map(before_layer).position(|r| r.is_err()),
        );
        assert_eq!(refused, Some(2));
        assert_eq!(
            seen.get(),
            3,
            "the gate stops the walk at the refused layer"
        );
        assert!(
            before_layer(0).is_ok(),
            "the gate is removed after its body"
        );
    }

    #[test]
    fn layer_hooks_pair_before_and_after_and_restore_on_exit() {
        assert!(!has_after_layer());
        let events = Rc::new(RefCell::new(Vec::<(&'static str, usize)>::new()));
        let eb = events.clone();
        let ea = events.clone();
        let dummy = Array::from_slice(&[0.0f32], &[1]);
        let err = with_layer_hooks(
            move |i| {
                eb.borrow_mut().push(("before", i));
                if i == 2 {
                    Err("layer 2 refused".into())
                } else {
                    Ok(())
                }
            },
            move |i, _arr| {
                ea.borrow_mut().push(("after", i));
                Ok(())
            },
            || -> crate::Result<()> {
                assert!(has_after_layer());
                for i in 0..4 {
                    before_layer(i)?;
                    after_layer(i, &dummy)?;
                }
                Ok(())
            },
        );
        assert!(matches!(err, Err(crate::Error::Unsupported(msg)) if msg == "layer 2 refused"));
        assert_eq!(
            *events.borrow(),
            vec![
                ("before", 0),
                ("after", 0),
                ("before", 1),
                ("after", 1),
                ("before", 2),
            ]
        );
        assert!(!has_after_layer());
        assert!(before_layer(0).is_ok());
    }
}
