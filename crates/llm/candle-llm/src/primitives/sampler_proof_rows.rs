//! Record the actual row at the greedy draw boundary only inside a scoped device proof.
#![cfg(test)]
use super::{read_logits_rows, Result, Tensor};
use std::cell::RefCell;

pub(crate) struct Draw {
    pub history: Vec<i32>,
    pub logits: Vec<f32>,
    pub chosen: i32,
}

thread_local! { static DRAWS: RefCell<Option<Vec<Draw>>> = const { RefCell::new(None) }; }

pub(super) fn observe(logits: &Tensor, history: &[i32], chosen: i32) -> Result<()> {
    DRAWS.with_borrow_mut(|rows| {
        if let Some(rows) = rows {
            let row = logits.reshape((1, logits.elem_count()))?;
            rows.push(Draw {
                history: history.to_vec(),
                logits: read_logits_rows(&row)?.remove(0),
                chosen,
            });
        }
        Ok(())
    })
}

pub(crate) fn capture<T>(f: impl FnOnce() -> T) -> (T, Vec<Draw>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            DRAWS.take();
        }
    }
    assert!(DRAWS.replace(Some(Vec::new())).is_none());
    let _reset = Reset;
    let result = f();
    (result, DRAWS.take().unwrap())
}
