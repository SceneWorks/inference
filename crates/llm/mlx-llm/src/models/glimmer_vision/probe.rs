//! Manual, nonqualifying W4A8 image probe. The comparison controller
//! authenticates and removes these private rows after both guards release.
use crate::error::Result;
use crate::primitives::{nn::to_f32_host, Rope};
use mlx_rs::Array;
use std::{
    cell::RefCell,
    fs::File,
    io::{BufWriter, Write},
};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Arm {
    Stock,
    Device,
    Welford,
}

struct Trace {
    arm: Arm,
    norms: u32,
    rotations: u32,
    rows: BufWriter<File>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) fn capture(arm: Arm, file: File, forward: impl FnOnce()) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TRACE.with(|t| t.take());
        }
    }
    TRACE.with_borrow_mut(|trace| {
        assert!(trace.is_none());
        *trace = Some(Trace {
            arm,
            norms: 0,
            rotations: 0,
            rows: BufWriter::new(file),
        });
    });
    let _reset = Reset;
    forward();
    let mut t = TRACE.with(|t| t.take().unwrap());
    assert_eq!(t.norms, if arm == Arm::Welford { 102 } else { 0 });
    assert_eq!(t.rotations, u32::from(arm == Arm::Device));
    t.rows.write_all(&t.norms.to_le_bytes()).unwrap();
    t.rows.write_all(&t.rotations.to_le_bytes()).unwrap();
    t.rows.flush().unwrap();
}

pub(super) fn welford() -> bool {
    TRACE.with_borrow_mut(|slot| {
        if let Some(trace) = slot.as_mut().filter(|t| t.arm == Arm::Welford) {
            trace.norms += 1;
            return true;
        }
        false
    })
}

pub(super) fn axis(host: Rope) -> Result<Rope> {
    let device = TRACE.with_borrow_mut(|slot| {
        if let Some(trace) = slot.as_mut().filter(|t| t.arm == Arm::Device) {
            trace.rotations += 1;
            return true;
        }
        false
    });
    let axis = if device {
        Rope::vision_axis_probe()?
    } else {
        host
    };
    if TRACE.with_borrow(Option::is_some) {
        assert_eq!(axis.inv_freq().len(), 24);
        record("frequencies", &Array::from_slice(axis.inv_freq(), &[24]));
    }
    Ok(axis)
}

pub(crate) fn record(name: &str, x: &Array) {
    TRACE.with_borrow_mut(|slot| {
        let Some(t) = slot else { return };
        let mut label = [0; 16];
        label[..name.len()].copy_from_slice(name.as_bytes());
        assert!(x.size() <= 2 * 6656);
        let data = to_f32_host(x).unwrap();
        assert!(data.iter().all(|v| v.is_finite()));
        t.rows.write_all(&label).unwrap();
        t.rows
            .write_all(&(data.len() as u32).to_le_bytes())
            .unwrap();
        for value in data {
            t.rows.write_all(&value.to_le_bytes()).unwrap();
        }
    })
}
