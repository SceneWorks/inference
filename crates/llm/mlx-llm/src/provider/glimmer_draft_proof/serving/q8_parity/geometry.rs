//! Only for the ignored paired-draft proof. Preserve one real two-row
//! target verification, its original cache append, acceptance and rollback.
use super::{delta, hash, json, values, Array, RefCell, Value};
use crate::primitives::attention::{sdpa, AttnMask};
use crate::Result;
use mlx_layers::{attention::AttentionOp, Projection};
use mlx_rs::{
    ops::{concatenate_axis, indexing::TryIndexOp, matmul, quantized_matmul},
    Dtype,
};

pub(crate) const POLICY: &str = "glimmer-draft-native-mlx-q8-geometry-cv-v1";
pub(super) const ARMS: [&str; 5] = ["packed", "dense", "projections", "attention", "all"];
const SITES: usize = 52 * 9 + 1;
struct Trial {
    packed: bool,
    dense: bool,
    attention: bool,
    stock: bool,
    focus: i32,
    paired: bool,
    pairs: usize,
    base: Option<i32>,
    sites: usize,
    adapted: usize,
    records: Vec<Value>,
}
thread_local! {static TRIAL:RefCell<Option<Trial>>=const{RefCell::new(None)};}

pub(super) fn trial<T>(arm: &str, focus: i32, paired: bool, f: impl FnOnce() -> T) -> (T, Value) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TRIAL.take();
        }
    }
    let _reset = Reset;
    assert!(arm == "stock" || ARMS.contains(&arm));
    assert!(TRIAL
        .replace(Some(Trial {
            packed: matches!(arm, "packed" | "projections" | "all"),
            dense: matches!(arm, "dense" | "projections" | "all"),
            attention: matches!(arm, "attention" | "all"),
            stock: arm == "stock",
            focus,
            paired,
            pairs: 0,
            base: None,
            sites: 0,
            adapted: 0,
            records: Vec::new(),
        }))
        .is_none());
    let result = f();
    let t = TRIAL.take().unwrap();
    assert!(t.base.is_none() && t.pairs > 0);
    assert_eq!(t.records.len(), if t.stock { 2 * SITES } else { 0 });
    (
        result,
        json!({"pairs":t.pairs,"sites":t.pairs*SITES,"adapted":t.pairs*t.adapted,"records":t.records}),
    )
}

pub(super) fn candidate() -> bool {
    TRIAL.with_borrow(|a| a.as_ref().is_some_and(|t| !t.stock))
}

pub(crate) fn active() -> bool {
    TRIAL.with_borrow(|a| a.as_ref().is_some_and(|t| t.base.is_some()))
}

/// Enter only at the real target boundary, excluding the assistant, ordinary
/// prefill, Off and the singleton COW replays.
pub(crate) fn pair<T>(base: i32, f: impl FnOnce() -> Result<T>) -> Result<T> {
    TRIAL.with_borrow_mut(|a| {
        if let Some(t) = a {
            assert!(t.base.replace(base).is_none());
            t.sites = 0;
            t.adapted = 0;
        }
    });
    let result = f()?;
    TRIAL.with_borrow_mut(|a| {
        if let Some(t) = a {
            assert_eq!(t.base.take(), Some(base));
            assert_eq!(t.sites, SITES);
            assert_eq!(t.adapted, if t.paired { 8 } else { 0 });
            t.pairs += 1;
        }
    });
    Ok(result)
}

impl Trial {
    fn observe(&self) -> bool {
        self.stock
            && self
                .base
                .is_some_and(|pos| pos == super::PROMPT as i32 || pos == self.focus)
    }

    fn record(&mut self, x: &Array, stock: &Array, serial: &Array, vector: &Array, peft: bool) {
        assert_eq!(stock.shape(), serial.shape());
        assert_eq!(stock.shape(), vector.shape());
        let serial = values(serial);
        self.records
            .push(json!({"base":self.base,"site":self.sites,"peft":peft,
            "input_sha256":hash(&values(x)),"stock":delta(&values(stock),&serial),
            "vector":delta(&values(vector),&serial)}));
    }
}

fn rows(f: impl Fn(i32) -> Result<Array>) -> Result<Array> {
    Ok(concatenate_axis(&[&f(0)?, &f(1)?], 1)?)
}

// MLX 0.32 quantized.cpp flattens contiguous X if W is rank two. Keep
// W/scales/biases as broadcast views so B=2, M=1 and each vector uses the
// single-token qmv_fast reduction in one batched dispatch.
fn packed(x: &Array, w: &Array, s: &Array, b: &Array) -> Result<Array> {
    assert_eq!(w.dtype(), Dtype::Uint32);
    let n = w.shape()[0];
    assert_eq!(w.shape(), [n, 6656 / 4]);
    assert_eq!(s.shape(), [n, 6656 / 32]);
    assert_eq!(b.shape(), s.shape());
    assert_eq!((s.dtype(), b.dtype()), (Dtype::Bfloat16, Dtype::Bfloat16));
    Ok(quantized_matmul(
        x.reshape(&[2, 1, 6656])?,
        w.expand_dims(0)?,
        s.expand_dims(0)?,
        Some(&b.expand_dims(0)?),
        true,
        32,
        8,
    )?
    .reshape(&[1, 2, n])?)
}

// As in the shared GEMV attention primitive, make the final dimension
// one. A left-hand [2,1,K] activation with a broadcast RHS can instead
// collapse back into M=2 GEMM on Metal.
fn dense(x: &Array, w: &Array) -> Result<Array> {
    assert_eq!(w.dtype(), Dtype::Bfloat16);
    let n = w.shape()[0];
    Ok(matmul(&w.expand_dims(0)?, &x.reshape(&[2, w.shape()[1], 1])?)?.reshape(&[1, 2, n])?)
}

fn projected(p: &Projection, x: &Array, use_packed: bool, use_dense: bool) -> Result<Array> {
    let y = match p {
        Projection::Dense { weight, bias: None } if use_dense => dense(x, weight)?,
        Projection::Quantized(q) if use_packed => {
            assert_eq!((q.group_size, q.bits, q.bias.is_none()), (32, 8, true));
            packed(x, &q.weight, &q.scales, &q.biases)?
        }
        Projection::Adapted(a) => {
            let base = if let Some((w, s, b, None, 32, 8)) = a.quantized_params() {
                if use_packed {
                    packed(x, w, s, b)?
                } else {
                    quantized_matmul(x, w, s, Some(b), true, 32, 8)?
                }
            } else {
                let Some((w, None)) = a.dense_weight() else {
                    panic!("wrong adapted projection")
                };
                if use_dense {
                    dense(x, w)?
                } else {
                    matmul(x, w.t())?
                }
            };
            if use_dense {
                rows(|i| {
                    Ok(a.proof_residual(
                        &x.try_index((.., i..i + 1, ..))?,
                        base.try_index((.., i..i + 1, ..))?,
                    )?)
                })?
            } else {
                a.proof_residual(x, base)?
            }
        }
        _ => p.forward(x)?,
    };
    Ok(y)
}

pub(crate) fn projection(p: &Projection, x: &Array) -> Result<Option<Array>> {
    TRIAL.with_borrow_mut(|a| {
        let Some(t) = a.as_mut().filter(|t| t.base.is_some()) else {
            return Ok(None);
        };
        // q, k, v, SDPA, attention gate, o, MLP gate, up, down. Then head.
        let (input, output, q8) = if t.sites == SITES - 1 {
            (6656, 202048, true)
        } else {
            match t.sites % 9 {
                0 | 4 => (6656, 4096, true),
                1 | 2 => (6656, 256, true),
                5 => (4096, 6656, false),
                6 | 7 => (6656, 19968, true),
                8 => (19968, 6656, false),
                _ => panic!("missing attention site"),
            }
        };
        assert_eq!(x.shape(), [1, 2, input]);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        assert_eq!(p.is_quantized(), q8);
        let peft = matches!(p, Projection::Adapted(_));
        t.adapted += usize::from(peft);
        let y = if !t.packed && !t.dense {
            p.forward(x)?
        } else {
            projected(p, x, t.packed, t.dense)?
        };
        assert_eq!(y.shape(), [1, 2, output]);
        assert_eq!(y.dtype(), Dtype::Bfloat16);
        if t.observe() {
            let serial = rows(|i| p.forward(&x.try_index((.., i..i + 1, ..))?))?;
            t.record(x, &y, &serial, &projected(p, x, true, true)?, peft);
        }
        t.sites += 1;
        Ok(Some(y))
    })
}

pub(crate) fn attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: AttnMask<'_>,
    layer: usize,
) -> Result<Option<Array>> {
    TRIAL.with_borrow_mut(|a| {
        let Some(t) = a.as_mut().filter(|t| t.base.is_some()) else {
            return Ok(None);
        };
        assert_eq!(t.sites, layer * 9 + 3);
        assert_eq!(q.shape(), [1, 32, 2, 128]);
        let base = t.base.unwrap();
        let expected = match mask {
            AttnMask::SlidingCausal { window: 2048 } if layer % 4 != 3 => base.min(2047),
            AttnMask::Causal if layer % 4 == 3 => base,
            _ => panic!("wrong Q8 verify mask"),
        };
        assert_eq!(k.shape(), [1, 2, expected + 2, 128]);
        assert_eq!(k.shape(), v.shape());
        let vector = || {
            AttentionOp::attend_llm_with_hooks(q, k, v, scale, mask.to_layers(), Some((1, 2)), None)
        };
        let y = if t.attention {
            vector()?
        } else {
            sdpa(q, k, v, scale, mask)?
        };
        if t.observe() {
            // Both frozen probes precede the local window boundary.
            assert_eq!(expected, base);
            let one = |i: i32| -> Result<Array> {
                let part = |a: &Array| a.try_index((.., .., ..base + i + 1, ..));
                sdpa(
                    &q.try_index((.., .., i..i + 1, ..))?,
                    &part(k)?,
                    &part(v)?,
                    scale,
                    mask,
                )
            };
            let serial = concatenate_axis(&[&one(0)?, &one(1)?], 2)?;
            t.record(q, &y, &serial, &vector()?, false);
            t.records.last_mut().unwrap()["kv_sha256"] =
                json!([hash(&values(k)), hash(&values(v))]);
        }
        t.sites += 1;
        Ok(Some(y))
    })
}

/// Same device and architecture string that the pinned MLX Metal dispatch
/// reads. Publish the architecture generation only, never the raw string.
pub(super) fn generation() -> u8 {
    assert!(crate::primitives::mlx_nax_available().unwrap());
    // SAFETY: the string belongs to the info object and is copied before
    // the object is freed. Both handles are released on all status paths.
    let bytes = unsafe {
        let device = mlx_sys::mlx_device_new_type(mlx_sys::mlx_device_type__MLX_GPU, 0);
        let mut info = mlx_sys::mlx_device_info_new();
        let mut s = std::ptr::null();
        let text = if mlx_sys::mlx_device_info_get(&mut info, device) == 0
            && mlx_sys::mlx_device_info_get_string(&mut s, info, c"architecture".as_ptr()) == 0
            && !s.is_null()
        {
            std::ffi::CStr::from_ptr(s).to_bytes().to_vec()
        } else {
            vec![]
        };
        mlx_sys::mlx_device_info_free(info);
        mlx_sys::mlx_device_free(device);
        text
    };
    let n = bytes.len();
    let generation = std::str::from_utf8(&bytes[n - 3..n - 1])
        .unwrap()
        .parse::<u8>()
        .unwrap();
    assert!(generation >= 17);
    generation
}
