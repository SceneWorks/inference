//! Manual CUDA diagnostics only. Observe the actual decoder operands over
//! the ordinary cache chunks, including the one-token forced steps.
//! Scratch rows stay inside the guarded job and cannot qualify a model.
use super::glimmer_rms;
use super::{DType, Result, Tensor};
use half::{bf16, f16};
use std::{cell::RefCell, fs::OpenOptions, io::Write, path::PathBuf};

const SCHEMA_ROWS: usize = 215;
const SCHEMA_FIRST_PREDICTOR: usize = 205;
const NVFP4_LAYERS: [usize; 6] = [0, 1, 3, 13, 25, 37];
const TEXT_LAYERS: usize = 52;
const TEXT_WIDTH: usize = 6656;
const MLP_WIDTH: usize = 19968;

struct Nvfp4Trace {
    index: Option<usize>,
    rows: [usize; TEXT_LAYERS],
    chunks: [Vec<u32>; TEXT_LAYERS],
    packed_rows: [usize; 3],
    packed_calls: usize,
    scalars: [[Option<[u32; 2]>; 3]; TEXT_LAYERS],
}

struct Trace {
    root: PathBuf,
    candidate: bool,
    nvfp4: Option<Nvfp4Trace>,
    layer: Option<usize>,
    weighted: usize,
    unscaled: usize,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) fn run(output: &std::path::Path, name: &str, candidate: bool, forward: impl FnOnce()) {
    assert!(matches!(name, "short" | "tool" | "image"));
    let arm = if candidate { "rsqrt" } else { "current" };
    run_trace(
        output.join(format!("{name}.{arm}")),
        candidate,
        None,
        forward,
    );
}

pub(crate) fn run_nvfp4(output: &std::path::Path, forward: impl FnOnce()) {
    run_trace(
        output.join("schema.current"),
        false,
        Some(Nvfp4Trace {
            index: None,
            rows: [0; TEXT_LAYERS],
            chunks: std::array::from_fn(|_| Vec::new()),
            packed_rows: [0; 3],
            packed_calls: 0,
            scalars: [[None; 3]; TEXT_LAYERS],
        }),
        forward,
    );
}

fn run_trace(root: PathBuf, candidate: bool, nvfp4: Option<Nvfp4Trace>, forward: impl FnOnce()) {
    std::fs::create_dir(&root).unwrap();
    TRACE.with(|slot| {
        assert!(slot
            .replace(Some(Trace {
                root,
                candidate,
                nvfp4,
                layer: None,
                weighted: 0,
                unscaled: 0
            }))
            .is_none());
        forward();
        let trace = slot.take().unwrap();
        assert!(trace.layer.is_none());
        if let Some(nvfp4) = trace.nvfp4 {
            assert!(nvfp4.index.is_none());
            assert_eq!(nvfp4.rows, [SCHEMA_ROWS; TEXT_LAYERS]);
            for i in NVFP4_LAYERS {
                assert!(nvfp4.scalars[i].iter().all(Option::is_some));
            }
            assert!(nvfp4.chunks.iter().all(|chunks| chunks == &nvfp4.chunks[0]));
            let bytes: Vec<u8> = nvfp4
                .chunks
                .into_iter()
                .flatten()
                .flat_map(u32::to_le_bytes)
                .collect();
            save_bytes(
                trace.root.join("chunks.u32le"),
                &bytes,
                TEXT_LAYERS * SCHEMA_ROWS * 4,
            );
        }
    });
}

pub(crate) fn active() -> bool {
    TRACE.with(|slot| slot.borrow().is_some())
}

pub(super) fn start(index: usize) {
    TRACE.with(|slot| {
        if let Some(trace) = &mut *slot.borrow_mut() {
            trace.layer = if let Some(nvfp4) = &mut trace.nvfp4 {
                assert!(index < TEXT_LAYERS && nvfp4.index.replace(index).is_none());
                nvfp4.packed_calls = 0;
                nvfp4.packed_rows = [0; 3];
                let selected = NVFP4_LAYERS.contains(&index);
                #[cfg(feature = "cuda")]
                if selected {
                    candle_quant_kernels::cublaslt::modelopt_static_witness(Some(capture_pack));
                }
                selected.then_some(index)
            } else {
                (index < 2).then_some(index)
            };
            trace.weighted = 0;
            trace.unscaled = 0;
        }
    });
}

pub(super) fn end(output: &Tensor) {
    observe(&[("tap", output)]);
    TRACE.with(|slot| {
        if let Some(trace) = &mut *slot.borrow_mut() {
            if let Some(layer) = trace.layer.take() {
                assert_eq!((trace.weighted, trace.unscaled), (4, 2));
                if let Some(nvfp4) = &trace.nvfp4 {
                    assert_eq!(nvfp4.index, Some(layer));
                    assert_eq!(nvfp4.packed_calls, 3);
                    assert_eq!(nvfp4.packed_rows, [output.elem_count() / TEXT_WIDTH; 3]);
                    #[cfg(feature = "cuda")]
                    candle_quant_kernels::cublaslt::modelopt_static_witness(None);
                }
            }
            if let Some(nvfp4) = &mut trace.nvfp4 {
                let i = nvfp4.index.take().unwrap();
                let output = output.reshape(((), TEXT_WIDTH)).unwrap();
                let old = nvfp4.rows[i];
                let chunk = output.dim(0).unwrap();
                let new = old + chunk;
                assert!(chunk > 0 && new <= SCHEMA_ROWS);
                nvfp4.rows[i] = new;
                nvfp4.chunks[i].push(chunk as u32);
                let start = old.max(SCHEMA_FIRST_PREDICTOR);
                if start < new {
                    let predictors = output.narrow(0, start - old, new - start).unwrap();
                    save_tensor(
                        trace.root.join(format!("predictor.{i}")),
                        &predictors,
                        (SCHEMA_ROWS - SCHEMA_FIRST_PREDICTOR) * TEXT_WIDTH * 2,
                    );
                }
            }
        }
    });
}

#[cfg(feature = "cuda")]
fn capture_pack(
    m: usize,
    k: usize,
    n: usize,
    input: f32,
    global: f32,
    codes: &[u8],
    scales: &[u8],
) -> candle_core::Result<()> {
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let trace = slot.as_mut().unwrap();
        let layer = trace.layer.unwrap();
        let nvfp4 = trace.nvfp4.as_mut().unwrap();
        assert_eq!(nvfp4.index, Some(layer));
        let call = nvfp4.packed_calls;
        let (name, want_k, want_n) = [
            ("mlp_gate", TEXT_WIDTH, MLP_WIDTH),
            ("up", TEXT_WIDTH, MLP_WIDTH),
            ("down", MLP_WIDTH, TEXT_WIDTH),
        ][call];
        assert_eq!((k, n), (want_k, want_n));
        assert!(m > 0 && m <= SCHEMA_ROWS);
        assert_eq!(codes.len(), m * k / 2);
        assert_eq!(scales.len(), m * k / 16);
        nvfp4.packed_calls += 1;
        nvfp4.packed_rows[call] = m;
        let bits = [input.to_bits(), global.to_bits()];
        let stem = format!("{layer}.{name}");
        if let Some(previous) = nvfp4.scalars[layer][call] {
            assert_eq!(previous, bits);
        } else {
            nvfp4.scalars[layer][call] = Some(bits);
            let bytes: Vec<u8> = bits.into_iter().flat_map(u32::to_le_bytes).collect();
            save_bytes(trace.root.join(format!("{stem}.globals")), &bytes, 8);
        }
        save_bytes(
            trace.root.join(format!("{stem}.codes")),
            codes,
            SCHEMA_ROWS * k / 2,
        );
        save_bytes(
            trace.root.join(format!("{stem}.scales")),
            scales,
            SCHEMA_ROWS * k / 16,
        );
        Ok(())
    })
}

fn save(trace: &Trace, key: &str, t: &Tensor) {
    let Some(layer) = trace.layer else { return };
    let cap = if trace.nvfp4.is_some() {
        let width = match key {
            "q" | "q_norm" | "q_rope" | "attention" | "gate" | "o_in" => 4096,
            "k" | "v" | "k_norm" | "k_rope" => 256,
            "mlp_gate" | "up" | "down_in" => MLP_WIDTH,
            "input" | "norm" | "o" | "post_attn" | "residual" | "pre_ff" | "down" | "post_ff"
            | "tap" => TEXT_WIDTH,
            other => panic!("unexpected NVFP4 component {other}"),
        };
        assert_eq!(t.dtype(), DType::BF16);
        assert_eq!(t.elem_count() % width, 0);
        SCHEMA_ROWS * width * 2
    } else {
        729 * MLP_WIDTH * 2
    };
    save_tensor(trace.root.join(format!("{layer}.{key}")), t, cap);
}

fn save_tensor(path: PathBuf, t: &Tensor, cap: usize) {
    assert!(t.device().is_cuda());
    let flat = t.flatten_all().unwrap();
    let bytes: Vec<u8> = match t.dtype() {
        DType::BF16 => flat
            .to_vec1::<bf16>()
            .unwrap()
            .into_iter()
            .flat_map(bf16::to_le_bytes)
            .collect(),
        DType::F16 => flat
            .to_vec1::<f16>()
            .unwrap()
            .into_iter()
            .flat_map(f16::to_le_bytes)
            .collect(),
        other => panic!("unexpected capture dtype {other:?}"),
    };
    save_bytes(path, &bytes, cap);
}

fn save_bytes(path: PathBuf, bytes: &[u8], cap: usize) {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap();
    assert!(file.metadata().unwrap().len() + bytes.len() as u64 <= cap as u64);
    file.write_all(bytes).unwrap();
}

pub(super) fn observe(rows: &[(&str, &Tensor)]) {
    TRACE.with(|slot| {
        if let Some(trace) = &*slot.borrow() {
            for (key, t) in rows {
                save(trace, key, t);
            }
        }
    });
}

// The candidate uses the existing CUDA f32 rsqrtf reduction. Keep the
// complete FP32 offset weight until rounding the normalized result.
pub(super) fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(trace) = slot.as_mut().filter(|t| t.layer.is_some()) else {
            return glimmer_rms::apply(x, weight, eps);
        };
        let (input, output) = [
            ("input", "norm"),
            ("o", "post_attn"),
            ("residual", "pre_ff"),
            ("down", "post_ff"),
        ][trace.weighted];
        trace.weighted += 1;
        let y = if trace.candidate {
            candle_layers::norm::rms_norm_f32(x, weight, eps)?
        } else {
            glimmer_rms::apply(x, weight, eps)?
        };
        save(trace, input, x);
        save(trace, output, &y);
        if output == "norm" && trace.nvfp4.is_none() {
            let (codes, scale) = candle_layers::glimmer_int4::activation_witness(&y)?;
            save(trace, "codes", &codes.to_dtype(DType::BF16)?);
            save(trace, "scale", &scale);
        }
        Ok(y)
    })
}

pub(super) fn rms_norm_unscaled(x: &Tensor, scale: &Tensor, eps: f64) -> Result<Tensor> {
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(trace) = slot.as_mut() else {
            return glimmer_rms::apply(x, scale, eps);
        };
        let dim = x.dim(candle_core::D::Minus1)?;
        // Embedding normalization precedes the stack. Vision keeps the
        // existing implementation in both arms to isolate text changes.
        let y = if trace.candidate
            && (trace.layer.is_some() || dim == core_llm::glimmer::HIDDEN_SIZE)
        {
            let unit = Tensor::ones(dim, DType::F32, x.device())?;
            candle_layers::norm::rms_norm_f32(x, &unit, eps)?
        } else {
            glimmer_rms::apply(x, scale, eps)?
        };
        if trace.layer.is_some() {
            let (input, output) = [("q", "q_norm"), ("k", "k_norm")][trace.unscaled];
            trace.unscaled += 1;
            save(trace, input, x);
            save(trace, output, &y);
        }
        Ok(y)
    })
}
