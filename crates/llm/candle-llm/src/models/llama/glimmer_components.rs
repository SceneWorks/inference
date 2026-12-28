//! Manual CUDA diagnostics only. Observe the actual decoder operands over
//! the ordinary cache chunks, including the one-token forced steps.
//! Scratch rows stay inside the guarded job and cannot qualify a model.
use super::glimmer_rms;
use super::{DType, Result, Tensor};
use half::{bf16, f16};
use std::{cell::RefCell, fs::OpenOptions, io::Write, path::PathBuf};

pub(crate) mod steps;

const SCHEMA_ROWS: usize = 215;
const SCHEMA_FIRST_PREDICTOR: usize = 205;
const NVFP4_LAYERS: [usize; 6] = [0, 1, 3, 13, 25, 37];
const TEXT_LAYERS: usize = 52;
const TEXT_WIDTH: usize = 6656;
const MLP_WIDTH: usize = 19968;

const WINDOW_ROWS: usize = 2367;
const WINDOW_FIRST_PREDICTOR: usize = 2360;
const WINDOW_TAIL: usize = 2304;

struct ChunkTrace {
    w8a16: bool,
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
    chunks: Option<ChunkTrace>,
    layer: Option<usize>,
    weighted: usize,
    unscaled: usize,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
    static PHYSICAL_MASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static W4A16: RefCell<Option<W4a16Trace>> = const { RefCell::new(None) };
}

const TOOL_ROWS: usize = 729;
const TOOL_FIRST: usize = 723;
const TOOL_CHUNKS: [usize; 8] = [256, 256, 212, 1, 1, 1, 1, 1];
const SHORT_ROWS: usize = 161;
const SHORT_FIRST: usize = 155;
const SHORT_CHUNKS: [usize; 6] = [156, 1, 1, 1, 1, 1];
const Q4_LAYERS: [usize; 2] = [3, 35];

#[derive(Clone, Copy)]
struct CaptureGeometry {
    total: usize,
    first: usize,
    chunks: &'static [usize],
    q4_stock: bool,
}

struct W4a16Trace {
    root: PathBuf,
    geometry: CaptureGeometry,
    layer: Option<usize>,
    rows: [usize; TEXT_LAYERS],
    chunks: [usize; TEXT_LAYERS],
}

pub(crate) fn run_w4a16(output: &std::path::Path, forward: impl Fn()) {
    use candle_layers::glimmer_int4::w4a16_proof::{self, Arm};
    for (name, arm) in [
        ("stock", Arm::Stock),
        ("f32-native-tiles", Arm::F32NativeTiles),
        ("f32-reference-tiles", Arm::F32ReferenceTiles),
    ] {
        capture_w4a16(
            output.join(name),
            CaptureGeometry {
                total: TOOL_ROWS,
                first: TOOL_FIRST,
                chunks: &TOOL_CHUNKS,
                q4_stock: false,
            },
            || w4a16_proof::run(arm, w4a16_witness, &forward),
        );
    }
}

pub(crate) fn run_w4a16_q4(output: &std::path::Path, forward: impl Fn()) {
    use candle_layers::attention::glimmer_q4_proof;
    use candle_layers::glimmer_int4::w4a16_proof::{self, Arm};
    for (name, arm, normalize) in [
        ("stock", Arm::Stock, false),
        ("projection-f32", Arm::F32NativeTiles, false),
        ("probability-before-value", Arm::Stock, true),
    ] {
        capture_w4a16(
            output.join(name),
            CaptureGeometry {
                total: SHORT_ROWS,
                first: SHORT_FIRST,
                chunks: &SHORT_CHUNKS,
                q4_stock: name == "stock",
            },
            || {
                glimmer_q4_proof::run(normalize, observe_q4_attention, record_q4_attention, || {
                    w4a16_proof::run(arm, w4a16_witness, &forward);
                });
            },
        );
    }
}

fn capture_w4a16(root: PathBuf, geometry: CaptureGeometry, forward: impl FnOnce()) {
    std::fs::create_dir(&root).unwrap();
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            W4A16.with(|slot| {
                slot.borrow_mut().take();
            });
        }
    }
    assert!(W4A16.with(|slot| slot.borrow().is_none()));
    assert!(W4A16.with(|slot| slot
        .replace(Some(W4a16Trace {
            root,
            geometry,
            layer: None,
            rows: [0; TEXT_LAYERS],
            chunks: [0; TEXT_LAYERS],
        }))
        .is_none()));
    let _reset = Reset;
    forward();
    W4A16.with(|slot| {
        let state = slot.borrow_mut().take().unwrap();
        assert!(state.layer.is_none());
        assert_eq!(state.rows, [geometry.total; TEXT_LAYERS]);
        assert_eq!(state.chunks, [geometry.chunks.len(); TEXT_LAYERS]);
    });
}

fn q4_layer(state: &W4a16Trace) -> Option<usize> {
    state.layer.filter(|&layer| {
        state.geometry.q4_stock && Q4_LAYERS.contains(&layer) && state.rows[layer] == 0
    })
}

pub(crate) fn record_q4_pack(key: &Tensor, value: &Tensor, codes: &Tensor, metadata: &Tensor) {
    steps::pack(codes, metadata);
    W4A16.with(|slot| {
        let state = slot.borrow();
        let Some(state) = state.as_ref() else {
            return;
        };
        let Some(layer) = q4_layer(state) else {
            return;
        };
        for tensor in [key, value, codes] {
            assert_eq!(tensor.dims(), [1, 2, 156, 128]);
        }
        assert_eq!(metadata.dims(), [1, 2, 156, 16]);
        assert_eq!(key.dtype(), DType::BF16);
        assert_eq!(value.dtype(), DType::BF16);
        assert_eq!(codes.dtype(), DType::U8);
        assert_eq!(metadata.dtype(), DType::F16);
        for (name, tensor, bytes) in [
            ("key", key, 2),
            ("value", value, 2),
            ("codes", codes, 1),
            ("metadata", metadata, 2),
        ] {
            save_tensor(
                state.root.join(format!("pack.{layer}.{name}")),
                tensor,
                tensor.elem_count() * bytes,
            );
        }
    });
}

fn observe_q4_attention() -> bool {
    W4A16.with(|slot| slot.borrow().as_ref().and_then(q4_layer).is_some())
}

fn record_q4_attention(tile: candle_layers::attention::glimmer_q4_proof::Tile<'_>) {
    W4A16.with(|slot| {
        let state = slot.borrow();
        let state = state.as_ref().unwrap();
        let layer = q4_layer(state).unwrap();
        for tensor in [tile.query, tile.stock, tile.candidate] {
            assert_eq!(tensor.dims(), [1, 2, 16 * 156, 128]);
        }
        for tensor in [tile.key, tile.value] {
            assert_eq!(tensor.dims(), [1, 2, 156, 128]);
        }
        for tensor in [tile.scores, tile.weights] {
            assert_eq!(tensor.dims(), [1, 2, 16 * 156, 156]);
        }
        assert_eq!(tile.mass.dims(), [1, 2, 16 * 156, 1]);
        for (name, tensor, dtype, bytes) in [
            ("query", tile.query, DType::F32, 4),
            ("key", tile.key, DType::BF16, 2),
            ("value", tile.value, DType::BF16, 2),
            ("scores", tile.scores, DType::F32, 4),
            ("weights", tile.weights, DType::F32, 4),
            ("mass", tile.mass, DType::F32, 4),
            ("stock", tile.stock, DType::F32, 4),
            ("candidate", tile.candidate, DType::F32, 4),
        ] {
            assert_eq!(tensor.dtype(), dtype);
            save_tensor(
                state.root.join(format!("attention.{layer}.{name}")),
                tensor,
                tensor.elem_count() * bytes,
            );
        }
    });
}

// Same input and exact first native output tile, on the actual first forced
// token. Preserve the original stock output, and replay that tile in FP32.
fn w4a16_witness(module: &str, first: usize, x: &Tensor, w: &Tensor, y: &Tensor) {
    let (layer, name) = match module {
        "model.language_model.layers.0.mlp.gate_proj" => (0, "gate0"),
        "model.language_model.layers.13.self_attn.q_proj" => (13, "q13"),
        _ => return,
    };
    if first != 0 {
        return;
    }
    W4A16.with(|slot| {
        let state = slot.borrow();
        let state = state.as_ref().unwrap();
        if state.geometry.total != TOOL_ROWS
            || state.layer != Some(layer)
            || state.rows[layer] != TOOL_FIRST + 1
        {
            return;
        }
        let tile = (4 * 1024 * 1024) / TEXT_WIDTH;
        assert_eq!(x.dims(), [1, TEXT_WIDTH]);
        assert_eq!(w.dims(), [tile, TEXT_WIDTH]);
        assert_eq!(y.dims(), [1, tile]);
        assert_eq!(x.dtype(), DType::BF16);
        assert_eq!(w.dtype(), DType::BF16);
        assert_eq!(y.dtype(), DType::BF16);
        let candidate = x
            .to_dtype(DType::F32)
            .unwrap()
            .matmul(&w.to_dtype(DType::F32).unwrap().t().unwrap())
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        for (key, tensor) in [
            ("input", x),
            ("weight", w),
            ("stock", y),
            ("candidate", &candidate),
        ] {
            save_tensor(
                state.root.join(format!("{name}.{key}")),
                tensor,
                tensor.elem_count() * 2,
            );
        }
    });
}

pub(crate) fn record_w4a16(logits: &[f32], taps: [usize; 5], values: &[Vec<f32>; 5]) -> bool {
    W4A16.with(|slot| {
        let state = slot.borrow();
        let Some(state) = state.as_ref() else {
            return false;
        };
        let written = |name: &str, rows: &[f32], width: usize| {
            assert_eq!(
                rows.len(),
                (state.geometry.total - state.geometry.first) * width
            );
            let bytes: Vec<u8> = rows.iter().copied().flat_map(f32::to_le_bytes).collect();
            save_bytes(state.root.join(name), &bytes, bytes.len());
        };
        written("logits.f32le", logits, core_llm::glimmer::VOCAB_SIZE);
        for (layer, rows) in taps.into_iter().zip(values) {
            written(&format!("tap{layer}.f32le"), rows, TEXT_WIDTH);
        }
        true
    })
}

// Reproduce the original masked ring geometry only inside the manual
// W8A16 diagnostic. No verifier, rollback, or ordinary serving call enters it.
pub(crate) fn with_physical_mask(forward: impl FnOnce()) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            PHYSICAL_MASK.set(false);
        }
    }
    assert!(!PHYSICAL_MASK.replace(true));
    let _reset = Reset;
    forward();
}

pub(crate) fn physical_mask() -> bool {
    PHYSICAL_MASK.get()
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
    run_chunks(output.join("schema.current"), false, forward);
}

pub(crate) fn run_w8a16(output: &std::path::Path, forward: impl FnOnce()) {
    run_chunks(output.join("window.current"), true, forward);
}

fn run_chunks(root: PathBuf, w8a16: bool, forward: impl FnOnce()) {
    run_trace(
        root,
        false,
        Some(ChunkTrace {
            w8a16,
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

fn run_trace(root: PathBuf, candidate: bool, chunks: Option<ChunkTrace>, forward: impl FnOnce()) {
    std::fs::create_dir(&root).unwrap();
    TRACE.with(|slot| {
        assert!(slot
            .replace(Some(Trace {
                root,
                candidate,
                chunks,
                layer: None,
                weighted: 0,
                unscaled: 0
            }))
            .is_none());
        forward();
        let trace = slot.take().unwrap();
        assert!(trace.layer.is_none());
        if let Some(capture) = trace.chunks {
            assert!(capture.index.is_none());
            let rows = if capture.w8a16 {
                assert_eq!(
                    capture.chunks[0],
                    [256, 256, 256, 256, 256, 256, 256, 256, 256, 57, 1, 1, 1, 1, 1, 1]
                );
                WINDOW_ROWS
            } else {
                for i in NVFP4_LAYERS {
                    assert!(capture.scalars[i].iter().all(Option::is_some));
                }
                SCHEMA_ROWS
            };
            assert_eq!(capture.rows, [rows; TEXT_LAYERS]);
            assert!(capture
                .chunks
                .iter()
                .all(|chunks| chunks == &capture.chunks[0]));
            let bytes: Vec<u8> = capture
                .chunks
                .into_iter()
                .flatten()
                .flat_map(u32::to_le_bytes)
                .collect();
            save_bytes(
                trace.root.join("chunks.u32le"),
                &bytes,
                TEXT_LAYERS * rows * 4,
            );
        }
    });
}

pub(crate) fn active() -> bool {
    TRACE.with(|slot| slot.borrow().is_some())
}

/// Whether a capture records, or counts, the separate steps of Q and K.
pub(super) fn separate_qk() -> bool {
    #[cfg(feature = "cuda")]
    if super::glimmer_training::forward::capturing() {
        return true;
    }
    active() || steps::capturing() || crate::glimmer_parity::components::capturing()
}

pub(super) fn start(index: usize) {
    crate::glimmer_parity::components::start_layer(index);
    steps::start(index);
    W4A16.with(|slot| {
        if let Some(state) = &mut *slot.borrow_mut() {
            assert!(index < TEXT_LAYERS && state.layer.replace(index).is_none());
        }
    });
    TRACE.with(|slot| {
        if let Some(trace) = &mut *slot.borrow_mut() {
            trace.layer = if let Some(capture) = &mut trace.chunks {
                assert!(index < TEXT_LAYERS && capture.index.replace(index).is_none());
                capture.packed_calls = 0;
                capture.packed_rows = [0; 3];
                let selected = if capture.w8a16 {
                    if witness_chunk(capture, index) {
                        candle_layers::glimmer_q8::w8a16_witness(Some(capture_w8a16));
                    }
                    index < 2
                } else {
                    NVFP4_LAYERS.contains(&index)
                };
                #[cfg(feature = "cuda")]
                if selected && !capture.w8a16 {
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
    crate::glimmer_parity::components::end_layer();
    steps::end();
    W4A16.with(|slot| {
        if let Some(state) = &mut *slot.borrow_mut() {
            let layer = state.layer.take().unwrap();
            let output = output.reshape(((), TEXT_WIDTH)).unwrap();
            let chunk = output.dim(0).unwrap();
            assert_eq!(chunk, state.geometry.chunks[state.chunks[layer]]);
            let old = state.rows[layer];
            let new = old + chunk;
            assert!(new <= state.geometry.total);
            state.rows[layer] = new;
            state.chunks[layer] += 1;
            let start = old.max(state.geometry.first);
            if start < new {
                let predictors = output.narrow(0, start - old, new - start).unwrap();
                save_tensor(
                    state.root.join(format!("predictor.{layer}")),
                    &predictors,
                    (state.geometry.total - state.geometry.first) * TEXT_WIDTH * 2,
                );
            }
        }
    });
    TRACE.with(|slot| {
        if let Some(trace) = &mut *slot.borrow_mut() {
            if let Some(layer) = trace.layer.take() {
                assert_eq!((trace.weighted, trace.unscaled), (4, 2));
                if let Some(capture) = &trace.chunks {
                    assert_eq!(capture.index, Some(layer));
                    if capture.w8a16 {
                        if witness_chunk(capture, layer) {
                            candle_layers::glimmer_q8::w8a16_witness(None);
                            assert_eq!(capture.packed_calls, 2);
                        }
                    } else {
                        assert_eq!(capture.packed_calls, 3);
                        assert_eq!(capture.packed_rows, [output.elem_count() / TEXT_WIDTH; 3]);
                        #[cfg(feature = "cuda")]
                        candle_quant_kernels::cublaslt::modelopt_static_witness(None);
                    }
                }
            }
            if let Some(capture) = &mut trace.chunks {
                let i = capture.index.take().unwrap();
                let output = output.reshape(((), TEXT_WIDTH)).unwrap();
                let old = capture.rows[i];
                let chunk = output.dim(0).unwrap();
                let new = old + chunk;
                let (rows, first) = if capture.w8a16 {
                    (WINDOW_ROWS, WINDOW_FIRST_PREDICTOR)
                } else {
                    (SCHEMA_ROWS, SCHEMA_FIRST_PREDICTOR)
                };
                assert!(chunk > 0 && new <= rows);
                capture.rows[i] = new;
                capture.chunks[i].push(chunk as u32);
                let start = old.max(first);
                if start < new {
                    let predictors = output.narrow(0, start - old, new - start).unwrap();
                    save_tensor(
                        trace.root.join(format!("predictor.{i}")),
                        &predictors,
                        (rows - first) * TEXT_WIDTH * 2,
                    );
                }
            }
        }
    });
}

fn witness_chunk(capture: &ChunkTrace, index: usize) -> bool {
    index == 0 && (capture.rows[index] == 0 || capture.rows[index] >= WINDOW_TAIL)
}

// Keep the FP32 output of the first and last prefill calls and the forced
// singletons. Files follow actual tile order, not a synthetic row-major GEMM.
fn capture_w8a16(matrix: &candle_core::quantized::QTensor, first: usize, y: &Tensor) {
    use sha2::{Digest, Sha256};
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let trace = slot.as_mut().unwrap();
        let capture = trace.chunks.as_mut().unwrap();
        assert!(capture.w8a16 && capture.index == Some(0));
        let call = capture.packed_calls;
        let name = ["mlp_gate", "up"][call];
        let start = capture.rows[0];
        let (rows, width) = y.dims2().unwrap();
        assert_eq!(y.dtype(), DType::F32);
        assert!(matrix.device().is_cuda());
        assert_eq!(matrix.dtype(), candle_core::quantized::GgmlDType::Q8_0);
        assert_eq!(matrix.shape().dims(), &[MLP_WIDTH, TEXT_WIDTH]);
        if width == MLP_WIDTH {
            assert!(start > WINDOW_FIRST_PREDICTOR && first == 0 && rows == 1);
            save_tensor(
                trace.root.join(format!("{name}.gemv")),
                y,
                6 * MLP_WIDTH * 4,
            );
            return;
        }
        assert_eq!(
            rows,
            match start {
                0 => 256,
                WINDOW_TAIL => 57,
                _ => 1,
            }
        );
        assert_eq!(first, capture.packed_rows[call]);
        assert_eq!(width, 1024.min(MLP_WIDTH - first));
        if start == 0 {
            let tile = matrix.narrow_rows(first, width).unwrap();
            let raw = tile.data().unwrap();
            assert_eq!(raw.len(), width * TEXT_WIDTH / 32 * 34);
            save_bytes(
                trace.root.join(format!("{name}.sha256")),
                &Sha256::digest(raw.as_ref()),
                20 * 32,
            );
        }
        save_tensor(
            trace.root.join(format!("{name}.tiles")),
            y,
            (256 + WINDOW_ROWS - WINDOW_TAIL) * MLP_WIDTH * 4,
        );
        capture.packed_rows[call] += width;
        if capture.packed_rows[call] == MLP_WIDTH {
            capture.packed_calls += 1;
        }
    });
}

pub(crate) fn capture_logits(rows: &[f32]) {
    TRACE.with(|slot| {
        let slot = slot.borrow();
        let Some(trace) = slot
            .as_ref()
            .filter(|t| t.chunks.as_ref().is_some_and(|c| c.w8a16))
        else {
            return;
        };
        assert_eq!(
            rows.len(),
            (WINDOW_ROWS - WINDOW_FIRST_PREDICTOR) * core_llm::glimmer::VOCAB_SIZE
        );
        let bytes: Vec<u8> = rows.iter().copied().flat_map(f32::to_le_bytes).collect();
        save_bytes(trace.root.join("logits.f32le"), &bytes, bytes.len());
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
        let nvfp4 = trace.chunks.as_mut().unwrap();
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
    let cap = if let Some(capture) = &trace.chunks {
        let width = match key {
            "q" | "q_norm" | "q_rope" | "attention" | "gate" | "o_in" => 4096,
            "k" | "v" | "k_norm" | "k_rope" => 256,
            "mlp_gate" | "up" | "down_in" => MLP_WIDTH,
            "input" | "norm" | "o" | "post_attn" | "residual" | "pre_ff" | "down" | "post_ff"
            | "tap" => TEXT_WIDTH,
            other => panic!("unexpected decoder component {other}"),
        };
        assert_eq!(t.dtype(), DType::BF16);
        assert_eq!(t.elem_count() % width, 0);
        let rows = if capture.w8a16 {
            WINDOW_ROWS
        } else {
            SCHEMA_ROWS
        };
        rows * width * 2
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
        DType::F32 => flat
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        DType::F16 => flat
            .to_vec1::<f16>()
            .unwrap()
            .into_iter()
            .flat_map(f16::to_le_bytes)
            .collect(),
        DType::U8 => flat.to_vec1::<u8>().unwrap(),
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

pub(super) fn observe(rows: &[(&'static str, &Tensor)]) {
    crate::glimmer_parity::components::observe(rows);
    steps::observe(rows);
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
            let y = glimmer_rms::apply(x, weight, eps)?;
            crate::glimmer_parity::components::weighted(x, &y);
            steps::weighted(x, &y);
            return Ok(y);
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
        if output == "norm" && trace.chunks.is_none() {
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
            let y = glimmer_rms::apply(x, scale, eps)?;
            crate::glimmer_parity::components::unscaled(x, &y);
            steps::unscaled(x, &y);
            return Ok(y);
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

/// Production attention over prescribed BF16 rows `[1, heads, rows, head_dim]`, for the probe of
/// `nvfp4_lora_layers_v1.md`. A `windowed` probe runs in the first local layer, any other in the
/// first global one. `prompt` selects the prompt path instead of the one-token kernel.
pub(crate) fn probe_attention(
    model: &super::CausalLm,
    [q, k, v]: [&Tensor; 3],
    windowed: bool,
    prompt: bool,
) -> super::Result<Tensor> {
    let layer = &model.stack.resident_layers().unwrap()[if windowed { 0 } else { 3 }];
    let super::Attention::Gqa(a) = &layer.attn else {
        panic!("expected resident Glimmer attention")
    };
    assert_eq!(a.sliding_window.is_some(), windowed);
    if prompt {
        let _prefill = crate::primitives::prefill_scope(true);
        let (mask, narrowing) = (super::AttnMask::Causal, super::MaskNarrowing::Causal);
        return a.attend_glimmer_dense(q, k, v, mask, narrowing, model.glimmer_mode());
    }
    let (rows, keys) = (q.dim(2)?, k.dim(2)?);
    let starts = super::glimmer_attention_starts(keys - rows, rows, q.device())?;
    a.attend_glimmer_fixed(
        q,
        &super::StoredKv::whole(k, v)?,
        keys - rows,
        &starts,
        None,
    )
}

/// Reuse the actual resident projections with the stock layer-zero operands.
/// Keep the original [batch, sequence, width] layout, including K/V dispatch.
pub(crate) fn replay_window_projections(
    model: &super::CausalLm,
    root: &std::path::Path,
    arm: &str,
) {
    use super::{Attention, Ffn, GateUp, QkvWeights};
    use std::io::{Read, Seek, SeekFrom};
    const N: usize = WINDOW_FIRST_PREDICTOR + 1 - WINDOW_TAIL;
    let input = |name: &str, width: usize| {
        let mut file = std::fs::File::open(root.join(format!("window.current/0.{name}"))).unwrap();
        file.seek(SeekFrom::Start((WINDOW_TAIL * width * 2) as u64))
            .unwrap();
        let mut bytes = vec![0u8; N * width * 2];
        file.read_exact(&mut bytes).unwrap();
        Tensor::from_raw_buffer(&bytes, DType::BF16, &[1, N, width], model.device()).unwrap()
    };
    let write = |name: &str, y: Tensor| {
        assert_eq!(y.dtype(), DType::BF16);
        assert_eq!(y.dims()[..2], [1, N]);
        save_tensor(
            root.join(format!("{arm}.{name}.bf16")),
            &y,
            N * MLP_WIDTH * 2,
        );
    };
    let layer = &model.stack.resident_layers().unwrap()[0];
    let (Attention::Gqa(a), Ffn::Dense(mlp)) = (&layer.attn, &layer.ffn) else {
        panic!("expected resident Glimmer decoder")
    };
    let (QkvWeights::Separate(q, Some(kv)), GateUp::Separate(gate, up)) = (&a.qkv, &mlp.gate_up)
    else {
        panic!("expected separate Glimmer projections")
    };
    let x = input("norm", TEXT_WIDTH);
    let (k, v) = a.kv_forward(kv, &x).unwrap();
    write("k", k);
    write("v", v);
    write("q", a.proj_forward(q, &x).unwrap());
    write(
        "gate",
        a.proj_forward(a.glimmer_gate.as_ref().unwrap(), &x)
            .unwrap(),
    );
    write("o", a.proj_forward(&a.o, &input("o_in", 4096)).unwrap());

    thread_local! {
        static TILES: RefCell<Vec<Tensor>> = const { RefCell::new(Vec::new()) };
    }
    let x = input("pre_ff", TEXT_WIDTH);
    for (name, projection) in [("mlp_gate", gate), ("up", up)] {
        candle_layers::glimmer_q8::w8a16_witness(Some(|_, first, part| {
            TILES.with_borrow_mut(|tiles| {
                assert_eq!(first, tiles.len() * 1024);
                assert_eq!(part.dtype(), DType::F32);
                assert_eq!(part.dims(), &[N, 1024.min(MLP_WIDTH - first)]);
                tiles.push(part.clone());
            });
        }));
        let y = mlp.proj_forward(projection, &x).unwrap();
        candle_layers::glimmer_q8::w8a16_witness(None);
        write(name, y);
        let tiles = TILES.take();
        assert_eq!(tiles.len(), 20);
        let f32 = Tensor::cat(&tiles, 1).unwrap();
        save_tensor(
            root.join(format!("{arm}.{name}.f32")),
            &f32,
            N * MLP_WIDTH * 4,
        );
    }
    write(
        "down",
        mlp.proj_forward(&mlp.down, &input("down_in", MLP_WIDTH))
            .unwrap(),
    );
}
