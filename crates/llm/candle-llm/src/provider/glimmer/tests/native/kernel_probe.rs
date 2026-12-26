//! Nonqualifying kernel probe (SW-7682). It asks which way of verifying a
//! four-row block keeps the exact bits of one-row decoding, and where the time
//! of a block goes. It reports counts and times and never judges them.
use super::*;
use crate::glimmer_phases;
use candle_core::Module;
use candle_layers::attention::{AttentionOp, AttnMask, DecodeAttnSpec, HeldColumns};
use candle_quant_kernels::block_gemv;
use candle_quant_kernels::moe_gemv::{IndexedExperts, MoeRows};
use half::bf16;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::Arc,
    time::Instant,
};

mod before_after;
mod packed;
mod pool_price;

const BLOCK: usize = 4;
/// Four blocks of distinct inputs.
const INPUTS: usize = 4 * BLOCK;
const WARMUP: usize = 5;
const SAMPLES: usize = 41;
const CASES: [(&str, u32); 2] = [("short", 48), ("long", 32)];
const ATTENTION: usize = g::NUM_HEADS * g::HEAD_DIM;
const NEIGHBOURS: [&str; 3] = ["zeros", "other", "large"];
/// Row counts of the kernels that Glimmer decodes with. Three and five rows run in
/// the variants compiled for four and eight.
const SHARED_ROWS: [usize; 6] = [1, 2, 3, 4, 5, 8];
/// Rank of the generated adapter factors.
const RANK: usize = 16;
/// Generated attention caches: name, positions before the step, first held
/// position and window.
const CACHES: [(&str, usize, usize, Option<usize>); 3] = [
    ("global_short", 600, 0, None),
    ("local_wrapped", 17_161, 14_866, Some(g::SLIDING_WINDOW)),
    ("global_long", 17_161, 0, None),
];

/// One matrix per shape that a decoder step multiplies, because cuBLAS picks its
/// kernel by shape. W8A16 packs only the MLP gate and up products; its
/// dense ones run through a cuBLAS handle with a workspace, so they are measured
/// again. The NVFP4 build packs everything and only runs the timed requests.
fn matrices(build: &str) -> &'static [&'static str] {
    match build {
        "bf16" => &[
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.k_proj.weight",
            "model.language_model.layers.0.self_attn.o_proj.weight",
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.0.mlp.down_proj.weight",
            "lm_head.weight",
        ],
        "candle_q8" => &[
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.k_proj.weight",
            "model.language_model.layers.0.self_attn.o_proj.weight",
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.0.mlp.up_proj.weight",
            "model.language_model.layers.0.mlp.down_proj.weight",
            "lm_head.weight",
        ],
        "nvfp4" => &[],
        other => panic!("unexpected kernel probe build {other}"),
    }
}

/// NVFP4 keeps its own attention, so its run measures none here.
fn caches(build: &str) -> &'static [(&'static str, usize, usize, Option<usize>)] {
    if build == "nvfp4" {
        &[]
    } else {
        &CACHES
    }
}

pub(super) fn validate(proof: &NativeProof) {
    let build = proof.request["build"].as_str().unwrap();
    assert!(proof.draft_path.is_some() && proof.adapter_path.is_none());
    assert_eq!(proof.request["layer_residency"], "resident");
    assert_eq!(proof.request["offload_policy"], "resident");
    if pool_price::selected(proof) {
        return pool_price::validate(proof);
    }
    if before_after::selected(proof) {
        return before_after::validate(proof);
    }
    let cases = CASES.map(|(name, tokens)| json!({"case":name,"max_new_tokens":tokens}));
    if packed::selected(proof) {
        return packed::validate(proof, json!(cases));
    }
    let caches = caches(build).iter().map(|(name, ..)| name);
    assert_eq!(
        proof.plan["kernel_probe"],
        json!({"matrices":matrices(build),"cases":cases,"samples":SAMPLES,"inputs":INPUTS,
            "shared_rows":SHARED_ROWS,"adapter_rank":RANK,"attention":caches.collect::<Vec<_>>()})
    );
}

#[cfg(feature = "cuda")]
fn environment(device: &Device) -> Value {
    use candle_core::cuda::cudarc::cublas::sys;
    let Device::Cuda(cuda) = device else {
        panic!("expected CUDA")
    };
    let blas = cuda.cublas_handle();
    let mut version = 0;
    // SAFETY: the live handle writes one int.
    unsafe { sys::cublasGetVersion_v2(*blas.handle(), &mut version) }
        .result()
        .unwrap();
    let stream = cuda.cuda_stream();
    let (major, minor) = candle_quant_kernels::device_compute_cap(cuda).unwrap();
    json!({"cublas_version":version,"gpu":stream.context().name().unwrap(),
        "compute_capability":[major, minor]})
}

#[cfg(not(feature = "cuda"))]
fn environment(_: &Device) -> Value {
    panic!("the kernel probe requires CUDA")
}

/// Read one tensor's bytes. The provider's own readers stay the only recorded
/// model inputs of the proof.
fn stored(root: &Path, key: &str) -> (String, Vec<usize>, Vec<u8>) {
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "safetensors") {
            continue;
        }
        let mut file = File::open(&path).unwrap();
        let mut size = [0; 8];
        file.read_exact(&mut size).unwrap();
        let size = u64::from_le_bytes(size);
        let mut header = vec![0; size as usize];
        file.read_exact(&mut header).unwrap();
        let header: Value = serde_json::from_slice(&header).unwrap();
        let Some(tensor) = header.get(key) else {
            continue;
        };
        let shape: Vec<usize> = serde_json::from_value(tensor["shape"].clone()).unwrap();
        let [start, end]: [u64; 2] =
            serde_json::from_value(tensor["data_offsets"].clone()).unwrap();
        file.seek(SeekFrom::Start(8 + size + start)).unwrap();
        let mut bytes = vec![0; (end - start) as usize];
        file.read_exact(&mut bytes).unwrap();
        return (tensor["dtype"].as_str().unwrap().into(), shape, bytes);
    }
    panic!("missing stored Glimmer tensor {key}")
}

/// Fixed-seed standard normal values (SplitMix64 and Box-Muller).
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn sample(&mut self) -> f32 {
        let radius = (-2. * (1. - self.uniform()).ln()).sqrt();
        (radius * (std::f64::consts::TAU * self.uniform()).cos()) as f32
    }
}

/// Hidden rows are RMS-normalized, so unit normal values have their scale.
/// The down projection reads `silu(gate) * up` and the attention output
/// projection reads `sigmoid(gate) * attention`.
fn inputs(k: usize, device: &Device) -> Tensor {
    let mut normal = Normal(7682);
    let values = (0..INPUTS * k)
        .map(|_| {
            let x = normal.sample();
            let sigmoid = 1. / (1. + (-x).exp());
            bf16::from_f32(match k {
                g::INTERMEDIATE_SIZE => x * sigmoid * normal.sample(),
                ATTENTION => sigmoid * normal.sample(),
                _ => x,
            })
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(values, (INPUTS, k), device).unwrap()
}

fn host(t: &Tensor) -> Vec<bf16> {
    t.flatten_all().unwrap().to_vec1().unwrap()
}

#[derive(Default)]
struct Difference {
    values: usize,
    differing: usize,
    max_abs: f32,
    max_ulps: i32,
    squares: f64,
}

impl Difference {
    fn add(&mut self, actual: &[bf16], expected: &[bf16]) {
        assert_eq!(actual.len(), expected.len());
        // Adjacent BF16 values, negative ones included, are one step apart.
        let step = |x: bf16| {
            let magnitude = i32::from(x.to_bits() & 0x7fff);
            if x.is_sign_negative() {
                -magnitude
            } else {
                magnitude
            }
        };
        for (&a, &b) in actual.iter().zip(expected) {
            assert!(a.is_finite() && b.is_finite());
            self.differing += usize::from(a.to_bits() != b.to_bits());
            self.max_abs = self.max_abs.max((a.to_f32() - b.to_f32()).abs());
            self.max_ulps = self.max_ulps.max((step(a) - step(b)).abs());
            self.squares += f64::from(b.to_f32()).powi(2);
        }
        self.values += actual.len();
    }

    fn json(&self) -> Value {
        json!({"values":self.values,"differing":self.differing,"max_abs":self.max_abs,
            "max_ulps":self.max_ulps,"expected_rms":(self.squares / self.values as f64).sqrt()})
    }
}

/// `expected` holds one output per input row. Only whole blocks are compared.
fn compare(expected: &[Vec<bf16>], mut run: impl FnMut(usize) -> Tensor, rows: usize) -> Value {
    let mut difference = Difference::default();
    for first in (0..=INPUTS - rows).step_by(rows) {
        difference.add(&host(&run(first)), &expected[first..first + rows].concat());
    }
    difference.json()
}

fn time(device: &Device, bytes_read: usize, mut run: impl FnMut() -> Vec<Tensor>) -> Value {
    let mut samples = Vec::with_capacity(SAMPLES);
    for i in 0..WARMUP + SAMPLES {
        device.synchronize().unwrap();
        let start = Instant::now();
        let output = run();
        device.synchronize().unwrap();
        let elapsed = start.elapsed().as_nanos() as u64;
        drop(output);
        if i >= WARMUP {
            samples.push(elapsed);
        }
    }
    samples.sort_unstable();
    json!({"samples":SAMPLES,"median_ns":samples[SAMPLES / 2],"min_ns":samples[0],
        "max_ns":samples[SAMPLES - 1],"weight_bytes_read":bytes_read})
}

/// [`time`] while the device's pool keeps freed memory, as it does during a request.
fn time_kept(device: &Device, bytes_read: usize, run: impl FnMut() -> Vec<Tensor>) -> Value {
    let _pool = glimmer::keep_pool(device);
    time(device, bytes_read, run)
}

/// The device's memory pool: the bytes it holds from the driver and those in use, now and at most
/// since [`settled`], and whether it keeps freed memory.
struct Counters {
    held: u64,
    used: u64,
    held_peak: u64,
    used_peak: u64,
    kept: bool,
}

#[cfg(feature = "cuda")]
fn pool(device: &Device) -> candle_quant_kernels::cuda_mempool::MemPool {
    let Device::Cuda(cuda) = device else {
        panic!("expected CUDA")
    };
    let ordinal = cuda.cuda_stream().context().ordinal() as i32;
    candle_quant_kernels::cuda_mempool::MemPool::device_current(ordinal).unwrap()
}

/// Read the counters without a wait, because a wait can itself hand memory back. What the pool of the
/// stored prefixes holds counts as used, because nothing else can have it.
#[cfg(feature = "cuda")]
fn counters(provider: &LlamaProvider, device: &Device) -> Counters {
    let pool = pool(device);
    let prefixes = provider.prefix_cache().lasting(device).unwrap().counters();
    let (stored, stored_peak) = (
        prefixes.reserved().unwrap(),
        prefixes.reserved_high().unwrap(),
    );
    Counters {
        held: pool.reserved().unwrap() + stored,
        used: pool.used().unwrap() + stored,
        held_peak: pool.reserved_high().unwrap() + stored_peak,
        used_peak: pool.used_high().unwrap() + stored_peak,
        kept: pool.release_threshold().unwrap() > 0,
    }
}
#[cfg(not(feature = "cuda"))]
fn counters(_: &LlamaProvider, device: &Device) -> Counters {
    panic!("the pool of {device:?} has no counters")
}

/// Wait for the device, read the counters and start new peaks.
fn settled(provider: &LlamaProvider, device: &Device) -> Counters {
    device.synchronize().unwrap();
    let state = counters(provider, device);
    #[cfg(feature = "cuda")]
    {
        assert!(pool(device).reset_high_water());
        let prefixes = provider.prefix_cache().lasting(device).unwrap();
        assert!(prefixes.counters().reset_high_water());
    }
    state
}

/// What `run` added to the memory that the pool holds, beside the bytes that `price` admits it
/// with and those that the prefix cache still holds afterwards. The state after the end is read
/// before anything waits, and then compared with that after a wait.
fn pool_growth<T>(
    provider: &LlamaProvider,
    device: &Device,
    price: u64,
    run: impl FnOnce() -> T,
) -> (T, Value) {
    let before = settled(provider, device);
    let output = run();
    let after = counters(provider, device);
    let waited = settled(provider, device);
    // A pool that did not grow may report no new peak.
    let peak = after.held_peak.max(after.held).max(before.held);
    let state = json!({"held_bytes":before.held,"idle_bytes":before.held - before.used,
        "peak_bytes":peak,"live_bytes":after.used_peak.saturating_sub(before.used),
        "price_bytes":price,"prefix_bytes":provider.prefix_cache_resident_bytes(),
        "kept_after":after.kept,"idle_after_bytes":after.held - after.used,
        "released_by_wait_bytes":after.held.saturating_sub(waited.held)});
    (output, state)
}

/// The price of one request, drafted at the depth of [`selected`].
fn price(provider: &LlamaProvider, prompt: usize, max_new: u32, draft: bool, vision: u64) -> u64 {
    let route = DecodeRoute::Engine {
        proposer: if draft {
            ProposerKind::BlockDraft
        } else {
            ProposerKind::None
        },
        drafts: if draft { BLOCK as u32 - 1 } else { 0 },
    };
    provider
        .request_bytes(route, prompt, max_new, vision)
        .unwrap()
}

fn rows(x: &Tensor, first: usize, count: usize) -> Tensor {
    x.narrow(0, first, count).unwrap()
}

fn dense(device: &Device, w: &Tensor) -> (Value, Value) {
    let (n, k) = w.dims2().unwrap();
    let bytes = 2 * n * k;
    let x = inputs(k, device);
    let zeros = Tensor::zeros((INPUTS, k), DType::BF16, device).unwrap();
    let large = (&x * 1e4).unwrap();
    // The model's own dense projection.
    let linear = candle_nn::Linear::new(w.clone(), None);
    let cublas = |x: &Tensor| linear.forward(&x.unsqueeze(0).unwrap()).unwrap();
    let one: Vec<_> = (0..INPUTS)
        .map(|row| host(&cublas(&rows(&x, row, 1))))
        .collect();
    let mut compared = serde_json::Map::new();
    let mut timed = serde_json::Map::new();
    compared.insert(
        "cublas_1_row_repeated".into(),
        compare(&one, |row| cublas(&rows(&x, row, 1)), 1),
    );
    compared.insert(
        "cublas_4_rows".into(),
        compare(&one, |first| cublas(&rows(&x, first, BLOCK)), BLOCK),
    );
    timed.insert(
        "cublas_1_row".into(),
        time(device, bytes, || vec![cublas(&rows(&x, 0, 1))]),
    );
    timed.insert(
        "cublas_1_row_4_calls".into(),
        time(device, BLOCK * bytes, || {
            (0..BLOCK).map(|row| cublas(&rows(&x, row, 1))).collect()
        }),
    );
    timed.insert(
        "cublas_4_rows".into(),
        time(device, bytes, || vec![cublas(&rows(&x, 0, BLOCK))]),
    );

    // One real row in a four-row product, by position and neighbours.
    let padded = |row: usize, position: usize, neighbours: &str| {
        let source = match neighbours {
            "zeros" => &zeros,
            "other" => &x,
            "large" => &large,
            other => panic!("unexpected neighbours {other}"),
        };
        let block: Vec<_> = (0..BLOCK)
            .map(|i| {
                if i == position {
                    rows(&x, row, 1)
                } else {
                    rows(source, (row + BLOCK + i) % INPUTS, 1)
                }
            })
            .collect();
        let out = cublas(&Tensor::cat(&block, 0).unwrap());
        out.narrow(1, position, 1).unwrap()
    };
    let fixed: Vec<_> = (0..INPUTS)
        .map(|row| host(&padded(row, 0, "zeros")))
        .collect();
    for neighbours in NEIGHBOURS {
        for position in 0..BLOCK {
            let run = |row| padded(row, position, neighbours);
            compared.insert(
                format!("padded_{neighbours}_{position}_against_1_row"),
                compare(&one, run, 1),
            );
            compared.insert(
                format!("padded_{neighbours}_{position}_against_padded_zeros_0"),
                compare(&fixed, run, 1),
            );
        }
    }
    let pad = rows(&zeros, 0, BLOCK - 1);
    timed.insert(
        "cublas_padded_to_4_rows".into(),
        time(device, bytes, || {
            let block = Tensor::cat(&[&rows(&x, 0, 1), &pad], 0).unwrap();
            vec![cublas(&block)]
        }),
    );

    // The fixed-order kernel, one task per row. Its tables are freed before the copies below.
    {
        let experts = IndexedExperts::dense(&w.unsqueeze(0).unwrap()).unwrap();
        let ids = Tensor::zeros((BLOCK, 1), DType::U32, device).unwrap();
        let fixed_order = |x: &Tensor| {
            let ids = rows(&ids, 0, x.dim(0).unwrap());
            experts.forward(x, &ids, MoeRows::PerToken).unwrap()
        };
        fixed_order_cases(device, bytes, &x, fixed_order, &mut compared, &mut timed);
        compared.insert(
            "fixed_order_1_row_against_cublas_1_row".into(),
            compare(&one, |row| fixed_order(&rows(&x, row, 1)), 1),
        );
        let shared = |x: &Tensor| block_gemv::dense(w, x).unwrap();
        shared_read_cases(
            device,
            bytes,
            &x,
            shared,
            fixed_order,
            &mut compared,
            &mut timed,
        );
    }

    // NVIDIA documents that a batch stride must not be zero, so each batch
    // entry gets its own copy of the matrix.
    let copies = Tensor::stack(&[w; BLOCK], 0).unwrap();
    let batched = |first: usize| {
        rows(&x, first, BLOCK)
            .unsqueeze(1)
            .unwrap()
            .matmul(&copies.t().unwrap())
            .unwrap()
    };
    compared.insert("batched_4_by_1_row".into(), compare(&one, batched, BLOCK));
    timed.insert(
        "batched_4_by_1_row".into(),
        time(device, BLOCK * bytes, || vec![batched(0)]),
    );
    (compared.into(), timed.into())
}

fn fixed_order_cases(
    device: &Device,
    bytes: usize,
    x: &Tensor,
    run: impl Fn(&Tensor) -> Tensor,
    compared: &mut serde_json::Map<String, Value>,
    timed: &mut serde_json::Map<String, Value>,
) {
    let one: Vec<_> = (0..INPUTS)
        .map(|row| host(&run(&rows(x, row, 1))))
        .collect();
    compared.insert(
        "fixed_order_1_row_repeated".into(),
        compare(&one, |row| run(&rows(x, row, 1)), 1),
    );
    compared.insert(
        "fixed_order_4_rows".into(),
        compare(&one, |first| run(&rows(x, first, BLOCK)), BLOCK),
    );
    timed.insert(
        "fixed_order_1_row".into(),
        time(device, bytes, || vec![run(&rows(x, 0, 1))]),
    );
    timed.insert(
        "fixed_order_1_row_4_calls".into(),
        time(device, BLOCK * bytes, || {
            (0..BLOCK).map(|row| run(&rows(x, row, 1))).collect()
        }),
    );
    timed.insert(
        "fixed_order_4_rows".into(),
        time(device, BLOCK * bytes, || vec![run(&rows(x, 0, BLOCK))]),
    );
}

/// Row `row` of `x` at `position` of a `count`-row block among other rows.
fn among(x: &Tensor, row: usize, position: usize, count: usize, neighbours: &str) -> Tensor {
    let scale = match neighbours {
        "zeros" => 0.,
        "other" => 1.,
        "large" => 1e4,
        other => panic!("unexpected neighbours {other}"),
    };
    let block: Vec<_> = (0..count)
        .map(|i| {
            if i == position {
                rows(x, row, 1)
            } else {
                (rows(x, (row + count + i - position) % INPUTS, 1) * scale).unwrap()
            }
        })
        .collect();
    Tensor::cat(&block, 0).unwrap()
}

/// The kernel that reads the weights once per launch. Its one-row result is
/// also compared with the older kernel, whose order it repeats.
fn shared_read_cases(
    device: &Device,
    bytes: usize,
    x: &Tensor,
    run: impl Fn(&Tensor) -> Tensor,
    older: impl Fn(&Tensor) -> Tensor,
    compared: &mut serde_json::Map<String, Value>,
    timed: &mut serde_json::Map<String, Value>,
) {
    let one: Vec<_> = (0..INPUTS)
        .map(|row| host(&run(&rows(x, row, 1))))
        .collect();
    compared.insert(
        "shared_read_1_row_repeated".into(),
        compare(&one, |row| run(&rows(x, row, 1)), 1),
    );
    compared.insert(
        "shared_read_1_row_against_fixed_order_1_row".into(),
        compare(
            &(0..INPUTS)
                .map(|row| host(&older(&rows(x, row, 1))))
                .collect::<Vec<_>>(),
            |row| run(&rows(x, row, 1)),
            1,
        ),
    );
    for count in SHARED_ROWS {
        timed.insert(
            format!("shared_read_{count}_rows"),
            time(device, bytes, || vec![run(&rows(x, 0, count))]),
        );
        if count == 1 {
            continue;
        }
        compared.insert(
            format!("shared_read_{count}_rows"),
            compare(&one, |first| run(&rows(x, first, count)), count),
        );
        for neighbours in NEIGHBOURS {
            for position in 0..count {
                let one_of = |row| {
                    let block = run(&among(x, row, position, count, neighbours));
                    rows(&block, position, 1)
                };
                compared.insert(
                    format!("shared_read_{count}_rows_{neighbours}_{position}"),
                    compare(&one, one_of, 1),
                );
            }
        }
    }
}

/// The adapter kernel on generated factors of one matrix's shape. Its one-row result
/// is also compared with the ordinary adapter, whose rounding it need not repeat.
fn adapter(device: &Device, n: usize, k: usize) -> Value {
    let mut normal = Normal(7689);
    let mut factor = |rows: usize, width: usize| {
        let values: Vec<_> = (0..rows * width).map(|_| 0.02 * normal.sample()).collect();
        Tensor::from_vec(values, (rows, width), device).unwrap()
    };
    let (a, b, base) = (factor(k, RANK), factor(RANK, n), factor(INPUTS, n));
    let base = base.to_dtype(DType::BF16).unwrap();
    let x = inputs(k, device);
    let add = |x: &Tensor, base: &Tensor| block_gemv::peft_lora(x, base, &a, &b, 0.7).unwrap().0;
    let block = |first, count| add(&rows(&x, first, count), &rows(&base, first, count));
    let one: Vec<_> = (0..INPUTS).map(|row| host(&block(row, 1))).collect();
    let ordinary: Vec<_> = (0..INPUTS)
        .map(|row| {
            let (x, base) = (rows(&x, row, 1), rows(&base, row, 1));
            host(
                &candle_layers::adapt::add_peft_lora_with_residual(&x, &base, &a, &b, 0.7)
                    .unwrap()
                    .0,
            )
        })
        .collect();
    let (mut compared, mut timed) = (serde_json::Map::new(), serde_json::Map::new());
    compared.insert(
        "1_row_against_ordinary".into(),
        compare(&ordinary, |row| block(row, 1), 1),
    );
    for count in SHARED_ROWS {
        let name = format!("{count}_rows");
        timed.insert(
            name.clone(),
            time(device, 4 * RANK * (n + k), || vec![block(0, count)]),
        );
        compared.insert(
            name.clone(),
            compare(&one, |first| block(first, count), count),
        );
        let large = |row: usize| {
            let x = among(&x, row, count - 1, count, "large");
            let base = among(&base, row, count - 1, count, "large");
            rows(&add(&x, &base), count - 1, 1)
        };
        compared.insert(name + "_large_neighbours", compare(&one, large, 1));
    }
    json!({"comparisons":compared,"timings":timed})
}

/// Decode attention on generated queries and caches. A query of a block, whose
/// cache already holds the block's later keys, is compared with its own step,
/// whose cache starts at its own window. The one-query result is also compared
/// with the ordinary attention, whose rounding it need not repeat.
fn attention(
    device: &Device,
    mode: GlimmerMode,
    (name, base, first, window): (&str, usize, usize, Option<usize>),
) -> Value {
    const MOST: usize = SHARED_ROWS[SHARED_ROWS.len() - 1];
    let mut normal = Normal(7690);
    let mut generated = |heads: usize, positions: usize| {
        let values: Vec<_> = (0..heads * positions * g::HEAD_DIM)
            .map(|_| bf16::from_f32(normal.sample()))
            .collect();
        Tensor::from_vec(values, (1, heads, positions, g::HEAD_DIM), device).unwrap()
    };
    let q = generated(g::NUM_HEADS, MOST);
    let (k, v) = (
        generated(g::KV_HEADS, base - first + MOST),
        generated(g::KV_HEADS, base - first + MOST),
    );
    let scale = (g::HEAD_DIM as f32).sqrt().recip();
    let spec = DecodeAttnSpec {
        scale,
        softcap: None,
        window,
    };
    let part =
        |t: &Tensor, at: usize, count: usize| t.narrow(2, at, count).unwrap().contiguous().unwrap();
    // The cache columns, counted from `first`, that the query at `at` may see.
    let seen = |at: usize| window.map_or(first, |w| at + 1 - w) - first..at + 1 - first;
    // Attend from `at` on over the cache columns `held`.
    let attend = |q: &Tensor, k: &Tensor, v: &Tensor, at: usize, held: std::ops::Range<usize>| {
        let start = Tensor::new(&[at as u32], device).unwrap();
        let (k, v) = (
            part(k, held.start, held.len()),
            part(v, held.start, held.len()),
        );
        AttentionOp::attend_decode_from(q, &k, &v, &start, first + held.start, None, spec).unwrap()
    };
    let one: Vec<_> = (0..MOST)
        .map(|row| {
            let at = base + row;
            host(&attend(&part(&q, row, 1), &k, &v, at, seen(at)))
        })
        .collect();
    // The attention that one-token steps used before.
    let ordinary = |row: usize| {
        let seen = seen(base + row);
        let (k, v) = (
            part(&k, seen.start, seen.len()),
            part(&v, seen.start, seen.len()),
        );
        let q = part(&q, row, 1);
        crate::primitives::attention::sdpa_gqa_f32(&q, &k, &v, scale, AttnMask::Causal, mode)
            .unwrap()
    };
    let mut against_ordinary = Difference::default();
    for (row, one) in one.iter().enumerate() {
        against_ordinary.add(one, &host(&ordinary(row)));
    }
    let (mut compared, mut timed) = (serde_json::Map::new(), serde_json::Map::new());
    compared.insert("1_row_against_ordinary".into(), against_ordinary.json());
    for count in SHARED_ROWS {
        let held = base + count - first;
        timed.insert(
            format!("{count}_rows"),
            time(device, 0, || {
                vec![attend(&part(&q, 0, count), &k, &v, base, 0..held)]
            }),
        );
        for neighbours in ["other", "large"] {
            let scale = if neighbours == "large" { 1e4 } else { 1. };
            let mut difference = Difference::default();
            for (row, one) in one.iter().enumerate().take(count) {
                // Scale every other query, and the keys and values this one may not see.
                let others = |t: &Tensor, own: std::ops::Range<usize>, end: usize| {
                    let scaled = |at, count| (part(t, at, count) * scale).unwrap();
                    let mut parts = Vec::new();
                    if own.start > 0 {
                        parts.push(scaled(0, own.start));
                    }
                    parts.push(part(t, own.start, own.len()));
                    if own.end < end {
                        parts.push(scaled(own.end, end - own.end));
                    }
                    Tensor::cat(&parts, 2).unwrap()
                };
                let seen = seen(base + row);
                let block = attend(
                    &others(&q, row..row + 1, count),
                    &others(&k, seen.clone(), held),
                    &others(&v, seen, held),
                    base,
                    0..held,
                );
                difference.add(&host(&part(&block, row, 1)), one);
            }
            compared.insert(format!("{count}_rows_{neighbours}"), difference.json());
        }
    }
    timed.insert(
        "ordinary_1_row".into(),
        time(device, 0, || vec![ordinary(0)]),
    );
    json!({"cache":name,"held":base - first,"comparisons":compared,"timings":timed})
}

/// The packed product in `candle_layers::glimmer_q8` for at most eight rows,
/// and the one it replaced.
fn q8(device: &Device, blocks: &Tensor, bytes: usize) -> (Value, Value) {
    let matrix = Arc::new(candle_layers::from_ggml_block_tensor(blocks, device).unwrap());
    let experts = IndexedExperts::ggml(std::slice::from_ref(&matrix), true).unwrap();
    let ids = Tensor::zeros((BLOCK, 1), DType::U32, device).unwrap();
    let run = |x: &Tensor| {
        let ids = rows(&ids, 0, x.dim(0).unwrap());
        experts
            .forward(&x.to_dtype(DType::F32).unwrap(), &ids, MoeRows::PerToken)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
    };
    let x = inputs(g::HIDDEN_SIZE, device);
    let (mut compared, mut timed) = Default::default();
    fixed_order_cases(device, bytes, &x, run, &mut compared, &mut timed);
    let shared = |x: &Tensor| block_gemv::q8_0(&matrix, x).unwrap();
    shared_read_cases(device, bytes, &x, shared, run, &mut compared, &mut timed);
    (Value::Object(compared), Value::Object(timed))
}

/// Runs before the model loads and holds one matrix at a time. The packed probe measures
/// the loaded model instead.
pub(super) fn one_matrix(proof: &NativeProof) -> Value {
    let build = proof.request["build"].as_str().unwrap();
    let mut device = crate::device::select_glimmer_device().unwrap();
    assert!(device.is_cuda());
    if packed::selected(proof) || pool_price::selected(proof) || before_after::selected(proof) {
        return json!({"environment":environment(&device)});
    }
    if build == "candle_q8" {
        crate::device::install_w8a16_workspace(&mut device).unwrap();
    }
    let environment = environment(&device);
    let mut results = Vec::new();
    for &key in matrices(build) {
        let (dtype, shape, bytes) = stored(&proof.model_path, key);
        let (n, k) = match key.rsplit('.').nth(1).unwrap() {
            "q_proj" => (ATTENTION, g::HIDDEN_SIZE),
            "k_proj" => (g::KV_HEADS * g::HEAD_DIM, g::HIDDEN_SIZE),
            "o_proj" => (g::HIDDEN_SIZE, ATTENTION),
            "gate_proj" | "up_proj" => (g::INTERMEDIATE_SIZE, g::HIDDEN_SIZE),
            "down_proj" => (g::HIDDEN_SIZE, g::INTERMEDIATE_SIZE),
            "lm_head" => (g::VOCAB_SIZE, g::HIDDEN_SIZE),
            other => panic!("unexpected matrix {other}"),
        };
        let size = bytes.len();
        let packed = build == "candle_q8"
            && [".mlp.gate_proj.weight", ".mlp.up_proj.weight"]
                .iter()
                .any(|name| key.ends_with(name));
        let (comparisons, timings) = if !packed {
            assert_eq!((dtype.as_str(), shape.as_slice()), ("BF16", &[n, k][..]));
            let w = Tensor::from_raw_buffer(&bytes, DType::BF16, &shape, &device).unwrap();
            drop(bytes);
            dense(&device, &w)
        } else {
            assert_eq!(
                (dtype.as_str(), shape.as_slice()),
                ("U8", &[n, k / 32, 34][..])
            );
            let blocks = Tensor::from_raw_buffer(&bytes, DType::U8, &shape, &Device::Cpu).unwrap();
            drop(bytes);
            q8(&device, &blocks, size)
        };
        let result = json!({"tensor":key,"dtype":dtype,"rows":n,"columns":k,"weight_bytes":size,
            "comparisons":comparisons,"timings":timings,"adapter":adapter(&device, n, k)});
        // Keep each finished matrix in the log if a later part fails.
        println!("GLIMMER_KERNEL_PROBE {result}");
        results.push(result);
        device.synchronize().unwrap();
    }
    let mode = if build == "candle_q8" {
        GlimmerMode::CandleQ8W8A16
    } else {
        GlimmerMode::Bf16
    };
    let mut attentions = Vec::new();
    for &cache in caches(build) {
        let result = attention(&device, mode, cache);
        println!("GLIMMER_KERNEL_PROBE {result}");
        attentions.push(result);
    }
    json!({"environment":environment,"matrices":results,"attention":attentions})
}

pub(super) fn requests(proof: &NativeProof, provider: &LlamaProvider, device: &Device) -> Value {
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected causal decoder")
    };
    if before_after::selected(proof) {
        return before_after::measure(proof, provider, device);
    }
    if pool_price::selected(proof) {
        let cases = pool_price::measure(proof, provider, model, device);
        return json!({"pool_cases":cases,"exits":exits(proof, provider, device)});
    }
    if !packed::selected(proof) {
        let cases = cold_requests(proof, provider, device);
        return json!({"cases":cases,"exits":exits(proof, provider, device)});
    }
    let [products, attention, masks] = packed::measure(proof, model, device);
    let cases = cold_requests(proof, provider, device);
    json!({"products":products,"attention":attention,"masks":masks,"cases":cases,
        "exits":exits(proof, provider, device)})
}

/// How the pool of a cold request starts: empty and keeping what is freed, empty and handing freed
/// memory back at every wait, or keeping as much idle memory as the request is priced at.
const POOLS: [&str; 3] = ["kept", "released", "full"];

/// The same cold greedy requests with and without the draft, once with a device wait at every
/// phase change, and once without for each of [`POOLS`].
fn cold_requests(proof: &NativeProof, provider: &LlamaProvider, device: &Device) -> Value {
    let cold = |req: &TextLlmRequest, draft: bool, split: bool, pool: &str, price: u64| {
        provider.clear_prefix_cache();
        // An empty pool also at the start of a run after a full one.
        settled(provider, device);
        let _full = (pool == "full").then(|| {
            let kept = glimmer::keep_pool(device);
            Tensor::zeros(price as usize, DType::U8, device).unwrap();
            kept
        });
        let run = || glimmer_phases::capture(device, split, || generate(provider, req, draft));
        let (((report, _), clock), mut state) = pool_growth(provider, device, price, || {
            if pool == "released" {
                glimmer_phases::release_pool(run)
            } else {
                run()
            }
        });
        assert_eq!(report["prefix_hit_tokens"], 0);
        state["start"] = json!(pool);
        (report, clock, state)
    };
    let mut cases = Vec::new();
    for (name, tokens) in CASES {
        let mut req = request(proof.reference.case(name).unwrap());
        req.max_new_tokens = tokens;
        // Compile and warm both paths first.
        let prompts = [false, true].map(|draft| {
            let (report, ..) = cold(&req, draft, false, "kept", 0);
            report["prompt_tokens"].as_u64().unwrap() as usize
        });
        let mut runs = Vec::new();
        let mut texts = Vec::new();
        for draft in [false, true] {
            let price = price(provider, prompts[0], tokens, draft, 0);
            for (split, pool) in [(true, "kept")]
                .into_iter()
                .chain(POOLS.map(|pool| (false, pool)))
            {
                let (report, clock, state) = cold(&req, draft, split, pool, price);
                let mut run = json!({"draft":draft,"pool":state,"clock":clock});
                for key in [
                    "prompt_tokens",
                    "generated_tokens",
                    "proposed_tokens",
                    "accepted_tokens",
                    "elapsed_ns",
                ] {
                    run[key] = report[key].clone();
                }
                runs.push(run);
                texts.push(report["token_ids"].clone());
            }
        }
        let same = texts.iter().all(|ids| ids == &texts[0]);
        let result = json!({"case":name,"same_tokens":same,"runs":runs});
        println!("GLIMMER_KERNEL_PROBE {result}");
        cases.push(result);
    }
    json!(cases)
}

/// The ends of a request after which its memory must be back with the driver.
const EXITS: [&str; 4] = ["finished", "cancelled", "panicked", "group"];

/// Whether the pool keeps freed memory while a request runs and hands it back after each end. The
/// group holds two requests, of which one ends early.
fn exits(proof: &NativeProof, provider: &LlamaProvider, device: &Device) -> Value {
    let mut req = request(proof.reference.case("short").unwrap());
    req.max_new_tokens = 16;
    req.speculative = Some(selected(false));
    let prompt = generate(provider, &req, false).1.prompt.len();
    let results = EXITS.map(|exit| {
        provider.clear_prefix_cache();
        // The flag of the first request must not reach the later ones.
        let mut req = req.clone();
        req.cancel = Default::default();
        let mut early = req.clone();
        early.cancel = Default::default();
        early.max_new_tokens = 4;
        let price = if exit == "group" {
            let Decoder::Causal(model) = &provider.model else {
                panic!("expected causal decoder")
            };
            glimmer::batch_bytes(model, prompt, 16, 2, 0).unwrap()
        } else {
            price(provider, prompt, 16, false, 0)
        };
        let mut kept = Vec::new();
        let (seen, mut state) = pool_growth(provider, device, price, || {
            capture(|| match exit {
                "group" => {
                    let replies = provider.generate_batch(&[req, early], &mut |_, event| {
                        if matches!(event, CoreEvent::Token { .. }) {
                            kept.push(counters(provider, device).kept);
                        }
                    });
                    assert!(replies.iter().all(Result::is_ok));
                }
                _ => {
                    let cancel = req.cancel.clone();
                    let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        provider.generate(&req, &mut |event| {
                            if matches!(event, CoreEvent::Token { .. }) {
                                kept.push(counters(provider, device).kept);
                                match exit {
                                    "cancelled" => cancel.cancel(),
                                    "panicked" => panic!("a reader that fails"),
                                    _ => {}
                                }
                            }
                        })
                    }));
                    assert_eq!(reply.is_err(), exit == "panicked");
                }
            })
            .1
        });
        state["exit"] = json!(exit);
        state["kept_during"] = json!(!kept.is_empty() && kept.iter().all(|&k| k));
        // Requests that decoded as a group, or none.
        state["lanes"] = json!(seen.batch.len());
        println!("GLIMMER_KERNEL_PROBE {state}");
        state
    });
    provider.clear_prefix_cache();
    json!(results)
}
