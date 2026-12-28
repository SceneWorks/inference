//! The fused NVFP4 decode GEMV behind `Projection::Nvfp4` (sc-24136, epic sc-24128).
//!
//! - **AC1 parity:** for every NVFP4 projection shape of Qwen3.8-27B — enumerated from the
//!   checkpoint's own `config.json` (`docs/reference/qwen38/config.json`, identical to the pinned
//!   snapshot's) — and every decode row count 1..=8, the GEMV output matches the
//!   dequantize-then-matmul reference within the declared tolerance
//!   (`candle_quant_kernels::GEMV_REL_RMS_TOL` on the relative RMS, `gemv_abs_bound` per element),
//!   plus the edge shapes whose `K` is not a multiple of the 16-block. The delta against the
//!   cuBLASLt W4A4 path on the same weight is measured and printed (it is not bit-identical by
//!   design: the GEMV does not quantize the activation). `NVFP4_GEMV_PARITY_OUTPUT=<json>` writes
//!   the table.
//! - **Dispatch:** ≤ 8 bf16 rows take the GEMV; 9+ rows, an f32 activation or the switch off take
//!   cuBLASLt — each recorded in the per-thread `Nvfp4PathTally` with its reason.
//! - **Seam:** the GEMV compiles once per device through `candle_quant_kernels::nvrtc`.
//! - **Microbench** (`#[ignore]`, `NVFP4_GEMV_BENCH_OUTPUT=<json>`): µs per call and effective GB/s,
//!   GEMV vs cuBLASLt, per 27B shape and row count 1..=8.
//!
//! GPU tests skip (loudly) without an sm_120 CUDA device — and fail instead under
//! `REQUIRE_SM120=1` (`candle_quant_kernels::skip_without_sm120`, sc-24140), so an acceptance run
//! proves they ran. They share the process-wide GEMV switch, so each holds
//! `nvfp4_gemv_policy_guard` (which also restores the switch).

#![cfg(feature = "cuda")]

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

use candle_core::{DType, Device, Tensor};
use candle_llm::models::Qwen35Config;
use candle_llm::primitives::{
    nvfp4_gemv_policy_guard, nvfp4_path_tally, set_nvfp4_gemv, Nvfp4GemvPolicyGuard, Projection,
    ProjectionFormat, ProjectionKind,
};
use candle_quant_kernels::{
    e4m3_to_f32, gemv_abs_bound, Nvfp4Weight, E2M1_LUT, GEMV_REL_RMS_TOL, NVFP4_BLOCK,
    NVFP4_GEMV_MAX_ROWS, NVFP4_GEMV_SRC,
};
use serde_json::{json, Value};
use std::collections::BTreeSet;

/// Every test here flips or depends on the process-wide GEMV switch: hold its lock (the guard
/// restores the switch on drop).
fn lock() -> Nvfp4GemvPolicyGuard {
    nvfp4_gemv_policy_guard(None)
}

fn nvfp4() -> Option<(Device, ProjectionFormat)> {
    let device = Device::new_cuda(0).ok()?;
    let format = ProjectionFormat::nvfp4(&device).ok()?;
    Some((device, format))
}

/// Every NVFP4 projection of Qwen3.8-27B as `(name, out = N, in = K)`, derived from the config the
/// way `Qwen35Model::from_weights_format` / `Qwen35Mtp::from_weights_with` load them: the full
/// attention layers' q (doubled by the output gate) / k / v / o, the Gated DeltaNet in (qkv, z) and
/// out projections (`in_proj_a` / `in_proj_b` stay dense), the SwiGLU gate / up / down, the MTP
/// head's `fc` (its decoder layer repeats the attention and MLP shapes) and the untied `lm_head`.
fn qwen38_27b_projection_shapes() -> Vec<(&'static str, usize, usize)> {
    let config: Value = serde_json::from_str(include_str!(
        "../../../../docs/reference/qwen38/config.json"
    ))
    .unwrap();
    let c = Qwen35Config::from_json(&config).unwrap();
    assert!(c.moe.is_none() && !c.tie_word_embeddings && c.mtp_num_hidden_layers > 0);
    let h = c.hidden_size as usize;
    let q_heads = (c.num_heads * c.head_dim) as usize;
    let kv = (c.num_kv_heads * c.head_dim) as usize;
    let key_dim = (c.linear_key_head_dim * c.linear_num_key_heads) as usize;
    let value_dim = (c.linear_value_head_dim * c.linear_num_value_heads) as usize;
    let inter = c.intermediate_size as usize;
    let shapes = vec![
        ("self_attn.q_proj (+gate)", 2 * q_heads, h),
        ("self_attn.k_proj", kv, h),
        ("self_attn.v_proj", kv, h),
        ("self_attn.o_proj", h, q_heads),
        ("linear_attn.in_proj_qkv", 2 * key_dim + value_dim, h),
        ("linear_attn.in_proj_z", value_dim, h),
        ("linear_attn.out_proj", h, value_dim),
        ("mlp.gate_proj / up_proj", inter, h),
        ("mlp.down_proj", h, inter),
        ("mtp.fc", h, 2 * h),
        ("lm_head", c.vocab_size as usize, h),
    ];
    // Pin the enumeration to the published 27B dims so a config drift is loud.
    assert_eq!(
        shapes.iter().map(|&(_, n, k)| (n, k)).collect::<Vec<_>>(),
        vec![
            (12288, 5120),
            (1024, 5120),
            (1024, 5120),
            (5120, 6144),
            (10240, 5120),
            (6144, 5120),
            (5120, 6144),
            (17408, 5120),
            (5120, 17408),
            (5120, 10240),
            (248_320, 5120),
        ]
    );
    shapes
}

/// Shapes whose `K` is not a multiple of the 16-block (or of 8, the activation's vector width),
/// served through the same projection.
const EDGE_SHAPES: &[(&str, usize, usize)] = &[
    ("edge K=17", 16, 17),
    ("edge K=80 (pads to 96)", 96, 80),
    ("edge K=1000", 32, 1000),
    ("edge K=5130", 128, 5130),
];

fn weight(n: usize, k: usize, device: &Device) -> Tensor {
    // Normal(0, 0.02) like a trained projection; generated on-device (the lm_head is 1.27 G
    // elements).
    Tensor::randn(0f32, 0.02, (n, k), device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap()
}

fn activation(m: usize, k: usize, device: &Device) -> Tensor {
    Tensor::randn(0f32, 1.0, (1, m, k), device)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap()
}

/// The reference rows checked for an `n`-row projection: every row up to 17408 (every 27B shape
/// but the head); for the 248320-row `lm_head`, the first and last 128-row scale atoms plus every
/// 16th row — 15.8 k rows across all 1940 row atoms.
fn reference_rows(n: usize) -> Vec<usize> {
    if n <= 17_408 {
        return (0..n).collect();
    }
    (0..n)
        .filter(|&r| r < 128 || r >= n - 128 || r % 16 == 0)
        .collect()
}

/// `dequant(W)[rows]` as an f64 `[rows.len(), k]` CPU tensor, decoded from the resident weight
/// through the codec's canonical layout (`Nvfp4Weight::to_host` inverts the device layout), so the
/// reference shares none of the kernel's layout arithmetic.
fn dequant_rows(w: &Nvfp4Weight, rows: &[usize]) -> Tensor {
    let host = w.to_host().unwrap();
    let (_, k) = w.shape();
    let row_bytes = host.cols_padded / 2;
    let mut out = Vec::with_capacity(rows.len() * k);
    for &r in rows {
        for c in 0..k {
            let blk = c / NVFP4_BLOCK;
            let scale = e4m3_to_f32(host.scales[host.scale_offset(r, blk)]) as f64
                * host.global_scale as f64;
            let byte = host.packed[r * row_bytes + c / 2];
            let code = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            out.push(E2M1_LUT[code as usize] as f64 * scale);
        }
    }
    Tensor::from_vec(out, (rows.len(), k), &Device::Cpu).unwrap()
}

fn host_f64(t: &Tensor, m: usize, cols: usize) -> Vec<f64> {
    t.reshape((m, cols))
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f64>()
        .unwrap()
}

#[derive(Default)]
struct Stats {
    num: f64,
    den: f64,
    max_abs: f64,
    max_ratio_to_bound: f64,
}

impl Stats {
    fn rel_rms(&self) -> f64 {
        (self.num / self.den.max(1e-300)).sqrt()
    }
}

/// Compare `got` (`[m, n]`) on the reference rows; `bound` enforces the declared per-element
/// tolerance (the GEMV) or only measures (the cuBLASLt delta).
fn compare(
    got: &[f64],
    n: usize,
    rows: &[usize],
    reference: &[f64],
    abs_dot: &[f64],
    k: usize,
    enforce: Option<&str>,
) -> Stats {
    let mut s = Stats::default();
    let m = got.len() / n;
    for mi in 0..m {
        for (j, &r) in rows.iter().enumerate() {
            let want = reference[mi * rows.len() + j];
            let err = (got[mi * n + r] - want).abs();
            s.num += err * err;
            s.den += want * want;
            s.max_abs = s.max_abs.max(err);
            let bound = gemv_abs_bound(want, abs_dot[mi * rows.len() + j], k);
            s.max_ratio_to_bound = s.max_ratio_to_bound.max(err / bound);
            if let Some(what) = enforce {
                assert!(
                    err <= bound,
                    "{what}: m={mi} row {r}: |{} - {want}| = {err} > declared bound {bound}",
                    got[mi * n + r]
                );
            }
        }
    }
    s
}

/// AC1: GEMV vs the dequantize-then-matmul reference on every 27B projection shape (and the edge
/// shapes) for rows 1..=8, under the declared tolerance; the cuBLASLt delta is recorded alongside.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn gemv_matches_the_dequant_reference_on_every_qwen38_27b_projection_shape() {
    let _guard = lock();
    let Some((device, format)) = nvfp4() else {
        candle_quant_kernels::skip_without_sm120("no sm_120 CUDA device");
        #[cfg(feature = "model-inference-proof")]
        crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/tests/nvfp4_gemv.rs:226 (gemv_matches_the_dequant_reference_on_every_qwen38_27b_projection_shape): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
        return;
    };
    device.set_seed(24_136).unwrap();
    let mut table = Vec::new();
    let shapes: Vec<_> = qwen38_27b_projection_shapes()
        .into_iter()
        .chain(EDGE_SHAPES.iter().copied())
        .collect();
    let mut seen = std::collections::HashSet::new();
    for (name, n, k) in shapes {
        if !seen.insert((n, k)) {
            continue; // v_proj repeats k_proj, out_proj repeats o_proj
        }
        let p = Projection::load_as(weight(n, k, &device), None, Some(&format)).unwrap();
        assert_eq!(p.kind(), ProjectionKind::Nvfp4);
        let Projection::Nvfp4(w) = &p else {
            unreachable!()
        };
        let rows = reference_rows(n);
        let w_ref = dequant_rows(w, &rows);
        for m in 1..=NVFP4_GEMV_MAX_ROWS {
            let x = activation(m, k, &device);
            set_nvfp4_gemv(Some(true));
            let before = nvfp4_path_tally();
            let y_gemv = p.forward(&x).unwrap();
            let d = nvfp4_path_tally().since(&before);
            assert_eq!((d.gemv, d.cublaslt), (1, 0), "{name} m={m} ran the GEMV");
            set_nvfp4_gemv(Some(false));
            let y_lt = p.forward(&x).unwrap();
            set_nvfp4_gemv(None);
            assert_eq!(y_gemv.dims(), &[1, m, n]);
            assert_eq!(y_gemv.dtype(), DType::BF16);

            let xh = x
                .reshape((m, k))
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap()
                .to_dtype(DType::F64)
                .unwrap();
            let reference = xh.matmul(&w_ref.t().unwrap()).unwrap();
            let abs_dot = xh
                .abs()
                .unwrap()
                .matmul(&w_ref.abs().unwrap().t().unwrap())
                .unwrap();
            let reference = reference.flatten_all().unwrap().to_vec1::<f64>().unwrap();
            let abs_dot = abs_dot.flatten_all().unwrap().to_vec1::<f64>().unwrap();
            let what = format!("{name} [{n},{k}] m={m}");
            let gemv = compare(
                &host_f64(&y_gemv, m, n),
                n,
                &rows,
                &reference,
                &abs_dot,
                k,
                Some(&what),
            );
            assert!(
                gemv.rel_rms() <= GEMV_REL_RMS_TOL,
                "{what}: rel-RMS {} > {GEMV_REL_RMS_TOL}",
                gemv.rel_rms()
            );
            let lt = compare(
                &host_f64(&y_lt, m, n),
                n,
                &rows,
                &reference,
                &abs_dot,
                k,
                None,
            );
            let y_g = host_f64(&y_gemv, m, n);
            let y_l = host_f64(&y_lt, m, n);
            let (mut dn, mut dd) = (0f64, 0f64);
            for (a, b) in y_g.iter().zip(&y_l) {
                dn += (a - b) * (a - b);
                dd += b * b;
            }
            let gemv_vs_cublaslt = (dn / dd.max(1e-300)).sqrt();
            eprintln!(
                "[nvfp4_gemv parity] {what:<44} gemv rel-RMS {:.3e} (max |err| {:.3e}, {:.3} of \
                 bound) | cuBLASLt W4A4 rel-RMS {:.3e} | gemv vs cuBLASLt {:.3e}",
                gemv.rel_rms(),
                gemv.max_abs,
                gemv.max_ratio_to_bound,
                lt.rel_rms(),
                gemv_vs_cublaslt
            );
            table.push(json!({
                "projection": name,
                "n": n,
                "k": k,
                "rows": m,
                "reference_rows_checked": rows.len(),
                "gemv_rel_rms": gemv.rel_rms(),
                "gemv_max_abs_err": gemv.max_abs,
                "gemv_max_err_over_declared_bound": gemv.max_ratio_to_bound,
                "cublaslt_w4a4_rel_rms": lt.rel_rms(),
                "cublaslt_w4a4_max_abs_err": lt.max_abs,
                "gemv_vs_cublaslt_rel_rms": gemv_vs_cublaslt,
            }));
        }
    }
    if let Ok(path) = std::env::var("NVFP4_GEMV_PARITY_OUTPUT") {
        let doc = json!({
            "suite": "nvfp4_gemv_parity",
            "story": "sc-24136",
            "label": std::env::var("NVFP4_GEMV_LABEL").unwrap_or_else(|_| "RTX Pro 6000 / sm_120".into()),
            "declared_tolerance": {
                "rel_rms_max": GEMV_REL_RMS_TOL,
                "per_element": "|y - ref| <= |ref|/128 + K * 2^-24 * sum_k |x*W|",
                "reference": "f64 x · dequant(W)^T over the resident weight read back through the codec",
            },
            "weights": "Normal(0, 0.02) bf16, quantized at load; activations Normal(0, 1) bf16",
            "rows": table,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
        eprintln!("[nvfp4_gemv parity] wrote {path}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED gemv_matches_the_dequant_reference_on_every_qwen38_27b_projection_shape");
}

/// One NVFP4 weight and its activations, made so that the exact products are known without the
/// packer: every activation is `code x block scale x 2^-6`, with a code of magnitude 6 per block.
struct Operands {
    codes: Vec<u8>,
    scales: Vec<u8>,
    x: Vec<f32>,
}

/// How the products of one output row are signed.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Signs {
    /// The second half of the columns repeats the first with a negated activation. The exact sum
    /// is 0, so the output is the accumulation error itself. Signs are random.
    Mixed,
    /// The same with positive products in the first half. The partial sums rise and fall, so
    /// rounding that leans toward zero cannot cancel.
    Ramp,
    /// No repeated half: ordinary sums.
    Free,
}

fn step(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 24) as u32
}

/// E4M3 bytes 24 to 87 hold 1/16 to 15: eight binades, so FP32 sums have to round.
fn block_scale(state: &mut u64) -> u8 {
    24 + (step(state) % 64) as u8
}

fn operands(n: usize, k: usize, rows: usize, packed: bool, signs: Signs) -> Operands {
    let state = &mut (0x9e37_79b9_7f4a_7c15 ^ ((n * 31 + k * 7 + rows) as u64));
    let half = if signs == Signs::Free { k } else { k / 2 };
    let sign = |state: &mut u64| {
        if signs == Signs::Ramp {
            0
        } else {
            (step(state) as u8 & 1) << 3
        }
    };
    let (mut codes, mut scales) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let (first, blocks) = (codes.len(), scales.len());
        for _ in 0..half / 2 {
            let (low, high) = (sign(state), sign(state));
            codes.push((step(state) as u8 & 0x77) | low | (high << 4));
        }
        scales.extend((0..half / NVFP4_BLOCK).map(|_| block_scale(state)));
        if half < k {
            codes.extend_from_within(first..);
            scales.extend_from_within(blocks..);
        }
    }
    let mut x = Vec::new();
    for _ in 0..rows {
        let first = x.len();
        while x.len() < first + half {
            let scale = e4m3_to_f32(block_scale(state)) / 64.;
            for i in 0..NVFP4_BLOCK {
                let code = if i == 0 { 7 } else { step(state) as u8 & 7 } | sign(state);
                x.push(if packed {
                    E2M1_LUT[code as usize] * scale
                } else {
                    // The scale has up to four significant bits, so the product is rounded to a
                    // BF16 activation here, before anything multiplies it.
                    let value = (128 + step(state) % 128) as f32 / 128. * scale;
                    let value = half::bf16::from_f32(value).to_f32();
                    if code & 8 == 0 {
                        value
                    } else {
                        -value
                    }
                });
            }
        }
        if half < k {
            x.extend_from_within(first..);
            x[first + half..].iter_mut().for_each(|v| *v = -*v);
        }
    }
    Operands { codes, scales, x }
}

const GLIMMER_GLOBAL: f32 = 0.0123;
const GLIMMER_INPUT: f32 = 1. / 64.;

/// `v` in BF16, rounded once: round to odd in FP32 first, so the second rounding decides alone.
fn bf16_once(v: f64) -> f64 {
    let near = v as f32;
    let odd = if near as f64 == v || near.to_bits() & 1 == 1 {
        near
    } else if (near as f64) < v {
        near.next_up()
    } else {
        near.next_down()
    };
    half::bf16::from_f32(odd).to_f64()
}

/// Roundings are bounded in units of `2^-24`, half the distance of neighbouring FP32 values.
const HALF_ULP: f64 = 1. / (1u64 << 24) as f64;
/// `glimmer_nvfp4_lora_steps.W4A16` and `W4A4`: products one tensor-core instruction adds, and
/// parallel running sums.
const W4A16_CHAINS: (usize, usize) = (16, 8);
const W4A4_CHAINS: (usize, usize) = (64, 1);

/// `glimmer_nvfp4_lora_steps.lean_limit`: root mean square, over column orders, of the one-sided
/// error when each partial sum loses `2u` of itself. A single order can exceed it.
fn lean_limit(peak: f64, norm: f64, k: usize, (products, lanes): (usize, usize)) -> f64 {
    let length = k.div_ceil(products * lanes);
    let steps = (length * lanes) as f64;
    let (mut drift, mut spread) = (0., 0.);
    for m in 1..=length {
        let share = m as f64 / steps;
        drift += share * share / length as f64;
        spread += share * (1. - share) / length as f64;
    }
    let spread = spread * k as f64 / (k - 1) as f64;
    2. * HALF_ULP * steps * (drift * peak * peak + spread * norm * norm).sqrt()
}

/// Grade one product `got` (`[rows, n]`) on its first and last eight rows. Returns the report and
/// whether every limit of [`gemv_and_cublaslt_errors_stay_inside_the_glimmer_bound`] holds.
fn glimmer_rounding(
    o: &Operands,
    (n, k, rows): (usize, usize, usize),
    signs: Signs,
    chains: (usize, usize),
    got: &[f64],
) -> (Value, bool) {
    const U: f64 = HALF_ULP;
    const TINY: f64 = f32::MIN_POSITIVE as f64;
    const GRADED: usize = 8;
    const ROW_TILE: usize = 1024;
    let graded: Vec<_> = (0..rows)
        .filter(|r| *r < GRADED || r + GRADED >= rows)
        .collect();
    let x: Vec<f64> = graded
        .iter()
        .flat_map(|r| &o.x[r * k..(r + 1) * k])
        .map(|v| *v as f64)
        .collect();
    let x = Tensor::from_vec(x, (graded.len(), k), &Device::Cpu).unwrap();
    // Every packed activation is a known code, so the input scale is part of `x` here.
    let factor = GLIMMER_GLOBAL as f64;
    // Every rounding may miss by 2u, as truncation does.
    let width = (2 * (k + 4)) as f64 * U;
    let gamma = width / (1. - width);
    let tiny = k as f64 * TINY;
    let (mut count, mut moved, mut signed, mut reaches) = (0usize, 0usize, 0f64, 0f64);
    let (mut square, mut to_bound, mut to_reach, mut leans) = (0f64, 0f64, 0f64, 0f64);
    let mut variance = 0f64;
    for first in (0..n).step_by(ROW_TILE) {
        let outputs = ROW_TILE.min(n - first);
        let w: Vec<f64> = (first * k..(first + outputs) * k)
            .map(|i| {
                let code = (o.codes[i / 2] >> (4 * (i % 2))) & 15;
                E2M1_LUT[code as usize] as f64 * e4m3_to_f32(o.scales[i / NVFP4_BLOCK]) as f64
            })
            .collect();
        let w = Tensor::from_vec(w, (outputs, k), &Device::Cpu).unwrap();
        let product = |x: &Tensor, w: &Tensor| {
            let y = x.matmul(&w.t().unwrap()).unwrap();
            y.flatten_all().unwrap().to_vec1::<f64>().unwrap()
        };
        let exact = product(&x, &w);
        let size = product(&x.abs().unwrap(), &w.abs().unwrap());
        let norm = product(&x.sqr().unwrap(), &w.sqr().unwrap());
        for (at, &row) in graded.iter().enumerate() {
            for j in 0..outputs {
                let i = at * outputs + j;
                let (y, value) = (exact[i] * factor, got[row * n + first + j]);
                let peak = match signs {
                    Signs::Mixed => 0.,
                    Signs::Ramp => size[i] / 2.,
                    Signs::Free => exact[i].abs(),
                };
                let bound = factor * (gamma * size[i] + tiny) + TINY;
                let steps = 4. * ((k - 1) as f64).sqrt() * (peak + norm[i].sqrt());
                let lean = factor * lean_limit(peak, norm[i].sqrt(), k, chains);
                let reach = U * factor * (steps + 6. * exact[i].abs()) + tiny + lean;
                // The root mean square error that the rounding count passes to Chebyshev's bound.
                let squares = (k - 1) as f64 * peak * peak + k as f64 * norm[i] / 4.;
                variance += (U * factor * squares.sqrt() + lean).powi(2);
                let (of_bound, of_reach) = if signs == Signs::Free {
                    // BF16 rounding hides the error, so only the cell of the result can be tested.
                    let ratio = |e: f64| {
                        let inside = bf16_once(y - e) <= value && value <= bf16_once(y + e);
                        if inside {
                            0.
                        } else {
                            f64::INFINITY
                        }
                    };
                    (ratio(bound), ratio(reach))
                } else {
                    assert_eq!(exact[i], 0.);
                    // `max` drops a NaN.
                    let e = if value.is_nan() {
                        f64::INFINITY
                    } else {
                        value.abs()
                    };
                    (e / bound, e / reach)
                };
                to_bound = to_bound.max(of_bound);
                to_reach = to_reach.max(of_reach);
                let error = value - bf16_once(y);
                moved += usize::from(error != 0.);
                signed += error;
                square += error * error;
                reaches += reach;
                leans += lean;
                count += 1;
            }
        }
    }
    let mean = signed / reaches;
    let lean = signed / count as f64 / (square / count as f64).sqrt().max(1e-300);
    let of_lean = signed / leans;
    let of_rms = (square / variance).sqrt();
    // For ordinary sums an error is a whole BF16 step, so neither says anything about the sum.
    let typical = signs == Signs::Free || (of_lean.abs() <= 1. && of_rms <= 1.);
    let inside = to_bound <= 1. && to_reach <= 1. && typical;
    let report = json!({
        "values": count, "moved": moved, "inside_the_bound": to_bound <= 1.,
        "inside_the_reach": to_reach <= 1., "max_error_over_bound": to_bound,
        "max_error_over_reach": to_reach, "mean_error_over_mean_reach": mean,
        "mean_error_over_mean_lean_limit": of_lean, "mean_error_over_rms_error": lean,
        "rms_error_over_rms_limit": of_rms,
    });
    (report, inside)
}

/// The rank-sized product `A x` of an adapter in FP32, by both native paths. The second half of the
/// columns repeats the first with negated activations, so the output is the accumulation error.
///
/// Section 4 takes these errors as round to nearest. The limits are `h`'s own bound for every value
/// and an eighth of `4 u sqrt(K-1) (peak + norm(p))` for the signed mean.
fn lora_rounding(device: &Device, k: usize, rows: usize, signs: Signs) -> Vec<(Value, bool)> {
    const RANK: usize = 16;
    assert_ne!(signs, Signs::Free);
    let state = &mut (0x2545_f491_4f6c_dd1d ^ ((k * 31 + rows) as u64));
    let mut plain = |scale: f32| {
        // 23 random bits, as the generated adapter has.
        let value = (step(state) % (1 << 23)) as f32 / (1 << 23) as f32 * scale;
        if signs == Signs::Mixed && step(state) & 1 == 1 {
            -value
        } else {
            value
        }
    };
    let half: Vec<f32> = (0..k / 2 * RANK).map(|_| plain(15. / 1024.)).collect();
    let a_t = [half.as_slice(), &half].concat();
    let mut x = Vec::new();
    for _ in 0..rows {
        let row: Vec<f32> = (0..k / 2)
            .map(|_| half::bf16::from_f32(plain(4.)).to_f32())
            .collect();
        x.extend_from_slice(&row);
        x.extend(row.iter().map(|v| -v));
    }
    let on_host = |values: &[f32], shape: (usize, usize)| {
        let t = Tensor::from_slice(values, shape, &Device::Cpu).unwrap();
        t.to_dtype(DType::F64).unwrap()
    };
    let (wide_x, wide_a) = (on_host(&x, (rows, k)), on_host(&a_t, (k, RANK)));
    let product = |x: Tensor, a: Tensor| host_f64(&x.matmul(&a).unwrap(), rows, RANK);
    let size = product(wide_x.abs().unwrap(), wide_a.abs().unwrap());
    let norm = product(wide_x.sqr().unwrap(), wide_a.sqr().unwrap());

    let a_t = Tensor::from_slice(&a_t, (k, RANK), device).unwrap();
    let x = Tensor::from_slice(&x, (rows, k), device).unwrap();
    let blas = __model_proof_output!(x.matmul(&a_t)).unwrap();
    // With B the identity and scale 1 the residual is `A x` itself.
    let x = x.to_dtype(DType::BF16).unwrap();
    let base = Tensor::zeros((rows, RANK), DType::BF16, device).unwrap();
    let one = Tensor::eye(RANK, DType::F32, device).unwrap();
    let (_, fixed) = __model_proof_output!(
        candle_quant_kernels::block_gemv::peft_lora(&x, &base, &a_t, &one, 1.),
        pair
    )
    .unwrap();
    [("cublas", blas), ("fixed-order", fixed)]
        .into_iter()
        .map(|(path, h)| {
            assert_eq!(h.dtype(), DType::F32);
            let (mut largest, mut signed, mut square, mut reaches) = (0f64, 0f64, 0f64, 0f64);
            for (i, e) in host_f64(&h, rows, RANK).into_iter().enumerate() {
                let peak = if signs == Signs::Ramp {
                    size[i] / 2.
                } else {
                    0.
                };
                let spread = HALF_ULP * (peak + norm[i].sqrt());
                let bound = 9. * (2. * k as f64).sqrt() * spread;
                let ratio = if e.is_nan() {
                    f64::INFINITY
                } else {
                    e.abs() / bound
                };
                largest = largest.max(ratio);
                signed += e;
                square += e * e;
                reaches += 4. * ((k - 1) as f64).sqrt() * spread;
            }
            let (mean, count) = (signed / reaches, (rows * RANK) as f64);
            let report = json!({
                "path": path, "values": rows * RANK, "max_error_over_bound": largest,
                "mean_error_over_mean_reach": mean,
                "mean_error_over_rms_error": signed / count / (square / count).sqrt().max(1e-300),
            });
            (report, largest <= 1. && mean.abs() <= 0.125)
        })
        .collect()
}

/// The activation rows of one cuBLASLt product for the registered prompts. The decoder cuts a prompt
/// into blocks of 256 rows and at each image and video. The loader accepts up to 1,024 rows, so the
/// whole prompts in tiles of that size are here too, although the decoder never sends them.
fn prompt_rows() -> BTreeSet<usize> {
    const BLOCK: usize = candle_layers::attention::EAGER_ATTN_QUERY_CHUNK_SIZE;
    const TILE: usize = candle_llm::modelopt::glimmer::MAX_ACTIVATION_ROWS;
    let text = include_str!("../../testdata/glimmer/reference_inputs.json");
    let cases: Value = serde_json::from_str(text).unwrap();
    let mut rows = BTreeSet::new();
    let mut cut = |from: usize, to: usize, size: usize| {
        rows.extend((from..to).step_by(size).map(|start| size.min(to - start)));
    };
    for case in cases.as_array().unwrap() {
        let (prompt, mut at) = (case["input_ids"].as_array().unwrap().len(), 0);
        cut(0, prompt, TILE);
        for item in case["media"].as_array().unwrap() {
            let ranges: Vec<[usize; 2]> =
                serde_json::from_value(item["token_ranges"].clone()).unwrap();
            for [start, stop] in ranges {
                cut(at, start, BLOCK);
                cut(start, stop, BLOCK);
                at = stop;
            }
        }
        cut(at, prompt, BLOCK);
    }
    rows
}

#[test]
fn the_registered_prompts_give_these_product_sizes() {
    let blocks = [2, 7, 8, 9, 57, 150, 156, 157, 206, 212, 256];
    let tiles = [156, 159, 176, 206, 313, 724, 777, 1024];
    assert_eq!(prompt_rows(), blocks.into_iter().chain(tiles).collect());
}

/// Errors with random signs have no mean, so only their root mean square can refuse them.
#[test]
fn the_rms_limit_refuses_errors_without_a_mean() {
    // Enough blocks that every output has a similar norm.
    let shape = (16, 4096, 8);
    for (signs, chains) in [(Signs::Mixed, W4A4_CHAINS), (Signs::Ramp, W4A16_CHAINS)] {
        let o = operands(shape.0, shape.1, shape.2, true, signs);
        let run = |size: f64| {
            let got: Vec<_> = (0..shape.0 * shape.2)
                .map(|i| if (i + i / 16) % 2 == 0 { size } else { -size })
                .collect();
            glimmer_rounding(&o, shape, signs, chains, &got)
        };
        let of = |report: &Value, name: &str| report[name].as_f64().unwrap().abs();
        let unit = 1e-9;
        let scale = unit / of(&run(unit).0, "rms_error_over_rms_limit");
        assert!(run(0.9 * scale).1);
        let (report, inside) = run(1.1 * scale);
        assert!(!inside);
        assert_eq!(report["inside_the_bound"], true);
        assert_eq!(report["inside_the_reach"], true);
        assert!(of(&report, "mean_error_over_mean_lean_limit") < 1e-6);
    }
}

/// Every generated activation is a BF16 value, so the device multiplies what the FP64 result uses.
#[test]
fn glimmer_operands_hold_bf16_activations() {
    for signs in [Signs::Mixed, Signs::Ramp, Signs::Free] {
        for packed in [false, true] {
            let o = operands(16, 256, 8, packed, signs);
            assert!(o.x.iter().all(|v| half::bf16::from_f32(*v).to_f32() == *v));
        }
    }
    // Two chains of two instructions: shares 1/4 and 1/2.
    let of = |peak, norm| lean_limit(peak, norm, 64, (16, 2)) / (8. * HALF_ULP);
    assert!((of(3., 0.) - 3. * (5f64 / 32.).sqrt()).abs() < 1e-12);
    assert!((of(0., 2.) - 2. * (7f64 / 32. * 64. / 63.).sqrt()).abs() < 1e-12);
}

/// Glimmer's NVFP4 products against section 3 of `nvfp4_lora_layers_v1.md`, on generated operands
/// of the real widths: the W4A16 kernel for one-token and prompt rows, and the cuBLASLt W4A4
/// product. NVIDIA leaves the order and rounding of tensor-core sums unspecified, so section 3 allows
/// errors that lean. The FP32 product `A x` of section 4 is measured beside them.
///
/// The limits. The first four were fixed before the second draft's first run, the last with the row
/// counts of [`prompt_rows`] before the third:
///
/// 1. every error is at most the worst case `B`, with `2u` for each rounding;
/// 2. every error is at most the reach of the rounding count, `4 u sqrt(K-1) (peak + norm(p))` plus
///    [`lean_limit`], where `peak` stands for the largest partial sum: 0, half the sum of
///    magnitudes, or `|y|`;
/// 3. the signed mean error is at most the mean of [`lean_limit`];
/// 4. for `A x`, every error is at most `h`'s bound and the signed mean at most an eighth of the
///    mean reach without a lean: FP32 arithmetic must round to nearest;
/// 5. for exact sums of 0, the root mean square error is at most the root mean square of
///    `u sqrt((K-1) peak^2 + K norm(p)^2 / 4) + lean`, which the rounding count passes to
///    Chebyshev's bound. Errors toward zero cancel in the mean of limit 3 when signs are random.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn gemv_and_cublaslt_errors_stay_inside_the_glimmer_bound() {
    use candle_quant_kernels::{nvfp4_weight::MixedModelOptContext, Nvfp4Tensor};
    let _guard = lock();
    let Ok(device) = Device::new_cuda(0) else {
        candle_quant_kernels::skip_without_sm120("no CUDA device");
        #[cfg(feature = "model-inference-proof")]
        crate::model_proof::missing_required_work("gemv_and_cublaslt_errors_stay_inside_the_glimmer_bound: no CUDA device, so no product was measured.");
        return;
    };
    let context = MixedModelOptContext::require(&device).unwrap();
    let (mut table, mut failures) = (Vec::new(), Vec::new());
    for (name, n, k, packed) in [
        ("q_proj", 4096, 6656, false),
        ("k_proj", 256, 6656, false),
        ("o_proj", 6656, 4096, false),
        ("mlp.gate_proj", 19_968, 6656, true),
        ("mlp.down_proj", 6656, 19_968, true),
    ] {
        let mut counts = BTreeSet::from([1, 8, 256]);
        if packed {
            counts.append(&mut prompt_rows());
        }
        for signs in [Signs::Mixed, Signs::Ramp, Signs::Free] {
            for &rows in &counts {
                let o = operands(n, k, rows, packed, signs);
                let weight = context
                    .stage_nvfp4(n, k, GLIMMER_GLOBAL, |r| {
                        Nvfp4Tensor::from_modelopt_parts(
                            &o.codes[r.start * k / 2..r.end * k / 2],
                            &o.scales[r.start * k / NVFP4_BLOCK..r.end * k / NVFP4_BLOCK],
                            GLIMMER_GLOBAL,
                            r.len(),
                            k,
                        )
                    })
                    .unwrap();
                let x = Tensor::from_slice(&o.x, (rows, k), &device)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                assert_eq!(
                    host_f64(&x, rows, k),
                    o.x.iter().map(|v| *v as f64).collect::<Vec<_>>(),
                    "the activations changed on their way to BF16"
                );
                let chains = if packed { W4A4_CHAINS } else { W4A16_CHAINS };
                let y = if packed {
                    __model_proof_output!(weight.forward_modelopt_static(&x, GLIMMER_INPUT))
                        .unwrap()
                } else {
                    __model_proof_output!(weight.forward_w4a16(&x)).unwrap()
                };
                assert_eq!(y.dtype(), DType::BF16);
                let (report, inside) =
                    glimmer_rounding(&o, (n, k, rows), signs, chains, &host_f64(&y, rows, n));
                let what = format!("{name} [{n},{k}] rows={rows} {signs:?}");
                eprintln!("[glimmer nvfp4 rounding] {what} inside={inside} {report}");
                if !inside {
                    failures.push(what.clone());
                }
                table.push(json!({
                    "operands": what, "path": if packed { "cublaslt-w4a4" } else { "gemv-w4a16" },
                    "inside": inside, "result": report,
                }));
            }
        }
    }
    for k in [4096, 6656, 19_968] {
        for signs in [Signs::Mixed, Signs::Ramp] {
            for rows in [1, 8, 256] {
                for (report, inside) in lora_rounding(&device, k, rows, signs) {
                    let what = format!(
                        "A x [16,{k}] rows={rows} {signs:?} {}",
                        report["path"].as_str().unwrap()
                    );
                    eprintln!("[glimmer nvfp4 rounding] {what} inside={inside} {report}");
                    if !inside {
                        failures.push(what.clone());
                    }
                    table.push(json!({
                        "operands": what, "path": report["path"], "inside": inside, "result": report,
                    }));
                }
            }
        }
    }
    if let Ok(path) = std::env::var("GLIMMER_NVFP4_ROUNDING_OUTPUT") {
        let doc = json!({"suite": "glimmer_nvfp4_rounding", "failures": failures, "rows": table});
        std::fs::write(&path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
    }
    assert!(failures.is_empty(), "beyond a limit: {failures:?}");

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED gemv_and_cublaslt_errors_stay_inside_the_glimmer_bound"
    );
}

/// The dispatch rule, visible in telemetry: ≤ 8 bf16 rows → GEMV; more rows (a prefill), an f32
/// activation or the switch off → cuBLASLt with the reason. The outputs agree either way.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn dispatch_takes_the_gemv_for_decode_rows_and_cublaslt_otherwise_visibly() {
    let _guard = lock();
    let Some((device, format)) = nvfp4() else {
        candle_quant_kernels::skip_without_sm120("no sm_120 CUDA device");
        #[cfg(feature = "model-inference-proof")]
        crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/tests/nvfp4_gemv.rs:355 (dispatch_takes_the_gemv_for_decode_rows_and_cublaslt_otherwise_visibly): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
        return;
    };
    let (n, k) = (256, 512);
    let p = Projection::load_as(weight(n, k, &device), None, Some(&format)).unwrap();
    let run = |x: &Tensor, switch: bool| {
        set_nvfp4_gemv(Some(switch));
        let before = nvfp4_path_tally();
        let y = p.forward(x).unwrap();
        set_nvfp4_gemv(None);
        (y, nvfp4_path_tally().since(&before))
    };
    for m in [1, 3, 5, 7, 8] {
        let (_, d) = run(&activation(m, k, &device), true);
        assert_eq!(d.label(), "gemv", "m={m}");
        assert_eq!(d.cublaslt_reason, None);
    }
    for m in [9, 16, 97] {
        let (y, d) = run(&activation(m, k, &device), true);
        assert_eq!(y.dims(), &[1, m, n]);
        assert_eq!(d.label(), "cublaslt", "m={m}");
        assert_eq!(d.cublaslt_reason, Some("rows"), "m={m}");
    }
    let f32x = activation(1, k, &device).to_dtype(DType::F32).unwrap();
    let (y, d) = run(&f32x, true);
    assert_eq!(y.dtype(), DType::F32);
    assert_eq!((d.label(), d.cublaslt_reason), ("cublaslt", Some("dtype")));
    let x = activation(4, k, &device);
    let (y_off, d) = run(&x, false);
    assert_eq!(
        (d.label(), d.cublaslt_reason),
        ("cublaslt", Some("disabled"))
    );
    let (y_on, _) = run(&x, true);
    // Different arithmetic (W4A16 vs W4A4), same projection: close, not identical.
    let rel = ((&y_on.to_dtype(DType::F32).unwrap() - &y_off.to_dtype(DType::F32).unwrap())
        .unwrap()
        .sqr()
        .unwrap()
        .sum_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
        / y_off
            .to_dtype(DType::F32)
            .unwrap()
            .sqr()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap())
    .sqrt();
    assert!(rel < 0.2, "gemv vs cuBLASLt rel {rel}");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED dispatch_takes_the_gemv_for_decode_rows_and_cublaslt_otherwise_visibly");
}

/// The GEMV is compiled through the shared nvrtc seam, once per device, however many NVFP4
/// projections and row counts use it.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn gemv_compiles_once_per_device_through_the_seam() {
    let _guard = lock();
    let Some((device, format)) = nvfp4() else {
        candle_quant_kernels::skip_without_sm120("no sm_120 CUDA device");
        #[cfg(feature = "model-inference-proof")]
        crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/tests/nvfp4_gemv.rs:417 (gemv_compiles_once_per_device_through_the_seam): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
        return;
    };
    let Device::Cuda(dev) = &device else {
        unreachable!()
    };
    set_nvfp4_gemv(Some(true));
    for (n, k) in [(16, 64), (64, 256), (32, 1000)] {
        let p = Projection::load_as(weight(n, k, &device), None, Some(&format)).unwrap();
        for m in 1..=NVFP4_GEMV_MAX_ROWS {
            p.forward(&activation(m, k, &device)).unwrap();
        }
    }
    set_nvfp4_gemv(None);
    assert_eq!(NVFP4_GEMV_SRC.compile_attempts(dev), 1);
    assert!(matches!(NVFP4_GEMV_SRC.cached(dev), Some(Ok(_))));

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED gemv_compiles_once_per_device_through_the_seam");
}

fn time_us(device: &Device, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..5 {
        f();
    }
    device.synchronize().unwrap();
    let start = std::time::Instant::now();
    for _ in 0..iters {
        f();
    }
    device.synchronize().unwrap();
    start.elapsed().as_secs_f64() * 1e6 / iters as f64
}

/// Per-shape kernel microbench: µs per call and effective GB/s (packed weight + scales + bf16
/// activation in + bf16 output out, per call) for the GEMV and for the cuBLASLt W4A4 forward, on
/// every 27B projection shape at rows 1..=8.
///
/// **L2 caveat.** `time_us` times `iters` back-to-back calls against the *same* resident weight
/// between two device synchronizes (5 untimed warm-up calls first). For a projection whose packed
/// weight + scales fit in the GPU's L2 (roughly ≤ 50 MB on this hardware), the warm-up call leaves
/// it L2-resident for every timed call after it, so the reported GB/s for those shapes reflects L2
/// bandwidth, not HBM bandwidth — decode in the real model reads whichever projection the token
/// stream last touched, which is not reliably L2-resident. Treat the GB/s column as an
/// upper-bound / cache-hit figure for small projections, not a guarantee of that throughput
/// against cold HBM.
#[test]
#[ignore = "microbench: run in release on an idle sm_120 GPU (NVFP4_GEMV_BENCH_OUTPUT=<json>)"]
fn nvfp4_gemv_microbench() {
    let _guard = lock();
    let (device, format) = nvfp4().expect("an sm_120 CUDA device");
    device.set_seed(7).unwrap();
    let mut seen = std::collections::HashSet::new();
    let mut rows_json = Vec::new();
    for (name, n, k) in qwen38_27b_projection_shapes() {
        if !seen.insert((n, k)) {
            continue;
        }
        let p = Projection::load_as(weight(n, k, &device), None, Some(&format)).unwrap();
        let Projection::Nvfp4(w) = &p else {
            unreachable!()
        };
        let weight_bytes = w.resident_bytes() as f64;
        let iters = if n > 100_000 { 50 } else { 200 };
        for m in 1..=NVFP4_GEMV_MAX_ROWS {
            let x = activation(m, k, &device);
            let io_bytes = weight_bytes + (m * k * 2 + m * n * 2) as f64;
            let gemv = time_us(&device, iters, || {
                w.forward_gemv(&x).unwrap();
            });
            let lt = time_us(&device, iters, || {
                w.forward(&x).unwrap();
            });
            eprintln!(
                "[nvfp4_gemv bench] {name:<28} [{n:>6},{k:>5}] m={m}  gemv {gemv:>8.1} us \
                 ({:>6.0} GB/s)  cuBLASLt {lt:>8.1} us  ({:.2}x)",
                io_bytes / gemv / 1e3,
                lt / gemv
            );
            rows_json.push(json!({
                "projection": name,
                "n": n,
                "k": k,
                "rows": m,
                "bytes_per_call": io_bytes,
                "gemv": {"us_per_call": gemv, "effective_gb_per_s": io_bytes / gemv / 1e3},
                "cublaslt_w4a4": {"us_per_call": lt, "effective_gb_per_s": io_bytes / lt / 1e3},
                "speedup_vs_cublaslt": lt / gemv,
            }));
        }
    }
    if let Ok(path) = std::env::var("NVFP4_GEMV_BENCH_OUTPUT") {
        let doc = json!({
            "suite": "nvfp4_gemv_microbench",
            "story": "sc-24136",
            "label": std::env::var("NVFP4_GEMV_LABEL").unwrap_or_else(|_| "RTX Pro 6000 / sm_120".into()),
            "timing": "wall clock over N back-to-back calls between two device synchronizes, after 5 warm-up calls",
            "effective_bytes": "packed NVFP4 weight + UE4M3 scales + bf16 activation + bf16 output, per call",
            "rows": rows_json,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
        eprintln!("[nvfp4_gemv bench] wrote {path}");
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED nvfp4_gemv_microbench");
}
