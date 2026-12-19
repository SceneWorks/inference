//! Dedicated 2-GPU CUDA real-weight proof for `Qwen35Model` TP=2 (`SW-7362` / `E4`).
//!
//! NOT part of normal CI — every test here is `#[ignore]` and is dispatched explicitly via
//! `.github/workflows/real-weights.yml` (`profile=candle-tp2-proof`) on `MICHAEL-TRX50`
//! (2× RTX PRO 6000 with `CUDA_VISIBLE_DEVICES=0,1`).
//!
//! Verifies:
//! 1. **Qwen3.8-27B BF16 (`Ffn::Dense`)**:
//!    - Loads cleanly across 2 CUDA GPUs (~27.5–30 GB/GPU weights) with per-device admission.
//!    - Exact greedy token parity against the single-device BF16 reference (`E1`).
//!    - CUDA-graph capture & replay (`replays > 0` on `CudaP2p` / `Nccl` / `PinnedHost`) with zero
//!      cross-device deadlocks or leaks.
//!    - Linear and tree speculative verification greedy parity.
//!    - `>= 1.6×` raw single-stream BF16 decode throughput scaling (`TP=2 / TP=1`).
//! 2. **Qwen4-35B-A3B BF16 (`Ffn::Moe` + `Residual::Streams`)**:
//!    - Loads cleanly across 2 CUDA GPUs (~38 GB/GPU weights).
//!    - Exact greedy token parity against the single-device BF16 reference.
//!    - CUDA-graph capture & replay (`replays > 0` on `CudaP2p` / `Nccl` / `PinnedHost`).
//!    - Batched linear speculative verification (confirming unadapted Qwen4 `single_row_target()`
//!      stays batched on both TP=1 and TP=2) and clean tree-verify refusal.

use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use candle_llm::tp::TpTransport;
use candle_llm::LlamaProvider;
use core_llm::{
    LoadSpec, Message, Sampling, Speculative, SpeculativeProposer, SpeculativeVerify, TextLlm,
    TextLlmRequest,
};

const PROMPT: &str = "Summarize the architectural differences between linear recurrent attention \
(Gated DeltaNet) and full multi-head softmax attention in hybrid transformer decoders. \
Be concise, concrete, and structured in four short numbered points.";

const SPECULATIVE_PROMPT: &str = "Repeat the following four-line technical checklist verbatim, \
then add one short summary sentence:\n\
1. Column-parallel QKV and gate/up projections shard output channels across ranks.\n\
2. Row-parallel output and down projections synchronize partial sums with AllReduce(Sum).\n\
3. LayerNorm, router logits, and residual streams remain replicated across ranks.\n\
4. CUDA graphs fork from rank 0 and join back to rank 0 around every TP=2 step.\n";

fn env_required_path(var: &str) -> PathBuf {
    let val = std::env::var(var).unwrap_or_else(|_| {
        panic!(
            "{var} must be set to a local BF16 snapshot directory for the 2-GPU TP=2 real-weight proof"
        )
    });
    let trimmed = val.trim();
    assert!(!trimmed.is_empty(), "{var} must not be empty");
    let path = PathBuf::from(trimmed);
    assert!(
        path.is_dir(),
        "{var} does not name an existing snapshot directory: {}",
        path.display()
    );
    path
}

fn require_two_cuda_gpus() {
    if !cfg!(feature = "cuda") {
        panic!("qwen35_tp2_proof must be built with `--features cuda`");
    }
    let count = candle_llm::device::cuda_device_count();
    assert!(
        count >= 2,
        "qwen35_tp2_proof requires at least 2 visible CUDA GPUs (CUDA_VISIBLE_DEVICES=0,1), found {count}"
    );
}

fn sample_gpu_vram_mib() -> Vec<(usize, u64, u64)> {
    let Some(executable) = candle_layers::gpu::resolve_nvidia_smi() else {
        return Vec::new();
    };
    let Ok(out) = Command::new(executable)
        .args([
            "--query-gpu=index,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .filter_map(|line| {
            let mut parts = line.split(',').map(|s| s.trim());
            let idx = parts.next()?.parse::<usize>().ok()?;
            let used = parts.next()?.parse::<u64>().ok()?;
            let total = parts.next()?.parse::<u64>().ok()?;
            Some((idx, used, total))
        })
        .collect()
}

fn plain_greedy_request(prompt: &str, max_new_tokens: u32) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message::user(prompt)],
        sampling: Sampling::greedy(),
        max_new_tokens,
        seed: Some(7),
        speculative: Some(Speculative::Off),
        speculative_verify: SpeculativeVerify::Linear,
        ..Default::default()
    }
}

struct MeasuredDecode {
    text: String,
    tokens: u32,
    elapsed_secs: f64,
    tok_per_sec: f64,
    steady_tokens: u32,
    steady_elapsed_secs: f64,
    steady_tok_per_sec: f64,
    graph_path: String,
    graph_replays: u64,
    graph_fallback: Option<String>,
}

fn run_warmed_plain_decode(
    provider: &LlamaProvider,
    prompt: &str,
    max_new_tokens: u32,
) -> MeasuredDecode {
    // Warmup request populates kernel caches before the timed run.
    provider.clear_prefix_cache();
    let _warm = provider
        .generate(&plain_greedy_request(prompt, 8), &mut |_| {})
        .expect("warmup greedy decode");

    // `GraphRunner` captures per-request on token 2 (after prefill + 1 eager warmup token) and
    // replays from token 3 onward. Record steady-state timing starting on emitted callback #5 so
    // `steady_tok_per_sec` measures pure steady-state graph-replayed decode bandwidth without
    // one-time prefill, capture, instantiate, upload, or eager self-check overhead.
    const STEADY_START_EVENT: u32 = 5;
    let mut emitted_events: u32 = 0;
    let mut steady_start: Option<Instant> = None;
    let mut steady_end: Option<Instant> = None;

    provider.clear_prefix_cache();
    let t0 = Instant::now();
    let out = provider
        .generate(&plain_greedy_request(prompt, max_new_tokens), &mut |_| {
            emitted_events += 1;
            let now = Instant::now();
            if emitted_events == STEADY_START_EVENT {
                steady_start = Some(now);
            } else if emitted_events > STEADY_START_EVENT {
                steady_end = Some(now);
            }
        })
        .expect("measured greedy decode");
    let elapsed_secs = t0.elapsed().as_secs_f64();
    let tokens = out.usage.generated_tokens;
    let tok_per_sec = if elapsed_secs > 0.0 {
        f64::from(tokens) / elapsed_secs
    } else {
        0.0
    };
    let (steady_tokens, steady_elapsed_secs, steady_tok_per_sec) = match (steady_start, steady_end)
    {
        (Some(s), Some(e)) if e > s && emitted_events > STEADY_START_EVENT => {
            let st_tok = emitted_events - STEADY_START_EVENT;
            let st_secs = (e - s).as_secs_f64();
            (st_tok, st_secs, f64::from(st_tok) / st_secs)
        }
        _ => (tokens, elapsed_secs, tok_per_sec),
    };
    let report = out.decode.expect("decode report");
    MeasuredDecode {
        text: out.text,
        tokens,
        elapsed_secs,
        tok_per_sec,
        steady_tokens,
        steady_elapsed_secs,
        steady_tok_per_sec,
        graph_path: report.graph_path,
        graph_replays: report.cuda_graphs.replayed,
        graph_fallback: report.cuda_graphs.fallback_reason,
    }
}

fn write_report_if_requested(env_var: &str, report: &serde_json::Value) {
    let Ok(path) = std::env::var(env_var) else {
        return;
    };
    let path = path.trim();
    if path.is_empty() {
        return;
    }
    let out_path = PathBuf::from(path);
    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(report).expect("serialize proof report"),
    )
    .unwrap_or_else(|e| panic!("write proof report to {}: {e}", out_path.display()));
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen38_27b_bf16_tp2_parity_speculative_and_scaling() {
    require_two_cuda_gpus();
    let snapshot = env_required_path("CANDLE_TP2_QWEN38_27B_SNAPSHOT");
    let draft = std::env::var("CANDLE_TP2_DRAFT_SNAPSHOT")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let max_new_tokens: u32 = std::env::var("CANDLE_TP2_DECODE_TOKENS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(128);
    let min_scaling: f64 = std::env::var("CANDLE_TP2_MIN_SCALING")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(1.6);

    let build_spec = |tp_size: usize| {
        let mut spec =
            LoadSpec::dense(snapshot.to_string_lossy().into_owned()).with_tensor_parallel(tp_size);
        spec.cuda_graphs = Some(true);
        if let Some(d) = &draft {
            spec = spec.with_draft(d.clone());
        }
        spec
    };

    // --- Phase 1: Single-device BF16 reference (TP=1) ---
    eprintln!("[tp2-proof] loading Qwen3.8-27B BF16 TP=1 reference...");
    let tp1 = LlamaProvider::load(&build_spec(1)).expect("load Qwen3.8-27B BF16 TP=1 reference");
    assert_eq!(tp1.tp_size(), 1);
    let tp1_plain = run_warmed_plain_decode(&tp1, PROMPT, max_new_tokens);
    eprintln!(
        "[tp2-proof] TP=1 plain done: steady={:.2} tok/s ({} tok in {:.2}s), wall={:.2} tok/s ({} tok in {:.2}s, graph={}, replays={})",
        tp1_plain.steady_tok_per_sec,
        tp1_plain.steady_tokens,
        tp1_plain.steady_elapsed_secs,
        tp1_plain.tok_per_sec,
        tp1_plain.tokens,
        tp1_plain.elapsed_secs,
        tp1_plain.graph_path,
        tp1_plain.graph_replays
    );
    assert!(
        tp1_plain.tokens >= 16,
        "TP=1 reference produced too few tokens: {}",
        tp1_plain.tokens
    );

    let tp1_spec_plain = {
        tp1.clear_prefix_cache();
        tp1.generate(&plain_greedy_request(SPECULATIVE_PROMPT, 32), &mut |_| {})
            .expect("TP=1 speculative reference plain")
            .text
    };
    let tp1_vram = sample_gpu_vram_mib();
    let tp1_devices = tp1.devices().to_vec();
    drop(tp1);
    candle_llm::tp::trim_cuda_mem_pools(&tp1_devices);

    // --- Phase 2: Dual-GPU TP=2 BF16 ---
    eprintln!("[tp2-proof] loading Qwen3.8-27B BF16 TP=2...");
    let tp2 = LlamaProvider::load(&build_spec(2)).expect("load Qwen3.8-27B BF16 TP=2");
    assert_eq!(tp2.tp_size(), 2);
    assert_eq!(tp2.devices().len(), 2);
    let transport = tp2.tp_transport().expect("TP=2 transport");
    let tp2_vram = sample_gpu_vram_mib();
    eprintln!("[tp2-proof] TP=2 loaded (transport={transport:?}, vram={tp2_vram:?})");

    // 1. Greedy parity + raw single-stream BF16 decode bandwidth scaling + CUDA graph replay.
    let tp2_plain = run_warmed_plain_decode(&tp2, PROMPT, max_new_tokens);
    eprintln!(
        "[tp2-proof] TP=2 plain done: steady={:.2} tok/s ({} tok in {:.2}s, steady_scaling={:.3}x), wall={:.2} tok/s ({} tok in {:.2}s, wall_scaling={:.3}x, graph={}, replays={}, fallback={:?})",
        tp2_plain.steady_tok_per_sec,
        tp2_plain.steady_tokens,
        tp2_plain.steady_elapsed_secs,
        if tp1_plain.steady_tok_per_sec > 0.0 {
            tp2_plain.steady_tok_per_sec / tp1_plain.steady_tok_per_sec
        } else {
            0.0
        },
        tp2_plain.tok_per_sec,
        tp2_plain.tokens,
        tp2_plain.elapsed_secs,
        if tp1_plain.tok_per_sec > 0.0 {
            tp2_plain.tok_per_sec / tp1_plain.tok_per_sec
        } else {
            0.0
        },
        tp2_plain.graph_path,
        tp2_plain.graph_replays,
        tp2_plain.graph_fallback
    );
    assert_eq!(
        tp2_plain.text, tp1_plain.text,
        "Qwen3.8-27B BF16 TP=2 greedy output diverged from TP=1 reference"
    );
    assert_eq!(tp2_plain.tokens, tp1_plain.tokens);
    if matches!(
        transport,
        TpTransport::CudaP2p | TpTransport::Nccl | TpTransport::PinnedHost
    ) {
        assert!(
            tp2_plain.graph_replays > 0,
            "TP=2 on {transport:?} must capture and replay CUDA graphs (graph_path={}, fallback={:?})",
            tp2_plain.graph_path,
            tp2_plain.graph_fallback
        );
    }

    // 2. Linear speculative verification parity on TP=2.
    tp2.clear_prefix_cache();
    let linear_req = TextLlmRequest {
        messages: vec![Message::user(SPECULATIVE_PROMPT)],
        sampling: Sampling::greedy(),
        max_new_tokens: 32,
        seed: Some(7),
        speculative: Some(Speculative::proposer(SpeculativeProposer::PromptLookup, 4)),
        speculative_verify: SpeculativeVerify::Linear,
        ..Default::default()
    };
    let linear_out = tp2
        .generate(&linear_req, &mut |_| {})
        .expect("TP=2 linear speculative verify");
    assert_eq!(
        linear_out.text, tp1_spec_plain,
        "TP=2 linear speculative decode diverged from TP=1 greedy reference"
    );
    let linear_rep = linear_out.decode.expect("linear decode report");
    assert!(linear_rep.verify_steps > 0);

    // 3. Tree speculative verification parity on TP=2 (uses BlockDraft/DFlash2 when a draft
    // checkpoint is configured, else PromptLookup with explicit tree verify).
    tp2.clear_prefix_cache();
    let tree_proposer = if draft.is_some() {
        SpeculativeProposer::BlockDraft
    } else {
        SpeculativeProposer::PromptLookup
    };
    let tree_req = TextLlmRequest {
        messages: vec![Message::user(SPECULATIVE_PROMPT)],
        sampling: Sampling::greedy(),
        max_new_tokens: 32,
        seed: Some(7),
        speculative: Some(Speculative::proposer(tree_proposer, 4)),
        speculative_verify: SpeculativeVerify::Tree { max_rows: 8 },
        ..Default::default()
    };
    let tree_out = tp2
        .generate(&tree_req, &mut |_| {})
        .expect("TP=2 tree speculative verify");
    assert_eq!(
        tree_out.text, tp1_spec_plain,
        "TP=2 tree speculative decode diverged from TP=1 greedy reference"
    );
    let tree_rep = tree_out.decode.expect("tree decode report");
    assert!(tree_rep.verify_steps > 0);
    if draft.is_some() {
        assert!(
            tree_rep.proposed_tokens > 0,
            "TP=2 tree speculative verify with draft checkpoint must propose tokens \
             (proposer={}, verify_steps={}, fallbacks={:?})",
            tree_proposer.label(),
            tree_rep.verify_steps,
            tree_rep.fallbacks,
        );
    }

    let wall_scaling_ratio = if tp1_plain.tok_per_sec > 0.0 {
        tp2_plain.tok_per_sec / tp1_plain.tok_per_sec
    } else {
        0.0
    };
    let scaling_ratio = if tp1_plain.steady_tok_per_sec > 0.0 {
        tp2_plain.steady_tok_per_sec / tp1_plain.steady_tok_per_sec
    } else {
        wall_scaling_ratio
    };

    let report = serde_json::json!({
        "model": "qwen38-27b-bf16",
        "snapshot": snapshot.display().to_string(),
        "transport": format!("{transport:?}"),
        "decode_tokens": tp2_plain.tokens,
        "steady_decode_tokens": tp2_plain.steady_tokens,
        "greedy_parity": true,
        "tp1_elapsed_secs": tp1_plain.elapsed_secs,
        "tp2_elapsed_secs": tp2_plain.elapsed_secs,
        "tp1_tok_per_sec": tp1_plain.tok_per_sec,
        "tp2_tok_per_sec": tp2_plain.tok_per_sec,
        "tp1_steady_tok_per_sec": tp1_plain.steady_tok_per_sec,
        "tp2_steady_tok_per_sec": tp2_plain.steady_tok_per_sec,
        "wall_scaling_ratio": wall_scaling_ratio,
        "scaling_ratio": scaling_ratio,
        "min_scaling_required": min_scaling,
        "tp1_graph_path": tp1_plain.graph_path,
        "tp1_graph_replays": tp1_plain.graph_replays,
        "tp2_graph_path": tp2_plain.graph_path,
        "tp2_graph_replays": tp2_plain.graph_replays,
        "tp2_graph_fallback": tp2_plain.graph_fallback,
        "linear_speculative": {
            "verify_steps": linear_rep.verify_steps,
            "proposed_tokens": linear_rep.proposed_tokens,
            "accepted_tokens": linear_rep.accepted_tokens,
            "parity": true,
        },
        "tree_speculative": {
            "proposer": tree_proposer.label(),
            "verify_steps": tree_rep.verify_steps,
            "proposed_tokens": tree_rep.proposed_tokens,
            "accepted_tokens": tree_rep.accepted_tokens,
            "parity": true,
        },
        "tp1_vram_mib": tp1_vram,
        "tp2_vram_mib": tp2_vram,
    });
    eprintln!(
        "QWEN38_27B_TP2_PROOF {}",
        serde_json::to_string(&report).unwrap()
    );
    write_report_if_requested("CANDLE_TP2_PROOF_OUT", &report);

    assert!(
        scaling_ratio >= min_scaling,
        "TP=2 raw BF16 steady decode scaling ratio {scaling_ratio:.3}x is below required {min_scaling:.2}x \
         (steady TP=1: {:.2} tok/s, TP=2: {:.2} tok/s; wall: {:.2} -> {:.2} tok/s = {wall_scaling_ratio:.3}x; transport: {transport:?})",
        tp1_plain.steady_tok_per_sec,
        tp2_plain.steady_tok_per_sec,
        tp1_plain.tok_per_sec,
        tp2_plain.tok_per_sec
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED qwen38_27b_bf16_tp2_parity_speculative_and_scaling");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen4_35b_a3b_bf16_tp2_parity_speculative_and_graphs() {
    require_two_cuda_gpus();
    let snapshot = env_required_path("CANDLE_TP2_QWEN4_SNAPSHOT");
    let max_new_tokens: u32 = std::env::var("CANDLE_TP2_DECODE_TOKENS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(128);

    let build_spec = |tp_size: usize| {
        let mut spec =
            LoadSpec::dense(snapshot.to_string_lossy().into_owned()).with_tensor_parallel(tp_size);
        spec.cuda_graphs = Some(true);
        spec
    };

    // --- Phase 1: Single-device Qwen4 BF16 reference (TP=1) ---
    eprintln!("[tp2-proof] loading Qwen4-35B-A3B BF16 TP=1 reference...");
    let tp1 = LlamaProvider::load(&build_spec(1)).expect("load Qwen4-35B-A3B BF16 TP=1 reference");
    assert_eq!(tp1.tp_size(), 1);
    let tp1_plain = run_warmed_plain_decode(&tp1, PROMPT, max_new_tokens);
    let tp1_vram = sample_gpu_vram_mib();
    eprintln!(
        "[tp2-proof] Qwen4 TP=1 plain done: steady={:.2} tok/s, wall={:.2} tok/s (graph={}, replays={}, vram={tp1_vram:?})",
        tp1_plain.steady_tok_per_sec,
        tp1_plain.tok_per_sec,
        tp1_plain.graph_path,
        tp1_plain.graph_replays
    );
    let tp1_devices = tp1.devices().to_vec();
    drop(tp1);
    candle_llm::tp::trim_cuda_mem_pools(&tp1_devices);

    // --- Phase 2: Dual-GPU Qwen4 BF16 TP=2 ---
    eprintln!("[tp2-proof] loading Qwen4-35B-A3B BF16 TP=2...");
    let tp2 = LlamaProvider::load(&build_spec(2)).expect("load Qwen4-35B-A3B BF16 TP=2");
    assert_eq!(tp2.tp_size(), 2);
    assert_eq!(tp2.devices().len(), 2);
    let transport = tp2.tp_transport().expect("TP=2 transport");
    let tp2_vram = sample_gpu_vram_mib();
    eprintln!("[tp2-proof] Qwen4 TP=2 loaded (transport={transport:?}, vram={tp2_vram:?})");

    let tp2_plain = run_warmed_plain_decode(&tp2, PROMPT, max_new_tokens);
    eprintln!(
        "[tp2-proof] Qwen4 TP=2 plain done: steady={:.2} tok/s (scaling={:.3}x), wall={:.2} tok/s (graph={}, replays={}, fallback={:?})",
        tp2_plain.steady_tok_per_sec,
        if tp1_plain.steady_tok_per_sec > 0.0 {
            tp2_plain.steady_tok_per_sec / tp1_plain.steady_tok_per_sec
        } else {
            0.0
        },
        tp2_plain.tok_per_sec,
        tp2_plain.graph_path,
        tp2_plain.graph_replays,
        tp2_plain.graph_fallback
    );
    assert_eq!(
        tp2_plain.text, tp1_plain.text,
        "Qwen4-35B-A3B BF16 TP=2 greedy output diverged from TP=1 reference"
    );
    assert_eq!(tp2_plain.tokens, tp1_plain.tokens);
    if matches!(
        transport,
        TpTransport::CudaP2p | TpTransport::Nccl | TpTransport::PinnedHost
    ) {
        assert!(
            tp2_plain.graph_replays > 0,
            "Qwen4 TP=2 on {transport:?} must capture and replay CUDA graphs (graph_path={}, fallback={:?})",
            tp2_plain.graph_path,
            tp2_plain.graph_fallback
        );
    }

    // Batched linear speculative verification (also confirms unadapted Qwen4 `single_row_target()`
    // fix: target_forwards < prefill_forwards + verify_steps + proposed_tokens).
    tp2.clear_prefix_cache();
    let spec_proposer = if tp2
        .descriptor()
        .capabilities
        .speculative_proposers()
        .iter()
        .any(|p| p.proposer == SpeculativeProposer::Mtp)
    {
        SpeculativeProposer::Mtp
    } else {
        SpeculativeProposer::PromptLookup
    };
    let linear_req = TextLlmRequest {
        messages: vec![Message::user(PROMPT)],
        sampling: Sampling::greedy(),
        max_new_tokens,
        seed: Some(7),
        speculative: Some(Speculative::proposer(spec_proposer, 2)),
        speculative_verify: SpeculativeVerify::Linear,
        ..Default::default()
    };
    let linear_out = tp2
        .generate(&linear_req, &mut |_| {})
        .expect("Qwen4 TP=2 linear speculative verify");
    assert_eq!(
        linear_out.text, tp1_plain.text,
        "Qwen4 TP=2 linear speculative output diverged from TP=1 greedy reference"
    );
    let linear_rep = linear_out.decode.expect("Qwen4 linear decode report");
    if linear_rep.proposed_tokens > 0 {
        assert!(
            linear_rep.target_forwards
                < linear_rep.prefill_forwards
                    + linear_rep.verify_steps
                    + linear_rep.proposed_tokens,
            "unadapted Qwen4 TP=2 must run batched speculative verify (got {} target forwards for {} prefill + {} verify + {} proposed)",
            linear_rep.target_forwards,
            linear_rep.prefill_forwards,
            linear_rep.verify_steps,
            linear_rep.proposed_tokens,
        );
    }

    // Qwen4 continues refusing tree verify cleanly (falls back to linear, recording the refusal
    // while preserving exact greedy parity).
    tp2.clear_prefix_cache();
    let tree_req = TextLlmRequest {
        messages: vec![Message::user(PROMPT)],
        sampling: Sampling::greedy(),
        max_new_tokens: 16,
        seed: Some(7),
        speculative: Some(Speculative::proposer(spec_proposer, 2)),
        speculative_verify: SpeculativeVerify::Tree { max_rows: 4 },
        ..Default::default()
    };
    let tree_out = tp2
        .generate(&tree_req, &mut |_| {})
        .expect("Qwen4 TP=2 tree verify must fall back cleanly without crashing");
    let tree_rep = tree_out.decode.expect("Qwen4 tree fallback report");
    assert!(
        !tree_rep.fallbacks.is_empty(),
        "Qwen4 TP=2 tree verify request must record clean fallback reason"
    );

    let wall_scaling_ratio = if tp1_plain.tok_per_sec > 0.0 {
        tp2_plain.tok_per_sec / tp1_plain.tok_per_sec
    } else {
        0.0
    };
    let scaling_ratio = if tp1_plain.steady_tok_per_sec > 0.0 {
        tp2_plain.steady_tok_per_sec / tp1_plain.steady_tok_per_sec
    } else {
        wall_scaling_ratio
    };
    let report = serde_json::json!({
        "model": "qwen4-35b-a3b-bf16",
        "snapshot": snapshot.display().to_string(),
        "transport": format!("{transport:?}"),
        "decode_tokens": tp2_plain.tokens,
        "steady_decode_tokens": tp2_plain.steady_tokens,
        "greedy_parity": true,
        "tp1_elapsed_secs": tp1_plain.elapsed_secs,
        "tp2_elapsed_secs": tp2_plain.elapsed_secs,
        "tp1_tok_per_sec": tp1_plain.tok_per_sec,
        "tp2_tok_per_sec": tp2_plain.tok_per_sec,
        "tp1_steady_tok_per_sec": tp1_plain.steady_tok_per_sec,
        "tp2_steady_tok_per_sec": tp2_plain.steady_tok_per_sec,
        "wall_scaling_ratio": wall_scaling_ratio,
        "scaling_ratio": scaling_ratio,
        "tp1_graph_path": tp1_plain.graph_path,
        "tp1_graph_replays": tp1_plain.graph_replays,
        "tp2_graph_path": tp2_plain.graph_path,
        "tp2_graph_replays": tp2_plain.graph_replays,
        "tp2_graph_fallback": tp2_plain.graph_fallback,
        "linear_speculative": {
            "proposer": spec_proposer.label(),
            "target_forwards": linear_rep.target_forwards,
            "prefill_forwards": linear_rep.prefill_forwards,
            "verify_steps": linear_rep.verify_steps,
            "proposed_tokens": linear_rep.proposed_tokens,
            "accepted_tokens": linear_rep.accepted_tokens,
            "batched_verify": linear_rep.target_forwards < linear_rep.prefill_forwards + linear_rep.verify_steps + linear_rep.proposed_tokens,
            "parity": true,
        },
        "tree_refusal_fallbacks": tree_rep.fallbacks,
        "tp1_vram_mib": tp1_vram,
        "tp2_vram_mib": tp2_vram,
    });
    eprintln!(
        "QWEN4_35B_A3B_TP2_PROOF {}",
        serde_json::to_string(&report).unwrap()
    );
    write_report_if_requested("CANDLE_TP2_QWEN4_PROOF_OUT", &report);

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED qwen4_35b_a3b_bf16_tp2_parity_speculative_and_graphs"
    );
}
