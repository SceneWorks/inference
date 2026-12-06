//! Stage-2 tests that run in every lane: the upstream-golden assembly parity (mock LM), the chunk
//! schedule, the repair, cancellation, and the candle-llm wiring over a tiny synthetic Llama. The
//! real-weight parity lives in `tests/stage2_real_weights.rs`; the Metal characterisation in
//! [`metal`].

use std::collections::HashMap;
use std::path::Path;

use candle_audio::candle_core::{DType, Device, Tensor};
use candle_audio::gen_core::{self, CancelFlag};

use super::*;
use crate::config::Assets;
use crate::tokens::{CODEBOOK_SIZE, CODEC_OFFSET};

// ---------------------------------------------------------------------------------------------
// The mock LM — the Rust twin of `MockModel` in scripts/reference/yue_stage2_reference.py.
// ---------------------------------------------------------------------------------------------

const MOCK_P: u64 = 4_194_301;
const MOCK_A: u64 = 2_654_435;

/// A deterministic integer "LM": row scores are a keyed permutation of `[0, P)`, plus `2P` on codes
/// `< 16` of the codebook after the last token's, unless `key % 8 == 0`. Exact in f32 (`3P < 2²⁴`).
#[derive(Default)]
pub(crate) struct MockLm {
    rows: Vec<Vec<u32>>,
    pub(crate) steps: usize,
    /// Trip this flag once `steps` reaches the given count (the cancellation test).
    pub(crate) cancel_at: Option<(usize, CancelFlag)>,
}

fn mock_scores(history: &[u32]) -> Vec<f32> {
    let n = history.len();
    let key = (n as u64 * 1_000_003
        + u64::from(history[n - 1]) * 7_919
        + u64::from(history[n - 2]) * 104_729)
        % MOCK_P;
    let last = history[n - 1];
    let expected = (CODEC_OFFSET..CODEC_OFFSET + 7 * CODEBOOK_SIZE)
        .contains(&last)
        .then(|| (last - CODEC_OFFSET) / CODEBOOK_SIZE + 1);
    let favoured = expected
        .filter(|_| !key.is_multiple_of(8))
        .map(|e| CODEC_OFFSET + e * CODEBOOK_SIZE);
    (STAGE2_SLICE_MIN..=STAGE2_SLICE_MAX)
        .map(|v| {
            let mut s = (u64::from(v) * MOCK_A + key) % MOCK_P;
            if favoured.is_some_and(|lo| (lo..lo + 16).contains(&v)) {
                s += 2 * MOCK_P;
            }
            s as f32
        })
        .collect()
}

impl Stage2Lm for MockLm {
    fn begin(&mut self, batch: usize, _capacity: usize) -> gen_core::Result<()> {
        self.rows = vec![Vec::new(); batch];
        Ok(())
    }

    fn step(&mut self, tokens: &[Vec<u32>]) -> gen_core::Result<Vec<Vec<f32>>> {
        assert_eq!(tokens.len(), self.rows.len(), "batch changed mid-group");
        self.steps += 1;
        if let Some((at, flag)) = &self.cancel_at {
            if self.steps >= *at {
                flag.cancel();
            }
        }
        Ok(self
            .rows
            .iter_mut()
            .zip(tokens)
            .map(|(row, t)| {
                row.extend(t);
                mock_scores(row)
            })
            .collect())
    }
}

fn fixture(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn hex_row(row: &[u32]) -> String {
    row.iter().map(|c| format!("{c:03x}")).collect()
}

/// **AC2** — upstream `stage2_inference` (verbatim, mock-driven) over three schedules: multi-row
/// groups + a partial last group + a ragged tail (937 frames, batch 2), one full chunk + tail
/// (337, batch 4), and a sub-chunk track (45). Every code of all 8 codebooks, and the number of
/// codes `fix_output` repaired, must match.
#[test]
fn upstream_chunking_batching_and_repair_reassemble_identically() {
    let golden = fixture("stage2_mock_reference.json");
    assert_eq!(golden["mock"]["p"], MOCK_P);
    assert_eq!(golden["mock"]["a"], MOCK_A);
    let cases = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let frames = case["frames"].as_u64().unwrap() as u32;
        let seed = case["cb0_seed"].as_u64().unwrap() as u32;
        let batch = case["batch_size"].as_u64().unwrap() as usize;
        let cb0: Vec<u32> = (0..frames)
            .map(|t| (t * 37 + (t * t) % 101 + seed) % CODEBOOK_SIZE)
            .collect();
        let (grid, repaired) =
            upsample_with(&mut MockLm::default(), &cb0, batch, &CancelFlag::new()).unwrap();
        grid.check_against(&cb0).unwrap();
        let want: Vec<&str> = case["codebooks_hex"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_str().unwrap())
            .collect();
        for (k, (row, want)) in grid.codebooks.iter().zip(&want).enumerate() {
            let got = hex_row(row);
            if got != *want {
                let t = (0..row.len())
                    .find(|&t| got[3 * t..3 * t + 3] != want[3 * t..3 * t + 3])
                    .unwrap();
                panic!(
                    "{name}: codebook {k} differs first at frame {t} (got {:?}, want {:?})",
                    &got[3 * t..3 * t + 3],
                    &want[3 * t..3 * t + 3]
                );
            }
        }
        assert_eq!(
            repaired as u64,
            case["repaired_codes"].as_u64().unwrap(),
            "{name}"
        );
        assert!(repaired > 0, "{name}: the case must exercise the repair");
    }
}

#[test]
fn chunk_plan_groups_full_chunks_then_the_ragged_tail() {
    let g = |start, rows, frames| ChunkGroup {
        start,
        rows,
        frames,
    };
    assert_eq!(
        chunk_plan(937, 2),
        [g(0, 2, 300), g(600, 1, 300), g(900, 1, 37)]
    );
    assert_eq!(chunk_plan(1200, 4), [g(0, 4, 300)]);
    assert_eq!(chunk_plan(1500, 4), [g(0, 4, 300), g(1200, 1, 300)]);
    assert_eq!(chunk_plan(45, 4), [g(0, 1, 45)]);
    assert_eq!(chunk_plan(300, 4), [g(0, 1, 300)]);
    assert!(chunk_plan(0, 4).is_empty());
    assert_eq!(
        chunk_plan(601, 0),
        [g(0, 1, 300), g(300, 1, 300), g(600, 1, 1)]
    );
}

#[test]
fn fix_output_uses_the_first_seen_most_frequent_unrepaired_value() {
    // Row 1: 5 and -3 both occur twice; 5 is seen first, so both invalid codes become 5.
    // Row 2: the invalid value 1500 dominates, so upstream "repairs" to it — the port then refuses.
    let grid = vec![
        vec![1, 2, 3],
        vec![5, -3, 7, -3, 5, 2000],
        vec![1500, 1500, 4],
    ];
    let (fixed, n) = fix_output(&grid);
    assert_eq!(fixed[0], [1, 2, 3]);
    assert_eq!(fixed[1], [5, 5, 7, 5, 5, 5]);
    assert_eq!(fixed[2], [1500, 1500, 4]);
    assert_eq!(n, 5);
}

#[test]
fn argmax_breaks_ties_to_the_lowest_id_and_refuses_nan() {
    assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), Some(1));
    assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), Some(0));
    assert_eq!(argmax(&[1.0, f32::NAN]), None);
    assert_eq!(argmax(&[]), None);
}

#[test]
fn a_repair_that_leaves_an_invalid_code_is_refused() {
    /// Always picks the last slice id (codebook 7): row 1 is all-invalid, so nothing can repair it.
    struct Stray(usize);
    impl Stage2Lm for Stray {
        fn begin(&mut self, batch: usize, _: usize) -> gen_core::Result<()> {
            self.0 = batch;
            Ok(())
        }
        fn step(&mut self, _: &[Vec<u32>]) -> gen_core::Result<Vec<Vec<f32>>> {
            let mut row = vec![0.0; SLICE_LEN];
            row[SLICE_LEN - 1] = 1.0;
            Ok(vec![row; self.0])
        }
    }
    let err = upsample_with(&mut Stray(0), &[1, 2, 3], 4, &CancelFlag::new()).unwrap_err();
    assert!(err.to_string().contains("repair left code"), "{err}");
}

#[test]
fn inputs_outside_codebook_zero_or_empty_are_refused() {
    let lm = &mut MockLm::default();
    assert!(upsample_with(lm, &[], 4, &CancelFlag::new()).is_err());
    assert!(upsample_with(lm, &[1, CODEBOOK_SIZE], 4, &CancelFlag::new()).is_err());
}

/// **R6** — a cancel raised mid-decode lands before the very next LM step.
#[test]
fn cancel_lands_before_the_next_lm_step() {
    let cancel = CancelFlag::new();
    let mut lm = MockLm {
        cancel_at: Some((10, cancel.clone())),
        ..MockLm::default()
    };
    let err = upsample_with(&mut lm, &[1; 700], 2, &cancel).unwrap_err();
    assert!(matches!(err, gen_core::Error::Canceled), "{err}");
    assert_eq!(lm.steps, 10, "no step may run after the cancel");
}

// ---------------------------------------------------------------------------------------------
// A tiny synthetic Llama through candle-llm.
// ---------------------------------------------------------------------------------------------

/// The real stage-2 vocabulary width (the slice needs `>= 53526`).
const VOCAB: usize = 83_840;
const HIDDEN: usize = 32;
const LAYERS: usize = 2;

fn synthetic_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": HIDDEN, "intermediate_size": 64, "num_attention_heads": 4,
        "num_hidden_layers": LAYERS, "num_key_value_heads": 2, "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": 8192,
        "tie_word_embeddings": false, "torch_dtype": "bfloat16",
        "bos_token_id": 1, "eos_token_id": 2
    })
}

/// Deterministic uniform `[-scale, scale)` values (SplitMix64).
fn uniform(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// The synthetic stage-2 weights. Random, except for the one piece of structure that makes the
/// teacher-forced loop meaningful: a codebook-`j` token's embedding carries a large component on
/// hidden dimension `j`, and the LM head scores codebook `j + 1` on that dimension — so, like the
/// real checkpoint, the model mostly places each residual in its own codebook (a structureless
/// random model strays so often that `fix_output` cannot repair the grid).
fn synthetic_tensors() -> HashMap<String, Tensor> {
    let (h, kv, ff) = (HIDDEN, HIDDEN / 2, 64);
    let mut t = HashMap::new();
    let mut seed = 1;
    let mut values = |len: usize, scale: f32| {
        seed += 1;
        uniform(seed, len, scale)
    };
    let mut embed = values(VOCAB * h, 0.3);
    let mut head = values(VOCAB * h, 0.3);
    let codec = CODEC_OFFSET as usize;
    for token in codec..codec + NUM_CODEBOOKS * CODEBOOK_SIZE as usize {
        let j = (token - codec) / CODEBOOK_SIZE as usize;
        embed[token * h + j] += 3.0;
        if j > 0 {
            head[token * h + j - 1] += 2.0;
        }
    }
    let tensor = |data: Vec<f32>, shape: (usize, usize)| {
        Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
    };
    t.insert(
        "model.embed_tokens.weight".into(),
        tensor(embed, (VOCAB, h)),
    );
    t.insert("lm_head.weight".into(), tensor(head, (VOCAB, h)));
    let ones = || Tensor::ones(h, DType::F32, &Device::Cpu).unwrap();
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        let s = 1.0 / (h as f32).sqrt();
        for (name, shape, scale) in [
            ("self_attn.q_proj", (h, h), s),
            ("self_attn.k_proj", (kv, h), s),
            ("self_attn.v_proj", (kv, h), s),
            ("self_attn.o_proj", (h, h), s),
            ("mlp.gate_proj", (ff, h), s),
            ("mlp.up_proj", (ff, h), s),
            ("mlp.down_proj", (h, ff), 1.0 / (ff as f32).sqrt()),
        ] {
            let data = values(shape.0 * shape.1, scale);
            t.insert(format!("{p}.{name}.weight"), tensor(data, shape));
        }
        t.insert(format!("{p}.input_layernorm.weight"), ones());
        t.insert(format!("{p}.post_attention_layernorm.weight"), ones());
    }
    t.insert("model.norm.weight".into(), ones());
    t
}

/// Write the synthetic model as a bf16 HF snapshot (config, tokenizer, safetensors) — the shape the
/// production loader reads.
pub(crate) fn write_synthetic_snapshot(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), synthetic_config().to_string()).unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{"version": "1.0", "added_tokens": [], "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"t0": 0}, "unk_token": "t0"}}"#,
    )
    .unwrap();
    let bf16: HashMap<String, Tensor> = synthetic_tensors()
        .into_iter()
        .map(|(k, v)| (k, v.to_dtype(DType::BF16).unwrap()))
        .collect();
    candle_audio::candle_core::safetensors::save(&bf16, dir.join("model.safetensors")).unwrap();
}

/// The synthetic snapshot as a [`CandleStage2Lm`] on `device`, computing in `dtype`.
pub(crate) fn synthetic_lm(dir: &Path, device: &Device, dtype: DType) -> CandleStage2Lm {
    let w = candle_llm::primitives::Weights::from_dir(dir, device).unwrap();
    let cfg = candle_llm::ModelConfig::from_dir(dir).unwrap();
    CandleStage2Lm::from_model(CausalLm::from_weights_dtype(&w, "", cfg, None, dtype).unwrap())
}

fn track(frames: u32) -> Vec<u32> {
    (0..frames).map(|t| (t * 53 + 7) % CODEBOOK_SIZE).collect()
}

/// **Production wiring** — `stage2::load` (tier resolution → `LlamaProvider::load` → the
/// teacher-forced loop) no longer refuses: over a tiered root holding a synthetic bf16 tier it
/// loads, and it upsamples a track into a valid grid whose row 0 is the input — dense, and with an
/// asserted Q8/Q4 that is not staged pre-quantized (quantized from `bf16/` on load). A root with
/// nothing staged is a load error, not a stub.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn production_load_upsamples_through_candle_llm() {
    let root = tempfile::tempdir().unwrap();
    write_synthetic_snapshot(&root.path().join("bf16"));
    let assets = Assets {
        stage1: root.path().join("absent-s1"),
        stage2: root.path().to_path_buf(),
        xcodec: root.path().join("absent-xc"),
    };
    let cb0 = track(12);
    for tier in [None, Some(Tier::Q8), Some(Tier::Q4)] {
        let mut stage2 = load(&assets, tier).unwrap();
        let grid = stage2.upsample(&cb0, &CancelFlag::new()).unwrap();
        grid.check_against(&cb0).unwrap();
    }
    let empty = Assets {
        stage2: root.path().join("absent-s2"),
        ..assets
    };
    assert!(load(&empty, None).is_err(), "nothing staged");

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage2::tests::production_load_upsamples_through_candle_llm");
}

/// **AC2 with a real LM** — batching is output-neutral: 2 full chunks + a ragged tail decoded as
/// one 2-row group produce exactly the grid of decoding every chunk alone.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn batched_length_groups_equal_single_row_decoding() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_snapshot(dir.path());
    let mut lm = synthetic_lm(dir.path(), &Device::Cpu, DType::F32);
    let cb0 = track(2 * CHUNK_FRAMES as u32 + 17);
    let cancel = CancelFlag::new();
    let (batched, _) = upsample_with(&mut lm, &cb0, 2, &cancel).unwrap();
    let (single, _) = upsample_with(&mut lm, &cb0, 1, &cancel).unwrap();
    batched.check_against(&cb0).unwrap();
    assert_eq!(batched, single);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage2::tests::batched_length_groups_equal_single_row_decoding");
}

/// The static-cache incremental decode computes the same logits as re-running the whole context
/// from scratch each step (upstream `generate` re-prefills every frame).
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn incremental_decode_matches_a_full_reprefill() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_snapshot(dir.path());
    let mut lm = synthetic_lm(dir.path(), &Device::Cpu, DType::F32);
    let cb0 = track(6);
    let d = characterise(&mut lm, &mut Reprefill::new(dir.path()), &cb0).unwrap();
    assert_eq!(d.positions, 6 * RESIDUALS);
    assert!(d.mismatches.is_empty(), "{:?}", d.mismatches);
    assert!(
        d.max_abs_logit_delta <= 1e-4 * d.max_abs_logit.max(1.0),
        "incremental vs re-prefill logits differ by {} (scale {})",
        d.max_abs_logit_delta,
        d.max_abs_logit
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage2::tests::incremental_decode_matches_a_full_reprefill");
}

/// Recomputes each step over the whole history with a fresh cache (upstream's per-frame prefill).
struct Reprefill {
    lm: CandleStage2Lm,
    history: Vec<u32>,
}

impl Reprefill {
    fn new(dir: &Path) -> Self {
        Self {
            lm: synthetic_lm(dir, &Device::Cpu, DType::F32),
            history: Vec::new(),
        }
    }
}

impl Stage2Lm for Reprefill {
    fn begin(&mut self, batch: usize, _: usize) -> gen_core::Result<()> {
        assert_eq!(batch, 1);
        self.history.clear();
        Ok(())
    }

    fn step(&mut self, tokens: &[Vec<u32>]) -> gen_core::Result<Vec<Vec<f32>>> {
        self.history.extend(&tokens[0]);
        self.lm.begin(1, self.history.len())?;
        self.lm.step(std::slice::from_ref(&self.history))
    }
}

/// The two divergence metrics the Metal bounds are stated in.
#[test]
fn divergence_metrics_are_relative_delta_and_flip_fraction() {
    let flip = Mismatch {
        frame: 0,
        codebook: 1,
        reference: STAGE2_SLICE_MIN,
        other: STAGE2_SLICE_MIN + 1,
        reference_margin: 0.1,
    };
    let d = Divergence {
        positions: 8,
        mismatches: vec![flip; 2],
        max_abs_logit_delta: 0.5,
        max_abs_logit: 20.0,
        ..Divergence::default()
    };
    assert_eq!(d.relative_logit_delta(), 0.025);
    assert_eq!(d.flip_fraction(), 0.25);
    assert_eq!(Divergence::default().relative_logit_delta(), 0.0);
    assert_eq!(Divergence::default().flip_fraction(), 0.0);
}

/// OPT-19 (SW-7446) AC2 weights-free contract test: Stage 2 E11 droppable-rung planning engages
/// on CUDA resident batches `1..=4` when budget covers workspace, reports the batch-limit blocker
/// for `batch > MAX_CAPTURED_TOKENS`, skips with zero workspace bytes under tight budget /
/// explicit opt-out / switch off / off-CUDA, and `Stage2GraphCache` preserves `can_take_back` /
/// `rollback_to` / `replay_advance` / `graph_identity` invariants. Zero forward compute.
#[test]
fn stage2_cuda_graph_plan_engages_resident_cuda_and_skips_budget_disabled_and_off_cuda() {
    use candle_audio::cuda_graph::{CudaGraphPolicy, CudaGraphSkipReason};
    use candle_llm::primitives::DecodeCache;

    let cfg = candle_llm::ModelConfig::from_json(&synthetic_config()).unwrap();
    let mut map = HashMap::new();
    let zeros = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap();
    map.insert("model.embed_tokens.weight".into(), zeros(&[VOCAB, HIDDEN]));
    let kv = 2 * (HIDDEN / 4);
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        map.insert(format!("{p}.input_layernorm.weight"), zeros(&[HIDDEN]));
        map.insert(
            format!("{p}.self_attn.q_proj.weight"),
            zeros(&[HIDDEN, HIDDEN]),
        );
        map.insert(format!("{p}.self_attn.k_proj.weight"), zeros(&[kv, HIDDEN]));
        map.insert(format!("{p}.self_attn.v_proj.weight"), zeros(&[kv, HIDDEN]));
        map.insert(
            format!("{p}.self_attn.o_proj.weight"),
            zeros(&[HIDDEN, HIDDEN]),
        );
        map.insert(
            format!("{p}.post_attention_layernorm.weight"),
            zeros(&[HIDDEN]),
        );
        map.insert(format!("{p}.mlp.gate_proj.weight"), zeros(&[64, HIDDEN]));
        map.insert(format!("{p}.mlp.up_proj.weight"), zeros(&[64, HIDDEN]));
        map.insert(format!("{p}.mlp.down_proj.weight"), zeros(&[HIDDEN, 64]));
    }
    map.insert("model.norm.weight".into(), zeros(&[HIDDEN]));
    map.insert("lm_head.weight".into(), zeros(&[VOCAB, HIDDEN]));
    let weights = candle_llm::primitives::weights::Weights::from_map(map, Device::Cpu);
    let model = CausalLm::from_weights_dtype(&weights, "", cfg, None, DType::F32).unwrap();
    let lm = CandleStage2Lm::from_model(model);

    assert_eq!(lm.cuda_graphs(), CudaGraphPolicy::Auto);
    assert_eq!(lm.cuda_graph_workspace_bytes(), 0);
    assert_eq!(lm.captured_cuda_graphs(), 0);

    // Live CPU always skips with zero workspace bytes.
    let live_cpu = lm.cuda_graph_plan_for(DEFAULT_BATCH_SIZE, 2702);
    assert!(!live_cpu.engaged());
    assert_eq!(live_cpu.workspace_bytes(), 0);
    assert_eq!(live_cpu.skip_reason(), Some(CudaGraphSkipReason::OffCuda));

    for batch in [1usize, 2, DEFAULT_BATCH_SIZE] {
        let engaged =
            lm.cuda_graph_plan_for_target(batch, 2702, true, true, Some(512 * 1024 * 1024));
        assert!(engaged.engaged(), "batch={batch}");
        let required = engaged.workspace_bytes();
        assert!(required > 0);

        let tight = lm.cuda_graph_plan_for_target(batch, 2702, true, true, Some(required - 1));
        assert!(!tight.engaged());
        assert_eq!(tight.workspace_bytes(), 0);
        assert_eq!(
            tight.skip_reason(),
            Some(CudaGraphSkipReason::InsufficientBudget {
                required_bytes: required,
                available_bytes: required - 1,
            })
        );

        let switch_off =
            lm.cuda_graph_plan_for_target(batch, 2702, true, false, Some(512 * 1024 * 1024));
        assert!(!switch_off.engaged());
        assert_eq!(switch_off.workspace_bytes(), 0);
        assert_eq!(
            switch_off.skip_reason(),
            Some(CudaGraphSkipReason::ProcessSwitchDisabled)
        );
    }

    // Batch beyond `GraphRunner::MAX_CAPTURED_TOKENS` skips cleanly via model blocker.
    let too_wide = lm.cuda_graph_plan_for_target(
        GraphRunner::<CausalLm>::MAX_CAPTURED_TOKENS + 1,
        2702,
        true,
        true,
        Some(1024 * 1024 * 1024),
    );
    assert!(!too_wide.engaged());
    assert_eq!(too_wide.workspace_bytes(), 0);
    assert_eq!(
        too_wide.skip_reason(),
        Some(CudaGraphSkipReason::ModelUnsupported(
            "stage2_batch_exceeds_graph_limit"
        ))
    );

    // Explicit opt-out skips cleanly with zero workspace bytes.
    let disabled_lm = CandleStage2Lm::from_model(
        CausalLm::from_weights_dtype(
            &weights,
            "",
            candle_llm::ModelConfig::from_json(&synthetic_config()).unwrap(),
            None,
            DType::F32,
        )
        .unwrap(),
    )
    .with_cuda_graphs(CudaGraphPolicy::Disabled);
    let disabled = disabled_lm.cuda_graph_plan_for_target(
        DEFAULT_BATCH_SIZE,
        2702,
        true,
        true,
        Some(512 * 1024 * 1024),
    );
    assert!(!disabled.engaged());
    assert_eq!(disabled.workspace_bytes(), 0);
    assert_eq!(
        disabled.skip_reason(),
        Some(CudaGraphSkipReason::ExplicitlyDisabled)
    );

    // `Stage2GraphCache` metadata contract (`batch = 2`, flattened `[1, batch * len]`).
    let step_cache = SendStaticStepKvCache::try_new(
        lm.model()
            .new_static_cache_batched(2, 32)
            .unwrap()
            .with_device_positions()
            .unwrap(),
    )
    .unwrap();
    let mut cache = Stage2GraphCache::new(step_cache, 2, 32);
    let id = cache.graph_identity();
    assert!(cache.can_take_back(2));
    assert!(cache.can_take_back(4));
    assert!(!cache.can_take_back(3), "non-multiple of batch refused");
    assert!(cache.replay_advance(3).is_err());
    cache.replay_advance(2).unwrap(); // +1 seq position
    cache.replay_advance(4).unwrap(); // +2 seq positions
    assert_eq!(cache.len(), 3);
    cache.rollback_to(1).unwrap();
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.graph_identity(), id);
    cache.reset();
    assert_eq!(cache.len(), 0);

    // Pending KV allocation reduces live CUDA free VRAM before planning and drops CUDA graphs
    // cleanly when post-KV headroom falls below the required workspace.
    use candle_audio::cuda_graph::{resolve_cuda_graph_budget, CUDA_GRAPH_FREE_RESERVE_BYTES};
    for batch in [1usize, 2, DEFAULT_BATCH_SIZE] {
        let pending_kv = lm.pending_graph_kv_bytes(batch, 2702);
        assert_eq!(
            pending_kv,
            (lm.model().static_kv_bytes(2702) as u64) * (batch as u64)
        );
        assert!(pending_kv > 0);
        let required = lm
            .cuda_graph_plan_for_target(batch, 2702, true, true, Some(512 * 1024 * 1024))
            .workspace_bytes();
        let exact_free = CUDA_GRAPH_FREE_RESERVE_BYTES + pending_kv + required;
        let fits = resolve_cuda_graph_budget(None, None, Some(exact_free), pending_kv);
        assert!(
            lm.cuda_graph_plan_for_target(batch, 2702, true, true, fits)
                .engaged(),
            "batch={batch}: exact post-KV headroom should engage"
        );
        let short = resolve_cuda_graph_budget(None, None, Some(exact_free - 1), pending_kv);
        let dropped = lm.cuda_graph_plan_for_target(batch, 2702, true, true, short);
        assert!(
            !dropped.engaged(),
            "batch={batch}: post-KV headroom 1 byte short must drop CUDA graphs"
        );
        assert_eq!(dropped.workspace_bytes(), 0);
        assert_eq!(
            dropped.skip_reason(),
            Some(CudaGraphSkipReason::InsufficientBudget {
                required_bytes: required,
                available_bytes: required - 1,
            })
        );
    }

    // Reusing an existing matching graph KV cache drops pending KV bytes to 0; a mismatched shape
    // still prices its full pending allocation.
    let mut lm_reused = lm;
    lm_reused.graph_cache = Some(cache);
    assert_eq!(lm_reused.pending_graph_kv_bytes(2, 32), 0);
    assert_eq!(
        lm_reused.pending_graph_kv_bytes(DEFAULT_BATCH_SIZE, 32),
        (lm_reused.model().static_kv_bytes(32) as u64) * (DEFAULT_BATCH_SIZE as u64)
    );
}

/// OPT-19 (SW-7446) AC1/AC2 portable synthetic parity proof: drives `Stage2GraphModel` +
/// `Stage2GraphCache` + `GraphRunner` over `batch = 2` (prefill + `len = 1` residual steps +
/// `len = 2` frame-boundary `[r_7, cb0]` step) and asserts logits match eager `CandleStage2Lm`
/// within `1e-4`, and off-CUDA `CandleStage2Lm` skips with zero workspace bytes.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn cuda_graph_stage2_batched_steps_match_eager_logits() {
    use candle_audio::cuda_graph::CudaGraphPolicy;

    let dir = tempfile::tempdir().unwrap();
    write_synthetic_snapshot(dir.path());
    let mut eager = synthetic_lm(dir.path(), &Device::Cpu, DType::F32)
        .with_cuda_graphs(CudaGraphPolicy::Disabled);
    let model_lm = synthetic_lm(dir.path(), &Device::Cpu, DType::F32);

    let batch = 2usize;
    let frames = 3usize;
    let capacity = chunk_capacity(frames);
    let row0 = vec![10u32, 20, 30];
    let row1 = vec![40u32, 50, 60];
    let mut prefill_rows = vec![chunk_prefix(&row0), chunk_prefix(&row1)];
    prefill_rows[0].push(codec_token(0, row0[0]));
    prefill_rows[1].push(codec_token(0, row1[0]));

    eager.begin(batch, capacity).unwrap();
    let step_cache = SendStaticStepKvCache::try_new(
        model_lm
            .model()
            .new_static_cache_batched(batch, capacity)
            .unwrap()
            .with_device_positions()
            .unwrap(),
    )
    .unwrap();
    let mut graph_cache = Stage2GraphCache::new(step_cache, batch, capacity);
    let graph_model = Stage2GraphModel::new(model_lm.model(), batch);
    let runner = GraphRunner::new(&graph_model);

    let eager_prefill = eager.step(&prefill_rows).unwrap();
    let flat_prefill: Vec<i32> = prefill_rows.iter().flatten().map(|&t| t as i32).collect();
    let graph_prefill = graph_model
        .forward_step(
            &mut graph_cache,
            StepRequest::last(&flat_prefill).as_prefill(),
        )
        .unwrap()
        .logits
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    for b in 0..batch {
        let max_diff = eager_prefill[b]
            .iter()
            .zip(&graph_prefill[b])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "prefill row {b} max |Δ| = {max_diff}");
    }

    // Exercise `len = 1` residual steps AND a `len = 2` frame-boundary step (`[r_7, cb0_1]`).
    let step_batches: Vec<Vec<Vec<u32>>> = vec![
        vec![vec![STAGE2_SLICE_MIN + 1], vec![STAGE2_SLICE_MIN + 2]],
        vec![vec![STAGE2_SLICE_MIN + 3], vec![STAGE2_SLICE_MIN + 4]],
        vec![
            vec![STAGE2_SLICE_MIN + 5, codec_token(0, row0[1])],
            vec![STAGE2_SLICE_MIN + 6, codec_token(0, row1[1])],
        ],
        vec![vec![STAGE2_SLICE_MIN + 7], vec![STAGE2_SLICE_MIN + 8]],
    ];
    for (idx, step_rows) in step_batches.iter().enumerate() {
        let want = eager.step(step_rows).unwrap();
        let flat: Vec<i32> = step_rows.iter().flatten().map(|&t| t as i32).collect();
        let got = runner
            .forward_step(&mut graph_cache, StepRequest::last(&flat))
            .unwrap()
            .logits
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        for b in 0..batch {
            let max_diff = want[b]
                .iter()
                .zip(&got[b])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "stage-2 step {idx} row {b} (len={}) max |Δ| = {max_diff}",
                step_rows[0].len()
            );
        }
    }

    // Live CPU `CandleStage2Lm` under `Auto` skips cleanly with zero workspace bytes.
    let mut cpu_auto = synthetic_lm(dir.path(), &Device::Cpu, DType::F32);
    cpu_auto.begin(batch, capacity).unwrap();
    assert!(!cpu_auto.last_cuda_graph_plan().unwrap().engaged());
    assert_eq!(cpu_auto.cuda_graph_workspace_bytes(), 0);
    assert_eq!(cpu_auto.captured_cuda_graphs(), 0);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage2::tests::cuda_graph_stage2_batched_steps_match_eager_logits");
}

/// OPT-19 (SW-7446) AC1/AC2 CUDA capture & replay proof for YuE Stage 2 (`batch = 2`, capturing
/// both `len = 1` residual steps and `len = 2` frame-boundary steps).
#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_audio::cuda_graph::CudaGraphPolicy;

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_graph_capture_and_replay_stage2_batched_matches_eager_on_cuda() {
        let _scope = candle_llm::decode::cuda_graphs_scope(Some(true));
        let device = candle_llm::select_device().expect("CUDA own-stream device");
        assert!(device.is_cuda(), "expected CUDA device, got {device:?}");

        let dir = tempfile::tempdir().unwrap();
        write_synthetic_snapshot(dir.path());
        let dtype = candle_llm::compute_dtype(&device);

        let mut eager =
            synthetic_lm(dir.path(), &device, dtype).with_cuda_graphs(CudaGraphPolicy::Disabled);
        let mut graphed = synthetic_lm(dir.path(), &device, dtype)
            .with_cuda_graphs(CudaGraphPolicy::Auto)
            .with_cuda_graph_budget(Some(512 * 1024 * 1024));

        // 5 frames x batch 2 gives 1 prefill + 4 len=2 frame boundaries + 30 len=1 residual steps,
        // enough to warm, capture, verify, and execute a full post-verify `Plan::Replay` for BOTH
        // the `len = 1` and `len = 2` graph shapes (`t = 4` replays `len = 2`).
        let batch = 2usize;
        let frames = 5usize;
        let capacity = chunk_capacity(frames);
        let row0 = vec![10u32, 20, 30, 40, 50];
        let row1 = vec![50u32, 60, 70, 80, 90];
        let mut feed_e = vec![chunk_prefix(&row0), chunk_prefix(&row1)];
        let mut feed_g = feed_e.clone();

        eager.begin(batch, capacity).unwrap();
        graphed.begin(batch, capacity).unwrap();
        assert!(graphed.last_cuda_graph_plan().unwrap().engaged());
        assert!(!eager.last_cuda_graph_plan().unwrap().engaged());
        assert_eq!(eager.cuda_graph_workspace_bytes(), 0);

        for t in 0..frames {
            feed_e[0].push(codec_token(0, row0[t]));
            feed_e[1].push(codec_token(0, row1[t]));
            feed_g[0].push(codec_token(0, row0[t]));
            feed_g[1].push(codec_token(0, row1[t]));
            for r in 0..RESIDUALS {
                let want = eager.step(&feed_e).unwrap();
                let got = graphed.step(&feed_g).unwrap();
                for b in 0..batch {
                    let max_diff = want[b]
                        .iter()
                        .zip(&got[b])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < 1e-2,
                        "frame {t} residual {r} row {b}: graphed logits diverged: max |Δ| = {max_diff}"
                    );
                    let id = pick(&want[b]).unwrap();
                    feed_e[b] = vec![id];
                    feed_g[b] = vec![id];
                }
            }
        }
        assert!(
            graphed.captured_cuda_graphs() >= 2,
            "expected >= 2 captured shapes (len=1 and len=2), got {}",
            graphed.captured_cuda_graphs()
        );

        // Tight budget skips cleanly with zero workspace bytes.
        let mut tight = synthetic_lm(dir.path(), &device, dtype)
            .with_cuda_graphs(CudaGraphPolicy::Auto)
            .with_cuda_graph_budget(Some(1));
        tight.begin(batch, capacity).unwrap();
        assert!(!tight.last_cuda_graph_plan().unwrap().engaged());
        assert_eq!(tight.cuda_graph_workspace_bytes(), 0);
        assert_eq!(tight.captured_cuda_graphs(), 0);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED stage2::tests::cuda::cuda_graph_capture_and_replay_stage2_batched_matches_eager_on_cuda");
    }
}

/// **AC3** — Metal computes in bf16 (candle-llm's GPU compute dtype, [`candle_llm::compute_dtype`]);
/// its residual picks are characterised against the CPU f32 reference on the same weights rather
/// than assumed equal. Compiled only with the `metal` feature (absent from every build without
/// it); run on Metal hardware with
/// `cargo test -p candle-audio-yue --features metal --lib stage2::tests::metal -- --nocapture`.
/// A `metal` build with no Metal device fails rather than skips. (candle's CPU backend has no bf16
/// matmul, so there is no CPU stand-in for this.)
#[cfg(feature = "metal")]
mod metal {
    use super::*;

    /// Bound on `max |Δlogit| / max |logit|` for Metal bf16 against CPU f32 on the synthetic model:
    /// measured 0.0069 (0.0888 at logit scale 12.86; M-series Metal, 2026-09-25), ~2× headroom.
    const MAX_REL_LOGIT_DELTA: f32 = 0.014;
    /// Bound on the fraction of residual picks that flip, teacher-forced on the reference stream:
    /// measured 17 of 168 (0.101 — this random model's slice logits sit close together, margins
    /// 0.001–0.046), ~2× headroom.
    const MAX_FLIP_FRACTION: f64 = 0.20;

    /// Characterise a bf16-computing LM against the f32 reference over one 24-frame chunk: report
    /// the flips and their margins, and bound both the logit noise
    /// ([`Divergence::relative_logit_delta`]) and the flip rate ([`Divergence::flip_fraction`]).
    fn check_bf16_divergence(
        tag: &str,
        reference: &mut CandleStage2Lm,
        bf16: &mut CandleStage2Lm,
    ) -> Divergence {
        let cb0 = track(24);
        let d = characterise(reference, bf16, &cb0).unwrap();
        eprintln!(
            "{tag}: {} of {} residual picks differ; max |Δlogit| {:.4} at logit scale {:.3}; \
             margins {:?}",
            d.mismatches.len(),
            d.positions,
            d.max_abs_logit_delta,
            d.max_abs_logit,
            d.mismatches
                .iter()
                .map(|m| m.reference_margin)
                .collect::<Vec<_>>()
        );
        assert_eq!(d.positions, cb0.len() * RESIDUALS);
        assert!(
            d.relative_logit_delta() <= MAX_REL_LOGIT_DELTA,
            "{tag}: relative logit delta {} exceeds {MAX_REL_LOGIT_DELTA}",
            d.relative_logit_delta()
        );
        assert!(
            d.flip_fraction() <= MAX_FLIP_FRACTION,
            "{tag}: flip fraction {} exceeds {MAX_FLIP_FRACTION}",
            d.flip_fraction()
        );
        d
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn metal_bf16_divergence_from_cpu_f32_is_characterised() {
        let device = Device::new_metal(0).expect("the metal feature requires a Metal device");
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_snapshot(dir.path());
        let mut cpu = synthetic_lm(dir.path(), &Device::Cpu, DType::F32);
        let mut gpu = synthetic_lm(dir.path(), &device, candle_llm::compute_dtype(&device));
        assert_eq!(gpu.model().compute_dtype(), DType::BF16);
        check_bf16_divergence("metal bf16", &mut cpu, &mut gpu);
        // The GPU's own teacher-forced output is a valid grid over the same input.
        let cb0 = track(CHUNK_FRAMES as u32 + 5);
        let (grid, _) = upsample_with(&mut gpu, &cb0, 2, &CancelFlag::new()).unwrap();
        grid.check_against(&cb0).unwrap();

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED stage2::tests::metal::metal_bf16_divergence_from_cpu_f32_is_characterised");
    }
}
