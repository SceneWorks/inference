//! Tiny DFlash2 fixtures (a random draft over the tiny `qwen3_5` target of the DSpine fixtures)
//! and the draft's load-time checks. The block-draft compute proofs live with the proposer
//! (`decode::block_draft::tests`).

use std::collections::HashMap;

use super::*;
use crate::models::dspine::tests::TINY_VOCAB;
use crate::models::BlockDraft;
use crate::primitives::sampler::{SplitMix64, TokenRng};
use mlx_rs::ops::matmul;

/// A DFlash2 config shaped like `Qwen3.8-27B-DFlash2` at toy size over the tiny target: two
/// non-causal sliding layers reading target layers 0 and 2, two-tap convolutions over 16-channel
/// groups, a rank-8 selector over the top 4 candidates, block 6 and an 8-row window, so a
/// 12-token prompt already exercises the window (E5).
pub(crate) fn tiny_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": false,
        "is_causal": false,
        "dflash_config": {
            "block_size": 6,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": TINY_VOCAB - 1,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": [0, 2]
        },
        "head_dim": 32,
        "hidden_act": "silu",
        "hidden_size": 64,
        "intermediate_size": 128,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "max_window_layers": 2,
        "model_type": "qwen3",
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 1,
        "num_target_layers": 4,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": 8,
        "tie_word_embeddings": false,
        "use_sliding_window": true,
        "vocab_size": TINY_VOCAB
    })
}

/// [`tiny_config_json`] parsed.
pub(crate) fn tiny_config() -> BlockDraftConfig {
    BlockDraftConfig::from_json(&tiny_config_json()).unwrap()
}

/// Every tensor of a `cfg` checkpoint, drawn from one fixed seed: random matrices and kernels,
/// unit norms.
pub(crate) fn tiny_tensors(cfg: &BlockDraftConfig) -> HashMap<String, Array> {
    let mut rng = SplitMix64::new(0x5EED_7194);
    let mut out = HashMap::new();
    for (name, shape) in cfg.tensors() {
        let dims: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        let n: usize = shape.iter().product::<usize>().max(1);
        let array = if name.ends_with("norm.weight") || name.ends_with("layernorm.weight") {
            Array::ones::<f32>(&dims).unwrap()
        } else {
            let data: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.8).collect();
            Array::from_slice(&data, &dims)
        };
        out.insert(name, array);
    }
    out
}

/// A tiny DFlash2 draft of `cfg` at `precision` (`None`: dense BF16).
pub(crate) fn tiny_draft_with(
    cfg: BlockDraftConfig,
    precision: Option<BlockDraftPrecision>,
) -> DFlash2Draft {
    DFlash2Draft::from_weights(&mut Weights::from_map(tiny_tensors(&cfg)), cfg, precision).unwrap()
}

/// The tiny DFlash2 draft at `precision`, as the proposer takes it.
pub(crate) fn tiny_draft(precision: Option<BlockDraftPrecision>) -> crate::models::BlockDraft {
    crate::models::BlockDraft::DFlash2(tiny_draft_with(tiny_config(), precision))
}

/// The tiny draft fits the tiny target by the shared check, and parses to DFlash2's head.
#[test]
fn the_tiny_dflash2_draft_fits_the_tiny_target() {
    let cfg = tiny_config();
    assert_eq!(cfg.format, core_llm::BlockDraftFormat::DFlash2);
    assert!(cfg
        .mismatches(&core_llm::BlockDraftTarget {
            family: core_llm::BlockDraftFamily::Qwen35,
            hidden_size: 64,
            num_layers: 4,
            vocab_size: TINY_VOCAB,
            tokenizer_vocab: TINY_VOCAB,
        })
        .is_empty());
    assert_eq!(cfg.context_rows(), Some(7));
    assert!(matches!(
        cfg.head,
        BlockDraftHead::DFlash2 {
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 8,
            causal: false,
            ..
        }
    ));
}

/// A build quantizes the projections — `fc`, the layers', the convolutions' kernel projections
/// and the selector's — at the requested precision, and keeps the codebooks and base kernels BF16.
#[test]
fn a_build_quantizes_the_projections_and_keeps_the_codebooks_bf16() {
    for precision in [BlockDraftPrecision::Q8, BlockDraftPrecision::Q4] {
        let draft = tiny_draft_with(tiny_config(), Some(precision));
        assert_eq!(draft.precision(), Some(precision));
        assert!(draft.fc.is_quantized() && draft.selector.is_quantized());
        assert!(draft.layers.iter().all(|l| l.body.q_proj.is_quantized()
            && l.attention_conv.kernel_projection.is_quantized()
            && l.mlp_conv.kernel_projection.is_quantized()));
        assert_eq!(draft.predecessor.dtype(), Dtype::Bfloat16);
        assert_eq!(
            draft.layers[0].mlp_conv.base_kernel.dtype(),
            Dtype::Bfloat16
        );
    }
    assert!(!tiny_draft_with(tiny_config(), None).fc.is_quantized());
}

/// The draft is built from the groups its load is priced by: one materialization group per layer
/// plus the head, each reading only its own group's tensors, together every stored tensor. A
/// build that reads outside its group is refused by name. Lazy: nothing is evaluated.
#[test]
fn the_dflash2_draft_builds_from_the_load_groups_its_load_is_priced_by() {
    let cfg = tiny_config();
    let groups = cfg.load_groups();
    let w = Weights::from_map(tiny_tensors(&cfg));
    let q8 = Some(BlockDraftPrecision::Q8);
    let draft = DFlash2Draft::build(&w, cfg.clone(), q8, &groups).unwrap();
    assert_eq!(draft.param_groups().len(), groups.len());
    assert!(w.unused_keys().is_empty(), "the build reads every tensor");
    let mut short = groups.clone();
    short[1]
        .tensors
        .retain(|t| !t.ends_with("mlp_conv.base_kernel"));
    let why = DFlash2Draft::build(&w, cfg, q8, &short)
        .unwrap_err()
        .to_string();
    assert!(why.contains("outside its priced load group"), "{why}");
}

/// A checkpoint missing a tensor, carrying one the draft does not read, or of a DSpine config, is
/// refused by name before anything is built.
#[test]
fn a_dflash2_checkpoint_outside_the_contract_is_refused_by_name() {
    let cfg = tiny_config();
    let mut tensors = tiny_tensors(&cfg);
    tensors.remove("layers.1.attention_conv.kernel_projection.weight");
    tensors.insert("mask_embedding".into(), Array::zeros::<f32>(&[64]).unwrap());
    let why = DFlash2Draft::from_weights(&mut Weights::from_map(tensors), cfg, None)
        .unwrap_err()
        .to_string();
    assert!(why.starts_with("block draft: tensors:"), "{why}");
    assert!(why.contains("`layers.1.attention_conv.kernel_projection.weight` is missing"));
    assert!(why.contains("unused tensors mask_embedding"));
    let dspine = crate::models::dspine::tests::tiny_config();
    let w = Weights::from_map(crate::models::dspine::tests::tiny_tensors(&dspine));
    let groups = dspine.load_groups();
    let why = DFlash2Draft::build(&w, dspine, None, &groups[1..])
        .unwrap_err()
        .to_string();
    assert!(why.contains("not a DFlash2 draft"), "{why}");
}

/// The block's attention mask is the reference's `context | block`: non-causal over the block,
/// and a context row at `c` visible to a block row at `p` while `p - c` is inside the window.
#[test]
fn the_block_mask_is_non_causal_over_the_block_and_windowed_over_the_context() {
    let draft = tiny_draft_with(tiny_config(), None);
    let mut ctx = BlockDraftContext::new(7);
    // No context: every block row sees the whole block.
    assert!(draft.mask(&ctx, 6).unwrap().is_none());
    // A full 7-row context (window 8): block row i no longer sees the first i context rows.
    let row = Array::zeros::<f32>(&[1, 1, 7, 32]).unwrap();
    ctx.keys = vec![row.clone(), row.clone()];
    ctx.values = vec![row.clone(), row];
    ctx.rows = 7;
    let mask = draft.mask(&ctx, 3).unwrap().unwrap();
    assert_eq!(mask.shape(), [1, 1, 3, 10]);
    // The block's queries are BF16 (`bf16` of the embeddings); the fused kernel needs a mask that
    // promotes to them, so an f32 mask would fail once the window clips the context.
    let queries = bf16(&Array::zeros::<f32>(&[1, 3, 64]).unwrap()).unwrap();
    assert_eq!(mask.dtype(), queries.dtype());
    let m = f32(&mask).unwrap();
    let m = m.as_slice::<f32>();
    for i in 0..3usize {
        for j in 0..10usize {
            let blocked = m[i * 10 + j] < -1.0;
            let want = j < 7 && j < i;
            assert_eq!(blocked, want, "row {i} key {j}");
        }
    }
}

/// A draft loaded from a BF16 checkpoint on disk — lazy safetensors loads, the production path —
/// releases every source as its group materializes and builds, at each precision, exactly the
/// arrays the resident build of the same weights does.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_dflash2_draft_loaded_from_disk_releases_its_sources_and_matches_the_resident_build() {
    let cfg = tiny_config();
    let dir = tempfile::tempdir().unwrap();
    let stored: Vec<(String, Array)> = tiny_tensors(&cfg)
        .into_iter()
        .map(|(name, a)| (name, a.as_dtype(Dtype::Bfloat16).unwrap()))
        .collect();
    let refs: Vec<_> = stored.iter().map(|(n, a)| (n.as_str(), a)).collect();
    Array::save_safetensors(refs, None, dir.path().join("model.safetensors")).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        tiny_config_json().to_string(),
    )
    .unwrap();
    for precision in [BlockDraftPrecision::Q8, BlockDraftPrecision::Q4] {
        let mut w = Weights::from_dir(dir.path()).unwrap();
        let loaded = DFlash2Draft::from_weights(&mut w, cfg.clone(), Some(precision)).unwrap();
        assert_eq!(w.len(), stored.len(), "released keys stay contained");
        assert!(
            w.into_map().is_empty(),
            "{precision:?}: every source released"
        );
        let resident = tiny_draft_with(tiny_config(), Some(precision));
        let (got, want) = (loaded.param_groups(), resident.param_groups());
        assert_eq!(got.len(), want.len());
        for (g, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got.len(), want.len());
            for (i, (a, b)) in got.iter().zip(want).enumerate() {
                assert_eq!(a.dtype(), b.dtype(), "{precision:?} group {g} array {i}");
                assert!(
                    a.array_eq(b, None).unwrap().item::<bool>(),
                    "{precision:?} group {g} array {i}"
                );
            }
        }
        // The production entry point dispatches on the checkpoint's `architectures`.
        let cfg = BlockDraftConfig::read(dir.path()).unwrap();
        let draft = crate::models::BlockDraft::load(dir.path(), cfg, precision).unwrap();
        assert!(matches!(draft, crate::models::BlockDraft::DFlash2(_)));
    }
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED models::dflash2::tests::a_dflash2_draft_loaded_from_disk_releases_its_sources_and_matches_the_resident_build"
    );
}

/// The selector's table against a host recomputation of the reference's edge formula: row `i`'s
/// candidates are the top-`K` of the row's logits, and `table[i, s, j] = logit_i(c_j) +
/// Σ_r pred[sender_s]_r · h_i,r · succ[c_j]_r` with row 0's senders the anchor.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn the_selector_table_is_the_reference_edge_score() {
    let draft = tiny_draft_with(tiny_config(), None);
    let mut rng = SplitMix64::new(0x7194);
    let n = 3usize;
    let data: Vec<f32> = (0..n * 64).map(|_| rng.next_f32() - 0.5).collect();
    let rows = bf16(&Array::from_slice(&data, &[n as i32, 64])).unwrap();
    let head_w: Vec<f32> = (0..TINY_VOCAB * 64).map(|_| rng.next_f32() - 0.5).collect();
    let head_w = Array::from_slice(&head_w, &[TINY_VOCAB as i32, 64]);
    let head = |x: &Array| -> Result<Array> { Ok(matmul(&f32(x)?, head_w.t())?) };
    let anchor = 7;
    let (cand, table) = draft.table(&rows, anchor, &head).unwrap();
    let k = 4usize;
    assert_eq!(cand.shape(), [n as i32, k as i32]);
    assert_eq!(table.shape(), [n as i32, k as i32, k as i32]);
    let host = |a: &Array| -> Vec<f32> {
        f32(a)
            .unwrap()
            .reshape(&[-1])
            .unwrap()
            .as_slice::<f32>()
            .to_vec()
    };
    let logits = host(&head(&rows).unwrap());
    let hidden = host(&draft.selector.forward(&rows).unwrap());
    let (pred, succ) = (host(&draft.predecessor), host(&draft.successor));
    // On the CPU the candidates lie column by column in memory.
    let cand = crate::primitives::contiguous(&cand).unwrap();
    let cand: Vec<i32> = cand.as_slice::<i32>().to_vec();
    let table = host(&table);
    let r = 8usize;
    let v = TINY_VOCAB;
    for i in 0..n {
        let row = &logits[i * v..(i + 1) * v];
        let mut order: Vec<usize> = (0..v).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        let mut top: Vec<i32> = order[..k].iter().map(|&t| t as i32).collect();
        top.sort_unstable();
        assert_eq!(&cand[i * k..(i + 1) * k], &top[..], "row {i} candidates");
        for s in 0..k {
            let sender = if i == 0 {
                anchor
            } else {
                cand[(i - 1) * k + s]
            } as usize;
            for j in 0..k {
                let c = cand[i * k + j] as usize;
                let edge: f32 = (0..r)
                    .map(|q| pred[sender * r + q] * hidden[i * r + q] * succ[c * r + q])
                    .sum();
                let want = row[c] + edge;
                let got = table[(i * k + s) * k + j];
                assert!(
                    (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "{i} {s} {j}: {got} vs {want}"
                );
            }
        }
    }
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED models::dflash2::tests::the_selector_table_is_the_reference_edge_score"
    );
}

/// The grouped dynamic causal convolution against a host loop of the reference's
/// `_grouped_dynamic_convolve`: output row `t`, channel `c` of group `g` is
/// `Σ_o (base[o, c] + dynamic[t, o, g]) · hidden[t - o, c]`, zero before the block — including a
/// block shorter than the taps.
#[test]
fn the_dynamic_convolution_is_the_reference_grouped_causal_sum() {
    let mut rng = SplitMix64::new(0xC0A7);
    let (h, gs, taps) = (32usize, 16usize, 2usize);
    let groups = h / gs;
    for t in [1usize, 5] {
        let mut draw = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_f32() - 0.5).collect() };
        let (x, d, b) = (draw(t * h), draw(t * taps * groups), draw(taps * h));
        let got = convolve(
            &Array::from_slice(&x, &[1, t as i32, h as i32]),
            &Array::from_slice(&d, &[1, t as i32, taps as i32, groups as i32]),
            &Array::from_slice(&b, &[taps as i32, h as i32]),
            gs,
        )
        .unwrap();
        let got = got.as_slice::<f32>();
        for row in 0..t {
            for c in 0..h {
                let want: f32 = (0..taps.min(row + 1))
                    .map(|o| {
                        (b[o * h + c] + d[(row * taps + o) * groups + c / gs])
                            * x[(row - o) * h + c]
                    })
                    .sum();
                let at = got[row * h + c];
                assert!(
                    (at - want).abs() < 1e-5,
                    "t {t} row {row} ch {c}: {at} vs {want}"
                );
            }
        }
    }
}

/// SW-7353 AC1: Fused 2-tap Metal dynamic convolution (both 4D single-stage and 5D two-stage
/// inputs, in F32 & BF16 on GPU streams, plus CPU-stream fallback) and on-device greedy chain
/// selection (`greedy_chain_device` GPU Metal kernel vs CPU ops) match host references cleanly.
#[test]
fn fused_convolve2_metal_and_greedy_chain_match_reference() {
    use crate::models::block_draft::{greedy_chain_device, greedy_chain_ops};

    let mut rng = SplitMix64::new(0x7353_AA11);
    let (b, h, gs, taps) = (1usize, 32usize, 8usize, 2usize);
    let groups = h / gs;
    let gpu = Stream::gpu();
    let cpu = Stream::cpu();

    for dt in [Dtype::Float32, Dtype::Bfloat16] {
        let tol = if dt == Dtype::Float32 { 1e-5 } else { 2e-2 };
        for t in [1usize, 5] {
            let mut draw =
                |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_f32() - 0.5).collect() };
            let x_data = draw(b * t * h);
            let d4_data = draw(b * t * taps * groups);
            let b2_data = draw(taps * h);
            let d5_data = draw(b * t * 2 * taps * groups);
            let b3_data = draw(2 * taps * h);

            let x = Array::from_slice(&x_data, &[b as i32, t as i32, h as i32])
                .as_dtype(dt)
                .unwrap();
            let d4 = Array::from_slice(&d4_data, &[b as i32, t as i32, taps as i32, groups as i32])
                .as_dtype(dt)
                .unwrap();
            let b2 = Array::from_slice(&b2_data, &[taps as i32, h as i32])
                .as_dtype(dt)
                .unwrap();
            let d5 = Array::from_slice(
                &d5_data,
                &[b as i32, t as i32, 2, taps as i32, groups as i32],
            )
            .as_dtype(dt)
            .unwrap();
            let b3 = Array::from_slice(&b3_data, &[2, taps as i32, h as i32])
                .as_dtype(dt)
                .unwrap();

            // 1. Single-stage 4D Metal kernel on GPU vs reference fallback on CPU stream.
            let gpu_out = mlx_rs::with_new_default_stream(gpu.clone(), || {
                let kernel = convolve_metal(&x, &d4, &b2, gs, 1, 0)
                    .unwrap()
                    .expect("GPU stream runs fused 2-tap Metal kernel");
                (kernel, convolve(&x, &d4, &b2, gs).unwrap())
            });
            let cpu_fallback = mlx_rs::with_new_default_stream(cpu.clone(), || {
                assert!(convolve_metal(&x, &d4, &b2, gs, 1, 0).unwrap().is_none());
                convolve(&x, &d4, &b2, gs).unwrap()
            });
            for got_arr in [&gpu_out.0, &gpu_out.1] {
                let got_f = f32(got_arr).unwrap();
                let want_f = f32(&cpu_fallback).unwrap();
                for (i, (g, w)) in got_f
                    .as_slice::<f32>()
                    .iter()
                    .zip(want_f.as_slice::<f32>())
                    .enumerate()
                {
                    assert!((g - w).abs() <= tol, "{dt:?} t={t} i={i}: {g} vs {w}");
                }
            }

            // 2. Two-stage 5D Metal kernel (stages 0 and 1 without at()/concatenate_axis).
            for stage in [0i32, 1] {
                let got = mlx_rs::with_new_default_stream(gpu.clone(), || {
                    convolve_metal(&x, &d5, &b3, gs, 2, stage)
                        .unwrap()
                        .expect("GPU stream runs 2-stage 5D Metal kernel")
                });
                let want = mlx_rs::with_new_default_stream(cpu.clone(), || {
                    let stage_d = at(&d5, stage, 2).unwrap();
                    let stage_b = b3.try_index(stage).unwrap();
                    convolve_reference(&x, &stage_d, &stage_b, gs).unwrap()
                });
                let got_f = f32(&got).unwrap();
                let want_f = f32(&want).unwrap();
                for (i, (g, w)) in got_f
                    .as_slice::<f32>()
                    .iter()
                    .zip(want_f.as_slice::<f32>())
                    .enumerate()
                {
                    assert!(
                        (g - w).abs() <= tol,
                        "{dt:?} 5D stage={stage} t={t} i={i}: {g} vs {w}"
                    );
                }
            }
        }
    }

    // 3. On-device greedy linear chain selection (GPU Metal kernel & CPU ops fallback).
    let cand = Array::from_slice(&[10i32, 20, 30, 40, 11, 21, 31, 41], &[2, 4]);
    let table = Array::from_slice(
        &[
            // row 0 sender 0 picks col 2 (id 30); tie at col 3 broken lower
            1.0f32, 2.0, 9.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            // row 1 sender 2 picks col 1 (id 21)
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 8.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0,
        ],
        &[2, 4, 4],
    );
    let gpu_chain =
        mlx_rs::with_new_default_stream(gpu, || greedy_chain_device(&cand, &table).unwrap());
    let cpu_chain =
        mlx_rs::with_new_default_stream(cpu, || greedy_chain_ops(&cand, &table, 2).unwrap());
    assert_eq!(gpu_chain.shape(), [1, 2]);
    assert_eq!(gpu_chain.as_slice::<i32>(), &[30, 21]);
    assert_eq!(cpu_chain.as_slice::<i32>(), &[30, 21]);
}

#[test]
fn glimmer_official_metadata_refuses_generic_conversion() {
    use core_llm::adapter::glimmer::Variant;
    use core_llm::glimmer::draft::{DraftIdentity, DraftPlan, DraftTier};
    use core_llm::DecodeBackend;
    let raw = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../contracts/core-llm/src/glimmer/draft/bf16.json"
    )))
    .unwrap();
    let plan = DraftPlan::new(Variant::Bf16, DecodeBackend::Mlx, DraftTier::Bf16, &raw).unwrap();
    assert!(glimmer_arithmetic(plan.config()));
    assert_eq!(draft_rope_dtype(plan.config()), Dtype::Float32);
    let mut generic = plan.config().clone();
    generic.verifier_family = None;
    assert!(!glimmer_arithmetic(&generic));
    assert_eq!(draft_rope_dtype(&generic), Dtype::Bfloat16);
    let mut tiny = plan.config().clone();
    tiny.head_dim = 16;
    assert!(!glimmer_arithmetic(&tiny));
    assert_eq!(draft_rope_dtype(&tiny), Dtype::Bfloat16);
    assert!(crate::models::BlockDraft::glimmer_load_bytes(&plan).unwrap() > plan.payload_bytes());
    let mut w = Weights::from_map(HashMap::new());
    assert!(matches!(
        DFlash2Draft::from_weights(&mut w, plan.config().clone(), Some(BlockDraftPrecision::Q8)),
        Err(BlockDraftRefusal::Precision(_))
    ));
    let official = DraftIdentity {
        tier: DraftTier::Bf16,
        target: Variant::Bf16,
        backend: DecodeBackend::Mlx,
        target_repository: "bound".into(),
        target_revision: "revision-a".into(),
        target_config_sha256: "config".into(),
        weight_sha256: [1; 32],
    };
    let original = identity_from_config(plan.config(), None, 0, Some(official.clone()));
    let mut changed = official.clone();
    changed.target_revision = "revision-b".into();
    assert_ne!(
        original,
        identity_from_config(plan.config(), None, 0, Some(changed))
    );
    let mut changed = official;
    changed.weight_sha256 = [2; 32];
    assert_ne!(
        original,
        identity_from_config(plan.config(), None, 0, Some(changed))
    );
}

/// The norm, `silu(gate) * up` and kernel projection of a draft, written out.
struct Arithmetic {
    norm: fn(&Array, &Array) -> Array,
    gated: fn(&Array, &Array) -> Array,
    kernel: fn(&Array, &Array) -> Array,
}

const EPS: f32 = 1e-6;

/// MLX's own BF16 operations, which every draft but Glimmer's runs.
const STOCK: Arithmetic = Arithmetic {
    norm: |x, w| mlx_rs::fast::rms_norm(x, w, EPS).unwrap(),
    gated: |gate, up| multiply(mlx_rs::nn::silu(gate).unwrap(), up).unwrap(),
    kernel: |x, w| matmul(x, w.swap_axes(0, 1).unwrap()).unwrap(),
};

/// The same three in FP32 with one rounding each. The norm sums 32 lanes, as PyTorch does for
/// rows of 128 values and for 16 or more rows of 6,656. It gives fewer such rows 64 to 512 lanes.
const ROUNDS_ONCE: Arithmetic = Arithmetic {
    norm: |x, w| crate::primitives::nn::rms_norm_vector(x, Some(&f32(w).unwrap()), EPS).unwrap(),
    gated: |gate, up| {
        let silu = mlx_rs::nn::silu(f32(gate).unwrap()).unwrap();
        multiply(bf16(&silu).unwrap(), up).unwrap()
    },
    kernel: |x, w| {
        let w = f32(w).unwrap().swap_axes(0, 1).unwrap();
        bf16(&matmul(f32(x).unwrap(), &w).unwrap()).unwrap()
    },
};

fn bits(a: &Array) -> Vec<u32> {
    let a = f32(a).unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().iter().map(|v| v.to_bits()).collect()
}

fn rows_of(seed: u64, rows: i32, width: usize) -> Array {
    let mut rng = SplitMix64::new(seed);
    let data: Vec<f32> = (0..rows * width as i32)
        .map(|_| rng.next_f32() - 0.5)
        .collect();
    bf16(&Array::from_slice(&data, &[1, rows, width as i32])).unwrap()
}

impl Arithmetic {
    fn heads(&self, cfg: &BlockDraftConfig, p: &Projection, x: &Array, norm: &Array) -> Array {
        let y = p.forward(x).unwrap();
        let heads = [1, x.shape()[1], -1, cfg.head_dim as i32];
        (self.norm)(&y.reshape(&heads).unwrap(), norm)
    }

    fn attend(
        &self,
        cfg: &BlockDraftConfig,
        layer: &DraftLayer,
        x: &Array,
        ctx: (&Array, &Array),
        rope: (&Array, &Array),
        mask: AttnMask<'_>,
    ) -> Array {
        use crate::models::block_draft::rotate;
        let rotated = |p, norm| {
            let y = self.heads(cfg, p, x, norm);
            let y = rotate(cfg, &y, rope.0, rope.1).unwrap();
            y.transpose_axes(&[0, 2, 1, 3]).unwrap()
        };
        let q = rotated(&layer.q_proj, &layer.q_norm);
        let k = rotated(&layer.k_proj, &layer.k_norm);
        let shape = [1, x.shape()[1], -1, cfg.head_dim as i32];
        let v = layer.v_proj.forward(x).unwrap().reshape(&shape).unwrap();
        let v = v.transpose_axes(&[0, 2, 1, 3]).unwrap();
        let k = concatenate_axis(&[ctx.0, &k], 2).unwrap();
        let v = concatenate_axis(&[ctx.1, &v], 2).unwrap();
        let scale = (cfg.head_dim as f32).powf(-0.5);
        let y = crate::primitives::attention::sdpa(&q, &k, &v, scale, mask).unwrap();
        let y = y.transpose_axes(&[0, 2, 1, 3]).unwrap();
        let y = y.reshape(&[1, x.shape()[1], -1]).unwrap();
        layer.o_proj.forward(&y).unwrap()
    }

    fn mlp(&self, layer: &DraftLayer, x: &Array) -> Array {
        let gate = layer.gate_proj.forward(x).unwrap();
        let up = layer.up_proj.forward(x).unwrap();
        layer.down_proj.forward(&(self.gated)(&gate, &up)).unwrap()
    }

    /// The whole block forward of `draft` over the context's live rows.
    fn block(&self, draft: &DFlash2Draft, ctx: &BlockDraftContext, embeds: &Array) -> Array {
        let layers = 0..draft.layers.len();
        let rows = layers.flat_map(|i| <[Array; 2]>::from(ctx.layer(i).unwrap().unwrap()));
        self.block_over(draft, ctx, &rows.collect::<Vec<_>>(), embeds)
    }

    /// [`Self::block`] over `rows`, the keys then values of each layer.
    fn block_over(
        &self,
        draft: &DFlash2Draft,
        ctx: &BlockDraftContext,
        rows: &[Array],
        embeds: &Array,
    ) -> Array {
        let cfg = &draft.cfg;
        let t = embeds.shape()[1];
        let rope = draft
            .rope
            .cos_sin(t, ctx.next, draft_rope_dtype(cfg))
            .unwrap();
        let conv = |c: &DynamicConv, x: &Array, inner: &dyn Fn(&Array) -> Array| {
            let Projection::Dense { weight, bias: None } = &c.kernel_projection else {
                panic!("a dense kernel projection")
            };
            let groups = x.shape()[2] / draft.group_size as i32;
            let taps = (self.kernel)(x, weight);
            let taps = taps.reshape(&[1, t, 2, 2, groups]).unwrap();
            let run = |x: &Array, stage: i32| {
                let taps = at(&taps, stage, 2).unwrap();
                let base = c.base_kernel.try_index(stage).unwrap();
                convolve(x, &taps, &base, draft.group_size).unwrap()
            };
            run(&inner(&run(x, 0)), 1)
        };
        let mask = draft.mask(ctx, t).unwrap();
        let mut x = bf16(embeds).unwrap();
        for (i, l) in draft.layers.iter().enumerate() {
            let y = (self.norm)(&x, &l.body.input_layernorm);
            let y = conv(&l.attention_conv, &y, &|h| {
                let context = (&rows[2 * i], &rows[2 * i + 1]);
                let mask = mask.as_ref().map_or(AttnMask::None, AttnMask::Additive);
                self.attend(cfg, &l.body, h, context, (&rope.0, &rope.1), mask)
            });
            x = add(&x, &y).unwrap();
            let y = (self.norm)(&x, &l.body.post_attention_layernorm);
            let y = conv(&l.mlp_conv, &y, &|h| self.mlp(&l.body, h));
            x = add(&x, &y).unwrap();
        }
        let rows = rows_from(&x, 1, 1).unwrap();
        let y = (self.norm)(&rows, &draft.norm);
        y.reshape(&[t - 1, -1]).unwrap()
    }
}

/// The context after steps of several sizes holds the last rows of each step's own K/V: while it
/// grows, once its window is full, and after a stored prefix is restored. A block leaves it alone,
/// so rejected drafts have nothing to undo. `block` compares a block over it with one over the
/// exact rows, which it gets as keys then values of each layer.
fn a_growing_context_keeps_its_bits(
    draft: &BlockDraft,
    block: &dyn Fn(&BlockDraftContext, &[Array]),
) {
    let cfg = draft.config();
    let live = |c: &BlockDraftContext| -> Vec<Array> {
        (0..cfg.num_hidden_layers)
            .flat_map(|i| <[Array; 2]>::from(c.layer(i).unwrap().unwrap()))
            .collect()
    };
    let mut ctx = BlockDraftContext::new(0);
    let mut fed: Vec<Vec<Array>> = Vec::new();
    for (step, rows) in [200, 13, 1, 60, 230, 7, 13, 150, 5].into_iter().enumerate() {
        let taps = rows_of(10 + step as u64, rows, cfg.tap_width());
        let mut alone = BlockDraftContext::new(ctx.next_position());
        draft.append_context(&mut alone, &taps).unwrap();
        fed.push(live(&alone));
        draft.append_context(&mut ctx, &taps).unwrap();
        let all: i32 = ctx.next_position();
        assert_eq!(
            ctx.rows(),
            cfg.context_rows().map_or(all, |k| all.min(k as i32))
        );
        let want: Vec<_> = (0..2 * cfg.num_hidden_layers)
            .map(|i| {
                let parts: Vec<_> = fed.iter().map(|f| &f[i]).collect();
                let all = concatenate_axis(&parts, 2).unwrap();
                rows_from(&all, all.shape()[2] - ctx.rows(), 2).unwrap()
            })
            .collect();
        let check = |c: &BlockDraftContext, state: &str| {
            assert_eq!(c.next_position(), all);
            for (i, (got, want)) in live(c).iter().zip(&want).enumerate() {
                assert!(
                    bits(got) == bits(want),
                    "{state}: array {i} at {} rows",
                    c.rows()
                );
            }
        };
        check(&ctx, "live");
        block(&ctx, &want);
        check(&ctx, "after a block");
        // A stored prefix holds the exact rows. The later steps go on from it.
        let stored = draft.snapshot_context(&ctx).unwrap();
        assert_eq!(stored.rows() as i32, ctx.rows());
        if step % 2 == 0 {
            ctx = draft.restore_context(&stored).unwrap();
            check(&ctx, "restored");
            block(&ctx, &want);
        }
    }
}

/// A tiny DFlash2 draft with learned-looking norms: unit norms would hide the second rounding.
fn arithmetic_draft(family: Option<core_llm::BlockDraftFamily>) -> DFlash2Draft {
    let mut v = tiny_config_json();
    v["head_dim"] = core_llm::glimmer::HEAD_DIM.into();
    v["hidden_size"] = 128.into();
    v["rope_parameters"]["rope_theta"] = core_llm::glimmer::ROPE_THETA.into();
    let mut cfg = BlockDraftConfig::from_json(&v).unwrap();
    cfg.verifier_family = family;
    let w = Weights::from_map(uneven_norms(tiny_tensors(&cfg)));
    let groups = cfg.load_groups();
    DFlash2Draft::build(&w, cfg, None, &groups).unwrap()
}

fn uneven_norms(mut tensors: HashMap<String, Array>) -> HashMap<String, Array> {
    for (name, array) in &mut tensors {
        if name.ends_with("norm.weight") {
            let n = array.shape()[0];
            let data: Vec<f32> = (0..n).map(|i| 0.7 + 0.013 * i as f32).collect();
            *array = Array::from_slice(&data, &[n]);
        }
    }
    tensors
}

/// SW-7690: the draft asks before its context grows and before a block, so that the buffers it leaves
/// behind stay inside the request's price. Composable mode keeps the norms lazy, and the inputs stay
/// unevaluated, so no layer has run.
#[test]
fn a_glimmer_draft_asks_before_its_arrays_change_size() {
    use crate::decode::step_memory::{recorded, StepMemory};
    use crate::primitives::weights::is_available;
    mlx_rs::with_new_default_stream(Stream::cpu(), || {
        let _lazy = mlx_layers::OpModeGuard::enter(mlx_layers::OpMode::Composable);
        let mut draft = arithmetic_draft(Some(core_llm::BlockDraftFamily::Glimmer));
        draft.cfg.sliding_window = Some(512);
        let mut prices = crate::provider::glimmer::test_step_prices(20, 64, 4, None);
        // Nothing fits beside another size.
        (prices.limit, prices.draft_row, prices.draft_key) = (1, 1, 1);
        let _held = StepMemory::begin(prices);
        let once = ["wait", "clear"];
        let mut ctx = BlockDraftContext::new(0);
        let mut append = |rows| {
            let taps = rows_of(1, rows, draft.cfg.tap_width());
            let (out, asked) = recorded(|| draft.append_context(&mut ctx, &taps));
            out.unwrap();
            assert!(!is_available(&taps));
            asked
        };
        assert!(append(1).is_empty());
        // The arrays keep their size until the context fills a block of 256 rows.
        assert!(append(1).is_empty());
        assert!(append(200).is_empty());
        assert_eq!(append(64), once);
        let block = |rows| {
            let embeds = rows_of(2, rows, draft.cfg.hidden_size);
            let (out, asked) = recorded(|| draft.block(&ctx, &embeds));
            out.unwrap();
            assert!(!is_available(&embeds));
            asked
        };
        assert_eq!(block(3), once);
        assert!(block(3).is_empty());
        assert_eq!(block(4), once);
    });
}

/// SW-7690: the K/V of a draft change size once per 256 rows and then stay at the window's, if it has
/// one. An array for every length would leave each smaller one in MLX's cache. Composable mode keeps the
/// norms lazy, and the taps stay unevaluated, so no layer has run.
#[test]
fn a_draft_context_grows_by_whole_blocks() {
    use crate::models::block_draft::join_block;
    use crate::primitives::weights::is_available;
    use core_llm::BlockDraftFamily::{Gemma4, Glimmer, Qwen35};
    mlx_rs::with_new_default_stream(Stream::cpu(), || {
        let _lazy = mlx_layers::OpModeGuard::enter(mlx_layers::OpMode::Composable);
        let of = |family| arithmetic_draft(Some(family)).cfg;
        let window = Some(601);
        for (mut cfg, window) in [
            (crate::models::dspine::tests::tiny_config(), window),
            (of(Glimmer), window),
            (of(Gemma4), window),
            (of(Qwen35), window),
            (of(Qwen35), None),
        ] {
            cfg.sliding_window = window;
            // Only what writes the context: loading a DSpine draft evaluates its weights and reads
            // them on the GPU.
            let w = Weights::from_map(tiny_tensors(&cfg));
            let tensors: Vec<_> = w.keys().map(str::to_string).collect();
            let r = GroupReader {
                w: &w,
                tensors: &tensors,
            };
            let layer = DraftLayer::load(&r, 0, None).unwrap();
            let writer = ContextWriter {
                cfg: &cfg,
                rope: &Rope::standard(cfg.head_dim as i32, cfg.rope_theta),
                fc: &r.projection("fc.weight", None).unwrap(),
                hidden_norm: &bf16(r.require("hidden_norm.weight").unwrap()).unwrap(),
                layers: vec![&layer; cfg.num_hidden_layers],
            };
            let mut ctx = BlockDraftContext::new(0);
            let [mut context, mut joined] = [(); 2].map(|()| std::collections::BTreeSet::new());
            let mut fed = 0;
            for rows in [20, 1, 13, 2, 7, 4].into_iter().cycle().take(120) {
                let taps = rows_of(1, rows, cfg.tap_width());
                writer.append(&mut ctx, &taps).unwrap();
                assert!(!is_available(&taps));
                fed += rows;
                let kept = window.map_or(fed, |w| fed.min(w as i32 - 1));
                assert_eq!((ctx.rows(), ctx.next_position()), (kept, fed));
                context.extend(ctx.arrays().map(|a| a.shape()[2]));
                let (k, _) = ctx.layer(0).unwrap().unwrap();
                assert_eq!(k.shape()[2], ctx.rows());
                let block = Array::zeros::<f32>(&[1, 1, 6, k.shape()[3]]).unwrap();
                joined.insert(join_block(&cfg, k, block).unwrap().shape()[2]);
            }
            assert_eq!(fed, 940);
            let last = window.map_or([768, 768], |_| [600, 606]);
            let sizes = |last: i32| match window {
                Some(_) => vec![256, 512, last],
                None => vec![256, 512, last, 1024],
            };
            assert_eq!(Vec::from_iter(context), sizes(last[0]));
            assert_eq!(Vec::from_iter(joined), sizes(last[1]));
        }
    });
}

/// SW-7690: a window near `i32::MAX` leaves no room for a block above it, and bounds nothing.
#[test]
fn a_huge_draft_window_does_not_overflow_the_room() {
    let mut cfg = tiny_config();
    cfg.sliding_window = Some(i32::MAX as usize);
    assert_eq!(crate::models::block_draft::kv_room(&cfg, 300, 6), 512);
}

/// SW-7690: only the Glimmer draft rounds its norms, SiLU and kernel projections once. A DFlash2
/// draft of any other family keeps MLX's own BF16 operations, bit for bit, through a whole block.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn only_a_glimmer_dflash2_draft_rounds_its_arithmetic_once() {
    crate::glimmer_app_build::require();
    use core_llm::BlockDraftFamily::{Gemma4, Glimmer, Qwen35};
    mlx_rs::with_new_default_stream(Stream::cpu(), || {
        for family in [None, Some(Gemma4), Some(Qwen35), Some(Glimmer)] {
            let draft = arithmetic_draft(family);
            let cfg = &draft.cfg;
            let (own, other) = if family == Some(Glimmer) {
                (&ROUNDS_ONCE, &STOCK)
            } else {
                (&STOCK, &ROUNDS_ONCE)
            };
            let taps = rows_of(1, 3, cfg.tap_width());
            let mut ctx = BlockDraftContext::new(0);
            draft.append_context(&mut ctx, &taps).unwrap();
            let rope = draft.rope.cos_sin(3, 0, draft_rope_dtype(cfg)).unwrap();
            for (i, layer) in draft.layers.iter().enumerate() {
                let keys = |a: &Arithmetic| {
                    let x = (a.norm)(&draft.fc.forward(&taps).unwrap(), &draft.hidden_norm);
                    let k = a.heads(cfg, &layer.body.k_proj, &x, &layer.body.k_norm);
                    let k = crate::models::block_draft::rotate(cfg, &k, &rope.0, &rope.1).unwrap();
                    bits(&k.transpose_axes(&[0, 2, 1, 3]).unwrap())
                };
                let got = bits(&ctx.layer(i).unwrap().unwrap().0);
                assert!(got == keys(own), "{family:?} layer {i} context keys");
                assert!(got != keys(other), "{family:?} layer {i} context keys");
            }
            let embeds = rows_of(2, 5, cfg.hidden_size);
            let got = bits(&draft.block(&ctx, &embeds).unwrap());
            assert!(got == bits(&own.block(&draft, &ctx, &embeds)), "{family:?}");
            // The norm and the SiLU each change the block alone. MLX's CPU product already rounds
            // once, so the kernel projection is told apart by the kernel it asks for.
            let norm = Arithmetic {
                norm: other.norm,
                ..*own
            };
            let gated = Arithmetic {
                gated: other.gated,
                ..*own
            };
            for mixed in [norm, gated] {
                assert!(
                    got != bits(&mixed.block(&draft, &ctx, &embeds)),
                    "{family:?}"
                );
            }
            for (window, causal) in [(Some(601), false), (None, false), (Some(601), true)] {
                let mut draft = arithmetic_draft(family);
                draft.cfg.sliding_window = window;
                draft.causal = causal;
                let draft = BlockDraft::DFlash2(draft);
                a_growing_context_keeps_its_bits(&draft, &|ctx, rows| {
                    let BlockDraft::DFlash2(d) = &draft else {
                        unreachable!()
                    };
                    let embeds = rows_of(2, 5, d.cfg.hidden_size);
                    let got = bits(&d.block(ctx, &embeds).unwrap());
                    assert!(got == bits(&own.block_over(d, ctx, rows, &embeds)));
                });
            }
            for l in &draft.layers {
                for conv in [&l.attention_conv, &l.mlp_conv] {
                    let before = decode_kernels::testing::asked();
                    conv.project(&embeds).unwrap();
                    let asked = decode_kernels::testing::asked() - before;
                    assert_eq!(asked, usize::from(family == Some(Glimmer)), "{family:?}");
                }
            }
        }
        crate::model_inference_device::record_model_inference_device();
    });
    println!("MODEL_INFERENCE_BODY_COMPLETED models::dflash2::tests::only_a_glimmer_dflash2_draft_rounds_its_arithmetic_once");
}

/// SW-7690: only a Glimmer draft is built to widen its kernel projections. This builds the drafts
/// and runs none of them; the two model proofs beside it compare whole blocks.
#[test]
fn only_a_glimmer_dflash2_draft_is_built_to_round_once() {
    use core_llm::BlockDraftFamily::{Gemma4, Glimmer, Qwen35};
    mlx_rs::with_new_default_stream(Stream::cpu(), || {
        for family in [None, Some(Gemma4), Some(Qwen35), Some(Glimmer)] {
            let draft = arithmetic_draft(family);
            let once = family == Some(Glimmer);
            for l in &draft.layers {
                assert_eq!([l.attention_conv.fp32, l.mlp_conv.fp32], [once; 2]);
            }
            let (x, w) = (rows_of(5, 4, 128), &draft.layers[0].body.input_layernorm);
            let got = bits(&crate::models::block_draft::draft_norm(&draft.cfg, &x, w).unwrap());
            let [stock, rounded] = [STOCK, ROUNDS_ONCE].map(|a| bits(&(a.norm)(&x, w)));
            assert_ne!(stock, rounded);
            assert!(got == if once { rounded } else { stock }, "{family:?}");
        }
    });
}

/// SW-7690: a DSpine draft shares the layer body and keeps its stock arithmetic.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a_dspine_draft_keeps_the_stock_layer_arithmetic() {
    use crate::models::dspine::tests as dspine;
    mlx_rs::with_new_default_stream(Stream::cpu(), || {
        let cfg = dspine::tiny_config();
        let w = Weights::from_map(uneven_norms(dspine::tiny_tensors(&cfg)));
        let groups = cfg.load_groups();
        let reader = GroupReader {
            w: &w,
            // Group 0 holds DSpine's version markers.
            tensors: &groups[1].tensors,
        };
        let layer = DraftLayer::load(&reader, 0, None).unwrap();
        let x = rows_of(3, 4, cfg.hidden_size);
        let rope = Rope::standard(cfg.head_dim as i32, cfg.rope_theta);
        let (cos, sin) = rope.cos_sin(4, 2, draft_rope_dtype(&cfg)).unwrap();
        let shape = [1, cfg.num_key_value_heads as i32, 2, cfg.head_dim as i32];
        let context = rows_of(4, 2, cfg.num_key_value_heads * cfg.head_dim);
        let context = context.reshape(&shape).unwrap();
        let ctx = (&context, &context);
        let own = (context.clone(), context.clone());
        let got = layer
            .attend(&cfg, &x, Some(own), &cos, &sin, AttnMask::None)
            .unwrap();
        let stock = STOCK.attend(&cfg, &layer, &x, ctx, (&cos, &sin), AttnMask::None);
        assert_eq!(bits(&got), bits(&stock));
        let got = layer.mlp(&cfg, &x).unwrap();
        assert_eq!(bits(&got), bits(&STOCK.mlp(&layer, &x)));
        assert_ne!(bits(&got), bits(&ROUNDS_ONCE.mlp(&layer, &x)));
        for window in [Some(601), None] {
            let mut cfg = cfg.clone();
            cfg.sliding_window = window;
            let draft = BlockDraft::DSpine(dspine::tiny_draft_with(cfg.clone(), None));
            a_growing_context_keeps_its_bits(&draft, &|ctx, rows| {
                let (cos, sin) = rope
                    .cos_sin(4, ctx.next_position(), draft_rope_dtype(&cfg))
                    .unwrap();
                let mask = match window {
                    Some(w) if ctx.rows() + 4 > w as i32 => {
                        AttnMask::SlidingCausal { window: w as i32 }
                    }
                    _ => AttnMask::Causal,
                };
                let own = ctx.layer(1).unwrap();
                let got = layer.attend(&cfg, &x, own, &cos, &sin, mask).unwrap();
                let rows = (&rows[2], &rows[3]);
                let want = STOCK.attend(&cfg, &layer, &x, rows, (&cos, &sin), mask);
                assert!(bits(&got) == bits(&want));
            });
        }
        crate::model_inference_device::record_model_inference_device();
    });
    println!("MODEL_INFERENCE_BODY_COMPLETED models::dflash2::tests::a_dspine_draft_keeps_the_stock_layer_arithmetic");
}

/// SW-7690: the request of a Glimmer draft covers the kernel projections' FP32 products: split
/// rows beside the BF16 weight, or one widened weight when the fused kernels are off.
#[test]
fn a_glimmer_draft_request_prices_its_fp32_kernel_projections() {
    use core_llm::adapter::glimmer::Variant;
    use core_llm::glimmer::draft::{DraftPlan, DraftTier};
    for (target, tier, raw) in [
        (
            Variant::MlxQ8,
            DraftTier::Bf16,
            include_str!("../../../../../contracts/core-llm/src/glimmer/draft/bf16.json"),
        ),
        (
            Variant::Int4,
            DraftTier::Int4,
            include_str!("../../../../../contracts/core-llm/src/glimmer/draft/int4.json"),
        ),
    ] {
        let raw = serde_json::from_str(raw).unwrap();
        let plan = DraftPlan::new(target, core_llm::DecodeBackend::Mlx, tier, &raw).unwrap();
        // Two projections in each of the five layers, 6656 -> 1664.
        for (new, rows) in [(1, 2_u64), (3, 4), (15, 16), (2048, 16)] {
            let added = |fused| {
                let request = || crate::models::BlockDraft::glimmer_request_bytes(&plan, new);
                crate::switches::GDN_KERNEL.scoped(fused, request).unwrap()
                    - plan.request_bytes(new).unwrap()
            };
            // The 16 rows that a block adds to one copy of the context's K/V.
            let joined = 16 * 5 * 2 * 2 * 8 * 128;
            assert_eq!(added(true), joined + 10 * rows * (2 * 6656 + 2 * 2 * 1664));
            assert_eq!(
                added(false),
                joined + 4 * (1664 * 6656 + rows * (6656 + 1664))
            );
        }
    }
}

/// SW-7690: a block of any depth splits into the row counts the few-rows kernel takes.
#[test]
fn a_draft_block_splits_into_two_to_eight_rows() {
    for rows in 2..=64 {
        let tiles: Vec<_> = decode_kernels::block_tiles(rows).collect();
        assert_eq!((tiles[0].start, tiles.last().unwrap().end), (0, rows));
        assert!(tiles.windows(2).all(|t| t[0].end == t[1].start));
        assert!(tiles.iter().all(|t| (2..=8).contains(&t.len())), "{rows}");
    }
}

/// SW-7690: the split kernel equals one FP32 product with one rounding. Every sum is exact in
/// FP32, so its order cannot matter, and is too wide for BF16.
#[test]
fn split_block_rows_on_metal_round_once() {
    if crate::test_device::without_metal() {
        return;
    }
    mlx_rs::with_new_default_stream(Stream::gpu(), || {
        let dyadic = |seed: u64, shape: &[i32]| {
            let mut rng = SplitMix64::new(seed);
            let n: i32 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|_| (rng.next_f32() * 255.0).floor() / 64.0 - 2.0)
                .collect();
            bf16(&Array::from_slice(&data, shape)).unwrap()
        };
        let w = dyadic(1, &[48, 128]);
        for rows in [2, 8, 9, 16] {
            let x = dyadic(rows as u64, &[1, rows, 128]);
            let got = decode_kernels::block_rows(&x, &w).unwrap().unwrap();
            assert_eq!(got.shape(), &[1, rows, 48]);
            assert_eq!(bits(&got), bits(&(ROUNDS_ONCE.kernel)(&x, &w)), "{rows}");
        }
    });
}

/// SW-7690: the selector's sums keep FP32 on every Mac. The operands have 23 fraction bits, of which
/// MLX's matrix product drops 13 on an M5. One rounding of each product and of each addition allows
/// `256 * 2^-24` of the sum of the magnitudes, a quarter of what the native proof allows.
#[test]
fn selector_edges_on_metal_keep_fp32() {
    if crate::test_device::without_metal() {
        return;
    }
    mlx_rs::with_new_default_stream(Stream::gpu(), || {
        let (k, r) = (16, 256);
        for n in [1, 7, 15] {
            let mut rng = SplitMix64::new(n as u64);
            let mut draw = || -> Vec<f32> {
                (0..n * k * r)
                    .map(|_| {
                        let sign = (rng.next_f32() < 0.5) as u32;
                        let low = (rng.next_f32() * 8192.0) as u32;
                        let high = (rng.next_f32() * 1024.0) as u32;
                        f32::from_bits(sign << 31 | 127 << 23 | high << 13 | low)
                    })
                    .collect()
            };
            let (weighted, successor) = (draw(), draw());
            let shape = [n as i32, k as i32, r as i32];
            let [a, b] = [&weighted, &successor].map(|v| Array::from_slice(v, &shape));
            let got = edge_scores(&a, &b).unwrap();
            assert_eq!(got.shape(), &[n as i32, k as i32, k as i32]);
            let got = crate::primitives::contiguous(&got).unwrap();
            let worst = got
                .as_slice::<f32>()
                .iter()
                .enumerate()
                .map(|(at, &got)| {
                    let (row, sender, candidate) = (at / (k * k), at / k % k, at % k);
                    let line = |v: &[f32], i: usize| v[(row * k + i) * r..][..r].to_vec();
                    let (mut sum, mut size) = (0f64, 0f64);
                    for (x, y) in line(&weighted, sender)
                        .iter()
                        .zip(line(&successor, candidate))
                    {
                        let product = f64::from(*x) * f64::from(y);
                        sum += product;
                        size += product.abs();
                    }
                    (f64::from(got) - sum).abs() / (size * r as f64 * 2f64.powi(-24))
                })
                .fold(0f64, f64::max);
            println!("selector edges n={n}: {worst:.3e} of the FP32 bound");
            assert!(worst <= 1.0, "n={n}: {worst} of the FP32 bound");
        }
    });
}

/// The seven packed matrices of every layer and the context's are read in place, for a block of rows.
#[test]
fn every_packed_matrix_is_read_in_place() -> Result<()> {
    use core_llm::glimmer::int4::Execution;
    use mlx_layers::{glimmer_int4::Packed, NativeProjection};
    let mut draft = tiny_draft_with(tiny_config(), None);
    let table = || Array::zeros::<half::f16>(&[2, 1]);
    let operands = [Array::zeros::<u8>(&[2, 128])?, table()?, table()?];
    let packed = Packed::synthetic(Execution::W4A16, operands);
    fn matrices(draft: &mut DFlash2Draft) -> Vec<&mut Projection> {
        let mut out = vec![&mut draft.fc];
        for l in &mut draft.layers {
            let b = &mut l.body;
            out.extend([&mut b.q_proj, &mut b.k_proj, &mut b.v_proj, &mut b.o_proj]);
            out.extend([&mut b.gate_proj, &mut b.up_proj, &mut b.down_proj]);
        }
        out
    }
    for p in matrices(&mut draft) {
        *p = Projection::Native(NativeProjection::GlimmerInt4(Box::new(packed.clone())));
    }
    draft.read_in_place();
    assert_eq!(draft.rows_in_place(), [draft_block(); 15]);
    Ok(())
}

fn draft_block() -> usize {
    tiny_config().block_size
}
