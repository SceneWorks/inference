//! Tiny block-draft fixtures (a random draft of each format over a tiny `qwen3_5` target, the MLX
//! fixtures' shapes) and the drafts' load-time checks — construction only, no forward. The
//! block-draft compute proofs live with the proposer (`decode::block_draft::tests`).

use super::*;
use crate::models::qwen35::tests::{cfg_json, synthetic_weights};
use crate::models::{Qwen35Config, Qwen35Model};
use crate::primitives::sampler::{SplitMix64, TokenRng};
use crate::primitives::Weights;

/// The proof device: the CUDA device the production selector opens with the graph runner on (its
/// own capturable stream) in a `cuda` build, else the CPU. The guard holds the graph switch.
pub(crate) fn proof_device() -> (Option<crate::decode::graph::CudaGraphsPolicyGuard>, Device) {
    #[cfg(feature = "cuda")]
    {
        let guard = crate::decode::graph::cuda_graphs_policy_guard(Some(true));
        let device = crate::device::select_device().expect("the CUDA proof device");
        assert!(device.is_cuda(), "a cuda build proves on the CUDA device");
        (Some(guard), device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        (None, Device::Cpu)
    }
}

/// The tiny target's vocabulary.
pub(crate) const TINY_VOCAB: usize = 50;

fn tiny_target_config() -> Qwen35Config {
    let mut v = cfg_json();
    v["text_config"]["hidden_size"] = 64.into();
    v["text_config"]["intermediate_size"] = 128.into();
    Qwen35Config::from_json(&v).unwrap()
}

/// The shared synthetic `qwen3_5` hybrid (three DeltaNet layers, one attention layer) at width
/// 64 — the MLX fixtures' target — on the CPU.
pub(crate) fn tiny_target() -> Qwen35Model {
    tiny_target_on(&Device::Cpu, false)
}

/// The tiny target on `device` (its compute dtype there). With `random`, its embedding and LM
/// head are redrawn at random: the synthetic weights are periodic over the vocabulary, which
/// leaves every next-token distribution on a few evenly spaced ids — a sampled proof needs
/// distributions a draft's candidates can overlap.
pub(crate) fn tiny_target_on(device: &Device, random: bool) -> Qwen35Model {
    tiny_target_quantized_on(device, random, None)
}

/// [`tiny_target_on`] with its large projections stored in `quant` (`None`: dense) — a target
/// whose verify step runs the quantized matmul kernels (and their scratch workspaces).
pub(crate) fn tiny_target_quantized_on(
    device: &Device,
    random: bool,
    quant: Option<crate::primitives::projection::QuantSpec>,
) -> Qwen35Model {
    let cfg = if quant.is_some() {
        // Every quantized matrix reads a multiple of the 32-column GGML block: the DeltaNet value
        // width (heads × head dim, `out_proj`'s input) is 4 × 4 = 16 at the shared fixture's
        // dims, so its head dims are 8 here (keys alike), a 32-wide value row.
        let mut v = cfg_json();
        v["text_config"]["hidden_size"] = 64.into();
        v["text_config"]["intermediate_size"] = 128.into();
        v["text_config"]["linear_key_head_dim"] = 8.into();
        v["text_config"]["linear_value_head_dim"] = 8.into();
        Qwen35Config::from_json(&v).unwrap()
    } else {
        tiny_target_config()
    };
    let mut tensors = synthetic_weights(&cfg).into_map();
    let mut rng = SplitMix64::new(0x7193_7A26);
    for name in ["lm_head.weight", "model.language_model.embed_tokens.weight"] {
        if random {
            let data: Vec<f32> = (0..TINY_VOCAB * 64)
                .map(|_| (rng.next_f32() - 0.5) * 0.8)
                .collect();
            let t = Tensor::from_vec(data, (TINY_VOCAB, 64), &Device::Cpu).unwrap();
            tensors.insert(name.into(), t);
        }
    }
    let tensors = tensors
        .into_iter()
        .map(|(k, t)| (k, t.to_device(device).unwrap()))
        .collect();
    let w = Weights::from_map(tensors, device.clone());
    Qwen35Model::from_weights_with(&w, "model.language_model", cfg, quant).unwrap()
}

/// The ids [`tiny_target_biased_on`] boosts, most first.
pub(crate) const BIASED_IDS: [usize; 6] = [1, 9, 3, 14, 22, 30];

/// [`tiny_target_on`] (random embedding and head) with every embedding row carrying one shared
/// direction and the head rows of [`BIASED_IDS`] aligned with it, by decreasing strength (SW-7198).
/// The direction rides the residual stream of the target and of a block draft (which embeds its
/// block with the target's embedding and scores its rows with the target's head) alike, so both
/// put most of their mass on those ids whatever the context: a draft that agrees with the target
/// often, as a trained one does — what a sampled acceptance proof needs to be sensitive to the
/// proposal distribution it divides by.
pub(crate) fn tiny_target_biased_on(device: &Device) -> Qwen35Model {
    let cfg = tiny_target_config();
    let hidden = 64usize;
    let mut tensors = synthetic_weights(&cfg).into_map();
    let mut rng = SplitMix64::new(0x7198_B1A5);
    let direction = |i: usize| if i.is_multiple_of(2) { 0.25f32 } else { -0.25 };
    let embed: Vec<f32> = (0..TINY_VOCAB * hidden)
        .map(|i| (rng.next_f32() - 0.5) * 0.8 + 6.0 * direction(i % hidden))
        .collect();
    let head: Vec<f32> = (0..TINY_VOCAB * hidden)
        .map(|i| {
            let (row, col) = (i / hidden, i % hidden);
            let boost = BIASED_IDS
                .iter()
                .position(|&id| id == row)
                .map_or(0.0, |rank| 0.3 - 0.04 * rank as f32);
            (rng.next_f32() - 0.5) * 0.8 + boost * direction(col)
        })
        .collect();
    for (name, data) in [
        ("model.language_model.embed_tokens.weight", embed),
        ("lm_head.weight", head),
    ] {
        tensors.insert(
            name.into(),
            Tensor::from_vec(data, (TINY_VOCAB, hidden), &Device::Cpu).unwrap(),
        );
    }
    let tensors = tensors
        .into_iter()
        .map(|(k, t)| (k, t.to_device(device).unwrap()))
        .collect();
    let w = Weights::from_map(tensors, device.clone());
    Qwen35Model::from_weights_with(&w, "model.language_model", cfg, None).unwrap()
}

/// The tiny target loaded as a Prism snapshot whose LM head (and every other matrix) stayed
/// dense: its registry packs one tensor no projection reads, so only the load is Prism.
pub(crate) fn tiny_prism_target() -> Qwen35Model {
    let cfg = tiny_target_config();
    let w = Weights::from_map(synthetic_weights(&cfg).into_map(), Device::Cpu);
    let name = "model.visual.unused.weight";
    let registry = crate::primitives::PrismRegistry::new(HashMap::from([(
        name.to_string(),
        std::sync::Arc::new(crate::primitives::prism::tests::one_row_weight(name)),
    )]))
    .unwrap();
    let dtype = crate::device::compute_dtype(&Device::Cpu);
    Qwen35Model::from_prism_weights(&w, "model.language_model", cfg, &registry, dtype).unwrap()
}

/// A DSpine config shaped like `Qwen3.8-27B-DSpine-b16` at toy size over [`tiny_target`]: two
/// layers reading target layers 0 and 2, block 6, top-4 refinement and an 8-row sliding window,
/// so a 12-token prompt already exercises the window (E5). The MLX fixture's config.
pub(crate) fn dspine_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["DSpineDraftModel"],
        "block_size": 6,
        "code_bridge_second_pass": {"first_exact": 1, "head_topk": 4, "mode": "serial_table"},
        "dflash_config": {
            "draft_block_causal": true,
            "mask_token_id": TINY_VOCAB - 1,
            "selected_prefix_code_bridge": {"code_size": 16, "eps": 1e-06, "rank": 8},
            "selected_prefix_decode_mode": "serial",
            "selected_prefix_feature_layers": [1, 2],
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_writes": true,
            "selected_prefix_last_write_refine": {"head_topk": 4, "kind": "exact_sender", "version": 1, "weight": 1.0},
            "selected_prefix_terminal": false,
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
        "rope_theta": 10000.0,
        "sliding_window": 8,
        "tie_word_embeddings": false,
        "use_sliding_window": true,
        "vocab_size": TINY_VOCAB
    })
}

/// A DFlash2 config shaped like `Qwen3.8-27B-DFlash2` at toy size: two non-causal sliding layers
/// reading target layers 0 and 2, two-tap convolutions over 16-channel groups, a rank-8 selector
/// over the top 4 candidates, block 6 and an 8-row window. The MLX fixture's config.
pub(crate) fn dflash2_config_json() -> serde_json::Value {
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

/// The tiny config of `format`, parsed.
pub(crate) fn tiny_config(format: BlockDraftFormat) -> BlockDraftConfig {
    BlockDraftConfig::from_json(&match format {
        BlockDraftFormat::DSpine => dspine_config_json(),
        BlockDraftFormat::DFlash2 => dflash2_config_json(),
    })
    .unwrap()
}

/// Every tensor of a `cfg` checkpoint, drawn from one fixed seed: random matrices, unit norms,
/// DSpine's version markers (I64 scalars, 1) and its disabled (zero) terminal projection.
pub(crate) fn tiny_tensors(cfg: &BlockDraftConfig) -> HashMap<String, Tensor> {
    let mut rng = SplitMix64::new(0x5EED_7197);
    let mut out = HashMap::new();
    for (name, shape) in cfg.tensors() {
        let n: usize = shape.iter().product::<usize>().max(1);
        let t = if shape.is_empty() {
            Tensor::new(1i64, &Device::Cpu).unwrap()
        } else if name.ends_with("out.weight") {
            Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap()
        } else if name.ends_with("norm.weight") || name.ends_with("layernorm.weight") {
            Tensor::ones(shape, DType::F32, &Device::Cpu).unwrap()
        } else {
            let data: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.8).collect();
            Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
        };
        out.insert(name, t);
    }
    out
}

/// A tiny draft of `cfg` at `precision` (`None`: dense) on the CPU in f32 (the CPU's compute
/// dtype), or on `device` in its compute dtype.
pub(crate) fn tiny_draft_on(
    cfg: BlockDraftConfig,
    precision: Option<BlockDraftPrecision>,
    device: &Device,
) -> BlockDraft {
    let source = DraftSource::Map(tiny_tensors(&cfg));
    BlockDraft::from_source(
        &source,
        cfg,
        precision,
        device,
        crate::device::compute_dtype(device),
    )
    .unwrap()
}

/// The tiny draft of `format` at `precision` on the CPU.
pub(crate) fn tiny_draft(
    format: BlockDraftFormat,
    precision: Option<BlockDraftPrecision>,
) -> BlockDraft {
    tiny_draft_on(tiny_config(format), precision, &Device::Cpu)
}

/// Both tiny drafts fit the tiny target by the shared check, and keep a 7-row context.
#[test]
fn the_tiny_drafts_fit_the_tiny_target() {
    let target = tiny_target();
    for format in BlockDraftFormat::ALL {
        let cfg = tiny_config(format);
        assert!(cfg
            .mismatches(&core_llm::BlockDraftTarget {
                family: core_llm::BlockDraftFamily::Qwen35,
                hidden_size: target.config().hidden_size as usize,
                num_layers: target.num_layers(),
                vocab_size: target.config().vocab_size as usize,
                tokenizer_vocab: TINY_VOCAB,
            })
            .is_empty());
        assert_eq!(cfg.context_rows(), Some(7));
    }
}

/// A build quantizes `fc` and every layer projection at the requested precision (GGML blocks),
/// and keeps them dense without one.
#[test]
fn a_build_quantizes_the_projections_at_the_requested_precision() {
    for format in BlockDraftFormat::ALL {
        for precision in [BlockDraftPrecision::Q8, BlockDraftPrecision::Q4] {
            let draft = tiny_draft(format, Some(precision));
            assert_eq!(draft.precision(), Some(precision));
            assert!(draft.is_quantized(), "{format:?} {precision:?}");
            assert_eq!(draft.config().format, format);
        }
        let dense = tiny_draft(format, None);
        assert!(!dense.is_quantized());
        assert_eq!(dense.causal(), format == BlockDraftFormat::DSpine);
    }
}

/// A build reads each tensor inside the load group it was priced in: a group that omits one is
/// refused by name.
#[test]
fn a_read_outside_its_priced_load_group_is_refused() {
    for format in BlockDraftFormat::ALL {
        let cfg = tiny_config(format);
        let source = DraftSource::Map(tiny_tensors(&cfg));
        let mut groups = cfg.load_groups();
        let first_layer = usize::from(format == BlockDraftFormat::DSpine);
        groups[first_layer]
            .tensors
            .retain(|t| !t.ends_with("q_proj.weight"));
        let why = match format {
            BlockDraftFormat::DSpine => {
                DSpineDraft::build(&source, cfg, None, &groups[1..], &Device::Cpu, DType::F32).err()
            }
            BlockDraftFormat::DFlash2 => {
                DFlash2Draft::build(&source, cfg, None, &groups, &Device::Cpu, DType::F32, None)
                    .err()
            }
        }
        .unwrap()
        .to_string();
        assert!(why.contains("outside its priced load group"), "{why}");
    }
}

/// DSpine's checks group refuses a version marker that is not 1 and a nonzero terminal
/// projection by name, and every format refuses a missing or unused tensor — the shared
/// [`BlockDraftConfig::check_tensors`].
#[test]
fn a_checkpoint_outside_the_contract_is_refused_by_name() {
    let cfg = tiny_config(BlockDraftFormat::DSpine);
    let load = |tensors: HashMap<String, Tensor>| {
        BlockDraft::from_source(
            &DraftSource::Map(tensors),
            cfg.clone(),
            None,
            &Device::Cpu,
            DType::F32,
        )
        .err()
        .unwrap()
    };
    let mut tensors = tiny_tensors(&cfg);
    tensors.insert(
        "last_write_refine_version".into(),
        Tensor::new(2i64, &Device::Cpu).unwrap(),
    );
    assert!(load(tensors).to_string().contains("is not version 1"));
    let mut tensors = tiny_tensors(&cfg);
    tensors.insert(
        "selected_prefix_bridge.out.weight".into(),
        Tensor::ones((16, 8), DType::F32, &Device::Cpu).unwrap(),
    );
    assert!(load(tensors)
        .to_string()
        .contains("nonzero terminal projection"));
    for format in BlockDraftFormat::ALL {
        let cfg = tiny_config(format);
        let mut tensors = tiny_tensors(&cfg);
        tensors.remove("fc.weight");
        tensors.insert(
            "stray.weight".into(),
            Tensor::ones(2, DType::F32, &Device::Cpu).unwrap(),
        );
        let why = BlockDraft::from_source(
            &DraftSource::Map(tensors),
            cfg,
            None,
            &Device::Cpu,
            DType::F32,
        )
        .err()
        .unwrap();
        assert_eq!(why.kind(), "tensors");
        let why = why.to_string();
        assert!(
            why.contains("`fc.weight` is missing") && why.contains("unused tensors stray.weight")
        );
    }
}

/// The block mask: a block row sees the context rows its window covers, and the block rows
/// before it (causal) or every block row (non-causal); a non-causal block whose window covers the
/// whole context masks nothing.
#[test]
fn the_block_mask_is_causal_or_not_over_the_block_and_windowed_over_the_context() {
    let draft = tiny_draft(BlockDraftFormat::DFlash2, None);
    let body = draft.body();
    let mut ctx = BlockDraftContext::new(0);
    let kv = Tensor::zeros((1, 1, 5, 32), DType::F32, &Device::Cpu).unwrap();
    ctx.keys = vec![kv.clone(); 2];
    ctx.values = vec![kv; 2];
    // 5 context rows, 3 block rows: row 2 sits 7 past context row 0 — outside the 8-row window
    // only for row 2 at context row 0 (2 + 5 - 0 = 7 < 8 is inside): nothing masked.
    assert!(body.mask(&ctx, 3, false).unwrap().is_none());
    let rows = |mask: Tensor| -> Vec<Vec<bool>> {
        mask.squeeze(0)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap()
            .into_iter()
            .map(|r| r.into_iter().map(|x| x == 0.0).collect())
            .collect()
    };
    let seen = rows(body.mask(&ctx, 4, false).unwrap().unwrap());
    assert_eq!(seen[3][..5], [false, true, true, true, true], "the window");
    assert!(seen.iter().all(|r| r[5..].iter().all(|&s| s)), "non-causal");
    let seen = rows(body.mask(&ctx, 4, true).unwrap().unwrap());
    for (i, r) in seen.iter().enumerate() {
        for (j, &s) in r[5..].iter().enumerate() {
            assert_eq!(s, j <= i, "causal row {i} col {j}");
        }
    }
}

/// A bare `[vocab, hidden]` matrix as the target head (its logits are `x · Wᵀ`).
struct MatrixHead<'a>(&'a Tensor);

impl TargetHead for MatrixHead<'_> {
    fn logits(&self, rows: &Tensor) -> Result<Tensor> {
        mm(rows, self.0)
    }

    fn scores(&self, rows: &Tensor, ids: &Tensor) -> Result<Tensor> {
        crate::primitives::head_rows::HeadRows::Dense(self.0.clone()).scores(
            &Projection::Dense(candle_nn::Linear::new(self.0.clone(), None)),
            rows,
            ids,
        )
    }
}

/// The selector's table against a host recomputation of the reference's edge formula: row `i`'s
/// candidates are the top-`K` of the row's logits, and `table[i, s, j] = logit_i(c_j) +
/// Σ_r pred[sender_s]_r · h_i,r · succ[c_j]_r` with row 0's senders the anchor.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn the_selector_table_is_the_reference_edge_score() {
    let (_guard, device) = proof_device();
    let BlockDraft::DFlash2(draft) =
        tiny_draft_on(tiny_config(BlockDraftFormat::DFlash2), None, &device)
    else {
        unreachable!()
    };
    let dtype = crate::device::compute_dtype(&device);
    let on_device = |data: Vec<f32>, shape: (usize, usize)| {
        Tensor::from_vec(data, shape, &Device::Cpu)
            .and_then(|t| t.to_device(&device)?.to_dtype(dtype))
            .unwrap()
    };
    let mut rng = SplitMix64::new(0x7194);
    let n = 3usize;
    let rows = on_device((0..n * 64).map(|_| rng.next_f32() - 0.5).collect(), (n, 64));
    let head_w = on_device(
        (0..TINY_VOCAB * 64).map(|_| rng.next_f32() - 0.5).collect(),
        (TINY_VOCAB, 64),
    );
    let head = |x: &Tensor| -> Result<Tensor> { mm(x, &head_w) };
    let anchor = 7;
    let (cand, table) = draft.table(&rows, anchor, &MatrixHead(&head_w)).unwrap();
    let k = 4usize;
    assert!(cand.len() == n && cand.iter().all(|c| c.len() == k));
    assert_eq!(table.len(), n * k * k);
    let host =
        |t: &Tensor| -> Vec<f32> { f32(t).unwrap().flatten_all().unwrap().to_vec1().unwrap() };
    let logits = host(&head(&rows).unwrap());
    let hidden = host(&draft.selector.forward(&rows).unwrap());
    let (pred, succ) = (host(&draft.predecessor), host(&draft.successor));
    let (r, v) = (8usize, TINY_VOCAB);
    for i in 0..n {
        let row = &logits[i * v..(i + 1) * v];
        let mut order: Vec<usize> = (0..v).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        let mut top: Vec<i32> = order[..k].iter().map(|&t| t as i32).collect();
        top.sort_unstable();
        assert_eq!(cand[i], top, "row {i} candidates");
        for s in 0..k {
            let sender = if i == 0 { anchor } else { cand[i - 1][s] } as usize;
            for j in 0..k {
                let c = cand[i][j] as usize;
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

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::block_draft::tests::the_selector_table_is_the_reference_edge_score");
}

/// A target head in one of the formats the target loads it in, its refinement rows read through
/// `rows` — the production row access, or the whole-head fallback.
struct ProjectionHead {
    head: Projection,
    rows: crate::primitives::head_rows::HeadRows,
}

impl TargetHead for ProjectionHead {
    fn logits(&self, rows: &Tensor) -> Result<Tensor> {
        self.head.forward(rows)
    }

    fn scores(&self, rows: &Tensor, ids: &Tensor) -> Result<Tensor> {
        self.rows.scores(&self.head, rows, ids)
    }
}

/// The candidate the greedy walk picks at each scored row of `table` (`[n, K, K]`, `k`
/// candidates): row 0 scored for the anchor, row `i` for the column picked at row `i - 1` — the
/// proposer's walk with the lowest id (the lowest column) winning a tie.
fn greedy_walk(table: &[f32], n: usize, k: usize) -> Vec<usize> {
    let mut sender = 0;
    let mut walk = Vec::with_capacity(n);
    for row in 0..n {
        let scores = &table[(row * k + sender) * k..(row * k + sender + 1) * k];
        let best = (0..k).fold(0, |b, j| if scores[j] > scores[b] { j } else { b });
        walk.push(best);
        sender = best;
    }
    walk
}

/// SW-7197 (the DSpine greedy defect): DSpine's exact-sender refinement table against a host
/// recomputation of the reference's `sampled_table` (each row's candidates rescored for every
/// candidate sender of the row before, the anchor for row 0), and the same table under every row
/// access the target's head can take — the dense gather, the host GGML block gather or the CUDA
/// indexed GEMV, the dequantized-forward Q8_0 head — against the whole head's columns: every score
/// finite, close, and the greedy walk over the gathered table picks, row by row, a candidate the
/// whole head scores as its best (exactly its best where the best two are not near-tied).
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn the_dspine_table_is_the_reference_refinement_under_every_head_access() {
    use crate::primitives::head_rows::HeadRows;
    use crate::primitives::quant::QuantizedLinear;
    use candle_core::quantized::GgmlDType;

    let (_guard, device) = proof_device();
    let dtype = crate::device::compute_dtype(&device);
    let cfg = tiny_config(BlockDraftFormat::DSpine);
    let BlockDraft::DSpine(draft) = tiny_draft_on(cfg.clone(), None, &device) else {
        unreachable!()
    };
    let hidden = cfg.hidden_size;
    let mut rng = SplitMix64::new(0x7197_D5B1);
    let mut draw = |shape: (usize, usize, usize)| {
        let n = shape.0 * shape.1 * shape.2;
        let data: Vec<f32> = (0..n).map(|_| rng.next_f32() - 0.5).collect();
        Tensor::from_vec(data, shape, &Device::Cpu)
            .and_then(|t| t.to_device(&device)?.to_dtype(dtype))
            .unwrap()
    };
    let mut context = BlockDraftContext::new(0);
    draft
        .body
        .append(
            &draft.layers.iter().collect::<Vec<_>>(),
            &mut context,
            &draw((1, 6, cfg.tap_width())),
        )
        .unwrap();
    let (t, anchor) = (5usize, 7i32);
    let block = draft
        .block(&context, &draw((1, t, hidden)), anchor)
        .unwrap();
    let n = t - 1;
    let w: Vec<f32> = {
        let mut rng = SplitMix64::new(0x7197_D5B2);
        (0..TINY_VOCAB * hidden)
            .map(|_| (rng.next_f32() - 0.5) * 0.8)
            .collect()
    };
    let w_host = Tensor::from_vec(w.clone(), (TINY_VOCAB, hidden), &Device::Cpu).unwrap();
    let w_dev = w_host.to_device(&device).unwrap();
    let head = |name: &str| -> Projection {
        match name {
            "dense" => {
                Projection::Dense(candle_nn::Linear::new(w_dev.to_dtype(dtype).unwrap(), None))
            }
            "q8_0" => Projection::Quantized(
                QuantizedLinear::quantize(&w_dev, GgmlDType::Q8_0, None).unwrap(),
            ),
            _ => Projection::Quantized(
                QuantizedLinear::quantize_dequantized(&w_dev, GgmlDType::Q8_0, None).unwrap(),
            ),
        }
    };
    let host =
        |t: &Tensor| -> Vec<f32> { f32(t).unwrap().flatten_all().unwrap().to_vec1().unwrap() };
    let tol = if device.is_cpu() { 1e-3f32 } else { 5e-2 };
    for name in ["dense", "q8_0", "q8_0 dequantized forward"] {
        let gathered = head(name);
        let gathered = ProjectionHead {
            rows: HeadRows::new(&gathered).unwrap(),
            head: gathered,
        };
        assert!(
            gathered.rows.is_gathered(),
            "{name}: {}",
            gathered.rows.label()
        );
        let whole = ProjectionHead {
            rows: HeadRows::Full("test"),
            head: head(name),
        };
        let (cand, table) = draft.table(&block, anchor, &gathered).unwrap();
        let (whole_cand, whole_table) = draft.table(&block, anchor, &whole).unwrap();
        let k = cand[0].len();
        assert_eq!(
            cand, whole_cand,
            "{name}: the candidates are the whole head's top-{k}"
        );
        assert_eq!(table.len(), n * k * k, "{name}");
        assert!(
            table.iter().all(|x| x.is_finite()),
            "{name}: a non-finite score"
        );
        for (i, (g, f)) in table.iter().zip(&whole_table).enumerate() {
            assert!(
                (g - f).abs() <= tol * f.abs().max(1.0),
                "{name}: score {i}: gathered {g} against the whole head's {f}"
            );
        }
        let walk = greedy_walk(&table, n, k);
        let mut sender = 0;
        for (row, &pick) in walk.iter().enumerate() {
            let scores = &whole_table[(row * k + sender) * k..(row * k + sender + 1) * k];
            let mut order: Vec<usize> = (0..k).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            let (best, second) = (scores[order[0]], scores[order[1]]);
            assert!(
                best - scores[pick] <= 2.0 * tol * best.abs().max(1.0),
                "{name}: row {row} picks column {pick} ({}), the whole head's best is column {} \
                 ({best})",
                scores[pick],
                order[0]
            );
            if best - second > 4.0 * tol * best.abs().max(1.0) {
                assert_eq!(pick, order[0], "{name}: row {row}: the greedy draft");
            }
            sender = pick;
        }
        if name != "dense" {
            continue;
        }
        // The reference's refinement, on the host in f32.
        let b = &draft.bridge;
        let (codebook, pg, prev, lw, bias) = (
            host(&b.codebook),
            host(&b.predecessor_gate_f32),
            host(&b.prev_f32),
            host(&b.last_write_f32),
            host(&b.gate_bias),
        );
        let (query, raw, rms, norm_w) = (
            host(&block.query),
            host(&block.raw),
            host(&block.rms),
            host(&draft.body.norm),
        );
        let (c, r) = (draft.code_size, draft.bridge_rank);
        let sqrt_c = (c as f32).sqrt();
        let eps = cfg.rms_norm_eps;
        let w_ref = host(&w_dev.to_dtype(dtype).unwrap());
        for i in 0..n {
            for s in 0..k {
                let sender = if i == 0 { anchor } else { cand[i - 1][s] } as usize;
                let e: Vec<f32> = (0..c).map(|x| codebook[sender * c + x] * sqrt_c).collect();
                let message: Vec<f32> = (0..r)
                    .map(|q| {
                        let gate_in = query[i * r + q]
                            + bias[q]
                            + (0..c).map(|x| e[x] * pg[q * c + x]).sum::<f32>();
                        let gate = 1.0 / (1.0 + (-gate_in).exp());
                        gate * (0..c).map(|x| e[x] * prev[q * c + x]).sum::<f32>()
                    })
                    .collect();
                let refined: Vec<f32> = (0..hidden)
                    .map(|h| {
                        raw[i * hidden + h]
                            + rms[i] * (0..r).map(|q| message[q] * lw[h * r + q]).sum::<f32>()
                    })
                    .collect();
                let norm =
                    (refined.iter().map(|x| x * x).sum::<f32>() / hidden as f32 + eps).sqrt();
                for j in 0..k {
                    let id = cand[i][j] as usize;
                    let want: f32 = (0..hidden)
                        .map(|h| refined[h] / norm * norm_w[h] * w_ref[id * hidden + h])
                        .sum();
                    let got = table[(i * k + s) * k + j];
                    assert!(
                        (got - want).abs() <= tol * want.abs().max(1.0),
                        "row {i} sender {s} candidate {j}: {got} against the reference {want}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::block_draft::tests::the_dspine_table_is_the_reference_refinement_under_every_head_access");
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
        let cpu = &Device::Cpu;
        let got = convolve(
            &Tensor::from_vec(x.clone(), (1, t, h), cpu).unwrap(),
            &Tensor::from_vec(d.clone(), (1, t, taps, groups), cpu).unwrap(),
            &Tensor::from_vec(b.clone(), (taps, h), cpu).unwrap(),
            gs,
        )
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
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

/// SW-7353 AC1: fused 2-tap `convolve2` (4D and 5D stage indexing, F32 and BF16) matches the
/// reference dynamic convolution loop, and `top_k_ascending_device` + `greedy_chain` +
/// `senders_device` match the host walk on the same score table.
#[test]
fn fused_convolve2_and_device_greedy_chain_match_references() {
    let mut rng = SplitMix64::new(0x7353_AC10);
    let cpu = &Device::Cpu;
    let (h, gs, taps) = (32usize, 16usize, 2usize);
    let groups = h / gs;
    for dtype in [DType::F32, DType::BF16] {
        for t in [1usize, 6] {
            let mut draw =
                |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_f32() - 0.5).collect() };
            let x = Tensor::from_vec(draw(t * h), (1, t, h), cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let base = Tensor::from_vec(draw(2 * taps * h), (2, taps, h), cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let dyn5 = Tensor::from_vec(draw(t * 2 * taps * groups), (1, t, 2, taps, groups), cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
            for stage in [0usize, 1] {
                let stage_base = base.get(stage).unwrap();
                let fused = convolve2(&x, &stage_base, &dyn5, gs, stage)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let stage_dyn = dyn5.narrow(2, stage, 1).unwrap().squeeze(2).unwrap();
                // Explicit reference loop avoids shortcutting back through convolve2.
                let x_f = f32(&x)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let b_f = f32(&stage_base)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let d_f = f32(&stage_dyn)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                for row in 0..t {
                    for c in 0..h {
                        let want: f32 = (0..taps.min(row + 1))
                            .map(|o| {
                                (b_f[o * h + c] + d_f[(row * taps + o) * groups + c / gs])
                                    * x_f[(row - o) * h + c]
                            })
                            .sum();
                        let got = fused[row * h + c];
                        assert!(
                            (got - want).abs() <= tol,
                            "{dtype:?} stage={stage} t={t} r={row} c={c}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    // Device top-k + greedy_chain against host walk on synthetic `[n, vocab]` logits & `[n, K, K]`.
    let n = 4usize;
    let vocab = 64usize;
    let k = 6usize;
    let raw: Vec<f32> = (0..n * vocab).map(|_| rng.next_f32() * 6.0 - 3.0).collect();
    let logits = Tensor::from_vec(raw, (n, vocab), cpu).unwrap();
    let (host_cands, cand_u32) = top_k_ascending(&logits, k).unwrap();
    let anchor = 13i32;
    let anchor_t = Tensor::new(&[anchor as u32], cpu).unwrap();
    assert_eq!(
        senders(anchor, &cand_u32)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap(),
        senders_device(&anchor_t, &cand_u32)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap()
    );
    let tbl_data: Vec<f32> = (0..n * k * k).map(|_| rng.next_f32() * 4.0 - 2.0).collect();
    let tbl = Tensor::from_vec(tbl_data.clone(), (n, k, k), cpu).unwrap();
    let chain = greedy_chain(&cand_u32, &tbl)
        .unwrap()
        .to_vec2::<u32>()
        .unwrap();
    let mut sender = 0usize;
    let mut want = Vec::with_capacity(n);
    for row in 0..n {
        let scores = &tbl_data[(row * k + sender) * k..(row * k + sender + 1) * k];
        let best_col =
            scores.iter().enumerate().fold(
                0usize,
                |best, (col, &s)| {
                    if s > scores[best] {
                        col
                    } else {
                        best
                    }
                },
            );
        want.push(host_cands[row][best_col] as u32);
        sender = best_col;
    }
    assert_eq!(chain[0], want);
}

/// SW-7353 AC1: `StaticRing` in [`BlockDraftContext`] maintains identical chronological K/V state
/// across ring wrap-around (`cap = 7`) and matches explicit masked attention across causal /
/// non-causal block queries in both `F32` and `BF16`.
#[test]
fn static_ring_context_matches_dynamic_wrapping_and_attention() {
    let cpu = &Device::Cpu;
    let mut rng = SplitMix64::new(0x7353_C702);
    let mut cfg = tiny_config(BlockDraftFormat::DFlash2);
    cfg.head_dim = 16;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 1;
    cfg.num_hidden_layers = 1;
    cfg.sliding_window = Some(8); // cap = 7

    for dtype in [DType::F32, DType::BF16] {
        let mut ring_ctx = BlockDraftContext::new_ring(&cfg, cpu, dtype, 0).unwrap();
        let mut dyn_ctx = BlockDraftContext::new(0);
        assert!(ring_ctx.ring.is_some());

        let (hkv, d) = (cfg.num_key_value_heads, cfg.head_dim);
        for chunk in [3usize, 4, 5, 2] {
            let k_data: Vec<f32> = (0..hkv * chunk * d).map(|_| rng.next_f32() - 0.5).collect();
            let v_data: Vec<f32> = (0..hkv * chunk * d).map(|_| rng.next_f32() - 0.5).collect();
            let k = Tensor::from_vec(k_data, (1, hkv, chunk, d), cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let v = Tensor::from_vec(v_data, (1, hkv, chunk, d), cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let ring = ring_ctx.ring.as_mut().unwrap();
            ring.stage_state(ring.appended, cpu).unwrap();
            ring.invalidate_snapshot();
            write_ring_rows_at(&ring.keys[0], &k, &ring.state, 2).unwrap();
            write_ring_rows_at(&ring.values[0], &v, &ring.state, 2).unwrap();
            ring.appended += chunk;
            ring_ctx.next += chunk as i32;

            let nk = match dyn_ctx.keys.first() {
                Some(old) => Tensor::cat(&[old, &k], 2).unwrap(),
                None => k,
            };
            let nv = match dyn_ctx.values.first() {
                Some(old) => Tensor::cat(&[old, &v], 2).unwrap(),
                None => v,
            };
            let held = nk.dim(2).unwrap();
            let cap = cfg.context_rows().unwrap();
            let (nk, nv) = if held > cap {
                (
                    nk.narrow(2, held - cap, cap).unwrap().contiguous().unwrap(),
                    nv.narrow(2, held - cap, cap).unwrap().contiguous().unwrap(),
                )
            } else {
                (nk, nv)
            };
            dyn_ctx.keys = vec![nk];
            dyn_ctx.values = vec![nv];
            dyn_ctx.next += chunk as i32;

            assert_eq!(ring_ctx.rows(), dyn_ctx.rows());
            assert_eq!(ring_ctx.next_position(), dyn_ctx.next_position());
            let r_tensors: Vec<_> = ring_ctx.tensors().collect();
            let d_tensors: Vec<_> = dyn_ctx.tensors().collect();
            assert_eq!(r_tensors.len(), d_tensors.len());
            for (rt, dt) in r_tensors.iter().zip(&d_tensors) {
                let ra = f32(rt)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let da = f32(dt)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                assert_eq!(ra, da);
            }
        }

        let t = 4usize;
        let nq = cfg.num_attention_heads;
        let q_data: Vec<f32> = (0..nq * t * d).map(|_| rng.next_f32() - 0.5).collect();
        let bk_data: Vec<f32> = (0..hkv * t * d).map(|_| rng.next_f32() - 0.5).collect();
        let bv_data: Vec<f32> = (0..hkv * t * d).map(|_| rng.next_f32() - 0.5).collect();
        let q = Tensor::from_vec(q_data, (1, nq, t, d), cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let bk = Tensor::from_vec(bk_data, (1, hkv, t, d), cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let bv = Tensor::from_vec(bv_data, (1, hkv, t, d), cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let ring = ring_ctx.ring.as_ref().unwrap();
        ring.stage_state(ring.appended, cpu).unwrap();
        for causal in [false, true] {
            let spec = DFlashAttnSpec {
                scale: (d as f32).powf(-0.5),
                window: cfg.sliding_window,
                causal,
            };
            let got = dflash_block_attention(
                &q,
                &ring.keys[0],
                &ring.values[0],
                &bk,
                &bv,
                &ring.state,
                spec,
            )
            .unwrap();
            let full_k = Tensor::cat(&[&dyn_ctx.keys[0], &bk], 2).unwrap();
            let full_v = Tensor::cat(&[&dyn_ctx.values[0], &bv], 2).unwrap();
            let rows = dyn_ctx.rows();
            let win = cfg.sliding_window;
            let mut m = vec![0f32; t * (rows + t)];
            for i in 0..t {
                for j in 0..(rows + t) {
                    let keep = if j < rows {
                        win.is_none_or(|w| i + rows - j < w)
                    } else {
                        !causal || j - rows <= i
                    };
                    if !keep {
                        m[i * (rows + t) + j] = MASK_NEG;
                    }
                }
            }
            let mask = Tensor::from_vec(m, (1, 1, t, rows + t), cpu).unwrap();
            let want = sdpa_gqa(
                &f32(&q).unwrap(),
                &f32(&full_k).unwrap(),
                &f32(&full_v).unwrap(),
                spec.scale,
                AttnMask::Additive(&mask),
            )
            .unwrap();
            let gf = f32(&got)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let wf = f32(&want)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
            for (idx, (g, w)) in gf.iter().zip(&wf).enumerate() {
                assert!(
                    (g - w).abs() <= tol * w.abs().max(1.0),
                    "{dtype:?} causal={causal} idx={idx}: {g} vs {w}"
                );
            }
        }
    }
}

/// SW-7353 AC2: `build_draft_shadow_lm_head` quantizes a dense target's head (respecting
/// `tie_word_embeddings`), supports chunked quantization past `BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS`,
/// and never marks the target quantized or alters its unmodified `weight_census()`.
#[test]
fn draft_shadow_head_respects_tied_embeddings_and_keeps_target_dense() {
    use core_llm::ResidentQuantization;
    let cpu = &Device::Cpu;
    for tied in [false, true] {
        let mut json = cfg_json();
        json["text_config"]["hidden_size"] = 64.into();
        json["text_config"]["intermediate_size"] = 128.into();
        json["text_config"]["tie_word_embeddings"] = tied.into();
        let cfg = Qwen35Config::from_json(&json).unwrap();
        let mut map = synthetic_weights(&cfg).into_map();
        if tied {
            map.remove("lm_head.weight");
        }
        let target = Qwen35Model::from_weights(
            &Weights::from_map(map, cpu.clone()),
            "model.language_model",
            cfg,
        )
        .unwrap();
        let before = target.weight_census();
        assert!(!target.is_quantized());
        assert_eq!(
            before.projections.resident_quantization(),
            ResidentQuantization::Dense
        );
        let q8 = target
            .build_draft_shadow_lm_head(BlockDraftPrecision::Q8)
            .unwrap()
            .expect("dense target builds Q8 shadow head");
        assert!(q8.projection().is_quantized());
        assert_eq!(target.weight_census(), before);
        assert!(!target.is_quantized());

        let rows = Tensor::rand(-0.5f32, 0.5, (2, 64), cpu).unwrap();
        let want = target.lm_head(&rows).unwrap().to_vec2::<f32>().unwrap();
        let got = q8.logits(&rows).unwrap().to_vec2::<f32>().unwrap();
        for (w_row, g_row) in want.iter().zip(&got) {
            let max_err = w_row
                .iter()
                .zip(g_row)
                .map(|(w, g)| (w - g).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 0.1, "tied={tied}: shadow Q8 max_err={max_err}");
        }
        let ids = Tensor::from_vec(vec![0u32, 3, 7, 15], (1, 4), cpu).unwrap();
        let row_scores = q8
            .scores(&rows.unsqueeze(0).unwrap(), &ids)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        for s in 0..2 {
            for (j, &id) in [0usize, 3, 7, 15].iter().enumerate() {
                assert!((row_scores[0][s][j] - got[s][id]).abs() < 1e-4);
            }
        }
    }

    // Exercise chunk boundary > BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS (8192) on CPU.
    let multi_rows = core_llm::BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS + 37;
    let w = Tensor::rand(-1.0f32, 1.0, (multi_rows, 32), cpu).unwrap();
    let shadow =
        DraftShadowHead::from_dense_weight(&w, None, BlockDraftPrecision::Q8, cpu).unwrap();
    assert!(shadow.projection().is_quantized());
    let x = Tensor::rand(-0.5f32, 0.5, (1, 32), cpu).unwrap();
    let got = shadow.logits(&x).unwrap();
    assert_eq!(got.dims(), &[1, multi_rows]);
}

/// [`tiny_draft_on`] with every matrix but the norms scaled by a tenth, so the draft's layers
/// barely move its residual stream — the target's embedding of its block, which over
/// [`tiny_target_biased_on`] carries the boosted direction — and its rows score like the target's
/// (SW-7198: most of a sampled tree's drafts are accepted).
pub(crate) fn tiny_draft_damped_on(
    cfg: BlockDraftConfig,
    precision: Option<BlockDraftPrecision>,
    device: &Device,
) -> BlockDraft {
    let tensors = tiny_tensors(&cfg)
        .into_iter()
        .map(|(k, t)| {
            let scaled = t.dtype() == DType::F32 && t.rank() == 2 && !k.contains("norm");
            (k, if scaled { (t * 0.1).unwrap() } else { t })
        })
        .collect();
    BlockDraft::from_source(
        &DraftSource::Map(tensors),
        cfg,
        precision,
        device,
        crate::device::compute_dtype(device),
    )
    .unwrap()
}

#[test]
fn glimmer_official_metadata_refuses_generic_conversion() {
    use core_llm::adapter::glimmer::Variant;
    use core_llm::glimmer::draft::{DraftPlan, DraftTier};
    use core_llm::DecodeBackend;
    let raw = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../contracts/core-llm/src/glimmer/draft/nvfp4.json"
    )))
    .unwrap();
    let plan = DraftPlan::new(
        Variant::Nvfp4,
        DecodeBackend::CandleCuda,
        DraftTier::Nvfp4,
        &raw,
    )
    .unwrap();
    assert_eq!(
        BlockDraft::glimmer_load_bytes(&plan).unwrap(),
        plan.load_bytes() + crate::modelopt::glimmer::WORKSPACE_BYTES as u64
    );
    let source = DraftSource::Map(HashMap::new());
    assert!(matches!(
        BlockDraft::from_source(
            &source,
            plan.config().clone(),
            Some(BlockDraftPrecision::Q8),
            &Device::Cpu,
            DType::F32
        ),
        Err(BlockDraftRefusal::Precision(_))
    ));
}

#[test]
fn glimmer_opmath_draft_rotation_rounds_only_after_split_half() -> Result<()> {
    let x = Tensor::ones((1, 1, 1, 2), DType::BF16, &Device::Cpu)?;
    let (s, c) = 0.5f32.sin_cos();
    let cos = Tensor::full(c, (1, 1, 2), &Device::Cpu)?;
    let sin = Tensor::full(s, (1, 1, 2), &Device::Cpu)?;
    for (family, table, expected) in [
        (
            Some(core_llm::BlockDraftFamily::Glimmer),
            DType::F32,
            0.3984375,
        ),
        (None, DType::BF16, 205. / 512.),
    ] {
        let y = DraftLayer::rotate(family, &x, &cos.to_dtype(table)?, &sin.to_dtype(table)?)?;
        assert_eq!(y.dtype(), DType::BF16);
        assert_eq!(
            y.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?[0],
            expected
        );
    }
    Ok(())
}

#[test]
fn glimmer_opmath_draft_silu_rounds_once() -> Result<()> {
    let gate = Tensor::new(&[0.75f32, -2.], &Device::Cpu)?.to_dtype(DType::BF16)?;
    let activated = DraftLayer::activate_gate(Some(core_llm::BlockDraftFamily::Glimmer), &gate)?;
    assert_eq!(activated.dtype(), DType::BF16);
    // Rounding each intermediate would give [0.51171875, -0.2392578125].
    assert_eq!(
        activated.to_dtype(DType::F32)?.to_vec1::<f32>()?,
        [0.5078125, -0.23828125]
    );
    Ok(())
}

/// SW-7679: binding an official BF16 or NVFP4 draft widens both kernel projections of every layer;
/// the INT4 draft and every other DFlash2 draft keep the plain matmul.
#[test]
fn glimmer_only_bf16_and_nvfp4_drafts_widen_their_kernel_projections() {
    use core_llm::glimmer::draft::DraftTier;
    let mut draft = tiny_draft(BlockDraftFormat::DFlash2, None);
    let widened = |draft: &BlockDraft| -> Vec<bool> {
        let BlockDraft::DFlash2(d) = draft else {
            panic!("expected the DFlash2 fixture")
        };
        d.layers
            .iter()
            .flat_map(|l| [l.attention_conv.fp32, l.mlp_conv.fp32])
            .collect()
    };
    assert_eq!(widened(&draft), [false; 4], "a draft outside Glimmer");
    for (tier, expected) in [
        (DraftTier::Bf16, true),
        (DraftTier::Int4, false),
        (DraftTier::Nvfp4, true),
    ] {
        draft.set_glimmer_tier_for_test(tier);
        assert_eq!(widened(&draft), [expected; 4], "{tier:?}");
    }
}

#[test]
fn glimmer_draft_graph_capture_refusal_keeps_eager_static_ring() {
    // Both append and block call the same selection gate. A ring remains
    // eligible for eager execution even when capture pools are unqualified.
    assert!(!dflash_capture_allowed(true, true));
    assert!(!dflash_capture_allowed(true, false));
    assert_eq!(
        dflash_graph_refusal(true),
        Some("Glimmer official draft CUDA graph pools are not memory-qualified")
    );
    assert!(dflash_capture_allowed(false, true));
    assert!(!dflash_capture_allowed(false, false));
    assert_eq!(dflash_graph_refusal(false), None);
}

/// Row counts of the products a [`leading_columns`] operand was asked for.
pub(crate) type ProductRows = std::sync::Arc<std::sync::Mutex<Vec<usize>>>;

/// An operand without weights: it notes its row count and keeps its input's first columns.
pub(crate) fn leading_columns((out, input): (usize, usize), rows: &ProductRows) -> Projection {
    struct Leading((usize, usize), ProductRows);
    impl candle_nn::linear::NativeLinearWeight for Leading {
        fn forward(&self, x: &Tensor, _: Option<&Tensor>) -> candle_core::Result<Tensor> {
            let dim = x.rank() - 1;
            assert_eq!(x.dim(dim)?, self.0 .1);
            self.1.lock().unwrap().push(x.dim(dim - 1)?);
            x.narrow(dim, 0, self.0 .0)?.contiguous()
        }
        fn dense_weight(&self) -> candle_core::Result<Tensor> {
            unreachable!()
        }
        fn format_id(&self) -> &'static str {
            "glimmer-q8-0-w8a16"
        }
        fn resident_bytes(&self) -> u64 {
            0
        }
        fn dims(&self) -> (usize, usize) {
            self.0
        }
        fn device(&self) -> &Device {
            &Device::Cpu
        }
    }
    let op = std::sync::Arc::new(Leading((out, input), rows.clone()));
    Projection::from_native(candle_nn::Linear::from_native(op, None)).unwrap()
}

/// The tiny DFlash2 draft with a `window`-row window, whose context side runs on
/// [`leading_columns`]; `rows` notes the row count of each context append.
pub(crate) fn context_recorder_draft(window: usize, rows: &ProductRows) -> BlockDraft {
    let mut cfg = tiny_config(BlockDraftFormat::DFlash2);
    cfg.sliding_window = Some(window);
    recording(tiny_draft_on(cfg, None, &Device::Cpu), rows)
}

/// The same for the first five layers of the full-width Glimmer decoder, with the window and the
/// K/V heads of its draft. Its other weights are zeros, since only the context side runs.
#[cfg(feature = "cuda")]
pub(crate) fn full_width_context_recorder_draft(device: &Device) -> BlockDraft {
    let mut cfg = tiny_config(BlockDraftFormat::DFlash2);
    cfg.sliding_window = Some(core_llm::glimmer::SLIDING_WINDOW);
    cfg.hidden_size = core_llm::glimmer::HIDDEN_SIZE;
    cfg.head_dim = core_llm::glimmer::HEAD_DIM;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 8;
    cfg.target_layer_ids = (0..5).collect();
    let dtype = crate::device::compute_dtype(device);
    let tensors = cfg.tensors().into_iter().map(|(name, shape)| {
        let norm = name.ends_with("norm.weight") || name.ends_with("layernorm.weight");
        let make = if norm { Tensor::ones } else { Tensor::zeros };
        (name, make(shape, dtype, &Device::Cpu).unwrap())
    });
    let source = DraftSource::Map(tensors.collect());
    let draft = BlockDraft::from_source(&source, cfg, None, device, dtype).unwrap();
    recording(draft, &ProductRows::default())
}

/// `draft` with a context side that runs on [`leading_columns`].
fn recording(mut draft: BlockDraft, rows: &ProductRows) -> BlockDraft {
    let BlockDraft::DFlash2(d) = &mut draft else {
        panic!("expected the DFlash2 fixture")
    };
    let (hidden, taps) = (d.body.cfg.hidden_size, d.body.cfg.tap_width());
    let side = d.body.cfg.num_key_value_heads * d.body.cfg.head_dim;
    d.body.fc = leading_columns((hidden, taps), rows);
    for layer in &mut d.layers {
        layer.body.k_proj = leading_columns((side, hidden), &ProductRows::default());
        layer.body.v_proj = leading_columns((side, hidden), &ProductRows::default());
    }
    draft
}

/// A snapshot keeps its bits when it moves, and what has no room there goes to ordinary memory.
#[test]
fn a_snapshot_moves_to_the_lasting_memory() {
    use crate::primitives::{lasting::Few, storage_address};
    let id = BlockDraftIdentity::glimmer_for_test(1);
    let mut snapshot = BlockDraftPrefixSnapshot::dummy_for_test(id, 2, 1, 3, 4, 3);
    let layers = snapshot.keys.iter_mut().chain(&mut snapshot.values);
    for (i, tensor) in layers.enumerate() {
        let row = Tensor::arange(0f32, 12., &Device::Cpu).unwrap();
        let row = row.affine(1., 100. * i as f64).unwrap();
        *tensor = row.reshape((1, 1, 3, 4)).unwrap();
    }
    let all = |snapshot: &BlockDraftPrefixSnapshot| {
        let tensors = snapshot.keys.iter().chain(&snapshot.values);
        let of = |t: &Tensor| {
            let values = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            (storage_address(t).unwrap(), t.dims().to_vec(), values)
        };
        tensors.map(of).collect::<Vec<_>>()
    };
    let before = all(&snapshot);
    snapshot.keep_in(None).unwrap();
    assert_eq!(all(&snapshot), before);
    let few = Few::new(3);
    snapshot.keep_in(Some(&*few)).unwrap();
    let after = all(&snapshot);
    for (before, after) in before.iter().zip(&after) {
        assert_eq!((&before.1, &before.2), (&after.1, &after.2));
    }
    let moved: Vec<_> = after.iter().take(3).map(|t| t.0).collect();
    assert_eq!(*few.made.lock().unwrap(), moved);
}
