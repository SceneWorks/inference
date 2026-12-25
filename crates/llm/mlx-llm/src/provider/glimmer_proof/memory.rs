//! Header-only dispatch estimates for the registered quant, adapter and draft
//! proofs. The controller checks live memory independently on every launch.
use super::*;
use crate::{load_memory, models::BlockDraft, primitives::glimmer_lora};
use core_llm::{
    adapter::glimmer::Variant,
    glimmer::{
        draft::{DraftPlan, DraftTier},
        int4::Execution,
        source::{Kv, Mode},
    },
};
use serde_json::Value;

/// The plan, its load, and its request with the part that only a proposed block holds.
fn assistant(variant: Variant) -> (DraftPlan, u64, [u64; 2]) {
    let (tier, config) = match variant {
        Variant::Bf16 | Variant::MlxQ8 => (
            DraftTier::Bf16,
            include_str!("../../../../../contracts/core-llm/src/glimmer/draft/bf16.json"),
        ),
        Variant::Int4 => (
            DraftTier::Int4,
            include_str!("../../../../../contracts/core-llm/src/glimmer/draft/int4.json"),
        ),
        _ => unreachable!(),
    };
    let plan = DraftPlan::new(
        variant,
        core_llm::DecodeBackend::Mlx,
        tier,
        &serde_json::from_str(config).unwrap(),
    )
    .unwrap();
    let cfg = plan.config();
    let raw_head = cfg.block_size * g::VOCAB_SIZE * 16;
    let taps = g::SLIDING_WINDOW * cfg.tap_width() * 2 * 2;
    let load = BlockDraft::glimmer_load_bytes(&plan).unwrap();
    let request =
        BlockDraft::glimmer_request_bytes(&plan, GENERATION).unwrap() + (raw_head + taps) as u64;
    let block = BlockDraft::glimmer_block_bytes(&plan, GENERATION).unwrap();
    (plan, load, [request, block])
}

pub(super) fn check_profiles(
    manifest: &Value,
    cfg: &ModelConfig,
    long: usize,
    [batch, batch_step]: [u64; 2],
    media_rows: usize,
    workspace: u64,
) {
    // The fourth, explicit block lane runs after the ordinary three-lane
    // batch. Price the entire 2048-token generation budget on the long
    // prompt, including the deepest draft and a whole extra block of dense KV.
    let row = g::NUM_LAYERS * g::KV_HEADS * g::HEAD_DIM * 2 * 2;
    let overshoot = crate::primitives::kv_cache::KV_BLOCK_TOKENS as usize * row
        + core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH as usize
            * (g::HIDDEN_SIZE + g::VOCAB_SIZE)
            * 2;
    let long_target =
        glimmer::request_bytes(cfg, long, GENERATION, glimmer::proof_geometry(), 0, 1, None)
            .unwrap()
            + overshoot as u64;
    assert!(long_target <= batch);
    // Include four full FP32 copies for baseline/selected 64-token sampling
    // and the 8 input/base/residual/output projection witnesses.
    let capture = (4 * 64 * g::VOCAB_SIZE * 4 + 8 * 4 * g::INTERMEDIATE_SIZE * 4) as u64;
    let active = crate::models::qwen35::qwen4::prefill_tokens() as usize;
    assert!(media_rows <= active);
    let mut raw: Value = serde_json::from_str(include_str!(
        "../../../../../contracts/core-llm/src/glimmer/config.json"
    ))
    .unwrap();
    let dense = g::Config::parse(&raw).unwrap().tensors();
    raw["quantization_config"] = serde_json::from_str(include_str!(
        "../../../../../contracts/core-llm/src/glimmer/int4_quant.json"
    ))
    .unwrap();
    let int4 = g::Config::parse(&raw).unwrap().tensors();
    // Charge two affine companions even for matrices retained dense.
    let affine = dense.values().filter(|(_, shape)| shape.len() == 2).count() * 2;
    for (build, variant, count, expected, cap) in [
        (
            "bf16",
            Variant::Bf16,
            dense.len(),
            73_572_064_776,
            BF16_ADAPTER_CAP,
        ),
        (
            "mlx_q8",
            Variant::MlxQ8,
            dense.len() + affine,
            70_847_459_192,
            66 << 30,
        ),
        ("int4", Variant::Int4, int4.len(), 45_808_866_376, 56 << 30),
    ] {
        let files = manifest["builds"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["build"] == build)
            .unwrap()["files"]
            .as_array()
            .unwrap();
        let shards = files
            .iter()
            .filter(|f| f["path"].as_str().unwrap().ends_with(".safetensors"))
            .map(|f| f["size"].as_u64().unwrap());
        // The BF16 decoder keeps the buffers its tensors were read into: no source is left beside it.
        let views = if variant == Variant::Bf16 {
            0
        } else {
            2 * shards.clone().max().unwrap()
        };
        // Account the full tower even when staged. Charging all files as
        // fixed also includes every header, irrespective of shard splits.
        let spec = LoadSpec::dense("glimmer")
            .with_layer_residency(core_llm::LayerResidency::Resident)
            .with_offload_policy(core_llm::OffloadPolicy::Resident);
        let (mut load, _, _) = load_memory::packed_glimmer_allocation_bytes(
            &spec,
            shards.clone().sum(),
            [count, 0, 0],
            28_129_897,
        )
        .unwrap();
        if variant == Variant::Bf16 {
            load = load.max(load_memory::glimmer_proof_load_bytes().0);
        }
        let origin = if variant == Variant::Int4 {
            "int4"
        } else {
            "bf16"
        };
        let (adapter, _) = glimmer_lora::fixture_memory(origin);
        let factors = adapter.load_peak_bytes().unwrap() + adapter.workspace_bytes(active).unwrap();
        // BF16's adapter policy permits the standalone adapter only. Packed
        // profiles charge both optional components, even in isolation.
        let (plan, draft_load, [draft_request, draft_block]) = assistant(variant);
        let draft = if variant == Variant::Bf16 {
            // The draft route materializes the original BF16 assistant
            // before any tower load or serving workspace. Count its full
            // payload, two group windows and Metal pacing through load.
            let tower = load_memory::glimmer_proof_load_bytes().2;
            let loading = load - tower
                + adapter.load_peak_bytes().unwrap()
                + draft_load
                + 2 * (192 << 20)
                + (4 << 30);
            assert_eq!(draft_load, 7_634_923_008);
            assert_eq!(loading, 69_203_691_656);
            // Each group releases the source arrays. Retain the payload and
            // pacing slack and require an actual post-load footprint check.
            let retained =
                plan.payload_bytes() + crate::primitives::weights::MATERIALIZE_PACE_SLACK_BYTES;
            let serving = load + retained + workspace + capture + draft_request;
            assert_eq!(draft_request, 761_896_704);
            assert_eq!(serving, 78_335_215_368);
            assert_eq!(serving + factors, 80_012_498_696);
            let after_load = tower + workspace + capture + draft_request + factors;
            assert_eq!(BF16_DRAFT_CAP - after_load, BF16_DRAFT_SETTLED_MAX);
            assert!(loading.max(serving + factors) <= BF16_DRAFT_CAP);
            0
        } else {
            // MLX Q8 prices the block's scratch by phase, below.
            let by_phase = if variant == Variant::MlxQ8 {
                draft_block
            } else {
                0
            };
            draft_load + draft_request - by_phase
        };
        let extra = match variant {
            Variant::Int4 => glimmer::packed::workspace(
                Mode::Int4 {
                    activation: Execution::W4A8,
                    kv: Kv::Int4,
                },
                active,
                long as u64 + GENERATION as u64 + 1,
            )
            .unwrap(),
            Variant::MlxQ8 => {
                assert_eq!(load, 42_062_493_576);
                assert_eq!(views, 7_384_682_352);
                assert_eq!(glimmer::affine_vision_bytes(), 3_476_480);
                // Keep both full shard views, draft and PEFT allowances.
                // Price widened operations on the long request and on the
                // three-lane continuous batch separately. Prefill is serial,
                // decode projects one row per lane and attends per cache.
                // Summed prompts bound every individual KV prefix, including
                // overshoot. The steps only submit their work: price each
                // lane's window of layers without the prefill's scratch.
                let extra = |rows: usize, prompt: usize| {
                    glimmer::packed::workspace(
                        Mode::MlxQ8,
                        rows,
                        prompt as u64 + GENERATION as u64 + 1,
                    )
                    .unwrap()
                };
                let prefill =
                    (long_target + extra(active, long)).max(batch + extra(media_rows, media_rows));
                // The block lane runs alone, after the batch. A block is proposed and verified
                // only after that lane's prefill, which holds none of the block's FP32 scratch.
                let rows = plan.config().block_size as u64;
                let keys = long as u64 + u64::from(GENERATION) + rows;
                let block = long_target
                    + glimmer::packed::step_workspace(rows, keys).unwrap()
                    + draft_block;
                let peak = prefill.max(block).max(batch_step);
                println!("Glimmer mlx_q8 prefill {prefill} block {block} step {batch_step}");
                2 * glimmer::affine_vision_bytes() + (peak - batch)
            }
            _ => 0,
        };
        let peak = load + views + workspace + capture + factors + draft + extra;
        println!("Glimmer {build} load {load} views {views} workspace {workspace} capture {capture} PEFT {factors} draft {draft} packed {extra} estimated bytes {peak}");
        assert_eq!(peak, expected);
        assert!(peak <= cap);
        if variant == Variant::MlxQ8 {
            // Sequential keeps one active decoder layer. Conservatively keep
            // every shard header, allocation rounding and the full vision tower.
            let layer_bytes = dense
                .iter()
                .filter(|(key, _)| key.starts_with("model.language_model.layers.0."))
                .map(|(key, (_, shape))| {
                    let elements = shape.iter().product::<usize>() as u64;
                    if shape.len() == 2
                        && key
                            .strip_suffix(".weight")
                            .and_then(g::q8::mlx_retained_projection)
                            .is_none()
                    {
                        elements + elements / g::q8::MLX_GROUP_SIZE as u64 * 4
                    } else {
                        elements * 2
                    }
                })
                .sum::<u64>();
            assert_eq!(layer_bytes, 684_609_536);
            let staged = spec
                .with_layer_residency(core_llm::LayerResidency::Sequential)
                .with_offload_policy(core_llm::OffloadPolicy::Sequential);
            let (staged_load, _, _) = load_memory::packed_glimmer_allocation_bytes(
                &staged,
                shards.sum::<u64>() - (g::NUM_LAYERS - 1) as u64 * layer_bytes,
                [count, 0, 0],
                28_129_897,
            )
            .unwrap();
            let staged_peak = peak - load + staged_load;
            assert_eq!(staged_peak, 35_914_825_592);
            assert!(staged_peak <= 34 << 30);
        }
    }
}
