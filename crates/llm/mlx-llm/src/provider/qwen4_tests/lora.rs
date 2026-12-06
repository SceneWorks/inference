//! Cross-runtime oracle for the explicit Qwen4 adapter workflow.
#![cfg(test)]

use super::*;
use core_llm::adapter::{LlmAdapterSpec, QwenLoraProjection, ValidatedLlmAdapter};
use std::path::PathBuf;

const IDENTITIES: [&str; 3] = ["base", "adapter", "alternate"];
const CASES: [&str; 2] = ["short", "long"];

struct Fixture {
    root: PathBuf,
    reference: HashMap<String, Array>,
    targets: usize,
    tolerance: f32,
}

impl Fixture {
    fn open() -> Self {
        let root = std::fs::canonicalize(
            std::env::var_os("SCENEWORKS_QWEN4_LORA_FIXTURE")
                .expect("generate the independent Transformers+PEFT Qwen4 fixture"),
        )
        .unwrap();
        let receipt = root.join("receipt.json");
        let info: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&receipt).unwrap()).unwrap();
        let output = PathBuf::from(
            std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output directory"),
        );
        std::fs::create_dir_all(&output).unwrap();
        std::fs::copy(receipt, output.join("qwen4-mlx-peft-fixture.json")).unwrap();
        Self {
            reference: Array::load_safetensors(root.join("reference.safetensors")).unwrap(),
            targets: ["target_modules", "target_parameters"]
                .map(|key| info[key].as_array().unwrap().len())
                .iter()
                .sum(),
            tolerance: info["parity_max_abs_tolerance"].as_f64().unwrap() as f32,
            root,
        }
    }

    fn spec(&self, tier: &Path, identity: &str) -> LoadSpec {
        let spec = LoadSpec {
            prefix_cache_bytes: Some(64 * 1024 * 1024),
            ..LoadSpec::dense(tier.to_str().unwrap())
        };
        if identity == "base" {
            return spec;
        }
        let config =
            core_llm::adapter::QwenAdapterGeometry::from_config_path(&tier.join("config.json"))
                .unwrap()
                .1;
        let adapter = LlmAdapterSpec::from_source(self.root.join(identity).to_str().unwrap())
            .with_expected_base_model(self.root.join("base").to_str().unwrap())
            .with_expected_base_config_sha256(config);
        spec.with_adapter_spec(adapter)
    }

    fn ids(&self, case: &str) -> Vec<i32> {
        self.reference[&format!("{case}.input_ids")]
            .as_dtype(Dtype::Int32)
            .unwrap()
            .as_slice::<i32>()
            .to_vec()
    }

    fn logits(&self, model: &Qwen35Model, case: &str) -> Vec<f32> {
        let ids = self.ids(case);
        let sparse = model.config().qwen4.as_ref().unwrap().sparse_attention;
        assert_eq!(
            ids.len() < (sparse.budget_groups() + 1) * sparse.group_size,
            case == "short"
        );
        let logits = model
            .forward(&input_ids(&ids), &mut model.new_cache(), 0)
            .unwrap();
        assert_eq!(
            logits.shape(),
            &[1, ids.len() as i32, model.config().vocab_size]
        );
        let rows = host(&logits);
        assert!(rows.iter().all(|x| x.is_finite()));
        rows
    }
}

/// For each addressed layer and expert, independently multiply the on-disk A/B entries using
/// scalar f32 arithmetic over a deterministic input. The base contributes its actual tier output.
fn check_factors(model: &Qwen35Model, adapter: &ValidatedLlmAdapter, expected_count: usize) {
    let factors = Array::load_safetensors(&adapter.weights_path).unwrap();
    assert_eq!(adapter.projections.len(), expected_count);
    let mut targets = std::collections::BTreeSet::new();
    let mut worst_error = 0.0f32;
    let mut largest_delta = 0.0f32;
    for item in &adapter.projections {
        targets.insert(item.projection);
        let routed = matches!(
            item.projection,
            QwenLoraProjection::MlpExpertsGateUpProj | QwenLoraProjection::MlpExpertsDownProj
        );
        let n = if routed {
            adapter.geometry.num_experts
        } else {
            1
        };
        let rank = item.rank as usize;
        let (width, height) = (item.in_features, item.out_features);
        let a = host(&factors[&item.lora_a_key]);
        let b = host(&factors[&item.lora_b_key]);
        // A permuted expert order distinguishes the expert axis from the rank axis.
        let ids: Vec<i32> = (0..n as i32).rev().collect();
        let vals: Vec<f32> = (0..n * width)
            .map(|i| ((i * 13 + 7) % 43) as f32 / 32.0 - 0.5)
            .collect();
        let x = Array::from_slice(&vals, &[n as i32, 1, width as i32])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let (base, got) = model
            .probe_qwen4_lora(
                item.layer,
                item.projection,
                &x,
                &Array::from_slice(&ids, &[n as i32]),
            )
            .unwrap();
        let (base, got) = (host(&base), host(&got));
        assert_eq!(got.len(), n * height);
        let mut effect = 0.0f32;
        for (row, &e) in ids.iter().enumerate() {
            let e = e as usize;
            let low: Vec<f32> = (0..rank)
                .map(|r| {
                    let offset = (e * rank + r) * width;
                    (0..width)
                        .map(|i| vals[row * width + i] * a[offset + i])
                        .sum()
                })
                .collect();
            for o in 0..height {
                let delta = (0..rank)
                    .map(|r| low[r] * b[(o * rank + r) * n + e])
                    .sum::<f32>()
                    * item.scale as f32;
                let y = base[row * height + o];
                let expected = y + delta;
                let diff = (got[row * height + o] - expected).abs();
                // BF16 cast of residual plus BF16 host add, one ulp of each.
                let rounding = (expected.abs() + delta.abs()) / 128.0 + 1e-4;
                assert!(
                    diff <= rounding,
                    "layer {}, {:?}, expert {e}, row {o}: {diff} exceeds {rounding}",
                    item.layer,
                    item.projection
                );
                effect = effect.max((got[row * height + o] - y).abs());
                worst_error = worst_error.max(diff);
                largest_delta = largest_delta.max(delta.abs());
            }
        }
        assert!(
            effect > 0.0,
            "unobserved residual on layer {} {:?}",
            item.layer,
            item.projection
        );
    }
    assert_eq!(targets.len(), 14);
    println!("{} actual projections: peak residual {largest_delta}, maximum factor-oracle error {worst_error}", adapter.projections.len());
}

fn digest(out: &core_llm::CompletedTextLlm) -> Option<&str> {
    out.execution
        .resolved()
        .expect("sealed provider output")
        .adapter_digest
        .as_deref()
}

fn run_identified(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
    identity: Option<&str>,
) -> (TextLlmOutput, Vec<u32>) {
    let mut ids = Vec::new();
    let done = provider
        .generate_with_execution_report(req, &mut |event| {
            if let CoreEvent::Token { id, .. } = event {
                ids.push(id);
            }
        })
        .unwrap();
    assert_eq!(digest(&done), identity);
    (done.output, ids)
}

/// Pick using only cold serial generation, before examining any optimized path.
fn distinguishing_request(providers: &[LlamaProvider; 3]) -> (TextLlmRequest, [Vec<u32>; 3]) {
    let topics = [
        "landscape",
        "garden",
        "cat",
        "airplane",
        "calendar",
        "steel",
        "ocean",
        "copper",
    ];
    for instruction in ["Describe", "Sketch", "Explain", "Name the color of"] {
        for topic in topics {
            let request = asking(
                &TextLlmRequest {
                    max_new_tokens: 16,
                    ..text_request(&format!("{instruction} the {topic}."))
                },
                Speculative::Off,
            );
            let ids = providers.each_ref().map(|provider| {
                provider.clear_prefix_cache();
                run(provider, &request).1
            });
            if ids.iter().all(|v| v.len() >= 3)
                && ids[0] != ids[1]
                && ids[0] != ids[2]
                && ids[1] != ids[2]
            {
                println!("Discriminating serial request {instruction} the {topic}: {ids:?}");
                return (request, ids);
            }
        }
    }
    panic!("no serial request distinguished the base and both adapters");
}

/// Recover the real conversation checkpoint and compare every resumed hidden row and both
/// families of live cache state to the uninterrupted prefill.
fn check_prefix_state(model: &Qwen35Model, prompt: &[i32], hit: usize) {
    use crate::decode::engine::seq_rows;

    if model.adapter_workspace_per_token == 0 {
        return;
    }
    let mut cold = model.new_cache();
    cold.capture_boundary(hit as i32);
    let (hidden, logits) = model
        .prefill_hidden_and_last_logits(&input_ids(prompt), &mut cold, 0)
        .unwrap();
    let mut warm = cold.at_boundary(hit as i32).unwrap();
    assert_eq!(warm.offset(), hit as i32);
    let suffix = &prompt[hit..];
    let (warm_hidden, warm_logits) = model
        .prefill_hidden_and_last_logits(&input_ids(suffix), &mut warm, hit as i32)
        .unwrap();
    let suffix_hidden = seq_rows(&hidden, hit as i32, suffix.len() as i32).unwrap();
    assert!(
        host(&warm_hidden) == host(&suffix_hidden),
        "resumed MTP target hidden rows after {hit}"
    );
    assert!(
        host(&warm_logits) == host(&logits),
        "resumed prompt logits after {hit}"
    );
    assert!(
        warm.delta_states() == cold.delta_states(),
        "resumed conv/SSM state after {hit}"
    );
    assert!(
        warm.attn_states() == cold.attn_states(),
        "resumed attention state after {hit}"
    );
}

/// Keep zero, one, or both speculative drafts. Each kept prefix must have the plain
/// recurrence/conv state and score the next token identically after rollback.
fn verify_kept_rows(model: &Qwen35Model, prompt: &[i32]) {
    use crate::decode::engine::{seq_rows, SpeculativeTarget};
    use crate::models::qwen35::Qwen35Cache;

    let mut prefix = model.new_cache();
    model
        .decode_logits(&input_ids(prompt), &mut prefix, 0)
        .unwrap();
    let start = prefix.offset();
    let ids = [65, 153, 181];
    let mut verified = prefix.clone();
    verified.arm_checkpoints(ids.len() as i32);
    let (rows, passes) = model
        .forward_linear_verify(&mut verified, &input_ids(&ids), start, true)
        .unwrap();
    assert_eq!(passes, ids.len());
    let hidden = rows.hidden.unwrap();
    assert_eq!(hidden.shape()[1], ids.len() as i32);
    assert_eq!(rows.logits.shape()[1], ids.len() as i32);
    for (i, &token) in ids.iter().enumerate() {
        let i = i as i32;
        let (h, logits) = model
            .prefill_hidden_and_last_logits(&input_ids(&[token]), &mut prefix, start + i)
            .unwrap();
        assert!(
            host(&h) == host(&seq_rows(&hidden, i, 1).unwrap()),
            "MTP hidden row {i}"
        );
        assert!(
            host(&logits) == host(&seq_rows(&rows.logits, i, 1).unwrap()),
            "verification logits row {i}"
        );
        let mut kept = verified.clone();
        kept.truncate(start + i + 1).unwrap();
        assert!(
            kept.delta_states() == prefix.delta_states(),
            "recurrent or conv state after accepting {i} drafts"
        );
        let next = input_ids(&[12]);
        let after = |cache: &mut Qwen35Cache| {
            host(&model.decode_logits(&next, cache, start + i + 1).unwrap())
        };
        assert!(
            after(&mut kept) == after(&mut prefix.clone()),
            "continuation after accepting {i} drafts"
        );
    }
}

fn isolated_requests(
    provider: &LlamaProvider,
    identity: Option<&str>,
    plain: &TextLlmRequest,
    expected: &[u32],
) -> u64 {
    let mut accepted = 0;
    let other = asking(
        &TextLlmRequest {
            max_new_tokens: 6,
            ..text_request("What color is it?")
        },
        Speculative::Off,
    );
    let requests = [plain.clone(), other];
    let serial: Vec<_> = requests
        .iter()
        .map(|request| {
            provider.clear_prefix_cache();
            let (out, ids) = run_identified(provider, request, identity);
            assert_eq!(out.decode.unwrap().prefix_hit_tokens, 0);
            assert!(!ids.is_empty());
            ids
        })
        .collect();
    assert_eq!(serial[0], expected);
    provider.clear_prefix_cache();
    let mut tokens = [Vec::new(), Vec::new()];
    let outputs = provider.generate_batch_with_execution_report(&requests, &mut |index, event| {
        if let CoreEvent::Token { id, .. } = event {
            tokens[index].push(id);
        }
    });
    for (slot, out) in outputs.into_iter().enumerate() {
        let out = out.unwrap();
        assert_eq!(digest(&out), identity);
        assert_eq!(out.output.decode.unwrap().path, "continuous");
        assert_eq!(tokens[slot], serial[slot]);
    }

    let report_mtp = |decode: &core_llm::DecodeReport| {
        assert_eq!(decode.proposer, ProposerKind::Mtp);
        assert!(decode.proposed_tokens > 0);
        assert!(decode.verify_steps >= decode.proposed_tokens);
        println!(
            "MTP prefix_hit={} proposed={} accepted={} verification_passes={}",
            decode.prefix_hit_tokens,
            decode.proposed_tokens,
            decode.accepted_tokens,
            decode.verify_steps
        );
        decode.accepted_tokens
    };
    for strategy in [
        Speculative::Off,
        Speculative::proposer(SpeculativeProposer::Mtp, 2),
    ] {
        let first = asking(plain, strategy);
        provider.clear_prefix_cache();
        let (out, ids) = run_identified(provider, &first, identity);
        assert_eq!(ids, serial[0], "cold {strategy:?} identity={identity:?}");
        if strategy != Speculative::Off {
            accepted += report_mtp(out.decode.as_ref().unwrap());
        }
        // Replay this exact discriminating request with its own prompt cached.
        let (warm, warm_ids) = run_identified(provider, &first, identity);
        let decode = warm.decode.unwrap();
        assert!(decode.prefix_hit_tokens > 0);
        if strategy != Speculative::Off {
            accepted += report_mtp(&decode);
        }
        assert_eq!(
            warm_ids, expected,
            "warm {strategy:?} identity={identity:?}"
        );
    }
    accepted
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn qwen4_peft_tiny_parity_and_isolation() {
    let fixture = Fixture::open();
    let base = fixture.root.join("base");
    fp32_on_cpu(|| {
        for identity in IDENTITIES {
            let provider = LlamaProvider::load(&fixture.spec(&base, identity)).unwrap();
            for case in CASES {
                let got = fixture.logits(provider.qwen35_model().unwrap(), case);
                let expected = host(&fixture.reference[&format!("bf16.{identity}.{case}.logits")]);
                let delta = max_difference(
                    &expected,
                    &host(&fixture.reference[&format!("bf16.base.{case}.logits")]),
                );
                let error = max_difference(&got, &expected);
                println!("Transformers+PEFT {identity}/{case}: maximum error {error}, adapter change {delta}, tolerance {}",fixture.tolerance);
                assert_eq!(got.len(), expected.len());
                assert!(error <= fixture.tolerance);
                if identity != "base" {
                    assert!(delta > 10.0 * fixture.tolerance);
                }
            }
        }
        crate::model_inference_device::record_model_inference_device();
    });

    let output = tempfile::tempdir().unwrap();
    for tier in [None, Some(Quantize::Q4), Some(Quantize::Q8)] {
        let path = if let Some(q) = tier {
            let path = output.path().join(format!("{q:?}"));
            prepare(&base, &path, q);
            core_llm::adapter::write_qwen4_proof_base(&base, &path).unwrap();
            path
        } else {
            base.clone()
        };
        let base_price = LlamaProvider::load_memory_estimate(&fixture.spec(&path, "base")).unwrap();
        let mut plain_logits = Vec::new();
        let providers =
            IDENTITIES.map(|identity| LlamaProvider::load(&fixture.spec(&path, identity)).unwrap());
        let (request, expected_ids) = distinguishing_request(&providers);
        let mut accepted = 0;
        let mut previous_digest = None;
        let mut previous_logits = Vec::new();
        let mut shared_prefix: Option<PrefixCache> = None;
        for (i, (identity, mut provider)) in IDENTITIES.into_iter().zip(providers).enumerate() {
            let spec = fixture.spec(&path, identity);
            let validated = core_llm::adapter::validate_qwen_adapter_load(&spec).unwrap();
            let digest = validated
                .as_ref()
                .map(|v| v.identity.adapter_digest.clone());
            assert_eq!(
                provider.adapter_identity().map(|a| &a.adapter_digest),
                digest.as_ref()
            );
            assert_eq!(provider.prefix.borrow().active_adapter(), digest.as_deref());
            assert!(provider.descriptor().capabilities.supports_lora_adapter);
            // Use the same cache for otherwise identical requests across all three
            // provider loads. Entries from the preceding model must be a miss.
            if let Some(mut cache) = shared_prefix.take() {
                cache.set_active_adapter(digest.clone());
                provider.prefix.replace(cache);
            }
            let cache_request = asking(&text_request("Keep this exact prefix."), Speculative::Off);
            let (cold, cold_ids) = run(&provider, &cache_request);
            assert_eq!(cold.decode.unwrap().prefix_hit_tokens, 0);
            let (warm, warm_ids) = run(&provider, &cache_request);
            let hit = warm.decode.unwrap().prefix_hit_tokens as usize;
            let (_, prompt) = provider
                .render_prompt(&cache_request, &cache_request.messages)
                .unwrap();
            assert!(hit > 0 && hit < prompt.len());
            println!(
                "{tier:?}/{identity}: restored {hit} of {} prompt tokens",
                prompt.len()
            );
            if matches!(tier, Some(Quantize::Q4)) && identity != "adapter" {
                crate::models::qwen35::qwen4::tests::prefill_trace::trace(
                    provider.qwen35_model().unwrap(),
                    &prompt,
                    hit,
                    identity,
                )
                .unwrap();
            }
            check_prefix_state(provider.qwen35_model().unwrap(), &prompt, hit);
            assert_eq!(
                cold_ids, warm_ids,
                "{tier:?}/{identity}: restored {hit} prompt tokens"
            );
            shared_prefix = Some(provider.prefix.replace(
                PrefixCache::with_budget(64 * 1024 * 1024).with_active_adapter(digest.clone()),
            ));
            let model = provider.qwen35_model().unwrap();
            assert_eq!(
                model.resident_quant().map(|q| q.bits),
                tier.map(|q| if q == Quantize::Q4 { 4 } else { 8 })
            );
            if let Some(adapter) = validated.as_ref() {
                let adapted_price = LlamaProvider::load_memory_estimate(&spec).unwrap();
                let extra = adapted_price.required_bytes - base_price.required_bytes;
                assert!(extra >= adapter.identity.adapter_weight_bytes);
                assert_eq!(
                    adapted_price.without_mtp_head_bytes.unwrap()
                        - base_price.without_mtp_head_bytes.unwrap(),
                    extra
                );
                assert!(model.adapter_workspace_per_token > 0);
                assert!(adapted_price.working_room_bytes >= base_price.working_room_bytes);
                check_factors(model, adapter, fixture.targets);
            }
            verify_kept_rows(model, &fixture.ids("long"));
            let logits: Vec<_> = CASES
                .iter()
                .map(|case| fixture.logits(model, case))
                .collect();
            accepted += isolated_requests(&provider, digest.as_deref(), &request, &expected_ids[i]);
            if identity == "base" {
                plain_logits = logits.clone();
            } else {
                assert_ne!(digest, previous_digest);
                for (i, case) in CASES.iter().enumerate() {
                    let change = max_difference(&logits[i], &plain_logits[i]);
                    assert!(change > 0.0 && logits[i] != previous_logits[i]);
                    println!("{tier:?}/{identity}/{case}: native max logit change {change}");
                }
                let Decoder::Qwen35(model) = &mut provider.model else {
                    unreachable!()
                };
                let factors = validated.as_ref().unwrap();
                assert!(model.apply_validated_qwen_lora(factors).is_err());
                assert_eq!(fixture.logits(model, "short"), logits[0]);
                model.clear_qwen_lora_adapter().unwrap();
                for (i, case) in CASES.iter().enumerate() {
                    assert_eq!(
                        fixture.logits(model, case),
                        plain_logits[i],
                        "base logits after clear"
                    );
                }
            }
            previous_digest = digest;
            previous_logits = logits;
        }
        assert!(accepted > 0, "{tier:?} must accept actual MTP drafts");
        let fresh = LlamaProvider::load(&fixture.spec(&path, "base")).unwrap();
        isolated_requests(&fresh, None, &request, &expected_ids[0]);
    }
    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::qwen4_tests::lora::qwen4_peft_tiny_parity_and_isolation");
}
